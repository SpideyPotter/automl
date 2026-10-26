"""One long-lived GPU pod; every run is exec'd into it.

Why not a Job per run: there is exactly one GPU, so per-run Jobs buy nothing
and cost an image pull and a cold dependency install each time. A single pod
also sidesteps Kyverno's require-gpu rule for setup, because the pod that runs
the install is the pod that already holds the GPU.

Polling does not use `kubectl exec` or `kubectl logs`: the trainer writes
status.json, train.log and events.jsonl onto the shared volume, which the host
reads directly. exec is needed only to start a run, cancel one, and install
dependencies once.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shlex
import time
from pathlib import Path

import yaml
from jinja2 import Template

from automl.backends.base import Capacity, StatusReport
from automl.core.config import get_settings
from automl.core.db import Run, RunState
from automl.core.profile import ClusterProfile

log = logging.getLogger("automl.backends.k8s")

POD_READY_TIMEOUT = 300.0
SETUP_TIMEOUT = 1800.0


class PodNotReady(RuntimeError):
    pass


class K8sBackend:
    name = "k8s"

    def __init__(self, profile: ClusterProfile):
        if profile.k8s is None:
            raise ValueError("profile.backend == 'k8s' but no k8s section")
        self.profile = profile
        self.k = profile.k8s
        self.settings = get_settings()
        self._api = None
        self._setup_ok = False

    # ---- client ----------------------------------------------------------
    @property
    def api(self):
        if self._api is None:
            from kubernetes import client, config

            if self.k.auth == "incluster":
                config.load_incluster_config()
            else:
                config.load_kube_config(context=self.k.kubeconfig_context)
            self._api = client.CoreV1Api()
        return self._api

    def _in_pod(self, host_path: Path | str) -> str:
        """Translate a host path to the path the pod sees."""
        root = Path(self.settings.root).resolve()
        p = Path(host_path).resolve()
        try:
            return str(Path(self.k.mount_path) / p.relative_to(root))
        except ValueError:
            return str(p)

    # ---- pod lifecycle ---------------------------------------------------
    def render_pod(self) -> dict:
        import yaml as _yaml

        tpl = Template((self.settings.root / "k8s" / "trainer_pod.yaml.j2").read_text())
        rendered = tpl.render(
            pod_name=self.k.pod_name,
            labels=self.k.required_labels,
            image=self.k.image,
            mount=self.k.mount_path,
            pod_python=self.k.pod_python,
            cpu=self.k.cpu,
            memory=self.k.memory,
            shm_size=self.k.shm_size,
            gpu_resource=self.k.gpu_resource,
            gpu_count=self.k.gpu_count,
            run_as_user=self.k.run_as_user,
            run_as_group=self.k.run_as_group if self.k.run_as_group is not None else self.k.run_as_user,
            storage_kind=self.k.storage_kind,
            host_path=self.k.host_path,
            pvc_name=self.k.pvc_name,
        )
        return _yaml.safe_load(rendered)

    def pod_phase(self) -> str | None:
        from kubernetes.client.rest import ApiException

        try:
            pod = self.api.read_namespaced_pod(self.k.pod_name, self.k.namespace)
        except ApiException as exc:
            if exc.status == 404:
                return None
            raise
        return pod.status.phase

    def pod_problems(self) -> list[str]:
        """Container-level reasons a pod isn't usable: image pull failures, OOM
        kills, scheduling refusals. These never reach train.log."""
        from kubernetes.client.rest import ApiException

        out: list[str] = []
        try:
            pod = self.api.read_namespaced_pod(self.k.pod_name, self.k.namespace)
        except ApiException:
            return ["pod not found"]
        for cond in pod.status.conditions or []:
            if cond.status != "True" and cond.reason:
                out.append(f"{cond.type}: {cond.reason} {cond.message or ''}".strip())
        for cs in (pod.status.container_statuses or []) + (pod.status.init_container_statuses or []):
            st = cs.state
            if st and st.waiting and st.waiting.reason:
                out.append(f"waiting: {st.waiting.reason} {st.waiting.message or ''}".strip())
            if st and st.terminated and st.terminated.reason:
                out.append(
                    f"terminated: {st.terminated.reason} exit={st.terminated.exit_code}".strip()
                )
        try:
            events = self.api.list_namespaced_event(
                self.k.namespace,
                field_selector=f"involvedObject.name={self.k.pod_name}",
            )
            for ev in sorted(events.items, key=lambda e: e.last_timestamp or 0)[-5:]:
                if ev.type == "Warning":
                    out.append(f"event {ev.reason}: {ev.message}")
        except ApiException:
            pass
        return out

    def ensure_pod(self, wait: bool = True) -> None:
        from kubernetes.client.rest import ApiException

        phase = self.pod_phase()
        if phase in ("Succeeded", "Failed"):
            log.warning("trainer pod in phase %s; recreating", phase)
            self.delete_pod()
            phase = None
        if phase is None:
            log.info("creating trainer pod %s", self.k.pod_name)
            try:
                self.api.create_namespaced_pod(self.k.namespace, self.render_pod())
            except ApiException as exc:
                if exc.status != 409:  # already created by a concurrent tick
                    raise PodNotReady(f"could not create pod: {exc.body or exc.reason}") from exc
        if not wait:
            return
        deadline = time.time() + POD_READY_TIMEOUT
        while time.time() < deadline:
            if self.pod_phase() == "Running":
                return
            time.sleep(3)
        raise PodNotReady(
            f"pod {self.k.pod_name} not Running after {POD_READY_TIMEOUT:.0f}s: "
            + "; ".join(self.pod_problems()[:4])
        )

    def delete_pod(self) -> None:
        from kubernetes.client.rest import ApiException

        try:
            self.api.delete_namespaced_pod(
                self.k.pod_name, self.k.namespace, grace_period_seconds=10
            )
        except ApiException as exc:
            if exc.status != 404:
                raise
        deadline = time.time() + 120
        while time.time() < deadline and self.pod_phase() is not None:
            time.sleep(2)

    # ---- exec ------------------------------------------------------------
    def exec(self, command: str, timeout: float = 120.0) -> tuple[int, str]:
        from kubernetes.stream import stream

        resp = stream(
            self.api.connect_get_namespaced_pod_exec,
            self.k.pod_name,
            self.k.namespace,
            command=["/bin/bash", "-lc", command],
            stderr=True,
            stdout=True,
            stdin=False,
            tty=False,
            _preload_content=False,
        )
        chunks: list[str] = []
        deadline = time.time() + timeout
        while resp.is_open() and time.time() < deadline:
            resp.update(timeout=1)
            if resp.peek_stdout():
                chunks.append(resp.read_stdout())
            if resp.peek_stderr():
                chunks.append(resp.read_stderr())
        out = "".join(chunks)
        # Channel 3 carries the exec status as a k8s Status object; the real
        # exit code is buried in details.causes[reason=ExitCode].
        try:
            payload = json.loads(resp.read_channel(3, timeout=5))
            if payload.get("status") == "Success":
                rc = 0
            else:
                causes = payload.get("details", {}).get("causes", [])
                code = next(
                    (c.get("message") for c in causes if c.get("reason") == "ExitCode"), None
                )
                rc = int(code) if code is not None and str(code).isdigit() else 1
        except Exception as exc:
            raise PodNotReady("pod exec did not return a valid exit status") from exc
        finally:
            resp.close()
        return rc, out

    # ---- one-time dependency install -------------------------------------
    def setup_marker_path(self) -> Path:
        return self.settings.root / self.k.setup_marker

    def ensure_setup(self, force: bool = False) -> str:
        """Install training deps into <mount>/.local, once.

        The marker lives on the shared volume, so it is visible from the host
        and survives pod restarts - the install is not repeated per run.
        """
        revision = hashlib.sha256(
            (self.settings.root / "trainer/requirements-pod.txt").read_bytes()
            + (self.settings.root / "k8s/setup.sh").read_bytes()
        ).hexdigest()
        marker = self.setup_marker_path()
        if not force and marker.is_file() and marker.read_text().strip() == revision:
            self._setup_ok = True
            return "already set up"
        self.ensure_pod()
        script = self._in_pod(self.settings.root / "k8s" / "setup.sh")
        cmd = f"bash {shlex.quote(script)} {shlex.quote(self.k.mount_path)} {shlex.quote(self.k.pod_python)}"
        log.info("running one-time pod setup")
        rc, out = self.exec(cmd, timeout=SETUP_TIMEOUT)
        if rc != 0 or not marker.is_file() or marker.read_text().strip() != revision:
            raise PodNotReady(f"pod setup failed (rc={rc}):\n{out[-4000:]}")
        self._setup_ok = True
        return out[-4000:]

    # ---- Backend protocol ------------------------------------------------
    def submit(self, run: Run) -> str:
        self.ensure_pod()
        if not self._setup_ok:
            self.ensure_setup()

        run_dir = run.dir()
        run_dir.mkdir(parents=True, exist_ok=True)

        # If a trainer from an earlier submission is still alive in the pod,
        # adopt it rather than launching a duplicate. This is the backstop for
        # an API restart between submit() and the database commit.
        adopted = self._adopt_live_trainer(run)
        if adopted:
            log.warning("run %s already has a live trainer (pid %s); adopting it", run.id, adopted)
            return f"{self.k.pod_name}:{run.study_id}:{run.id}:{adopted}"

        # Persist the assigned device before launch so restart recovery sees it.
        if self.profile.concurrency > 1:
            occupied = set()
            for directory in self._live_run_dirs():
                cfg = yaml.safe_load((directory / "config.yaml").read_text())
                occupied.add(str(cfg["device"]))
            device = next((str(i) for i in range(self.k.gpu_count) if str(i) not in occupied), None)
            if device is None:
                raise PodNotReady("no unassigned GPU available")
            cfg_path = run_dir / "config.yaml"
            cfg = yaml.safe_load(cfg_path.read_text())
            cfg["device"] = device
            cfg_path.write_text(yaml.safe_dump(cfg))

        pod_dir = self._in_pod(run_dir)
        trainer = self._in_pod(self.settings.root / "trainer" / "train.py")
        pid_file = f"{pod_dir}/pid"

        # setsid detaches the trainer from the exec channel, so this call
        # returns immediately and the run survives the connection closing.
        cmd = (
            f"cd {shlex.quote(self.k.mount_path)} || exit 1; "
            f"mkdir -p {shlex.quote(pod_dir)} || exit 1; "
            f"setsid nohup python {shlex.quote(trainer)} {shlex.quote(pod_dir)} "
            f">> {shlex.quote(pod_dir)}/train.log 2>&1 < /dev/null & "
            f"echo $! > {shlex.quote(pid_file)}; sleep 1; cat {shlex.quote(pid_file)}"
        )
        rc, out = self.exec(cmd, timeout=60)
        pid = out.strip().splitlines()[-1].strip() if out.strip() else ""
        if not pid.isdigit():
            raise PodNotReady(f"could not start trainer in pod (rc={rc}): {out[-1000:]}")
        # The handle carries study_id as well as run_id so the run directory
        # can be computed, not searched for: a stale studies/<other>/runs/<id>
        # left by an earlier database would otherwise shadow the real one and
        # we would read the wrong run's status.json.
        return f"{self.k.pod_name}:{run.study_id}:{run.id}:{pid}"

    def recover(self, run: Run) -> str | None:
        pid_file = run.dir() / "pid"
        try:
            pid = int(pid_file.read_text().strip())
        except (ValueError, OSError):
            return None
        try:
            state = json.loads((run.dir() / "status.json").read_text()).get("state")
        except (ValueError, OSError):
            state = None
        if state in ("succeeded", "failed") or (
            self.pod_phase() == "Running" and self._trainer_alive(pid, run.dir())
        ):
            return f"{self.k.pod_name}:{run.study_id}:{run.id}:{pid}"
        return None

    def _adopt_live_trainer(self, run: Run) -> str | None:
        """Return the pid of a trainer still running for this run, if any."""
        pid_file = run.dir() / "pid"
        status_file = run.dir() / "status.json"
        if not pid_file.exists() or status_file.exists():
            return None
        try:
            pid = pid_file.read_text().strip()
        except OSError:
            return None
        if not pid.isdigit():
            return None
        return pid if self._trainer_alive(int(pid), run.dir()) else None

    def _trainer_alive(self, pid: int, run_dir: Path) -> bool:
        """Check identity as well as liveness: pod restarts can reuse PIDs.

        Exec errors propagate rather than being mistaken for a dead trainer.
        """
        script = (
            "import pathlib,sys; "
            "p=pathlib.Path('/proc')/sys.argv[1]; "
            "stat=(p/'stat').read_text(); "
            "cmd=(p/'cmdline').read_bytes().split(bytes([0])); "
            "sys.exit(0 if stat.rsplit(')',1)[1].split()[0] != 'Z' "
            "and sys.argv[2].encode() in cmd else 1)"
        )
        rc, _ = self.exec(
            f"python -c {shlex.quote(script)} {pid} {shlex.quote(self._in_pod(run_dir))}",
            timeout=20,
        )
        return rc == 0

    def _live_run_dirs(self) -> list[Path]:
        candidates = []
        for pid_file in self.settings.studies_dir.glob("*/runs/*/pid"):
            try:
                status = json.loads((pid_file.parent / "status.json").read_text())
                if status.get("state") in ("succeeded", "failed", "cancelled"):
                    continue
            except (OSError, json.JSONDecodeError):
                pass
            try:
                pid = int(pid_file.read_text().strip())
            except (OSError, ValueError):
                continue
            candidates.append((pid, pid_file.parent))
        if not candidates or self.pod_phase() != "Running":
            return []
        return [directory for pid, directory in candidates if self._trainer_alive(pid, directory)]

    @staticmethod
    def _parse(handle: str) -> tuple[str, int | None, int, int]:
        parts = handle.split(":")
        if len(parts) == 4:
            pod, study_id, run_id, pid = parts
            return pod, int(study_id), int(run_id), int(pid)
        # Handles written before study_id was included.
        pod, run_id, pid = parts
        return pod, None, int(run_id), int(pid)

    def _run_dir(self, study_id: int | None, run_id: int) -> Path | None:
        if study_id is not None:
            d = self.settings.studies_dir / str(study_id) / "runs" / str(run_id)
            return d if d.exists() else None
        matches = sorted(self.settings.studies_dir.glob(f"*/runs/{run_id}"))
        if len(matches) > 1:
            log.warning(
                "run %s matches %d directories (%s); legacy handle cannot disambiguate",
                run_id, len(matches), ", ".join(str(m) for m in matches),
            )
        return matches[0] if matches else None

    def status(self, handle: str) -> StatusReport:
        _, study_id, run_id, pid = self._parse(handle)
        run_dir = self._run_dir(study_id, run_id)
        status_file = run_dir / "status.json" if run_dir else None

        if status_file and status_file.exists():
            try:
                data = json.loads(status_file.read_text())
            except (json.JSONDecodeError, OSError):
                data = {}
            state = data.get("state")
            if state == "succeeded":
                return StatusReport(RunState.succeeded)
            if state == "failed":
                return StatusReport(
                    RunState.failed,
                    error=data.get("error", "trainer failed"),
                    diagnostics=(data.get("traceback", "") or "").splitlines()[-25:],
                )
            if state == "running":
                phase = self.pod_phase()
                if phase != "Running":
                    # The pod died under a live run: OOM kill, eviction, node drain.
                    return StatusReport(
                        RunState.failed,
                        error=f"trainer pod left Running (phase={phase}) mid-run",
                        diagnostics=self.pod_problems(),
                    )
                if run_dir and not self._trainer_alive(pid, run_dir):
                    return StatusReport(RunState.failed, error="trainer exited without a terminal status")
                return StatusReport(RunState.running)

        phase = self.pod_phase()
        if phase is None:
            return StatusReport(
                RunState.failed, error="trainer pod disappeared before the run started",
                diagnostics=self.pod_problems(),
            )
        if phase != "Running":
            return StatusReport(RunState.submitted, diagnostics=self.pod_problems())
        if run_dir and not self._trainer_alive(pid, run_dir):
            return StatusReport(RunState.failed, error="trainer exited before reporting startup")
        return StatusReport(RunState.submitted)

    def cancel(self, handle: str) -> None:
        _, study_id, run_id, pid = self._parse(handle)
        try:
            directory = self._run_dir(study_id, run_id)
            if directory is None or not self._trainer_alive(pid, directory):
                return
            # Kill the process group; the trainer spawns dataloader workers.
            self.exec(f"kill -TERM -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null || true", timeout=30)
        except Exception:
            log.warning("cancel exec failed for %s", handle, exc_info=True)

    def cleanup(self, handle: str) -> None:
        """The pod is shared and long-lived, so there is nothing per-run to
        release. Idle shutdown is handled by the scheduler, not here."""
        return

    def capacity(self) -> Capacity:
        total = self.profile.concurrency
        active = len(self._live_run_dirs())

        foreign = None
        used, limit = self.gpu_quota()
        if used is not None and limit:
            # Quota consumed beyond our own pod means something else holds the
            # GPU. Without this the scheduler would retry submits forever.
            ours = 1 if self.pod_phase() in ("Running", "Pending") else 0
            if used > ours * self.k.gpu_count:
                foreign = (
                    f"{self.k.gpu_resource} usage {used}/{limit} exceeds this service's "
                    f"{ours * self.k.gpu_count}; another workload holds the GPU"
                )
        return Capacity(free_slots=max(0, total - active), total_slots=total, foreign_usage=foreign)

    def gpu_quota(self) -> tuple[int | None, int | None]:
        """Read real GPU usage from the namespace quota, not our own bookkeeping."""
        from kubernetes.client.rest import ApiException

        key = f"requests.{self.k.gpu_resource}"
        try:
            quotas = self.api.list_namespaced_resource_quota(self.k.namespace)
        except ApiException:
            return None, None
        for q in quotas.items:
            hard = (q.status.hard or {}) if q.status else {}
            used = (q.status.used or {}) if q.status else {}
            if key in hard:
                try:
                    return int(used.get(key, 0)), int(hard[key])
                except (TypeError, ValueError):
                    return None, None
        return None, None
