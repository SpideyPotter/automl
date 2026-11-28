"""The `automl` command: start, stop and inspect the control plane.

    automl start [profile]     profiles: local (stub trainer, no GPU) | dgx | ...
    automl start dgx --foreground
    automl stop | status | logs [-f] | setup | url | version
    automl user add NAME [--role admin] | list | passwd NAME | role NAME ROLE | signout NAME | remove NAME

Stdlib only, so `automl status` and `automl stop` stay instant and work even
when the server's own imports are broken. The server is the same uvicorn app
scripts/dev.sh used to launch, started with this interpreter from the
workspace root (settings read `.env` and `profiles/` from there).
"""

from __future__ import annotations

import argparse
import contextlib
import getpass
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("AUTOML_ROOT") or Path(__file__).resolve().parents[1])
LOG = ROOT / "automl-api.log"
PID_FILE = ROOT / ".automl.pid"
START_TIMEOUT = 30.0


def _port(args) -> int:
    return int(getattr(args, "port", None) or os.environ.get("AUTOML_PORT") or 8000)


def _host(args) -> str:
    return getattr(args, "host", None) or os.environ.get("AUTOML_HOST") or "127.0.0.1"


def _request(port: int, path: str, method: str = "GET", timeout: float = 3.0) -> dict | None:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read() or b"{}")
    except (urllib.error.URLError, OSError, ValueError):
        return None


def health(port: int) -> dict | None:
    """The server's /healthz, or None when what is on the port is not AutoMl."""
    data = _request(port, "/healthz")
    return data if isinstance(data, dict) and data.get("ok") else None


def port_busy(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def server_pid(port: int) -> int | None:
    info = health(port) or {}
    if isinstance(info.get("pid"), int):
        return info["pid"]
    with contextlib.suppress(OSError, ValueError):
        pid = int(PID_FILE.read_text().split()[0])
        if _pid_alive(pid):
            return pid
    # A server started some other way (an older dev.sh): ask the kernel.
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
        out = subprocess.run(
            ["ss", "-ltnpH", f"sport = :{port}"], capture_output=True, text=True, timeout=5, check=False
        ).stdout
        if "pid=" in out:
            return int(out.split("pid=", 1)[1].split(",", 1)[0])
    return None


LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _settings():
    """App settings as the server will see them (.env is read from the workspace)."""
    os.chdir(ROOT)
    from automl.core.config import get_settings

    get_settings.cache_clear()
    return get_settings()


def auth_on(env: dict[str, str]) -> bool:
    if "AUTOML_AUTH" in env:
        return env["AUTOML_AUTH"].strip().lower() in {"1", "true", "yes", "on"}
    return _settings().auth


def server_env(profile: str, auth: bool = False) -> dict[str, str]:
    env = dict(os.environ, AUTOML_PROFILE_NAME=profile)
    if auth:
        env["AUTOML_AUTH"] = "true"
    if profile == "local":
        env.setdefault("AUTOML_TRAINER", "stub")
    return env


def uvicorn_cmd(host: str, port: int) -> list[str]:
    return [sys.executable, "-m", "uvicorn", "automl.api.app:app", "--host", host, "--port", str(port)]


def profiles() -> list[str]:
    return sorted(p.stem for p in (ROOT / "profiles").glob("*.yaml"))


def cmd_start(args) -> int:
    port, host = _port(args), _host(args)
    profile = args.profile or os.environ.get("AUTOML_PROFILE_NAME") or "local"
    if health(port):
        print(f"AutoMl already on http://127.0.0.1:{port}")
        return 0
    if port_busy(port):
        print(f"port {port} is in use by something that is not AutoMl.", file=sys.stderr)
        print(f"pick another:  automl start {profile} --port 8421", file=sys.stderr)
        return 1
    if profile not in profiles():
        print(f"no such profile: {profile} (have: {' '.join(profiles())})", file=sys.stderr)
        return 1

    cmd, env = uvicorn_cmd(host, port), server_env(profile, auth=args.auth)
    signed_in = auth_on(env)
    if host not in LOOPBACK and not signed_in and not args.insecure:
        print(f"refusing to listen on {host} with sign-in off: anyone who can reach it could run code on the GPU.",
              file=sys.stderr)
        print(f"turn sign-in on:  automl start {profile} --host {host} --auth", file=sys.stderr)
        return 1
    if signed_in and not _has_admin():
        print("sign-in is on but there is no admin account yet:  automl user add NAME --role admin",
              file=sys.stderr)
    if args.foreground:
        os.chdir(ROOT)
        os.execve(sys.executable, cmd, env)

    with LOG.open("wb") as log, open(os.devnull, "rb") as devnull:
        proc = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdin=devnull, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    PID_FILE.write_text(f"{proc.pid} {port}\n")
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline:
        if health(port):
            break
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    if not health(port):
        print(f"failed to start; last lines of {LOG}:", file=sys.stderr)
        print("\n".join(LOG.read_text(errors="replace").splitlines()[-20:]), file=sys.stderr)
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        PID_FILE.unlink(missing_ok=True)
        return 1
    trainer = env.get("AUTOML_TRAINER", "real")
    print(f"AutoMl on http://127.0.0.1:{port}  (profile={profile} trainer={trainer} "
          f"sign-in={'on' if signed_in else 'off'} pid={proc.pid})")
    print(f"tunnel from your machine:  ssh -L {port}:localhost:{port} {getpass.getuser()}@{socket.gethostname()}")
    if profile != "local":
        print("first run on a fresh pod:  automl setup")
    return 0


def cmd_stop(args) -> int:
    port = _port(args)
    if not health(port):
        print(f"AutoMl not running on :{port}")
        PID_FILE.unlink(missing_ok=True)
        return 0
    pid = server_pid(port)
    if pid is None:
        print(f"AutoMl is on :{port} but its pid is not known; stop it manually", file=sys.stderr)
        return 1
    os.kill(pid, signal.SIGTERM)
    for _ in range(60):
        if not health(port):
            break
        time.sleep(0.5)
    else:
        print(f"pid {pid} did not exit after SIGTERM", file=sys.stderr)
        return 1
    PID_FILE.unlink(missing_ok=True)
    print(f"stopped {pid}")
    return 0


def cmd_status(args) -> int:
    port = _port(args)
    info = health(port)
    if info:
        print(f"AutoMl running on :{port} (pid {server_pid(port) or 'not visible'})")
        print(json.dumps(info, indent=2))
        return 0
    if port_busy(port):
        print(f":{port} is in use by another service (not AutoMl)")
        return 1
    print(f"AutoMl not running on :{port}")
    return 3


def cmd_logs(args) -> int:
    if not LOG.exists():
        print(f"no log yet at {LOG}", file=sys.stderr)
        return 1
    lines = LOG.read_text(errors="replace").splitlines()
    print("\n".join(lines[-args.lines:]))
    if not args.follow:
        return 0
    with LOG.open(errors="replace") as fh, contextlib.suppress(KeyboardInterrupt):
        fh.seek(0, os.SEEK_END)
        while True:
            line = fh.readline()
            if line:
                sys.stdout.write(line)
                sys.stdout.flush()
            else:
                time.sleep(0.5)
    return 0


def cmd_setup(args) -> int:
    port = _port(args)
    if not health(port):
        print("AutoMl is not running; start it first:  automl start dgx", file=sys.stderr)
        return 1
    path = "/admin/setup" + ("?force=true" if args.force else "")
    print("installing trainer dependencies in the pod (this can take a few minutes)...")
    result = _request(port, path, method="POST", timeout=1800)
    if result is None:
        print("setup failed; see  automl logs", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2) if "output" not in result else result["output"])
    return 0


def cmd_url(args) -> int:
    port = _port(args)
    print(f"http://127.0.0.1:{port}")
    if not health(port):
        print("(not running)", file=sys.stderr)
        return 3
    return 0


def _has_admin() -> bool:
    _settings()
    from automl.core import users
    from automl.core.db import init_db

    init_db()
    return users.has_admin()


def _read_password(username: str) -> str:
    if not sys.stdin.isatty():
        return sys.stdin.readline().rstrip("\n")
    first = getpass.getpass(f"password for {username}: ")
    if getpass.getpass("again: ") != first:
        raise SystemExit("passwords did not match")
    return first


def cmd_user(args) -> int:
    _settings()
    from automl.core import users
    from automl.core.db import Role, init_db

    init_db()
    try:
        if args.action == "list":
            rows = users.list_users()
            if not rows:
                print("no users yet:  automl user add NAME --role admin")
            for u in rows:
                print(f"{u.username:<24} {u.role.value:<7} {'disabled' if u.disabled else ''}")
        elif args.action == "add":
            users.add_user(args.name, _read_password(args.name), Role(args.role))
            print(f"added {args.name} ({args.role})")
        elif args.action == "passwd":
            users.set_password(args.name, _read_password(args.name))
            print(f"changed the password for {args.name}; their devices are signed out")
        elif args.action == "role":
            users.set_role(args.name, Role(args.role))
            print(f"{args.name} is now {args.role}")
        elif args.action == "signout":
            print(f"signed {args.name} out of {users.sign_out_everywhere(args.name)} device(s)")
        elif args.action == "remove":
            users.remove_user(args.name)
            print(f"removed {args.name}")
    except users.UserError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def cmd_version(_args) -> int:
    from importlib.metadata import PackageNotFoundError, version

    try:
        print(f"automl {version('automl')}  ({ROOT})")
    except PackageNotFoundError:
        print(f"automl (not installed)  ({ROOT})")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="automl", description="AutoMl control plane")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_text):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--port", type=int, help="default $AUTOML_PORT or 8000")
        sp.set_defaults(fn=fn)
        return sp

    sp = add("start", cmd_start, "start the server in the background")
    sp.add_argument("profile", nargs="?", help="local (default) | dgx | ...")
    sp.add_argument("--host", help="bind address, default $AUTOML_HOST or 127.0.0.1")
    sp.add_argument("--foreground", "-f", action="store_true", help="run attached to this terminal")
    sp.add_argument("--auth", action="store_true", help="require sign-in (same as AUTOML_AUTH=true)")
    sp.add_argument("--insecure", action="store_true",
                    help="allow a non-loopback --host with sign-in off (not recommended)")
    add("stop", cmd_stop, "stop the server")
    add("status", cmd_status, "is it running, and its health")
    sp = add("logs", cmd_logs, "show the server log")
    sp.add_argument("--follow", "-f", action="store_true")
    sp.add_argument("--lines", "-n", type=int, default=40)
    sp = add("setup", cmd_setup, "one-time dependency install in the trainer pod")
    sp.add_argument("--force", action="store_true")
    add("url", cmd_url, "print the web UI address")
    add("version", cmd_version, "print the version and workspace")

    up = sub.add_parser("user", help="accounts for sign-in")
    up.set_defaults(fn=cmd_user)
    actions = up.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="list accounts")
    a = actions.add_parser("add", help="add an account (asks for the password; or pipe it on stdin)")
    a.add_argument("name")
    a.add_argument("--role", choices=["member", "admin"], default="member")
    for name, text in (("passwd", "set a new password and sign out their devices"),
                       ("signout", "sign out all of their devices"), ("remove", "delete the account")):
        actions.add_parser(name, help=text).add_argument("name")
    r = actions.add_parser("role", help="make someone a member or an admin")
    r.add_argument("name")
    r.add_argument("role", choices=["member", "admin"])
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
