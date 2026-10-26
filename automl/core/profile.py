"""Cluster profile: every target-specific value lives here, never in backend code.

Moving from the DGX to the in-house cluster is a new YAML file, not a code change.
See profiles/dgx.yaml and profiles/inhouse.yaml.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class K8sProfile(BaseModel):
    """Kubernetes-specific settings for one cluster."""

    namespace: str
    gpu_resource: str = Field(description="e.g. nvidia.com/mig-2g.35gb or nvidia.com/gpu")
    gpu_count: int = Field(1, ge=1)
    image: str
    required_labels: dict[str, str] = Field(default_factory=dict)
    cpu: str = "12"
    memory: str = "24Gi"
    shm_size: str = "8Gi"
    run_as_user: int | None = None
    run_as_group: int | None = None
    # One long-lived pod holds the GPU and every run is exec'd into it, rather
    # than a Job per run. The NGC image supplies torch+CUDA; deps installed
    # into <mount>/.local persist across pod restarts.
    pod_name: str = "automl-trainer"
    setup_marker: str = ".local/.automl_setup_done"
    # A sleeping pod still holds the GPU. Off by default; turn on to release the
    # slice back to the shared quota when the queue drains.
    idle_shutdown: bool = False
    idle_shutdown_seconds: int = 1800
    pod_python: str = "3.10"
    mount_path: str = "/workspace"
    # Storage: hostPath on the DGX (no PVC rights), PVC in-house.
    storage_kind: Literal["hostPath", "pvc"] = "hostPath"
    host_path: str | None = None
    pvc_name: str | None = None
    # Auth: kubeconfig on the DGX (cannot create rolebindings), in-cluster SA in-house.
    auth: Literal["kubeconfig", "incluster"] = "kubeconfig"
    kubeconfig_context: str | None = None
    # Kyverno require-gpu blocks CPU-only pods on the DGX; setup/util Jobs must
    # claim a GPU there, which makes them queue entries rather than side-tasks.
    gpu_always_required: bool = False


class ClusterProfile(BaseModel):
    """A named execution target."""

    name: str
    backend: Literal["k8s", "local"] = "k8s"
    concurrency: int = Field(1, ge=1, description="Concurrent runs. 1 on the DGX: one MIG slice.")
    device: str = Field("0", description="Ultralytics device string; 'cpu' for the dev loop.")
    # Batch defaults are MIG-sized on the DGX and need re-tuning on a full GPU.
    batch_defaults: dict[str, int] = Field(default_factory=dict)
    k8s: K8sProfile | None = None

    @model_validator(mode="after")
    def validate_gpu_slots(self):
        if self.backend == "k8s":
            if self.k8s is None:
                raise ValueError("k8s backend requires a k8s profile")
            if self.concurrency > self.k8s.gpu_count:
                raise ValueError("concurrency cannot exceed the pod GPU count")
            if self.concurrency > 1 and self.device != "0":
                raise ValueError("concurrent GPU runs require device='0'; devices are assigned per run")
        return self

    @classmethod
    def load(cls, path: str | Path) -> ClusterProfile:
        data = yaml.safe_load(Path(path).read_text())
        return cls.model_validate(data)

    def default_batch(self, model: str) -> int:
        """Pick a batch size from the model's scale suffix, e.g. 'yolov8s.pt' -> 16.

        Matches the scale letter that follows the version digits. A substring
        search would be wrong here: every 'yolo*' name contains an 'l'.
        """
        stem = Path(model).stem.lower()
        m = re.search(r"(?:yolo|yolov|rtdetr)[-_]?\d*([nsmlx])\b", stem)
        if m:
            scale = m.group(1)
            if scale in self.batch_defaults:
                return self.batch_defaults[scale]
        return self.batch_defaults.get("default", 16)
