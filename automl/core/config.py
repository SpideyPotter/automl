"""Process-wide settings. Paths are resolved once so nothing below the backend
addresses files by host path."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from automl.core.profile import ClusterProfile

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUTOML_", env_file=".env", extra="ignore")

    root: Path = ROOT
    profile_name: str = "local"
    db_url: str = ""
    host: str = "127.0.0.1"
    port: int = 8000
    poll_interval: float = 5.0
    # A run that never reports in-pod progress within this window is declared
    # failed: pre-start failures (image pull, OOM, admission) write no train.log.
    submit_timeout: float = 900.0
    roboflow_api_key: str | None = None
    # v2 assistant. Provider is a prefix on the model name, so switching
    # provider is one env var: groq/..., openai/gpt-4o, anthropic/..., xai/...
    # Tool calling is required, which rules out several Groq models.
    llm_model: str = "groq/openai/gpt-oss-120b"
    llm_api_key: str | None = None
    # Sign-in. Off keeps the SSH-tunnel setup working as before; turn it on
    # before the API is reachable from anywhere else (a phone, a proxy).
    auth: bool = False
    token_days: int = 90

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def weights_dir(self) -> Path:
        return self.root / "weights"

    @property
    def studies_dir(self) -> Path:
        return self.root / "studies"

    @property
    def profile_path(self) -> Path:
        return self.root / "profiles" / f"{self.profile_name}.yaml"

    def profile(self) -> ClusterProfile:
        return ClusterProfile.load(self.profile_path)

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.weights_dir, self.studies_dir):
            d.mkdir(parents=True, exist_ok=True)

    def sqlalchemy_url(self) -> str:
        if self.db_url:
            return self.db_url
        database = self.root / "automl.db"
        legacy = self.root / "idts.db"
        if not database.exists() and legacy.exists():
            database = legacy
        return f"sqlite:///{database}"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
