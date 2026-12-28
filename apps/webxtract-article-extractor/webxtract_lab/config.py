"""Environment-based configuration for the webxtract demo."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NODE_RUNNER_DIR = APP_ROOT / "node_runner"
DEFAULT_FIXTURES_DIR = APP_ROOT / "data" / "fixtures"
DEFAULT_USER_AGENT = (
    "webxtract-article-extractor/0.1 (+https://github.com/daniel-dqsdatalabs/tech-demos; research)"
)


class Settings(BaseSettings):
    """Runtime settings (env prefix WEBXTRACT_)."""

    model_config = SettingsConfigDict(env_prefix="WEBXTRACT_", extra="ignore")

    gradio_port: int = Field(default=7863, ge=1, le=65535)
    gradio_host: str = Field(default="127.0.0.1")
    node_bin: str = Field(default="node")
    npm_bin: str = Field(default="npm")
    node_runner_dir: Path = Field(default=DEFAULT_NODE_RUNNER_DIR)
    fixtures_dir: Path = Field(default=DEFAULT_FIXTURES_DIR)
    fetch_timeout_seconds: float = Field(default=20.0, gt=0)
    fetch_max_bytes: int = Field(default=5_000_000, gt=0)
    user_agent: str = Field(default=DEFAULT_USER_AGENT)
    node_timeout_seconds: float = Field(default=60.0, gt=0)

    @field_validator("node_runner_dir", "fixtures_dir", mode="before")
    @classmethod
    def _expand_path(cls, value: object) -> object:
        if isinstance(value, str):
            return Path(value).expanduser()
        return value


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
