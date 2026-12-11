"""Environment-based configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings (env prefix SKELETON_)."""

    model_config = SettingsConfigDict(env_prefix="SKELETON_", extra="ignore")

    dry_run: bool = Field(
        default=False, description="Skip external I/O; return deterministic data."
    )
    api_key: str | None = Field(default=None)
    data_dir: Path = Field(default=Path(".skeleton_data"))


@lru_cache
def get_settings() -> Settings:
    return Settings()
