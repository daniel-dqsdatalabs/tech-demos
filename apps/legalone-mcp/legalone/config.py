"""Environment-based configuration for Legal One MCP."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_prefix="LEGALONE_", extra="ignore")

    base_url: str = Field(
        default="https://br.legalone.thomsonreuters.com",
        description=(
            "Tenant Legal One URL (Brazil default). Set LEGALONE_BASE_URL to your "
            "organization's Thomson Reuters Legal One host."
        ),
    )
    headless: bool = Field(default=True, description="Run Chromium headless.")
    storage_state: Path = Field(
        default=Path(".legalone/storage_state.json"),
        description="Playwright storage state file for session reuse (LEGALONE_STORAGE_STATE).",
    )
    demo: bool = Field(
        default=False,
        description="When true (LEGALONE_DEMO=1), skip browser and return fake data.",
    )
    user: str | None = Field(default=None)
    password: str | None = Field(default=None)
    login_path: str = Field(
        default="/login",
        description="Path appended to base_url for sign-in. TODO: adjust per tenant.",
    )
    navigation_timeout_ms: int = Field(default=60_000)


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""

    return Settings()
