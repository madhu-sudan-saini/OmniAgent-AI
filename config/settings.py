"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application settings.

    Values are loaded from environment variables and an optional .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM provider selection
    llm_provider: Literal["groq", "openai", "ollama"] = Field(default="groq")

    # Groq
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="llama-3.3-70b-versatile")

    # OpenAI-compatible
    openai_api_key: str = Field(default="")
    openai_model: str = Field(default="gpt-4o-mini")
    openai_base_url: str = Field(default="https://api.openai.com/v1")

    # Ollama
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.2")

    # Tools
    tavily_api_key: str = Field(default="")

    # App behavior
    max_revisions: int = Field(default=2, ge=0, le=5)
    max_upload_mb: int = Field(default=10, ge=1, le=50)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    log_level: str = Field(default="INFO")
    chroma_persist_dir: str = Field(default="./chroma_db")

    # Runtime
    app_name: str = Field(default="OmniAgent AI")
    request_timeout: int = Field(default=60, ge=10, le=300)

    @property
    def max_upload_bytes(self) -> int:
        """Return upload limit in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def project_root(self) -> Path:
        """Return project root directory."""
        return Path(__file__).resolve().parents[1]

    def validate_provider_config(self, provider: str | None = None) -> None:
        """Validate that required credentials exist for the selected provider.

        Args:
            provider: Optional provider override.

        Raises:
            ValueError: If required configuration is missing.
        """
        selected = (provider or self.llm_provider).lower()
        if selected == "groq" and not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. Set it in .env or the app settings. "
                "Get a key from https://console.groq.com/."
            )
        if selected == "openai" and not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Set it in .env or the app settings."
            )
        if selected == "ollama":
            # Ollama is local; no API key required, but base URL must exist.
            if not self.ollama_base_url:
                raise ValueError("OLLAMA_BASE_URL is missing for Ollama provider.")
        if selected not in {"groq", "openai", "ollama"}:
            raise ValueError(f"Unsupported LLM provider: {selected}")

    def masked_summary(self) -> dict[str, str]:
        """Return a safe config summary without secrets."""
        return {
            "llm_provider": self.llm_provider,
            "groq_model": self.groq_model,
            "openai_model": self.openai_model,
            "ollama_model": self.ollama_model,
            "tavily_configured": "yes" if bool(self.tavily_api_key) else "no",
            "max_revisions": str(self.max_revisions),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
