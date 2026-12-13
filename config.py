"""Application configuration, environment variable loading, and privacy rules."""

from enum import Enum
import os
from urllib.parse import urlparse

from pydantic import BaseModel, Field

_LOCAL_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})


class ProviderKind(str, Enum):
    """Supported LLM backend modes."""

    OLLAMA = "ollama"
    CLOUD_OPENAI = "cloud_openai"


def is_local_endpoint(url: str) -> bool:
    """Return True only when a URL points strictly to the local machine."""
    parsed = urlparse(url.strip())
    hostname = (parsed.hostname or "").lower()
    return hostname in _LOCAL_HOSTNAMES


def validate_endpoint_url(url: str) -> str:
    """Validate LLM endpoint URL scheme, host, and transport security.

    Only http/https URLs without embedded credentials are permitted, and remote
    (non-localhost) endpoints must use HTTPS so API keys and hardware data are encrypted.
    """
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(
            f"Unsupported endpoint URL scheme '{parsed.scheme}'; only http and https are allowed."
        )
    if not parsed.hostname:
        raise ValueError(f"Invalid endpoint URL '{url}': missing hostname.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Endpoint URL must not embed username/password credentials.")
    if not is_local_endpoint(cleaned) and scheme != "https":
        raise ValueError(
            f"Remote endpoint '{cleaned}' must use HTTPS to protect credentials and hardware data."
        )
    return cleaned


def _env_bool(name: str, default: bool = False) -> bool:
    """Parse boolean environment variable flags safely."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class AppConfig(BaseModel):
    """Runtime settings loaded from explicit arguments or environment variables."""

    provider_kind: ProviderKind = Field(default=ProviderKind.OLLAMA)
    model_name: str = Field(default="qwen2.5:7b")
    ollama_base_url: str = Field(default="http://localhost:11434")
    cloud_base_url: str = Field(default="https://api.openai.com/v1")
    api_key_env_var: str = Field(
        default="OPENAI_API_KEY",
        description="Name of the environment variable holding the cloud API key.",
    )
    cloud_consent_granted: bool = Field(
        default=False,
        description="Explicit user permission to transmit hardware data to a remote LLM.",
    )
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    command_timeout_seconds: float = Field(default=5.0, gt=0)
    max_tool_iterations: int = Field(default=5, ge=1, le=20)

    def active_endpoint(self) -> str:
        """Return the base URL for the configured LLM provider."""
        if self.provider_kind == ProviderKind.OLLAMA:
            return self.ollama_base_url.rstrip("/")
        return self.cloud_base_url.rstrip("/")

    def requires_cloud_consent(self) -> bool:
        """Return True whenever hardware data could leave the local machine."""
        return self.provider_kind != ProviderKind.OLLAMA or not is_local_endpoint(
            self.active_endpoint()
        )

    def get_api_key(self) -> str | None:
        """Read the cloud API key from environment variables without storing it in code."""
        raw = os.environ.get(self.api_key_env_var)
        if raw is None:
            return None
        cleaned = raw.strip()
        return cleaned if cleaned else None

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Build configuration from environment variables."""
        raw_provider = os.environ.get("HARDWARE_QA_PROVIDER", ProviderKind.OLLAMA.value).strip().lower()
        provider = (
            ProviderKind(raw_provider)
            if raw_provider in {p.value for p in ProviderKind}
            else ProviderKind.OLLAMA
        )
        default_model = "qwen2.5:7b" if provider == ProviderKind.OLLAMA else "gpt-4o-mini"
        return cls(
            provider_kind=provider,
            model_name=os.environ.get("HARDWARE_QA_MODEL", default_model).strip() or default_model,
            ollama_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
            cloud_base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
            api_key_env_var=os.environ.get("HARDWARE_QA_API_KEY_ENV", "OPENAI_API_KEY").strip()
            or "OPENAI_API_KEY",
            cloud_consent_granted=_env_bool("HARDWARE_QA_CLOUD_CONSENT", default=False),
        )
