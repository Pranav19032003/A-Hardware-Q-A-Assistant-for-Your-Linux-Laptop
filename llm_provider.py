"""LLM provider abstraction supporting local Ollama and cloud function-calling APIs."""

from abc import ABC, abstractmethod
from collections.abc import Callable
import json
from typing import Any, Literal
import urllib.error
import urllib.request

from pydantic import BaseModel, Field

from config import AppConfig, ProviderKind, is_local_endpoint, validate_endpoint_url


class LLMProviderError(Exception):
    """Base error for LLM provider failures."""


class MissingCredentialsError(LLMProviderError):
    """Raised when a cloud provider API key environment variable is missing or empty."""


class CloudConsentError(LLMProviderError):
    """Raised when sending data to a non-local endpoint without user consent."""


class UnsupportedToolCallingError(LLMProviderError):
    """Raised when the selected model/endpoint does not support tool calling."""


class LLMAPIError(LLMProviderError):
    """Raised on HTTP errors, network failures, timeouts, or malformed API responses."""


class ToolCallRequest(BaseModel):
    """Normalized representation of an LLM request to call a registered tool."""

    id: str
    name: str
    arguments: str | dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    """Normalized conversation message exchanged with any LLM provider."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMResponse(BaseModel):
    """Normalized provider response containing either final text or tool call requests."""

    content: str | None = None
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    finish_reason: str | None = None
    model: str | None = None


HttpPostFn = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, str]]


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects to prevent leaking credentials or hardware data to third-party hosts."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise LLMAPIError(f"Blocked unexpected HTTP {code} redirect to '{newurl}'.")


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _default_http_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
) -> tuple[int, str]:
    """Send an HTTP POST JSON request with redirect blocking using Python's standard library."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _NO_REDIRECT_OPENER.open(request, timeout=timeout_seconds) as response:
            status_code = getattr(response, "status", 200)
            raw_text = response.read().decode("utf-8", errors="replace")
            return status_code, raw_text
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        return exc.code, err_body
    except LLMAPIError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMAPIError(f"Network error contacting LLM endpoint '{url}': {exc}") from exc


def _arguments_to_json_str(raw: str | dict[str, Any]) -> str:
    """Serialize tool call arguments as a JSON string for OpenAI-format history."""
    if isinstance(raw, str):
        return raw if raw.strip() else "{}"
    return json.dumps(raw)


def _arguments_to_dict(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Convert tool call arguments to a dict for Ollama-format history."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            pass
    return {}


class LLMProvider(ABC):
    """Abstract interface for tool-capable LLM chat backends."""

    @property
    @abstractmethod
    def provider_label(self) -> str:
        """Human-readable label describing the active provider and model."""

    @property
    @abstractmethod
    def endpoint(self) -> str:
        """Base endpoint URL for privacy/consent checks."""

    @property
    @abstractmethod
    def is_local(self) -> bool:
        """Return True when the endpoint runs strictly on localhost."""

    @abstractmethod
    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Send conversation messages and tool definitions and return an LLMResponse."""


class OpenAICompatibleProvider(LLMProvider):
    """Provider using OpenAI-compatible `/chat/completions` function calling."""

    def __init__(
        self,
        *,
        model_name: str,
        base_url: str,
        api_key: str | None,
        api_key_env_var: str = "OPENAI_API_KEY",
        require_api_key: bool = True,
        consent_granted: bool = False,
        timeout_seconds: float = 30.0,
        http_post_fn: HttpPostFn | None = None,
    ) -> None:
        self._model_name = model_name
        self._base_url = validate_endpoint_url(base_url)
        self._api_key = api_key
        self._api_key_env_var = api_key_env_var
        self._require_api_key = require_api_key
        self._consent_granted = consent_granted
        self._timeout_seconds = timeout_seconds
        self._http_post = http_post_fn or _default_http_post

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleProvider(model={self._model_name!r}, "
            f"base_url={self._base_url!r}, api_key='***')"
        )

    @property
    def provider_label(self) -> str:
        return f"openai-compatible ({self._model_name})"

    @property
    def endpoint(self) -> str:
        return self._base_url

    @property
    def is_local(self) -> bool:
        return is_local_endpoint(self._base_url)

    def grant_consent(self) -> None:
        """Explicitly record user consent to transmit data to this endpoint."""
        self._consent_granted = True

    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        if not self.is_local and not self._consent_granted:
            raise CloudConsentError(
                f"Refusing to transmit hardware data to remote endpoint '{self._base_url}' "
                "without explicit user consent."
            )
        if self._require_api_key and not self._api_key:
            raise MissingCredentialsError(
                f"Missing API key in environment variable '{self._api_key_env_var}'."
            )

        formatted_messages: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role}
            if msg.content is not None:
                entry["content"] = msg.content
            elif msg.role == "assistant" and msg.tool_calls:
                entry["content"] = None
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": _arguments_to_json_str(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.role == "tool":
                if msg.tool_call_id:
                    entry["tool_call_id"] = msg.tool_call_id
                if msg.name:
                    entry["name"] = msg.name
            formatted_messages.append(entry)

        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": formatted_messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        url = f"{self._base_url}/chat/completions"
        status_code, raw_body = self._http_post(url, headers, payload, self._timeout_seconds)

        if status_code >= 400:
            lowered = raw_body.lower()
            if "does not support tools" in lowered or ("tool" in lowered and "unsupported" in lowered):
                raise UnsupportedToolCallingError(
                    f"Model '{self._model_name}' does not support tool calling: {raw_body}"
                )
            if status_code in (401, 403):
                raise MissingCredentialsError(
                    f"Authentication rejected by '{url}' (HTTP {status_code}). Check '{self._api_key_env_var}'."
                )
            raise LLMAPIError(f"LLM API returned HTTP {status_code}: {raw_body}")

        try:
            data = json.loads(raw_body)
            choice = data["choices"][0]
            message = choice["message"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMAPIError(f"Malformed JSON response from LLM API: {exc}") from exc

        parsed_calls: list[ToolCallRequest] = []
        for idx, raw_call in enumerate(message.get("tool_calls") or []):
            func = raw_call.get("function") or {}
            name = str(func.get("name") or "").strip()
            if not name:
                continue
            parsed_calls.append(
                ToolCallRequest(
                    id=str(raw_call.get("id") or f"call-{idx}"),
                    name=name,
                    arguments=func.get("arguments", "{}"),
                )
            )

        return LLMResponse(
            content=message.get("content"),
            tool_calls=parsed_calls,
            finish_reason=choice.get("finish_reason"),
            model=data.get("model", self._model_name),
        )


class OllamaProvider(LLMProvider):
    """Local Ollama `/api/chat` provider with explicit tool-calling support checks."""

    def __init__(
        self,
        *,
        model_name: str,
        base_url: str = "http://localhost:11434",
        consent_granted: bool = False,
        timeout_seconds: float = 30.0,
        http_post_fn: HttpPostFn | None = None,
    ) -> None:
        self._model_name = model_name
        self._base_url = validate_endpoint_url(base_url)
        self._consent_granted = consent_granted
        self._timeout_seconds = timeout_seconds
        self._http_post = http_post_fn or _default_http_post

    @property
    def provider_label(self) -> str:
        return f"ollama ({self._model_name})"

    @property
    def endpoint(self) -> str:
        return self._base_url

    @property
    def is_local(self) -> bool:
        return is_local_endpoint(self._base_url)

    def grant_consent(self) -> None:
        """Record consent if a non-local Ollama server URL is intentionally used."""
        self._consent_granted = True

    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        if not self.is_local and not self._consent_granted:
            raise CloudConsentError(
                f"Ollama URL '{self._base_url}' is not localhost. Refusing to send hardware data "
                "to a remote host without explicit user consent."
            )

        formatted_messages: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {
                "role": msg.role,
                "content": msg.content or "",
            }
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "function": {
                            "name": tc.name,
                            "arguments": _arguments_to_dict(tc.arguments),
                        }
                    }
                    for tc in msg.tool_calls
                ]
            if msg.role == "tool" and msg.name:
                entry["tool_name"] = msg.name
            formatted_messages.append(entry)

        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": formatted_messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        url = f"{self._base_url}/api/chat"
        headers = {"Content-Type": "application/json"}
        status_code, raw_body = self._http_post(url, headers, payload, self._timeout_seconds)

        if status_code >= 400:
            lowered = raw_body.lower()
            if "does not support tools" in lowered or ("tools" in lowered and "not support" in lowered):
                raise UnsupportedToolCallingError(
                    f"Local Ollama model '{self._model_name}' does not support tool calling. "
                    "Use a tool-capable model such as qwen2.5, llama3.1, or mistral."
                )
            raise LLMAPIError(f"Ollama API returned HTTP {status_code}: {raw_body}")

        try:
            data = json.loads(raw_body)
            message = data["message"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise LLMAPIError(f"Malformed JSON response from Ollama: {exc}") from exc

        parsed_calls: list[ToolCallRequest] = []
        for idx, raw_call in enumerate(message.get("tool_calls") or []):
            func = raw_call.get("function") or {}
            name = str(func.get("name") or "").strip()
            if not name:
                continue
            parsed_calls.append(
                ToolCallRequest(
                    id=str(raw_call.get("id") or f"ollama-call-{idx}"),
                    name=name,
                    arguments=func.get("arguments", {}),
                )
            )

        return LLMResponse(
            content=message.get("content") or None,
            tool_calls=parsed_calls,
            finish_reason=data.get("done_reason"),
            model=data.get("model", self._model_name),
        )


def create_llm_provider(
    config: AppConfig,
    *,
    http_post_fn: HttpPostFn | None = None,
) -> LLMProvider:
    """Instantiate the configured LLM provider without embedding credentials in source code."""
    if config.provider_kind == ProviderKind.OLLAMA:
        return OllamaProvider(
            model_name=config.model_name,
            base_url=config.ollama_base_url,
            consent_granted=config.cloud_consent_granted,
            timeout_seconds=config.llm_timeout_seconds,
            http_post_fn=http_post_fn,
        )
    return OpenAICompatibleProvider(
        model_name=config.model_name,
        base_url=config.cloud_base_url,
        api_key=config.get_api_key(),
        api_key_env_var=config.api_key_env_var,
        require_api_key=True,
        consent_granted=config.cloud_consent_granted,
        timeout_seconds=config.llm_timeout_seconds,
        http_post_fn=http_post_fn,
    )
