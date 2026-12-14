"""Inference — openrouter."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
from json import JSONDecodeError, dumps, loads
from math import isfinite
from os import environ
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request as UrlRequest, urlopen

from equational.inference.records import BudgetUnit, ModelRequest


DEFAULT_OPENROUTER_ENDPOINT = (
    "https://openrouter.ai/api/v1/chat/completions"
)


class OpenRouterError(RuntimeError):
    """A failed request, optionally retaining an unusable billed completion."""

    def __init__(self, message: str, *, completion: OpenRouterCompletion | None = None,
                 status_code: int | None = None, retry_after_seconds: float | None = None,
                 metadata: Mapping | None = None):
        super().__init__(message)
        self.completion = completion
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.metadata = deepcopy(dict(metadata)) if isinstance(metadata, Mapping) else None


class ReasoningEffort(str, Enum):
    """OpenRouter's normalized reasoning-effort levels."""

    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


@dataclass(frozen=True)
class OpenRouterReasoning:
    """Optional reasoning control sent alongside the total output budget.

    Exactly one of ``effort`` and ``max_tokens`` must be set. Support for an
    exact reasoning-token allocation depends on the selected model.
    """

    effort: ReasoningEffort | None = None
    max_tokens: int | None = None
    exclude: bool = True
    context: str | None = None

    def __post_init__(self) -> None:
        if (self.effort is None) == (self.max_tokens is None):
            raise ValueError(
                "set exactly one reasoning effort or reasoning token budget"
            )
        if self.effort is not None and not isinstance(
            self.effort,
            ReasoningEffort,
        ):
            raise ValueError("reasoning effort must be a ReasoningEffort")
        if self.max_tokens is not None and (
            not isinstance(self.max_tokens, int)
            or isinstance(self.max_tokens, bool)
            or self.max_tokens < 1
        ):
            raise ValueError("reasoning token budget must be positive")
        if not isinstance(self.exclude, bool):
            raise ValueError("reasoning exclusion flag must be boolean")
        if self.context not in (None, "all_turns", "current_turn"):
            raise ValueError("reasoning context must be all_turns, current_turn, or None")

    def payload(self) -> dict[str, object]:
        result: dict[str, object] = {"exclude": self.exclude}
        if self.effort is not None:
            result["effort"] = self.effort.value
        else:
            result["max_tokens"] = self.max_tokens
        if self.context is not None:
            result["context"] = self.context
        return result


@dataclass(frozen=True)
class OpenRouterUsage:
    """Native-token usage reported by OpenRouter for one completion."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    cost: float | None = None


@dataclass(frozen=True)
class OpenRouterCompletion:
    """The text and accounting returned for one model request."""

    request: ModelRequest
    requested_model: str
    model: str | None
    generation_id: str | None
    content: str
    finish_reason: str | None
    provider: str | None
    usage: OpenRouterUsage
    # Preserve tool IDs and provider reasoning blocks verbatim for continuation.
    assistant_message: dict | None = None

    @property
    def tool_calls(self):
        return tuple((self.assistant_message or {}).get("tool_calls") or ())


@dataclass(frozen=True)
class OpenRouterClient:
    """Issue non-streaming chat-completion requests to OpenRouter."""

    api_key: str = field(repr=False, compare=False)
    endpoint: str = DEFAULT_OPENROUTER_ENDPOINT
    timeout_seconds: float = 120.0
    http_referer: str | None = None
    app_title: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ValueError("OpenRouter API key must be nonempty")
        if not isinstance(self.endpoint, str) or not self.endpoint.strip():
            raise ValueError("OpenRouter endpoint must be nonempty")
        if (
            not isinstance(self.timeout_seconds, (int, float))
            or isinstance(self.timeout_seconds, bool)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("OpenRouter timeout must be positive")
        for label, value in (
            ("HTTP referer", self.http_referer),
            ("application title", self.app_title),
        ):
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"OpenRouter {label} must be nonempty")
        object.__setattr__(self, "api_key", self.api_key.strip())
        object.__setattr__(self, "endpoint", self.endpoint.strip())

    @classmethod
    def from_env(
        cls,
        *,
        endpoint: str = DEFAULT_OPENROUTER_ENDPOINT,
        timeout_seconds: float = 120.0,
        http_referer: str | None = None,
        app_title: str | None = None,
    ) -> OpenRouterClient:
        """Construct a client using ``OPENROUTER_API_KEY``."""

        api_key = environ.get("OPENROUTER_API_KEY")
        if api_key is None or not api_key.strip():
            raise OpenRouterError("OPENROUTER_API_KEY is not set")
        return cls(
            api_key=api_key,
            endpoint=endpoint,
            timeout_seconds=timeout_seconds,
            http_referer=http_referer,
            app_title=app_title,
        )

    def complete(
        self,
        request: ModelRequest,
        *,
        model: str,
        reasoning: OpenRouterReasoning | None = None,
        on_response: Callable[[Any], None] | None = None,
        service_tier: str | None = None,
    ) -> OpenRouterCompletion:
        """Execute a request, sending a token cap only when one is supplied."""

        payload = request_payload(request, model, reasoning, service_tier=service_tier)
        return _completion_from_payload(request, model, self._send("POST", self.endpoint, payload, on_response))

    def batch(self, method, batch_id=None, payload=None):
        """Submit or retrieve a remote batch, without retrying an ambiguous POST."""
        from urllib.parse import quote
        base = self.endpoint.removesuffix("/chat/completions") + "/batches"
        url = base if batch_id is None else base + "/" + quote(batch_id, safe="")
        return self._send(method, url, payload)

    def _send(self, method, url, payload=None, on_response=None):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.http_referer is not None:
            headers["HTTP-Referer"] = self.http_referer
        if self.app_title is not None:
            headers["X-OpenRouter-Title"] = self.app_title

        url_request = UrlRequest(
            url,
            data=dumps(payload).encode("utf-8") if payload is not None else None,
            headers=headers,
            method=method,
        )
        try:
            with urlopen(
                url_request,
                timeout=self.timeout_seconds,
            ) as response:
                raw_response = response.read()
        except HTTPError as error:
            try:
                decoded = loads(error.read().decode("utf-8"))
            except (UnicodeDecodeError, JSONDecodeError, OSError):
                decoded = {"error": {"code": error.code, "message": str(error.reason)}}
            if on_response is not None:
                on_response(decoded)
            detail = _error_message(decoded.get("error")) if isinstance(decoded, Mapping) else str(error.reason)
            raise OpenRouterError(
                f"OpenRouter returned HTTP {error.code}: {detail}",
                status_code=error.code,
                retry_after_seconds=_retry_after(error.headers.get("Retry-After") if error.headers else None),
                metadata=_error_metadata(decoded.get("error")) if isinstance(decoded, Mapping) else None,
            ) from error
        except (URLError, OSError, TimeoutError) as error:
            raise OpenRouterError(
                f"OpenRouter request failed: {error}"
            ) from error

        try:
            decoded = loads(raw_response.decode("utf-8"))
        except (UnicodeDecodeError, JSONDecodeError) as error:
            raise OpenRouterError(
                "OpenRouter returned a non-JSON response"
            ) from error
        if on_response is not None:
            on_response(decoded)
        return decoded


def request_payload(request, model, reasoning=None, *, service_tier=None):
    """Use the same prompt, reasoning policy and output ceiling in either API."""
    if not isinstance(request, ModelRequest):
        raise ValueError("OpenRouter completion needs a ModelRequest")
    budget = request.output_budget
    if budget is not None and budget.unit is not BudgetUnit.TOKENS:
        raise ValueError(
            "OpenRouter can enforce token output budgets, not character "
            "output budgets"
        )
    if not isinstance(model, str) or not model.strip():
        raise ValueError("OpenRouter model must be nonempty")
    model = model.strip()
    if reasoning is not None and not isinstance(
        reasoning,
        OpenRouterReasoning,
    ):
        raise ValueError("reasoning control must be OpenRouterReasoning")
    if (
        reasoning is not None
        and reasoning.max_tokens is not None
        and budget is not None
        and reasoning.max_tokens >= budget.limit
    ):
        raise ValueError(
            "reasoning token budget must leave room within the total "
            "output budget"
        )

    payload: dict[str, object] = {
        "model": model,
        "messages": list(request.messages) if request.messages is not None else [{"role": "user", "content": request.prompt}],
        "stream": False,
    }
    if service_tier is not None:
        if service_tier not in ("default", "flex", "priority", "fast"):
            raise ValueError("invalid service_tier")
        payload["service_tier"] = service_tier
    if request.tools:
        payload.update(tools=list(request.tools), tool_choice=request.tool_choice or "auto",
                       provider={"require_parameters": True})
    if budget is not None:
        # Strict tool routing uses OpenRouter's advertised parameter name.
        # Do not require parallel_tool_calls: some tool-capable endpoints
        # do not advertise it. The caller must bound individual tool calls.
        payload["max_tokens" if request.tools else "max_completion_tokens"] = budget.limit
    if reasoning is not None:
        payload["reasoning"] = reasoning.payload()

    return payload


def _completion_from_payload(
    request: ModelRequest,
    requested_model: str,
    payload: Any,
) -> OpenRouterCompletion:
    if not isinstance(payload, Mapping):
        raise OpenRouterError("OpenRouter response must be a JSON object")
    if "error" in payload:
        raise OpenRouterError(
            f"OpenRouter returned an error: {_error_message(payload['error'])}",
            status_code=_error_code(payload["error"]),
            metadata=_error_metadata(payload["error"]),
        )

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise OpenRouterError("OpenRouter response contains no choices")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise OpenRouterError("OpenRouter response choice is invalid")
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise OpenRouterError("OpenRouter response contains no message")
    content = _message_text(message.get("content"))

    usage_payload = payload.get("usage")
    usage = _usage_from_payload(
        usage_payload if isinstance(usage_payload, Mapping) else {}
    )
    completion = OpenRouterCompletion(
        request=request,
        requested_model=requested_model,
        model=_optional_string(payload.get("model")),
        generation_id=_optional_string(payload.get("id")),
        content=content.strip(),
        finish_reason=_optional_string(choice.get("finish_reason")),
        provider=_optional_string(payload.get("provider")),
        usage=usage,
        assistant_message={**deepcopy(dict(message)), "role": "assistant"},
    )

    if "error" in choice or choice.get("finish_reason") == "error":
        error = choice.get("error", {})
        raise OpenRouterError(
            f"OpenRouter returned an error: {_error_message(error)}",
            completion=completion, status_code=_error_code(error),
            metadata=_error_metadata(error),
        )

    tool_calls = message.get("tool_calls")
    if tool_calls is not None:
        if not isinstance(tool_calls, list) or any(
            not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]
            or call.get("type") != "function" or not isinstance(call.get("function"), dict)
            or not isinstance(call["function"].get("name"), str) or not call["function"]["name"]
            or not isinstance(call["function"].get("arguments"), str)
            for call in tool_calls
        ):
            raise OpenRouterError("OpenRouter returned malformed tool calls", completion=completion)
        if len({call["id"] for call in tool_calls}) != len(tool_calls):
            raise OpenRouterError("OpenRouter returned duplicate tool call IDs", completion=completion)
        if tool_calls and (not request.tools or request.tool_choice == "none"):
            raise OpenRouterError("OpenRouter returned tool calls when tools were disabled", completion=completion)
    if not content.strip() and not tool_calls:
        raise OpenRouterError(
            "OpenRouter response message contains no text", completion=completion,
        )
    return completion


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            if not isinstance(part, Mapping):
                continue
            text = part.get("text")
            if isinstance(text, str):
                pieces.append(text)
        return "\n".join(pieces)
    return ""


def _usage_from_payload(payload: Mapping[str, Any]) -> OpenRouterUsage:
    details = payload.get("completion_tokens_details")
    reasoning_tokens = None
    if isinstance(details, Mapping):
        reasoning_tokens = _optional_nonnegative_int(
            details.get("reasoning_tokens")
        )
    return OpenRouterUsage(
        prompt_tokens=_optional_nonnegative_int(payload.get("prompt_tokens")),
        completion_tokens=_optional_nonnegative_int(
            payload.get("completion_tokens")
        ),
        reasoning_tokens=reasoning_tokens,
        total_tokens=_optional_nonnegative_int(payload.get("total_tokens")),
        cost=_optional_nonnegative_float(payload.get("cost")),
    )


def _optional_nonnegative_int(value: Any) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise OpenRouterError("OpenRouter returned invalid token usage")
    return value


def _optional_nonnegative_float(value: Any) -> float | None:
    if value is None:
        return None
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or value < 0
    ):
        raise OpenRouterError("OpenRouter returned invalid cost usage")
    return float(value)


def _optional_string(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            seconds = (date - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, seconds) if isfinite(seconds) else None


def _error_metadata(error: Any) -> Mapping | None:
    metadata = error.get("metadata") if isinstance(error, Mapping) else None
    return metadata if isinstance(metadata, Mapping) else None


def _error_code(error: Any) -> int | None:
    code = error.get("code") if isinstance(error, Mapping) else None
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def _error_message(error: Any) -> str:
    if isinstance(error, Mapping):
        message = error.get("message")
        if isinstance(message, str) and message:
            return message
    if isinstance(error, str) and error:
        return error
    return "request failed"
