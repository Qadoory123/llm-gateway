"""Provider adapters.

Every real provider here speaks the OpenAI chat format, so one HTTP
adapter covers Workers AI, Groq and OpenRouter. The differences that
matter are kept explicit: fixed base URLs, an allowlist of model IDs,
and where the key comes from. There is no way for a client to supply a
base URL, and redirects are not followed, so a visitor key can only
ever go to the provider the visitor picked.

Only allowlisted models can be dispatched. OpenRouter models must also
end in ":free", checked again at dispatch time, so a config mistake
cannot turn into a paid call. The gateway never sends OpenRouter a
fallback list, for the same reason.

Keys are used for one request and never stored or logged. Owner keys
come from the environment. A visitor key arrives in a header, is passed
straight to the adapter, and goes out of scope with the request.
"""
import json
import os
import re
import time
from dataclasses import dataclass, field

import httpx

from . import simulator
from .config import Route
from .schemas import ChatRequest

# Model IDs checked against provider docs in January 2027. Free rosters
# change, so re-check before adding to this list. Anything not listed
# here cannot be called, whatever the alias config says.
ALLOWED_MODELS: dict[str, frozenset[str]] = {
    "workers_ai": frozenset({
        "@cf/meta/llama-3.1-8b-instruct-fp8-fast",
        "@cf/openai/gpt-oss-20b",
    }),
    "groq": frozenset({
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
    }),
    "openrouter": frozenset({
        "minimax/minimax-m2.7:free",
        "z-ai/glm-4.7-flash:free",
    }),
    "simulator": frozenset({"simulator-1", "simulator-embed-1"}),
}

OWNER_KEY_ENV = {
    "workers_ai": "CLOUDFLARE_API_TOKEN",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

MAX_RESPONSE_BYTES = 2_000_000
_ACCOUNT_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

# Tests inject a mock transport here. Production code never sets it.
_transport: httpx.BaseTransport | None = None


def set_transport_for_tests(transport: httpx.BaseTransport | None) -> None:
    global _transport
    _transport = transport


class ProviderError(Exception):
    """A provider failure, mapped to something safe to show a client.

    The upstream body is never carried in the message. It can contain
    account details, and the client cannot act on it anyway.
    """

    def __init__(self, status: int, kind: str, message: str,
                 retry_after: int | None = None):
        super().__init__(message)
        self.status = status
        # quota, transient, auth, validation or aborted
        self.kind = kind
        self.message = message
        self.retry_after = retry_after


@dataclass
class ProviderResult:
    content: str | None
    tool_calls: list | None
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    served_model: str
    usage_estimated: bool = False
    quota: dict = field(default_factory=dict)


@dataclass
class StreamEvent:
    content: str = ""
    tool_calls: list | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    served_model: str = ""


def assert_allowed(route: Route) -> None:
    allowed = ALLOWED_MODELS.get(route.provider, frozenset())
    if route.model not in allowed:
        raise ProviderError(
            400, "validation",
            f"model {route.model} is not on the {route.provider} allowlist")
    if route.provider == "openrouter" and not route.model.endswith(":free"):
        raise ProviderError(
            400, "validation", "only free OpenRouter models can be called")


def owner_key(provider: str) -> str | None:
    env_name = OWNER_KEY_ENV.get(provider)
    if not env_name:
        return None
    return os.environ.get(env_name) or None


def is_configured(provider: str) -> bool:
    if provider == "simulator":
        return True
    if provider == "workers_ai":
        account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        return bool(owner_key(provider)) and bool(_ACCOUNT_RE.match(account))
    return bool(owner_key(provider))


def base_url(provider: str) -> str:
    if provider == "groq":
        return "https://api.groq.com/openai/v1"
    if provider == "openrouter":
        return "https://openrouter.ai/api/v1"
    if provider == "workers_ai":
        account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
        if not _ACCOUNT_RE.match(account):
            raise ProviderError(503, "transient",
                                "Workers AI account is not configured")
        return f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1"
    raise ProviderError(400, "validation", f"unknown provider {provider}")


def _payload(route: Route, req: ChatRequest, output_cap: int,
             stream: bool) -> dict:
    body: dict = {
        "model": route.model,
        "messages": [m.model_dump(exclude_none=True) for m in req.messages],
        "max_tokens": output_cap,
        "stream": stream,
    }
    if req.temperature is not None:
        body["temperature"] = req.temperature
    if req.top_p is not None:
        body["top_p"] = req.top_p
    if req.stop is not None:
        body["stop"] = req.stop
    if req.tools:
        body["tools"] = [t.model_dump(exclude_none=True, by_alias=True)
                         for t in req.tools]
    if req.tool_choice is not None:
        body["tool_choice"] = req.tool_choice
    if req.response_format is not None:
        body["response_format"] = req.response_format.model_dump(
            exclude_none=True, by_alias=True)
    if stream and req.stream_options and req.stream_options.include_usage:
        body["stream_options"] = {"include_usage": True}
    # The client's `user` field and seed are not forwarded. One is a
    # client-chosen identifier the provider does not need, the other is
    # only meaningful on routes that declare seed support.
    return body


def _error_for_status(status: int, headers: httpx.Headers) -> ProviderError:
    retry_after = None
    raw_retry = headers.get("retry-after", "")
    if raw_retry.isdigit():
        retry_after = int(raw_retry)
    if status == 429:
        return ProviderError(429, "quota", "provider rate limit reached",
                             retry_after)
    if status in (401, 403):
        return ProviderError(502, "auth", "provider rejected the gateway key")
    if status == 400 or status == 404 or status == 422:
        return ProviderError(400, "validation",
                             "provider rejected the request")
    return ProviderError(502, "transient", f"provider returned {status}",
                         retry_after)


def _quota_headers(headers: httpx.Headers) -> dict:
    quota = {}
    for name in ("x-ratelimit-remaining-requests",
                 "x-ratelimit-remaining-tokens",
                 "x-ratelimit-limit-requests"):
        if headers.get(name):
            quota[name] = headers[name]
    return quota


def _client(timeout: float) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=5.0),
        follow_redirects=False,
        transport=_transport,
        headers={"User-Agent": "llm-gateway/0.3"},
    )


def _check_served_model(route: Route, served_model: str) -> None:
    # If OpenRouter ever answers with a model that is not free, treat it
    # as a provider failure and stop using the route. The call already
    # happened, so this cannot undo a charge, but it stops the next one
    # and makes the problem visible instead of silent.
    if route.provider == "openrouter" and served_model \
            and not served_model.endswith(":free"):
        raise ProviderError(
            502, "auth",
            "OpenRouter answered with a model that is not free")


def complete(route: Route, req: ChatRequest, output_cap: int,
             api_key: str | None = None, fault: str | None = None,
             timeout: float = 30.0) -> ProviderResult:
    assert_allowed(route)
    if route.provider == "simulator":
        if fault == "rate_limit":
            raise ProviderError(429, "quota", "simulator rate limit")
        if fault == "provider_error":
            raise ProviderError(502, "transient", "simulator provider error")
        result = simulator.complete(req)
        text = result["content"] or json.dumps(result["tool_calls"] or [])
        return ProviderResult(
            content=result["content"], tool_calls=result["tool_calls"],
            finish_reason=result["finish_reason"],
            prompt_tokens=simulator.prompt_tokens(req),
            completion_tokens=simulator.count_tokens(text),
            served_model=route.model)
    key = api_key or owner_key(route.provider)
    if not key:
        raise ProviderError(503, "transient",
                            f"{route.provider} is not configured")
    try:
        with _client(timeout) as client:
            response = client.post(
                f"{base_url(route.provider)}/chat/completions",
                json=_payload(route, req, output_cap, stream=False),
                headers={"Authorization": f"Bearer {key}"})
    except httpx.TimeoutException:
        raise ProviderError(504, "transient", "provider timed out") from None
    except httpx.HTTPError:
        raise ProviderError(502, "transient",
                            "could not reach the provider") from None
    if response.status_code != 200:
        raise _error_for_status(response.status_code, response.headers)
    if len(response.content) > MAX_RESPONSE_BYTES:
        raise ProviderError(502, "transient", "provider response too large")
    try:
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise ProviderError(502, "transient",
                            "provider returned an unreadable response") from None
    served_model = str(data.get("model") or route.model)
    _check_served_model(route, served_model)
    usage = data.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    estimated = prompt_tokens is None or completion_tokens is None
    content = message.get("content")
    tool_calls = message.get("tool_calls")
    if prompt_tokens is None:
        prompt_tokens = simulator.prompt_tokens(req)
    if completion_tokens is None:
        text = content or json.dumps(tool_calls or [])
        completion_tokens = simulator.count_tokens(text)
    return ProviderResult(
        content=content, tool_calls=tool_calls,
        finish_reason=choice.get("finish_reason") or "stop",
        prompt_tokens=int(prompt_tokens),
        completion_tokens=int(completion_tokens),
        served_model=served_model, usage_estimated=estimated,
        quota=_quota_headers(response.headers))


def _simulator_stream(route: Route, req: ChatRequest, fault: str | None):
    if fault == "rate_limit":
        raise ProviderError(429, "quota", "simulator rate limit")
    if fault == "provider_error":
        raise ProviderError(502, "transient", "simulator provider error")
    result = simulator.complete(req)
    sent = 0

    def check_abort():
        if fault == "abort_after_2" and sent > 2:
            raise ProviderError(502, "aborted", "simulator stream aborted")

    if result["tool_calls"]:
        for index, call in enumerate(result["tool_calls"]):
            yield StreamEvent(tool_calls=[{
                "index": index, "id": call["id"], "type": "function",
                "function": {"name": call["function"]["name"],
                             "arguments": ""}}],
                served_model=route.model)
            arguments = call["function"]["arguments"]
            for start in range(0, len(arguments), 12):
                sent += 1
                check_abort()
                yield StreamEvent(tool_calls=[{
                    "index": index,
                    "function": {"arguments": arguments[start:start + 12]}}],
                    served_model=route.model)
    else:
        words = (result["content"] or "").split(" ")
        for i, word in enumerate(words):
            sent += 1
            check_abort()
            yield StreamEvent(content=word if i == 0 else " " + word,
                              served_model=route.model)
    text = result["content"] or json.dumps(result["tool_calls"] or [])
    yield StreamEvent(
        finish_reason=result["finish_reason"],
        prompt_tokens=simulator.prompt_tokens(req),
        completion_tokens=simulator.count_tokens(text),
        served_model=route.model)


def stream(route: Route, req: ChatRequest, output_cap: int,
           api_key: str | None = None, fault: str | None = None,
           timeout: float = 30.0):
    """Yield StreamEvents. Closing the generator closes the upstream
    response, which is how a client disconnect cancels the provider
    call instead of leaving it running."""
    assert_allowed(route)
    if route.provider == "simulator":
        yield from _simulator_stream(route, req, fault)
        return
    key = api_key or owner_key(route.provider)
    if not key:
        raise ProviderError(503, "transient",
                            f"{route.provider} is not configured")
    started = time.monotonic()
    client = _client(timeout)
    try:
        with client.stream(
                "POST", f"{base_url(route.provider)}/chat/completions",
                json=_payload(route, req, output_cap, stream=True),
                headers={"Authorization": f"Bearer {key}"}) as response:
            if response.status_code != 200:
                response.read()
                raise _error_for_status(response.status_code,
                                        response.headers)
            total_bytes = 0
            for line in response.iter_lines():
                if time.monotonic() - started > timeout * 4:
                    raise ProviderError(504, "aborted",
                                        "provider stream ran too long")
                total_bytes += len(line)
                if total_bytes > MAX_RESPONSE_BYTES:
                    raise ProviderError(502, "aborted",
                                        "provider response too large")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    raise ProviderError(
                        502, "aborted",
                        "provider sent an unreadable stream chunk") from None
                if isinstance(chunk.get("error"), dict):
                    raise ProviderError(502, "aborted",
                                        "provider stream failed")
                served_model = str(chunk.get("model") or route.model)
                _check_served_model(route, served_model)
                usage = chunk.get("usage") or {}
                choices = chunk.get("choices") or []
                if not choices:
                    if usage:
                        yield StreamEvent(
                            prompt_tokens=usage.get("prompt_tokens"),
                            completion_tokens=usage.get("completion_tokens"),
                            served_model=served_model)
                    continue
                delta = choices[0].get("delta") or {}
                yield StreamEvent(
                    content=delta.get("content") or "",
                    tool_calls=delta.get("tool_calls"),
                    finish_reason=choices[0].get("finish_reason"),
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    served_model=served_model)
    except httpx.TimeoutException:
        raise ProviderError(504, "aborted", "provider timed out") from None
    except httpx.HTTPError:
        raise ProviderError(502, "aborted",
                            "could not reach the provider") from None
    finally:
        client.close()
