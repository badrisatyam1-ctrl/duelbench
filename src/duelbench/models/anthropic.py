"""Anthropic Messages API through the official `anthropic` SDK (pip install 'duelbench[anthropic]').

Evaluation-specific choices:

* No automatic fallback to another model on a refusal: a duel must measure the
  model it names. Refusals are recorded (stop reason "refusal"). Pass
  ``fallbacks=default`` explicitly to opt in; the model that actually answered is
  then recorded in ``model_version``.
* Current Claude models reject sampling parameters (temperature, top_p), so they
  are not sent unless ``sampling=true``; outputs therefore vary between runs, which
  is what ``--epochs`` measures.
* Thinking is adaptive on current models; ``effort=low|medium|high|xhigh|max``
  sets ``output_config.effort`` and is reported, since it changes results.
* Responses are streamed (no HTTP timeout on long answers) and assistant content is
  replayed verbatim in multi-turn tool loops, as the API requires.
"""

from __future__ import annotations

import time
from typing import Any

from ..types import GenerateRequest, GenerateResult, Image, Message, ToolCall, Usage
from .base import Model, ModelError

_STOP = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls",
         "refusal": "refusal", "pause_turn": "pause"}


def to_anthropic(messages: list[Message]) -> tuple[str | None, list[dict]]:
    system_parts: list[str] = []
    out: list[dict] = []
    pending_results: list[dict] = []

    def flush_results() -> None:
        if pending_results:
            out.append({"role": "user", "content": list(pending_results)})
            pending_results.clear()

    for m in messages:
        if m.role == "system":
            system_parts.append(m.text())
            continue
        if m.role == "tool":
            pending_results.append({"type": "tool_result", "tool_use_id": m.tool_call_id or "",
                                    "content": m.text() or "(no output)"})
            continue
        flush_results()
        if m.role == "assistant" and m.meta.get("anthropic_content"):
            out.append({"role": "assistant", "content": m.meta["anthropic_content"]})
            continue
        blocks: list[dict] = []
        for p in m.parts():
            if isinstance(p, Image):
                im = p.as_supported()
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": im.media_type(),
                                                           "data": im.b64()}})
            elif p:
                blocks.append({"type": "text", "text": str(p)})
        for c in m.tool_calls or []:
            blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments})
        if not blocks:
            blocks.append({"type": "text", "text": "(empty)"})
        out.append({"role": m.role, "content": blocks})
    flush_results()
    return ("\n\n".join(s for s in system_parts if s) or None), out


class Anthropic(Model):
    backend = "anthropic"
    default_concurrency = 8

    def __init__(self, name: str, **kw: Any):
        super().__init__(name, **kw)
        self.capabilities = {"generate", "vision", "tools"}
        self._client = None
        self._sdk = None

    def describe(self) -> dict:
        d = super().describe()
        d["effort"] = self.options.get("effort", "model default")
        if self.options.get("fallbacks"):
            d["fallbacks"] = self.options["fallbacks"]
        return d

    async def start(self) -> None:
        try:
            import anthropic
        except ImportError as e:
            raise ModelError("the Anthropic backend needs the SDK: pip install 'duelbench[anthropic]'",
                             fatal=True) from e
        self._sdk = anthropic
        kwargs: dict[str, Any] = {"max_retries": 0, "timeout": self.timeout}  # the engine retries
        if self.options.get("api_key"):
            kwargs["api_key"] = self.options["api_key"]
        if self.options.get("base_url"):
            kwargs["base_url"] = self.options["base_url"]
        self._client = anthropic.AsyncAnthropic(**kwargs)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()

    def _params(self, req: GenerateRequest) -> dict:
        system, msgs = to_anthropic(req.messages)
        # thinking shares max_tokens with the answer: never starve it
        floor = int(self.options.get("min_max_tokens", 16000))
        params: dict[str, Any] = {
            "model": self.name,
            "max_tokens": int(self.options.get("max_tokens") or max(req.max_tokens or 0, floor)),
            "messages": msgs,
        }
        if system:
            params["system"] = system
        if req.stop:
            params["stop_sequences"] = req.stop
        if req.tools:
            params["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                               for t in req.tools]
        if str(self.options.get("sampling", "")).lower() in ("1", "true", "yes"):
            if req.temperature is not None:
                params["temperature"] = req.temperature
            if req.top_p is not None:
                params["top_p"] = req.top_p
        effort = req.extra.get("effort") or self.options.get("effort")
        if effort:
            params["output_config"] = {"effort": effort}
        if self.options.get("thinking"):
            t = self.options["thinking"]
            params["thinking"] = t if isinstance(t, dict) else {"type": str(t)}
        if self.options.get("fallbacks"):
            fb = self.options["fallbacks"]
            params["fallbacks"] = fb if fb != "default" else "default"
        for k, v in req.extra.items():
            if k not in ("effort",):
                params[k] = v
        return params

    async def generate(self, req: GenerateRequest) -> GenerateResult:
        if self._client is None:
            await self.start()
        req = self.merged(req)
        params = self._params(req)
        betas = params.pop("betas", None) or self.options.get("betas")
        if params.get("fallbacks") and not betas:
            betas = ["server-side-fallback-2026-07-01"]
        sdk = self._sdk
        t0 = time.perf_counter()
        try:
            if betas:
                if isinstance(betas, str):
                    betas = [b.strip() for b in betas.split(",") if b.strip()]
                async with self._client.beta.messages.stream(betas=betas, **params) as stream:
                    msg = await stream.get_final_message()
            else:
                async with self._client.messages.stream(**params) as stream:
                    msg = await stream.get_final_message()
        except sdk.RateLimitError as e:
            err = ModelError(f"{self.label}: rate limited: {e}", retryable=True)
            try:
                err.retry_after = float(e.response.headers.get("retry-after"))  # type: ignore[attr-defined]
            except (TypeError, ValueError):
                pass
            raise err from e
        except (sdk.AuthenticationError, sdk.PermissionDeniedError) as e:
            raise ModelError(f"{self.label}: access refused: {e}. Set ANTHROPIC_API_KEY.", fatal=True) from e
        except sdk.NotFoundError as e:
            raise ModelError(f"{self.label}: unknown model or endpoint: {e}", fatal=True) from e
        except sdk.APIStatusError as e:
            retry = e.status_code in (408, 409, 429) or e.status_code >= 500
            raise ModelError(f"{self.label}: HTTP {e.status_code}: {e}", retryable=retry) from e
        except sdk.APIConnectionError as e:  # includes timeouts
            raise ModelError(f"{self.label}: connection error: {e}", retryable=True) from e
        latency = time.perf_counter() - t0
        return self._parse(msg, latency)

    def _parse(self, msg: Any, latency: float) -> GenerateResult:
        texts, thoughts, calls = [], [], []
        for b in msg.content:
            if b.type == "text":
                texts.append(b.text)
            elif b.type == "thinking":
                if getattr(b, "thinking", ""):
                    thoughts.append(b.thinking)
            elif b.type == "tool_use":
                calls.append(ToolCall(id=b.id, name=b.name, arguments=dict(b.input or {})))
        u = msg.usage
        cached_in = (getattr(u, "cache_read_input_tokens", 0) or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        extra: dict[str, Any] = {"anthropic_content": msg.to_dict()["content"]}
        if msg.stop_reason == "refusal":
            det = getattr(msg, "stop_details", None)
            extra["refusal_category"] = getattr(det, "category", None) if det else None
        return GenerateResult(
            text="".join(texts),
            reasoning="\n".join(thoughts) or None,
            tool_calls=calls,
            stop_reason=_STOP.get(msg.stop_reason, msg.stop_reason),
            usage=Usage((u.input_tokens or 0) + cached_in, u.output_tokens),
            latency_s=latency,
            model_version=getattr(msg, "model", None),
            extra=extra,
        )
