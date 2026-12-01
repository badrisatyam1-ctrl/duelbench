"""Ollama native API (/api/chat, /api/embed): local models on CPU, CUDA or Apple Metal.

The native API reports exact load, prompt and decode timings, which the
OpenAI-compatible endpoint does not.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

from ..types import (
    EmbedRequest,
    EmbedResult,
    GenerateRequest,
    GenerateResult,
    Message,
    ToolCall,
    Usage,
)
from . import http
from .base import LOCAL_MACHINE, CapabilityError, Model, ModelError


def default_host() -> str:
    h = os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip()
    if not h.startswith(("http://", "https://")):
        h = "http://" + h
    h = h.replace("://0.0.0.0", "://127.0.0.1")
    if h.count(":") == 1:  # no port
        h += ":11434"
    return h.rstrip("/")


def to_ollama_messages(messages: list[Message]) -> list[dict]:
    out = []
    for m in messages:
        d: dict[str, Any] = {"role": m.role, "content": m.text()}
        imgs = m.images()
        if imgs:
            d["images"] = [im.as_supported(("image/png", "image/jpeg")).b64() for im in imgs]
        if m.tool_calls:
            d["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls]
        if m.role == "tool" and m.name:
            d["tool_name"] = m.name
        out.append(d)
    return out


class Ollama(Model):
    backend = "ollama"
    default_concurrency = 1

    def __init__(self, name: str, **kw: Any):
        super().__init__(name, **kw)
        self.host = str(self.options.get("host") or default_host()).rstrip("/")
        self.capabilities = {"generate", "tools", "vision", "embed"}
        self._http = None
        self._no_think = False
        self.info: dict = {}

    def resource(self) -> str | None:
        from urllib.parse import urlparse

        host = urlparse(self.host).hostname or ""
        return LOCAL_MACHINE if host in ("localhost", "127.0.0.1", "::1") else f"ollama@{self.host}"

    async def start(self) -> None:
        self._http = http.client(self.timeout, self.concurrency)
        try:
            data = await http.post_json(self._http, f"{self.host}/api/show", {"model": self.name}, {}, self.label)
        except ModelError as e:
            if "not found" in str(e).lower():
                raise ModelError(f"{self.label}: model not installed; run `ollama pull {self.name}`",
                                 fatal=True) from e
            raise
        caps = data.get("capabilities")
        if caps:  # recent Ollama versions list them
            m = set()
            if "completion" in caps:
                m |= {"generate"}
            if "vision" in caps:
                m.add("vision")
            if "tools" in caps:
                m.add("tools")
            if "embedding" in caps:
                m.add("embed")
            if "thinking" in caps:
                m.add("thinking")
            self.capabilities = m
        det = data.get("details") or {}
        self.info = {k: det.get(k) for k in ("family", "parameter_size", "quantization_level", "format")}
        try:  # the digest pins the exact weights in the cache key and the report
            r = await self._http.get(f"{self.host}/api/tags")
            for m in (r.json().get("models") or []) if r.status_code == 200 else []:
                if m.get("name") in (self.name, f"{self.name}:latest") or m.get("model") == self.name:
                    self.info["digest"] = (m.get("digest") or "")[:12] or None
                    break
        except Exception:  # noqa: BLE001 - informative only
            pass

    async def close(self) -> None:
        if self._http:
            await self._http.aclose()

    def fingerprint(self) -> dict:
        fp = super().fingerprint()
        if self.info.get("digest"):
            fp["digest"] = self.info["digest"]
        return fp

    def describe(self) -> dict:
        return super().describe() | {"host": self.host, **{k: v for k, v in self.info.items() if v}}

    async def generate(self, req: GenerateRequest) -> GenerateResult:
        if self._http is None:
            await self.start()
        if "generate" not in self.capabilities:
            raise CapabilityError(f"{self.label} is not a chat model")
        req = self.merged(req)
        opts: dict[str, Any] = {}
        if req.temperature is not None:
            opts["temperature"] = req.temperature
        if req.top_p is not None:
            opts["top_p"] = req.top_p
        if req.max_tokens is not None:
            opts["num_predict"] = req.max_tokens
        if req.seed is not None:
            opts["seed"] = req.seed
        if req.stop:
            opts["stop"] = req.stop
        for k in ("num_ctx", "num_thread", "num_gpu"):
            if k in self.options:
                opts[k] = int(self.options[k])
        extra = dict(req.extra)
        opts.update(extra.pop("options", {}))
        body: dict[str, Any] = {"model": self.name, "messages": to_ollama_messages(req.messages),
                                "stream": False, "options": opts,
                                "keep_alive": self.options.get("keep_alive", "10m")}
        think = extra.pop("think", self.options.get("think"))
        if think is not None and not self._no_think:
            body["think"] = _as_think(think)
        if req.tools:
            if "tools" not in self.capabilities:
                raise CapabilityError(f"{self.label} does not support tool calling")
            body["tools"] = [{"type": "function", "function": t.schema()} for t in req.tools]
        body.update(extra)
        t0 = time.perf_counter()
        try:
            data = await http.post_json(self._http, f"{self.host}/api/chat", body, {}, self.label)
        except ModelError as e:
            msg = str(e).lower()
            if "think" in body and "think" in msg:
                self._no_think = True  # this model has no thinking mode
                body.pop("think")
                data = await http.post_json(self._http, f"{self.host}/api/chat", body, {}, self.label)
            elif "does not support tools" in msg:
                self.capabilities.discard("tools")
                raise CapabilityError(f"{self.label} does not support tool calling") from e
            else:
                raise
        latency = time.perf_counter() - t0
        msg = data.get("message") or {}
        calls = [ToolCall(id=uuid.uuid4().hex[:12], name=(c.get("function") or {}).get("name", ""),
                          arguments=(c.get("function") or {}).get("arguments") or {})
                 for c in msg.get("tool_calls") or []]
        ev, evd = data.get("eval_count"), data.get("eval_duration")
        pe, ped = data.get("prompt_eval_count"), data.get("prompt_eval_duration")
        timing = {
            "load_s": (data.get("load_duration") or 0) / 1e9,
            "decode_tok_s": ev / (evd / 1e9) if ev and evd else None,
            "prefill_tok_s": pe / (ped / 1e9) if pe and ped else None,
        }
        reason = data.get("done_reason")
        return GenerateResult(
            text=msg.get("content", "") or "",
            reasoning=msg.get("thinking") or None,
            tool_calls=calls,
            stop_reason="tool_calls" if calls else {"length": "length"}.get(reason, reason),
            usage=Usage(pe, ev),
            latency_s=latency,
            model_version=data.get("model"),
            extra={k: v for k, v in timing.items() if v is not None},
        )

    async def embed(self, req: EmbedRequest) -> EmbedResult:
        if self._http is None:
            await self.start()
        t0 = time.perf_counter()
        body = {"model": self.name, "input": req.texts, "keep_alive": self.options.get("keep_alive", "10m")}
        data = await http.post_json(self._http, f"{self.host}/api/embed", body, {}, self.label)
        return EmbedResult(vectors=data.get("embeddings", []), usage=Usage(data.get("prompt_eval_count"), None),
                           latency_s=time.perf_counter() - t0)


def _as_think(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    s = str(v).lower()
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off"):
        return False
    return s  # "low" / "medium" / "high" for models that accept levels
