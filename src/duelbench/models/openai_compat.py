"""OpenAI-compatible chat completions: OpenAI itself and the many servers and
providers that speak the same protocol (vLLM, llama.cpp server, LM Studio,
SGLang, mlx_lm.server, OpenRouter, Groq, Together, Mistral, DeepSeek, Gemini...).
"""

from __future__ import annotations

import ipaddress
import json
import time
import uuid
from typing import Any
from urllib.parse import urlparse

from ..types import (
    EmbedRequest,
    EmbedResult,
    GenerateRequest,
    GenerateResult,
    Image,
    Message,
    ToolCall,
    Usage,
)
from . import http
from .base import LOCAL_MACHINE, Model, ModelError

# provider -> (base URL, environment variable holding the key)
PRESETS: dict[str, tuple[str, str | None]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),
    "fireworks": ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
    "vllm": ("http://localhost:8000/v1", None),
    "sglang": ("http://localhost:30000/v1", None),
    "llamacpp": ("http://localhost:8080/v1", None),
    "mlx": ("http://localhost:8080/v1", None),
    "lmstudio": ("http://localhost:1234/v1", None),
    "llamafile": ("http://localhost:8080/v1", None),
    "jan": ("http://localhost:1337/v1", None),
    "koboldcpp": ("http://localhost:5001/v1", None),
}

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
LOCAL_SUFFIXES = (".local", ".lan", ".home", ".internal", ".localhost")
_CGNAT = ipaddress.ip_network("100.64.0.0/10")  # Tailscale and other mesh VPNs


def is_local_host(host: str) -> bool:
    """A server on this machine or on the local network: localhost, a private address, or a name that public DNS
    does not serve (a Docker service such as `llama`, a LAN name such as `gpu-box` or `nas.local`)."""
    host = (host or "").lower().rstrip(".")
    if not host:
        return False
    if host in LOCAL_HOSTS or host.endswith(LOCAL_SUFFIXES):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host  # a single-label name only resolves locally
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip in _CGNAT


def to_openai_messages(messages: list[Message]) -> list[dict]:
    out = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.text()})
            continue
        d: dict[str, Any] = {"role": m.role}
        if isinstance(m.content, str):
            d["content"] = m.content
        else:
            parts = []
            for p in m.content:
                if isinstance(p, Image):
                    parts.append({"type": "image_url", "image_url": {"url": p.as_supported().data_url()}})
                elif p:
                    parts.append({"type": "text", "text": str(p)})
            d["content"] = parts
        if m.tool_calls:
            d["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                for c in m.tool_calls
            ]
            if not d.get("content"):
                d["content"] = None
        out.append(d)
    return out


def parse_arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {"value": val}
    except (json.JSONDecodeError, TypeError):
        return {"_raw": str(raw)}


class OpenAICompatible(Model):
    backend = "openai"
    default_concurrency = 8

    def __init__(self, name: str, provider: str = "openai", **kw: Any):
        super().__init__(name, **kw)
        self.provider = provider
        base, key_env = PRESETS.get(provider, PRESETS["openai"])
        self.base_url = str(self.options.get("base_url") or base).rstrip("/")
        self.api_key = http.env_key(self.options, key_env)
        self.key_env = self.options.get("api_key_env") or key_env
        self.label = kw.get("label") or f"{provider}:{name}"
        host = urlparse(self.base_url).hostname or ""
        local = self.options.get("local")
        self.local = is_local_host(host) if local is None else str(local).lower() in ("1", "true", "yes")
        if self.local and kw.get("concurrency") is None:
            self.concurrency = 1  # a local server usually serves one request at a time well
        caps = self.options.get("capabilities")
        if caps:
            self.capabilities = set(str(caps).replace(" ", "").split(","))
        elif "embed" in name.lower():
            self.capabilities = {"embed"}
        else:
            self.capabilities = {"generate", "vision", "tools"}
        self._dropped: set[str] = set()
        self._max_tokens_field = "max_completion_tokens" if "api.openai.com" in self.base_url else "max_tokens"
        self._http = None

    def resource(self) -> str | None:
        host = urlparse(self.base_url).hostname or ""
        if host in LOCAL_HOSTS:
            return LOCAL_MACHINE
        return self.base_url if self.local else None

    def describe(self) -> dict:
        d = super().describe() | {"base_url": self.base_url, "provider": self.provider}
        if self._dropped:
            d["dropped_params"] = sorted(self._dropped)
        return d

    async def start(self) -> None:
        if self.key_env and not self.api_key:
            raise ModelError(f"{self.label}: set the {self.key_env} environment variable "
                             "(or pass api_key=... / api_key_env=...)", fatal=True)
        self._http = http.client(self.timeout, self.concurrency)

    async def close(self) -> None:
        if self._http:
            await self._http.aclose()

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            h["X-Title"] = "duelbench"
        return h

    def _body(self, req: GenerateRequest) -> dict:
        body: dict[str, Any] = {"model": self.name, "messages": to_openai_messages(req.messages)}
        if req.max_tokens is not None:
            body[self._max_tokens_field] = req.max_tokens
        for k in ("temperature", "top_p", "seed"):
            v = getattr(req, k)
            if v is not None:
                body[k] = v
        if req.stop:
            body["stop"] = req.stop
        if req.tools:
            body["tools"] = [{"type": "function", "function": t.schema()} for t in req.tools]
        body.update(req.extra)
        for k in self._dropped:
            body.pop(k, None)
        return body

    async def generate(self, req: GenerateRequest) -> GenerateResult:
        if self._http is None:
            await self.start()
        req = self.merged(req)
        for _ in range(4):  # adapt to servers that reject some parameters
            body = self._body(req)
            t0 = time.perf_counter()
            try:
                data = await http.post_json(self._http, f"{self.base_url}/chat/completions", body,
                                            self._headers(), self.label)
            except ModelError as e:
                if self._adapt(e, body):
                    continue
                raise
            return self._parse(data, time.perf_counter() - t0)
        raise ModelError(f"{self.label}: request rejected after adapting parameters")

    def _adapt(self, err: ModelError, body: dict) -> bool:
        """Drop or rename a parameter the server says it does not support."""
        if getattr(err, "status", None) != 400:
            return False
        msg = str(getattr(err, "body", "")).lower()
        if "max_tokens" in msg and "max_completion_tokens" in msg and self._max_tokens_field == "max_tokens":
            self._max_tokens_field = "max_completion_tokens"
            return True
        for p in ("temperature", "top_p", "seed", "stop", "reasoning_effort"):
            if p in body and p not in self._dropped and p in msg and (
                    "unsupported" in msg or "not support" in msg or "unrecognized" in msg or "only the default" in msg):
                self._dropped.add(p)
                return True
        return False

    def _parse(self, data: dict, latency: float) -> GenerateResult:
        try:
            choice = data["choices"][0]
        except (KeyError, IndexError, TypeError) as e:
            raise ModelError(f"{self.label}: unexpected response: {str(data)[:300]}", retryable=True) from e
        msg = choice.get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):  # some servers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            calls.append(ToolCall(id=c.get("id") or uuid.uuid4().hex[:12], name=fn.get("name", ""),
                                  arguments=parse_arguments(fn.get("arguments"))))
        u = data.get("usage") or {}
        details = u.get("completion_tokens_details") or {}
        finish = choice.get("finish_reason")
        return GenerateResult(
            text=content or "",
            reasoning=msg.get("reasoning_content") or msg.get("reasoning") or None,
            tool_calls=calls,
            stop_reason={"tool_calls": "tool_calls", "length": "length"}.get(finish, finish),
            usage=Usage(u.get("prompt_tokens"), u.get("completion_tokens"), details.get("reasoning_tokens")),
            latency_s=latency,
            model_version=data.get("model"),
        )

    async def embed(self, req: EmbedRequest) -> EmbedResult:
        if self._http is None:
            await self.start()
        t0 = time.perf_counter()
        data = await http.post_json(self._http, f"{self.base_url}/embeddings",
                                    {"model": self.name, "input": req.texts}, self._headers(), self.label)
        rows = sorted(data.get("data", []), key=lambda r: r.get("index", 0))
        u = data.get("usage") or {}
        return EmbedResult(vectors=[r["embedding"] for r in rows], usage=Usage(u.get("prompt_tokens"), None),
                           latency_s=time.perf_counter() - t0)
