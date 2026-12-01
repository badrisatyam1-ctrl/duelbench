"""Core data types shared by tasks, models, scorers and the engine.

Everything a model receives is a *request* (GenerateRequest, ClassifyRequest,
EmbedRequest, PredictRequest) and everything it returns is the matching
*result*. Tasks turn a Sample into requests; scorers turn an Outcome into a
Score. Keeping these small and serialisable is what makes caching, resuming
and mixing very different kinds of AI on one task possible.
"""

from __future__ import annotations

import base64
import hashlib
import io
import mimetypes
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------- inputs


@dataclass(eq=False)
class Image:
    """An image given to a model: a local path, raw bytes or a URL."""

    path: str | None = None
    data: bytes | None = None
    url: str | None = None
    mime: str | None = None
    _digest: str | None = field(default=None, repr=False)

    def read(self) -> bytes:
        if self.data is not None:
            return self.data
        if self.path is not None:
            self.data = Path(self.path).read_bytes()
            return self.data
        if self.url is not None:
            if self.url.startswith("data:"):
                header, b64 = self.url.split(",", 1)
                self.mime = self.mime or header[5:].split(";")[0]
                self.data = base64.b64decode(b64)
                return self.data
            import httpx

            r = httpx.get(self.url, timeout=60, follow_redirects=True)
            r.raise_for_status()
            self.data = r.content
            return self.data
        raise ValueError("empty Image")

    def media_type(self) -> str:
        if self.mime:
            return self.mime
        data = self.read()
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return "image/png"
        if data[:3] == b"\xff\xd8\xff":
            return "image/jpeg"
        if data[:6] in (b"GIF87a", b"GIF89a"):
            return "image/gif"
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "image/webp"
        guess = mimetypes.guess_type(self.path or self.url or "")[0]
        return guess or "image/png"

    def b64(self) -> str:
        return base64.b64encode(self.read()).decode("ascii")

    def data_url(self) -> str:
        return f"data:{self.media_type()};base64,{self.b64()}"

    def pil(self):
        from PIL import Image as PILImage

        return PILImage.open(io.BytesIO(self.read())).convert("RGB")

    def digest(self) -> str:
        if self._digest is None:
            self._digest = hashlib.sha256(self.read()).hexdigest()
        return self._digest

    def as_supported(self, allowed=("image/png", "image/jpeg", "image/gif", "image/webp")) -> Image:
        """Return an image in a format every API accepts (re-encode to PNG otherwise)."""
        if self.media_type() in allowed:
            return self
        buf = io.BytesIO()
        self.pil().save(buf, format="PNG")
        return Image(data=buf.getvalue(), mime="image/png")

    def to_json(self) -> dict:
        return {"type": "image", "sha256": self.digest(), "path": self.path}


def make_image(value: Any) -> Image:
    """Accept an Image, a PIL image, bytes, a path or a URL."""
    if isinstance(value, Image):
        return value
    if isinstance(value, (bytes, bytearray)):
        return Image(data=bytes(value))
    if isinstance(value, dict) and "bytes" in value:  # Hugging Face datasets with decode=False
        if value.get("bytes"):
            return Image(data=value["bytes"])
        return Image(path=value.get("path"))
    if isinstance(value, str):
        if value.startswith(("http://", "https://", "data:")):
            return Image(url=value)
        return Image(path=value)
    if isinstance(value, Path):
        return Image(path=str(value))
    if hasattr(value, "save"):  # PIL image
        buf = io.BytesIO()
        value.convert("RGB").save(buf, format="PNG")
        return Image(data=buf.getvalue(), mime="image/png")
    raise TypeError(f"cannot turn {type(value).__name__} into an Image")


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_json(self) -> dict:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class Tool:
    """A tool an agent may call. `fn` receives the arguments as keyword arguments."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any] | None = None

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


Content = str | list  # a list mixes str and Image parts


@dataclass
class Message:
    role: str  # system | user | assistant | tool
    content: Content = ""
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    # provider state that must be sent back unchanged (e.g. signed thinking blocks); not logged
    meta: dict[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return "\n".join(p for p in self.content if isinstance(p, str))

    def images(self) -> list[Image]:
        if isinstance(self.content, str):
            return []
        return [p for p in self.content if isinstance(p, Image)]

    def parts(self) -> list:
        return [self.content] if isinstance(self.content, str) else list(self.content)

    def to_json(self) -> dict:
        d: dict[str, Any] = {"role": self.role}
        if isinstance(self.content, str):
            d["content"] = self.content
        else:
            d["content"] = [p.to_json() if isinstance(p, Image) else p for p in self.content]
        if self.tool_calls:
            d["tool_calls"] = [c.to_json() for c in self.tool_calls]
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        return d


# --------------------------------------------------------------------- samples


@dataclass
class Sample:
    """One item of a task. `input` may be text, messages, an Image or a dict."""

    id: str
    input: Any = None
    target: Any = None
    choices: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    group: str | None = None  # items sharing a group are correlated (clustered standard errors)


# --------------------------------------------------------------------- requests / results


@dataclass
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None

    def add(self, other: Usage) -> None:
        for f in ("input_tokens", "output_tokens", "reasoning_tokens"):
            b = getattr(other, f)
            if b is not None:
                setattr(self, f, (getattr(self, f) or 0) + b)

    def to_json(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_json(cls, d: dict | None) -> Usage:
        return cls(**(d or {}))


@dataclass
class GenerateRequest:
    messages: list[Message]
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop: list[str] | None = None
    seed: int | None = None
    tools: list[Tool] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def key(self) -> dict:
        return {
            "messages": [m.to_json() for m in self.messages],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stop": self.stop,
            "seed": self.seed,
            "tools": [t.schema() for t in self.tools] if self.tools else None,
            "extra": self.extra,
        }


@dataclass
class GenerateResult:
    text: str = ""
    reasoning: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str | None = None  # stop | length | tool_calls | content_filter | ...
    usage: Usage = field(default_factory=Usage)
    latency_s: float | None = None
    model_version: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # backend timings (load time, decode speed...)
    cached: bool = False

    def to_json(self) -> dict:
        return {
            "text": self.text,
            "reasoning": self.reasoning,
            "tool_calls": [c.to_json() for c in self.tool_calls],
            "stop_reason": self.stop_reason,
            "usage": self.usage.to_json(),
            "latency_s": self.latency_s,
            "model_version": self.model_version,
            "extra": self.extra,
        }

    @classmethod
    def from_json(cls, d: dict) -> GenerateResult:
        return cls(
            text=d.get("text", ""),
            reasoning=d.get("reasoning"),
            tool_calls=[ToolCall(**c) for c in d.get("tool_calls", [])],
            stop_reason=d.get("stop_reason"),
            usage=Usage.from_json(d.get("usage")),
            latency_s=d.get("latency_s"),
            model_version=d.get("model_version"),
            extra=d.get("extra") or {},
        )


@dataclass
class ClassifyRequest:
    input: Any  # Image or str
    labels: list[str]
    label_ids: list[str] | None = None  # e.g. ImageNet WordNet ids aligned with labels
    k: int = 5
    instruction: str | None = None  # used when a generative model answers

    def key(self) -> dict:
        inp = self.input.to_json() if isinstance(self.input, Image) else self.input
        return {
            "input": inp,
            "labels": self.labels,
            "label_ids": self.label_ids,
            "k": self.k,
            "instruction": self.instruction,
        }


@dataclass
class ClassifyResult:
    ranking: list[int]  # indices into request.labels, best first
    scores: list[float] | None = None
    raw: str | None = None
    usage: Usage = field(default_factory=Usage)
    latency_s: float | None = None
    cached: bool = False

    def to_json(self) -> dict:
        return {
            "ranking": self.ranking,
            "scores": self.scores,
            "raw": self.raw,
            "usage": self.usage.to_json(),
            "latency_s": self.latency_s,
        }

    @classmethod
    def from_json(cls, d: dict) -> ClassifyResult:
        return cls(
            ranking=d["ranking"],
            scores=d.get("scores"),
            raw=d.get("raw"),
            usage=Usage.from_json(d.get("usage")),
            latency_s=d.get("latency_s"),
        )


@dataclass
class EmbedRequest:
    texts: list[str]
    purpose: str | None = None  # "query" | "document" | None

    def key(self) -> dict:
        return {"texts": self.texts, "purpose": self.purpose}


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    usage: Usage = field(default_factory=Usage)
    latency_s: float | None = None
    cached: bool = False

    def to_json(self) -> dict:
        return {"vectors": self.vectors, "usage": self.usage.to_json(), "latency_s": self.latency_s}

    @classmethod
    def from_json(cls, d: dict) -> EmbedResult:
        return cls(vectors=d["vectors"], usage=Usage.from_json(d.get("usage")), latency_s=d.get("latency_s"))


@dataclass
class PredictRequest:
    """Escape hatch for any other kind of AI: the input is passed as-is."""

    input: Any
    task: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def key(self) -> dict:
        inp = self.input.to_json() if isinstance(self.input, Image) else self.input
        return {"input": inp, "task": self.task, "metadata": self.metadata}


@dataclass
class PredictResult:
    output: Any
    usage: Usage = field(default_factory=Usage)
    latency_s: float | None = None
    cached: bool = False

    def to_json(self) -> dict:
        return {"output": self.output, "usage": self.usage.to_json(), "latency_s": self.latency_s}

    @classmethod
    def from_json(cls, d: dict) -> PredictResult:
        return cls(output=d.get("output"), usage=Usage.from_json(d.get("usage")), latency_s=d.get("latency_s"))


# --------------------------------------------------------------------- outcomes and scores


@dataclass
class Outcome:
    """What a model produced for one sample (possibly over several calls)."""

    output: Any = None
    text: str | None = None
    reasoning: str | None = None
    transcript: list[Message] | None = None
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0
    calls: int = 0
    cached_calls: int = 0
    stop_reason: str | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def absorb(self, result: Any) -> None:
        """Accumulate usage and timing of one model call."""
        self.calls += 1
        if getattr(result, "cached", False):
            self.cached_calls += 1
        if getattr(result, "latency_s", None):
            self.latency_s += result.latency_s
        if getattr(result, "usage", None):
            self.usage.add(result.usage)


@dataclass
class Score:
    value: float | None  # main score; None when the task uses a corpus-level metric only
    answer: Any = None  # the answer extracted from the output, for display
    explanation: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # numeric entries become secondary metrics

    @classmethod
    def of(cls, ok: bool, answer: Any = None, explanation: str | None = None, **extra) -> Score:
        return cls(1.0 if ok else 0.0, answer, explanation, dict(extra))


def asdict_shallow(obj: Any) -> dict:
    return {f.name: getattr(obj, f.name) for f in fields(obj)}
