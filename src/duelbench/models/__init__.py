"""Model specs: one string names any contestant.

    [label=]backend:name[?option=value&option=value]

Examples::

    ollama:qwen3:1.7b?think=false
    openai:gpt-5-mini                      (OPENAI_API_KEY)
    vllm:Qwen/Qwen3-8B?base_url=http://gpu-box:8000/v1
    anthropic:claude-opus-5-5?effort=high  (ANTHROPIC_API_KEY)
    timm:convnext_tiny.fb_in22k_ft_in1k?device=mps
    clip:openai/clip-vit-base-patch32
    hf:Qwen/Qwen3-0.6B
    st:sentence-transformers/all-MiniLM-L6-v2
    py:my_module:my_function
    cmd:python my_agent.py
    oracle / random / constant:42

Generation settings given as options (temperature, top_p, max_tokens, seed) become
the contestant's own parameters and override the task defaults.
"""

from __future__ import annotations

import re
from importlib.metadata import entry_points
from typing import Any
from urllib.parse import parse_qsl

from .anthropic import Anthropic
from .base import CapabilityError, Model, ModelError
from .baselines import Constant, Oracle, RandomBaseline
from .external import Command, PythonModel
from .local import Clip, HFText, SentenceTransformer, Timm
from .ollama import Ollama
from .openai_compat import PRESETS, OpenAICompatible

BACKENDS: dict[str, Any] = {
    "ollama": Ollama,
    "anthropic": Anthropic,
    "timm": Timm,
    "clip": Clip,
    "siglip": Clip,
    "hf": HFText,
    "st": SentenceTransformer,
    "cmd": Command,
    "py": PythonModel,
    "oracle": Oracle,
    "random": RandomBaseline,
    "constant": Constant,
}
for _provider in PRESETS:
    BACKENDS[_provider] = OpenAICompatible

GEN_PARAMS = {"temperature", "top_p", "max_tokens", "seed"}

_LABEL = re.compile(r"^([A-Za-z0-9_.\-]+)=(.+)$")


def _coerce(v: str) -> Any:
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def parse_spec(spec: str) -> tuple[str | None, str, str, dict]:
    """Split 'label=backend:name?a=1' into (label, backend, name, options)."""
    spec = spec.strip()
    label = None
    m = _LABEL.match(spec)
    if m and ":" not in m.group(1):
        label, spec = m.group(1), m.group(2)
    backend, sep, rest = spec.partition(":")
    backend = backend.strip().lower()
    if not sep:
        return label, backend, "", {}
    if backend == "cmd":  # the rest is a shell command: no option parsing
        return label, backend, rest.strip(), {}
    name, _, query = rest.partition("?")
    options = {k: _coerce(v) for k, v in parse_qsl(query, keep_blank_values=True)}
    return label, backend, name.strip(), options


def plugin_backends() -> dict[str, Any]:
    found = {}
    try:
        for ep in entry_points(group="duelbench.models"):
            found[ep.name] = ep
    except Exception:  # noqa: BLE001
        pass
    return found


def create_model(spec: str, *, label: str | None = None, params: dict | None = None,
                 options: dict | None = None, concurrency: int | None = None) -> Model:
    lab, backend, name, opts = parse_spec(spec)
    opts.update(options or {})
    gen = dict(params or {})
    for k in list(opts):
        if k in GEN_PARAMS:
            gen[k] = opts.pop(k)
    cls = BACKENDS.get(backend)
    if cls is None:
        ep = plugin_backends().get(backend)
        if ep is None:
            known = ", ".join(sorted(BACKENDS))
            raise ValueError(f"unknown model backend '{backend}' in '{spec}'. Known: {known}")
        cls = ep.load()
    kwargs: dict[str, Any] = {"label": label or lab, "params": gen, "concurrency": concurrency or opts.pop(
        "concurrency", None), **opts}
    if cls is OpenAICompatible:
        kwargs["provider"] = backend
    if not name and backend not in ("oracle", "random"):
        raise ValueError(f"model spec '{spec}' needs a name after '{backend}:'")
    model = cls(name, **kwargs)
    if label or lab:
        model.label = label or lab
    return model


__all__ = ["BACKENDS", "CapabilityError", "Model", "ModelError", "create_model", "parse_spec"]
