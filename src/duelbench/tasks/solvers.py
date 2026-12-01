"""How a model answers a sample, for each kind of task."""

from __future__ import annotations

import math
from typing import Any

from ..types import ClassifyRequest, EmbedRequest, GenerateRequest, Image, Outcome, PredictRequest, Sample
from ..util import LETTERS
from .base import NO_ORACLE, Task, build_messages, sample_images, target_index, target_letter, target_list

_PRIVATE_EXTRA = ("anthropic_content",)


def public_extra(extra: dict) -> dict:
    return {k: v for k, v in (extra or {}).items() if k not in _PRIVATE_EXTRA}


def generate_request(task: Task, messages, **override) -> GenerateRequest:
    g = {**task.generate, **override}
    known = {"max_tokens", "temperature", "top_p", "stop", "seed"}
    extra = {k: v for k, v in g.items() if k not in known and k != "k"}
    return GenerateRequest(messages=messages, max_tokens=g.get("max_tokens"), temperature=g.get("temperature"),
                           top_p=g.get("top_p"), stop=g.get("stop"), seed=g.get("seed"), extra=extra)


async def solve_generate(task: Task, sample: Sample, model, ctx) -> Outcome:
    messages = build_messages(task, sample)
    res = await ctx.generate(model, generate_request(task, messages))
    out = Outcome(output=res.text, text=res.text, reasoning=res.reasoning, stop_reason=res.stop_reason,
                  extra=public_extra(res.extra))
    out.absorb(res)
    if res.model_version:
        out.extra["model_version"] = res.model_version
    return out


async def solve_classify(task: Task, sample: Sample, model, ctx) -> Outcome:
    labels = task.labels or sample.choices
    if not labels:
        raise ValueError(f"task '{task.name}': classify needs labels")
    imgs = sample_images(sample)
    inp: Any = imgs[0] if imgs else (sample.input if isinstance(sample.input, str) else str(sample.input))
    req = ClassifyRequest(input=inp, labels=labels, label_ids=task.label_ids, k=int(task.generate.get("k", 5)),
                          instruction=task.prompt if isinstance(task.prompt, str) else None)
    res = await ctx.classify(model, req)
    names = [labels[i] for i in res.ranking[:3] if 0 <= i < len(labels)]
    out = Outcome(output=res.ranking, text=res.raw or ", ".join(names), stop_reason="stop")
    out.absorb(res)
    out.extra["top"] = names
    return out


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


async def solve_embed(task: Task, sample: Sample, model, ctx) -> Outcome:
    inp = sample.input
    if isinstance(inp, dict):
        texts = [inp.get("text1") or inp.get("sentence1"), inp.get("text2") or inp.get("sentence2")]
    else:
        texts = list(inp)
    res = await ctx.embed(model, EmbedRequest(texts=[str(t) for t in texts]))
    sim = _cosine(res.vectors[0], res.vectors[1]) if len(res.vectors) >= 2 else float("nan")
    out = Outcome(output=sim, text=f"{sim:.4f}", stop_reason="stop")
    out.absorb(res)
    return out


async def solve_predict(task: Task, sample: Sample, model, ctx) -> Outcome:
    res = await ctx.predict(model, PredictRequest(input=sample.input, task=task.name, metadata=sample.metadata))
    out = Outcome(output=res.output, text=str(res.output)[:4000], stop_reason="stop")
    out.absorb(res)
    return out


async def solve_agent(task: Task, sample: Sample, model, ctx) -> Outcome:
    from .agent import run_agent

    return await run_agent(task, sample, model, ctx)


SOLVERS = {
    "generate": solve_generate,
    "choice": solve_generate,
    "classify": solve_classify,
    "embed": solve_embed,
    "predict": solve_predict,
    "agent": solve_agent,
}


# --------------------------------------------------------------------- baselines


def oracle_output(task: Task, sample: Sample) -> Any:
    if task.oracle is NO_ORACLE:
        return NO_ORACLE
    if task.oracle is not None:
        return task.oracle(sample)
    if task.kind == "choice":
        letter = target_letter(sample)
        return f"The answer is ({letter})." if letter else str(sample.target)
    if task.kind == "classify":
        i = target_index(task, sample)
        n = len(task.labels or sample.choices or [])
        return [i] + [j for j in range(n) if j != i] if i is not None else []
    if task.kind == "embed":
        return float(sample.target)
    t = target_list(sample.target)
    return t[0] if t else ""


def random_output(task: Task, sample: Sample, rng) -> Any:
    if task.kind == "choice" and sample.choices:
        return f"The answer is ({LETTERS[rng.randrange(len(sample.choices))]})."
    if task.kind == "classify":
        n = len(task.labels or sample.choices or [])
        order = list(range(n))
        rng.shuffle(order)
        return order
    if task.kind == "embed":
        return rng.random()
    if sample.choices:
        return f"Answer: {LETTERS[rng.randrange(len(sample.choices))]}"
    return ""


async def solve(task: Task, sample: Sample, model, ctx) -> Outcome:
    if getattr(model, "is_baseline", False) and not (task.game is not None and task.solver is not None):
        if model.backend == "oracle":
            value = oracle_output(task, sample)
            if value is NO_ORACLE:
                return Outcome(output=None, text="(no gold output for this task)", extra={"no_oracle": True})
        else:
            value = random_output(task, sample, model.rng(sample.id, ctx.epoch))
        text = value if isinstance(value, str) else str(value)
        if task.kind == "classify" and isinstance(value, list):
            labels = task.labels or sample.choices or []
            text = ", ".join(labels[i] for i in value[:3] if 0 <= i < len(labels))
        return Outcome(output=value, text=text, stop_reason="stop", extra={"baseline": model.backend})
    if task.solver is not None:
        return await task.solver(task, sample, model, ctx)
    solver = SOLVERS.get(task.kind)
    if solver is None:
        raise ValueError(f"task '{task.name}' of kind '{task.kind}' needs a custom solver")
    return await solver(task, sample, model, ctx)


def incapable(model, task: Task, samples: list[Sample]) -> str | None:
    """Why this contestant cannot take this task, or None if it can."""
    if getattr(model, "is_baseline", False):
        return None
    caps = model.capabilities
    images = any(is_image_input(s) for s in samples[:5])
    missing = [c for c in task.requires if c not in caps]
    if task.kind in ("generate", "choice", "versus"):
        if "generate" not in caps:
            return f"{model.label} cannot generate text"
        if images and "vision" not in caps:
            return f"{model.label} cannot see images"
    elif task.kind == "classify":
        if "classify" not in caps and not ("generate" in caps and (not images or "vision" in caps)):
            return f"{model.label} can neither classify nor answer about {'images' if images else 'text'}"
    elif task.kind == "agent":
        if "generate" not in caps and "agent" not in caps:
            return f"{model.label} cannot act as an agent"
    elif task.kind not in caps:
        return f"{model.label} lacks the '{task.kind}' capability"
    if missing and not (task.kind == "agent" and "agent" in caps):
        return f"{model.label} lacks: {', '.join(missing)}"
    return None


def is_image_input(sample: Sample) -> bool:
    return isinstance(sample.input, Image) or bool(sample_images(sample))
