"""Scorers: turn what a model produced into a number.

Pick one by name in a task.yaml (``scorer: number``) or build one in Python
(``scorers.Number()``). Any function ``fn(sample, outcome) -> bool | float | dict``
works too.
"""

from __future__ import annotations

from typing import Any

from .code import Code, SandboxFailure, splice_completion
from .judge import Judge, PairwiseJudge
from .match import (
    F1,
    SCORERS,
    WER,
    Choice,
    CorpusMetric,
    Exact,
    Function,
    Includes,
    Math,
    Number,
    Regex,
    Scorer,
    TopK,
    as_score,
    spearman_metric,
)

ALL: dict[str, Any] = {**SCORERS, "code": Code, "judge": Judge}


def get_scorer(spec: Any, base_dir: str | None = None) -> Any:
    """From a YAML value: 'number', {name: regex, pattern: ...}, or 'file.py:function'."""
    if spec is None:
        return None
    if callable(spec) and not isinstance(spec, type):
        return spec if isinstance(spec, Scorer) else Function(spec)
    if isinstance(spec, str):
        if ":" in spec and spec.split(":")[0] not in ALL:
            from ..models.external import load_object

            target = spec
            if base_dir and not spec.startswith("/") and spec.split(":")[0].endswith(".py"):
                import os

                target = os.path.join(base_dir, spec)
            return Function(load_object(target))
        name, args = spec, {}
    elif isinstance(spec, dict):
        args = dict(spec)
        name = args.pop("name", None) or args.pop("type", None)
    else:
        raise TypeError(f"cannot build a scorer from {spec!r}")
    if name not in ALL:
        raise ValueError(f"unknown scorer '{name}'. Built-in: {', '.join(sorted(ALL))}")
    return ALL[name](**args)


__all__ = ["ALL", "Choice", "Code", "CorpusMetric", "Exact", "F1", "Function", "Includes", "Judge", "Math",
           "Number", "PairwiseJudge", "Regex", "SandboxFailure", "Scorer", "TopK", "WER", "as_score",
           "get_scorer", "spearman_metric", "splice_completion"]
