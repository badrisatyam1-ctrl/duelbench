"""Reference contestants that need no model: they calibrate a task.

* ``oracle``  answers with the gold target: a correct task scores 100 %.
* ``random``  answers at random: gives the chance level.
* ``constant:<text>`` always gives the same answer.

`duel check` runs the first two on every task; a task where the oracle does not
reach 100 % has a broken scorer or broken data.
"""

from __future__ import annotations

import random
from typing import Any

from ..types import (
    ClassifyRequest,
    ClassifyResult,
    EmbedRequest,
    EmbedResult,
    GenerateRequest,
    GenerateResult,
    PredictRequest,
    PredictResult,
)
from .base import Model


class Baseline(Model):
    is_baseline = True
    default_concurrency = 64

    def __init__(self, name: str = "", **kw: Any):
        super().__init__(name or self.backend, **kw)
        self.label = kw.get("label") or (f"{self.backend}:{name}" if name else self.backend)
        self.capabilities = {"generate", "vision", "tools", "classify", "embed", "predict"}

    def rng(self, sample_id: str, epoch: int = 0) -> random.Random:
        return random.Random(f"{self.backend}|{sample_id}|{epoch}")


class Oracle(Baseline):
    backend = "oracle"


class RandomBaseline(Baseline):
    backend = "random"


class Constant(Baseline):
    backend = "constant"
    is_baseline = False  # an ordinary model: it does not look at the sample

    async def generate(self, req: GenerateRequest) -> GenerateResult:
        return GenerateResult(text=self.name, stop_reason="stop", latency_s=0.0)

    async def classify(self, req: ClassifyRequest) -> ClassifyResult:
        low = [lab.lower() for lab in req.labels]
        i = low.index(self.name.lower()) if self.name.lower() in low else 0
        return ClassifyResult(ranking=[i], latency_s=0.0)

    async def embed(self, req: EmbedRequest) -> EmbedResult:
        return EmbedResult(vectors=[[1.0] for _ in req.texts], latency_s=0.0)

    async def predict(self, req: PredictRequest) -> PredictResult:
        return PredictResult(output=self.name, latency_s=0.0)
