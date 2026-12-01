"""Shared test helpers: fake contestants with controlled behaviour."""

from __future__ import annotations

import asyncio
import random

import pytest

from duelbench.models.base import Model, ModelError
from duelbench.types import GenerateResult, Usage


class FakeModel(Model):
    """Answers correctly with probability `skill`, using the targets it is given."""

    backend = "fake"
    default_concurrency = 8

    def __init__(self, name="fake", answers=None, skill=1.0, fail_first=0, fatal=False, **kw):
        super().__init__(name, **kw)
        self.capabilities = {"generate", "tools", "vision"}
        self.answers = answers or {}
        self.skill = skill
        self.fail_first = fail_first
        self.fatal = fatal
        self.calls = 0

    async def generate(self, req):
        self.calls += 1
        if self.fatal:
            raise ModelError("bad key", fatal=True)
        if self.fail_first > 0:
            self.fail_first -= 1
            raise ModelError("temporary", retryable=True)
        prompt = req.messages[-1].text()
        rng = random.Random(f"{self.name}|{prompt}")
        ans = self.answers.get(prompt, "")
        text = ans if rng.random() < self.skill else "wrong"
        await asyncio.sleep(0)
        return GenerateResult(text=text, stop_reason="stop", usage=Usage(10, 2), latency_s=0.01)


@pytest.fixture
def tmp_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DUELBENCH_HOME", str(tmp_path / ".duelbench"))
    return tmp_path
