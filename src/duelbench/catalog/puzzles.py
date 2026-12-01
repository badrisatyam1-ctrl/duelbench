"""Abstract reasoning puzzles."""

from __future__ import annotations

import json
import re

from ..registry import task
from ..tasks.base import Task
from ..types import Sample, Score
from ..util import data_dir, download, extract_archive, strip_thinking


def grid_text(g: list[list[int]]) -> str:
    return "\n".join(" ".join(str(c) for c in row) for row in g)


def parse_grid(text: str) -> list[list[int]] | None:
    """The last block of rows made of digits (spaces or commas allowed), or a JSON list of lists."""
    text = strip_thinking(text)
    fenced = re.findall(r"```[a-z]*\n(.*?)```", text, re.S)
    candidates = fenced[::-1] + [text]
    for chunk in candidates:
        m = re.findall(r"\[\s*\[[\d,\s\[\]]*\]\s*\]", chunk)
        for raw in reversed(m):
            try:
                g = json.loads(raw)
                if g and all(isinstance(r, list) and r for r in g):
                    return g
            except json.JSONDecodeError:
                pass
        blocks, cur = [], []
        for line in chunk.splitlines():
            if re.fullmatch(r"\s*\d([\s,]*\d)*\s*", line):
                cur.append([int(x) for x in re.findall(r"\d", line)])
            elif cur:
                blocks.append(cur)
                cur = []
        if cur:
            blocks.append(cur)
        if blocks:
            return blocks[-1]
    return None


class GridMatch:
    async def __call__(self, sample: Sample, outcome, ctx) -> Score:
        g = parse_grid(outcome.text or "")
        if g is None:
            return Score(0.0, answer=None, extra={"invalid": 1.0})
        ok = g == sample.target
        shape_ok = len(g) == len(sample.target) and all(len(a) == len(b) for a, b in zip(g, sample.target, strict=False))
        return Score(1.0 if ok else 0.0, answer=f"{len(g)}x{len(g[0]) if g else 0}",
                     extra={"invalid": 0.0, "right_shape": float(shape_ok)})


ARC_PROMPT = """Find the common rule that maps each input grid to its output grid in the examples, then apply it to
the test input. Grids are rows of digits 0-9 (each digit is a colour).

{examples}

Test input:
{test}

Give the test output grid as rows of digits separated by spaces, inside a ``` code block, and nothing after it."""


@task("arc_agi_2", tags=["reasoning", "puzzle", "frontier"],
      description="ARC-AGI-2 public evaluation: 120 abstract grid puzzles")
def arc_agi_2() -> Task:
    def load():
        archive = download("https://github.com/arcprize/ARC-AGI-2/archive/refs/heads/main.zip",
                           data_dir("arc_agi_2") / "ARC-AGI-2-main.zip")
        root = extract_archive(archive, data_dir("arc_agi_2") / "repo")
        ev = next(root.glob("*/data/evaluation"))
        for path in sorted(ev.glob("*.json")):
            data = json.loads(path.read_text())
            examples = "\n\n".join(f"Example {i + 1} input:\n{grid_text(p['input'])}\n\nExample {i + 1} output:\n"
                                   f"{grid_text(p['output'])}" for i, p in enumerate(data["train"]))
            for j, t in enumerate(data["test"]):
                yield Sample(id=f"{path.stem}-{j}", input={"examples": examples, "test": grid_text(t["input"])},
                             target=t["output"], group=path.stem)

    return Task(name="arc_agi_2", dataset=load, kind="generate",
                prompt=lambda s: ARC_PROMPT.format(examples=s.input["examples"], test=s.input["test"]),
                scorer=GridMatch(), generate={"max_tokens": 16384, "temperature": 0.0},
                oracle=lambda s: "```\n" + grid_text(s.target) + "\n```",
                description="Abstraction and Reasoning Corpus, second edition: each puzzle shows a few input/output "
                            "grids; the model must infer the rule and produce the test output exactly.",
                source="https://github.com/arcprize/ARC-AGI-2", license="Apache-2.0",
                citation="Chollet et al., ARC-AGI-2: A New Challenge for Frontier AI Reasoning Systems, "
                         "arXiv:2505.11831 (2025)", tags=["reasoning", "puzzle"], chance=0.0,
                notes=["The official score allows 2 attempts per test input: run with --epochs 2 and read pass@2.",
                       "Puzzles with several test inputs count each input; intervals are clustered by puzzle.",
                       "Its interactive successor ARC-AGI-3 (2026) is played through the ARC Prize SDK."])
