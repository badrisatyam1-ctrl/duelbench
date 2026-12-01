"""LLM judges: grade one answer (pointwise) or pick the better of two (pairwise).

Known biases of LLM judges (Zheng et al., 2023: MT-Bench and Chatbot Arena) and the
counter-measures used here:
  * position bias  -> pairwise comparisons are run twice with the answers swapped; a
                      verdict that flips is counted as a tie and reported;
  * verbosity bias -> the default criteria tell the judge that length is not quality;
  * self-preference-> the report warns when the judge is also a contestant.
The judge is any model spec (--judge), and its calls are cached like any other.
"""

from __future__ import annotations

import re
from typing import Any

from ..types import GenerateRequest, Message, Outcome, Sample, Score
from ..util import render, strip_thinking
from .match import Scorer, answer_text, targets_of

POINTWISE = """You are grading an answer to a question against the reference answer.

Question:
{{ question }}

Reference answer:
{{ target }}

Answer to grade:
{{ answer }}

Decide whether the answer is CORRECT (it contains the reference answer's meaning without contradicting it;
wording, extra detail and hedging are fine), INCORRECT (it contradicts the reference or gives a different
answer), or NOT_ATTEMPTED (it does not give an answer, e.g. "I don't know").
Reply with one line: GRADE: CORRECT, GRADE: INCORRECT or GRADE: NOT_ATTEMPTED."""

PAIRWISE = """You are comparing two answers to the same request. Judge which one is better for the user:
correctness first, then helpfulness and clarity. Length is not quality: do not prefer the longer answer.

Request:
{{ question }}
{{ reference }}
[Answer 1]
{{ first }}
[End of answer 1]

[Answer 2]
{{ second }}
[End of answer 2]

Explain briefly, then end with exactly one of: VERDICT: 1, VERDICT: 2, VERDICT: TIE."""


def question_text(sample: Sample, prompt_preview: str | None = None) -> str:
    if prompt_preview:
        return prompt_preview
    if isinstance(sample.input, str):
        return sample.input
    if isinstance(sample.input, dict):
        return str(sample.input.get("question") or sample.input.get("text") or sample.input)
    return str(sample.input)


class Judge(Scorer):
    """Pointwise grading by a judge model. Grades map to scores (CORRECT = 1)."""

    name = "judge"

    def __init__(self, template: str = POINTWISE, grades: dict[str, float] | None = None, max_tokens: int = 2048):
        self.template = template
        self.grades = grades or {"CORRECT": 1.0, "INCORRECT": 0.0, "NOT_ATTEMPTED": 0.0}
        self.max_tokens = max_tokens

    async def __call__(self, sample: Sample, outcome: Outcome, ctx: Any) -> Score:
        judge = ctx.judge
        if judge is None:
            raise RuntimeError("this task needs a judge model: add --judge <model spec>")
        prompt = render(self.template, {"question": question_text(sample, ctx.prompt_text(sample)),
                                        "target": " / ".join(targets_of(sample)),
                                        "answer": answer_text(outcome) or "(empty answer)"})
        res = await ctx.generate(judge, GenerateRequest([Message("user", prompt)], max_tokens=self.max_tokens,
                                                        temperature=0.0))
        text = strip_thinking(res.text)
        found = re.findall(r"GRADE:\s*\**\s*([A-Z_]+)", text.upper())
        grade = found[-1] if found else None
        if grade not in self.grades:
            return Score(0.0, answer=grade, explanation=text[-400:], extra={"judge_invalid": 1.0})
        return Score(self.grades[grade], answer=grade, explanation=text[-400:],
                     extra={"judge_invalid": 0.0, **{f"is_{g.lower()}": float(g == grade) for g in self.grades}})


class PairwiseJudge:
    """Which of two answers is better? Asked twice, with the order swapped."""

    def __init__(self, template: str = PAIRWISE, max_tokens: int = 2048, use_reference: bool = True):
        self.template = template
        self.max_tokens = max_tokens
        self.use_reference = use_reference

    async def _ask(self, ctx, sample: Sample, first: str, second: str) -> str | None:
        ref = ""
        if self.use_reference and targets_of(sample):
            ref = "\nReference answer (for correctness): " + " / ".join(targets_of(sample)) + "\n"
        prompt = render(self.template, {"question": question_text(sample, ctx.prompt_text(sample)),
                                        "reference": ref, "first": first or "(empty)", "second": second or "(empty)"})
        res = await ctx.generate(ctx.judge, GenerateRequest([Message("user", prompt)], max_tokens=self.max_tokens,
                                                            temperature=0.0))
        found = re.findall(r"VERDICT:\s*\**\s*(1|2|TIE)", strip_thinking(res.text).upper())
        return found[-1] if found else None

    async def compare(self, ctx, sample: Sample, a: Outcome, b: Outcome) -> dict:
        if ctx.judge is None:
            raise RuntimeError("pairwise judging needs a judge model: add --judge <model spec>")
        ta, tb = answer_text(a), answer_text(b)
        v1 = await self._ask(ctx, sample, ta, tb)  # A shown first
        v2 = await self._ask(ctx, sample, tb, ta)  # B shown first
        pick1 = {"1": "A", "2": "B", "TIE": "tie"}.get(v1 or "")
        pick2 = {"1": "B", "2": "A", "TIE": "tie"}.get(v2 or "")
        if pick1 is None or pick2 is None:
            winner, consistent = "tie", False
        elif pick1 == pick2:
            winner, consistent = pick1, True
        else:
            winner, consistent = "tie", pick1 == "tie" or pick2 == "tie"
        score_a = {"A": 1.0, "B": 0.0, "tie": 0.5}[winner]
        return {"winner": winner, "score_a": score_a, "consistent": consistent, "verdicts": [v1, v2]}
