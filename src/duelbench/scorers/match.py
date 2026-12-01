"""Scorers that compare an answer with the target: exact, includes, regex, choice,
number, math, F1, top-k classification, custom functions, and corpus metrics."""

from __future__ import annotations

import inspect
import re
import string
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np

from ..models.base import extract_letter
from ..stats import spearman as _spearman
from ..types import Outcome, Sample, Score
from ..util import strip_thinking

# --------------------------------------------------------------------- helpers

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.I)


def normalize(text: Any, *, ignore_case: bool = True, strip_punct: bool = True, articles: bool = True) -> str:
    s = "" if text is None else str(text)
    if ignore_case:
        s = s.lower()
    if strip_punct:
        s = "".join(ch for ch in s if ch not in set(string.punctuation))
    if articles:
        s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def targets_of(sample: Sample) -> list[str]:
    t = sample.target
    if t is None:
        return []
    if isinstance(t, (list, tuple, set)):
        return [str(x) for x in t]
    return [str(t)]


def answer_text(outcome: Outcome) -> str:
    if isinstance(outcome.output, str):
        return strip_thinking(outcome.output)
    return strip_thinking(outcome.text or ("" if outcome.output is None else str(outcome.output)))


_ANSWER_LINE = re.compile(r"(?i)(?:final answer|answer|réponse)\s*(?:is|est)?\s*[:：]\s*(.+)")


def final_answer(text: str) -> str:
    """The part after the last 'Answer:' if any, else the whole text."""
    found = _ANSWER_LINE.findall(text)
    if found:
        return found[-1].strip().strip("*").strip()
    return text.strip()


class Scorer:
    name = "scorer"

    async def __call__(self, sample: Sample, outcome: Outcome, ctx: Any) -> Score:
        return self.score(sample, outcome, ctx)

    def score(self, sample: Sample, outcome: Outcome, ctx: Any) -> Score:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------- text matching


class Exact(Scorer):
    name = "exact"

    def __init__(self, ignore_case: bool = True, strip_punct: bool = True, extract: str = "auto"):
        self.kw = {"ignore_case": ignore_case, "strip_punct": strip_punct}
        self.extract = extract

    def score(self, sample, outcome, ctx):
        text = answer_text(outcome)
        ans = final_answer(text) if self.extract == "auto" else text.strip()
        a = normalize(ans, **self.kw)
        ok = any(a == normalize(t, **self.kw) for t in targets_of(sample))
        return Score.of(ok, answer=ans[:200])


class Includes(Scorer):
    name = "includes"

    def __init__(self, ignore_case: bool = True):
        self.ignore_case = ignore_case

    def score(self, sample, outcome, ctx):
        text = normalize(answer_text(outcome), ignore_case=self.ignore_case)
        hits = [t for t in targets_of(sample) if normalize(t, ignore_case=self.ignore_case) in text]
        return Score.of(bool(hits), answer=hits[0] if hits else None)


class Regex(Scorer):
    name = "regex"

    def __init__(self, pattern: str, group: int = 1, ignore_case: bool = True, last: bool = True):
        self.pattern = re.compile(pattern, re.S | (re.I if ignore_case else 0))
        self.group = group
        self.last = last

    def score(self, sample, outcome, ctx):
        found = list(self.pattern.finditer(answer_text(outcome)))
        if not found:
            return Score(0.0, answer=None, extra={"invalid": 1.0})
        m = found[-1] if self.last else found[0]
        ans = m.group(self.group).strip()
        ok = any(normalize(ans) == normalize(t) for t in targets_of(sample))
        return Score.of(ok, answer=ans, invalid=0.0)


def _tokens(s: str) -> list[str]:
    return normalize(s).split()


class F1(Scorer):
    """Token-level F1 as in SQuAD (best over the acceptable answers)."""

    name = "f1"

    def score(self, sample, outcome, ctx):
        pred = _tokens(final_answer(answer_text(outcome)))
        best = 0.0
        for t in targets_of(sample):
            gold = _tokens(t)
            common = Counter(pred) & Counter(gold)
            same = sum(common.values())
            if not pred or not gold:
                f = float(pred == gold)
            elif same == 0:
                f = 0.0
            else:
                p, r = same / len(pred), same / len(gold)
                f = 2 * p * r / (p + r)
            best = max(best, f)
        return Score(best, answer=" ".join(pred)[:200])


# --------------------------------------------------------------------- multiple choice


class Choice(Scorer):
    name = "choice"

    def score(self, sample, outcome, ctx):
        from ..tasks.base import target_letter

        n = len(sample.choices or []) or 26
        letter = extract_letter(answer_text(outcome), n)
        gold = target_letter(sample)
        return Score.of(letter is not None and letter == gold, answer=letter, invalid=float(letter is None))


# --------------------------------------------------------------------- numbers and math


_NUM = re.compile(r"-?\$?\s?\d[\d,]*(?:\.\d+)?(?:/\d+)?%?|-?\.\d+")


def _to_float(s: str) -> float | None:
    s = s.strip().replace("$", "").replace(",", "").replace(" ", "").rstrip(".").rstrip("%")
    s = s.replace("\\!", "")
    if not s:
        return None
    try:
        if "/" in s:
            a, b = s.split("/", 1)
            return float(a) / float(b)
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def _to_int(s: str) -> int | None:
    t = s.strip().replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    if t.endswith(".0"):
        t = t[:-2]
    try:
        return int(t)
    except ValueError:
        return None


def boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (braces balanced)."""
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx < 0:
        m = re.findall(r"\\boxed\s+([^\s$]+)", text)
        return m[-1] if m else None
    i = text.index("{", idx)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


def extract_number(text: str) -> str | None:
    text = strip_thinking(text)
    for getter in (lambda t: t.rsplit("####", 1)[1] if "####" in t else None, boxed):
        v = getter(text)
        if v:
            m = _NUM.findall(v.replace("{,}", ","))
            if m:
                return m[-1]
    m = re.findall(r"(?i)(?:final answer|answer|réponse)\s*(?:is|est|:)\s*[:\s]*\**\s*\$?(-?[\d,]*\.?\d+(?:/\d+)?)", text)
    if m:
        return m[-1]
    nums = _NUM.findall(text)
    return nums[-1] if nums else None


class Number(Scorer):
    """Numeric answers (GSM8K, AIME...): '#### 42', \\boxed{42}, 'Answer: 42' or the last number."""

    name = "number"

    def __init__(self, rel_tol: float = 1e-6, abs_tol: float = 1e-9):
        self.rel_tol, self.abs_tol = rel_tol, abs_tol

    def score(self, sample, outcome, ctx):
        raw = extract_number(answer_text(outcome))
        val = _to_float(raw) if raw else None
        if val is None:
            return Score(0.0, answer=raw, extra={"invalid": 1.0})
        ok = False
        for t in targets_of(sample):
            traw = extract_number(t) or t
            ia, ib = _to_int(raw), _to_int(traw)
            if ia is not None and ib is not None:  # integers: exact, whatever their size
                ok = ok or ia == ib
                continue
            tv = _to_float(traw)
            if tv is not None and abs(val - tv) <= max(self.abs_tol, self.rel_tol * abs(tv)):
                ok = True
        return Score.of(ok, answer=raw.strip(), invalid=0.0)


_LATEX_JUNK = [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\dfrac", "\\frac"),
               ("\\tfrac", "\\frac"), ("^\\circ", ""), ("^{\\circ}", ""), ("\\%", ""), ("%", ""), ("$", ""),
               ("\\displaystyle", ""), (" ", "")]


def _norm_math(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    for a, b in _LATEX_JUNK:
        s = s.replace(a, b)
    s = s.rstrip(".")
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"^(?:x|y|k|n|a|b)=", "", s)
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


def _frac_value(s: str) -> float | None:
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if m:
        try:
            v = float(m.group(2)) / float(m.group(3))
            return -v if m.group(1) else v
        except ZeroDivisionError:
            return None
    return _to_float(s)


class Math(Scorer):
    """Competition-math answers in LaTeX. Uses Hugging Face `math-verify` when installed
    (pip install 'duelbench[math]'), otherwise a normaliser that handles common forms."""

    name = "math"

    def __init__(self):
        try:
            from math_verify import parse, verify  # type: ignore

            self._mv = (parse, verify)
        except ImportError:
            self._mv = None

    def score(self, sample, outcome, ctx):
        text = answer_text(outcome)
        pred = boxed(text)
        if pred is None:
            m = re.findall(r"(?i)final answer\s*(?:is)?\s*[:：]?\s*\$?([^\n$]+)", text)
            pred = m[-1].strip() if m else None
        if pred is None:
            return Score(0.0, answer=None, extra={"invalid": 1.0})
        for t in targets_of(sample):
            if self._mv is not None:
                parse, verify = self._mv
                try:
                    if verify(parse(f"${t}$"), parse(f"${pred}$")):
                        return Score.of(True, answer=pred, invalid=0.0)
                except Exception:  # noqa: BLE001 - fall back to the normaliser
                    pass
            a, b = _norm_math(pred), _norm_math(t)
            if a == b:
                return Score.of(True, answer=pred, invalid=0.0)
            va, vb = _frac_value(a), _frac_value(b)
            if va is not None and vb is not None and abs(va - vb) <= 1e-6 * max(1.0, abs(vb)):
                return Score.of(True, answer=pred, invalid=0.0)
        return Score.of(False, answer=pred, invalid=0.0)


# --------------------------------------------------------------------- classification


class TopK(Scorer):
    """Top-1 is the main score; top-5 is reported as a secondary metric."""

    name = "topk"

    def __init__(self, k: int = 5):
        self.k = k

    def score(self, sample, outcome, ctx):
        from ..tasks.base import target_index

        gold = target_index(ctx.task, sample)
        ranking = outcome.output if isinstance(outcome.output, list) else []
        if gold is None:
            raise ValueError(f"sample {sample.id}: target {sample.target!r} is not one of the task's labels")
        labels = ctx.task.labels or sample.choices or []
        top1 = bool(ranking) and ranking[0] == gold
        ans = labels[ranking[0]] if ranking and 0 <= ranking[0] < len(labels) else None
        return Score.of(top1, answer=ans, **{f"top{self.k}": float(gold in ranking[: self.k])})


# --------------------------------------------------------------------- custom


class Function(Scorer):
    """Wrap fn(sample, outcome) -> bool | float | Score | dict (sync or async)."""

    def __init__(self, fn: Callable):
        self.fn = fn
        self.name = getattr(fn, "__name__", "custom")

    async def __call__(self, sample, outcome, ctx):
        params = inspect.signature(self.fn).parameters
        args = (sample, outcome, ctx) if len(params) >= 3 else (sample, outcome)
        value = self.fn(*args)
        if inspect.isawaitable(value):
            value = await value
        return as_score(value)


def as_score(value: Any) -> Score:
    if isinstance(value, Score):
        return value
    if isinstance(value, bool):
        return Score.of(value)
    if isinstance(value, (int, float)):
        return Score(float(value))
    if isinstance(value, dict):
        v = value.get("value", value.get("score"))
        extra = {k: x for k, x in value.items() if k not in ("value", "score", "answer", "explanation")}
        return Score(None if v is None else float(v), value.get("answer"), value.get("explanation"), extra)
    if value is None:
        return Score(None)
    raise TypeError(f"a scorer returned {type(value).__name__}; expected bool, float, dict or Score")


# --------------------------------------------------------------------- corpus-level metrics


class CorpusMetric:
    """A metric over the whole set (not an average of per-item scores)."""

    def __init__(self, name: str, fn: Callable[[np.ndarray, np.ndarray], float], higher_is_better: bool = True,
                 scale: float = 1.0):
        self.name, self.fn, self.higher_is_better, self.scale = name, fn, higher_is_better, scale

    def __call__(self, preds, targets) -> float:
        return float(self.fn(np.asarray(preds, dtype=float), np.asarray(targets, dtype=float))) * self.scale


def spearman_metric() -> CorpusMetric:
    return CorpusMetric("spearman x100", _spearman, True, 100.0)


def _levenshtein(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


class WER(Scorer):
    """Word error rate. Per item: edits/ref_words (lower is better); the report gives the
    corpus WER (total edits / total reference words) as the main metric."""

    name = "wer"

    def score(self, sample, outcome, ctx):
        ref = normalize(targets_of(sample)[0] if targets_of(sample) else "").split()
        hyp = normalize(answer_text(outcome)).split()
        edits = _levenshtein(ref, hyp)
        return Score(edits / max(len(ref), 1), answer=" ".join(hyp)[:200],
                     extra={"edits": float(edits), "ref_words": float(len(ref))})


SCORERS: dict[str, Callable[..., Any]] = {
    "exact": Exact,
    "includes": Includes,
    "regex": Regex,
    "f1": F1,
    "choice": Choice,
    "number": Number,
    "math": Math,
    "topk": TopK,
    "wer": WER,
}
