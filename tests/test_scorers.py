import asyncio
from types import SimpleNamespace

import pytest

from duelbench.models.base import extract_letter
from duelbench.scorers import F1, Choice, Exact, Includes, Math, Number, Regex, TopK, splice_completion
from duelbench.scorers.match import boxed, extract_number
from duelbench.tasks.base import Task
from duelbench.types import Outcome, Sample


def score(scorer, sample, text, ctx=None):
    return asyncio.run(scorer(sample, Outcome(output=text, text=text), ctx))


@pytest.mark.parametrize("text,expected", [
    ("The answer is (C).", "C"), ("Answer: B", "B"), ("**D**", "D"), ("B", "B"), ("I think A is wrong; final answer: C", "C"),
    ("<think>maybe A</think>Answer: D", "D"), ("\\boxed{B}", "B"), ("no idea", None),
])
def test_extract_letter(text, expected):
    assert extract_letter(text, 4) == expected


@pytest.mark.parametrize("text,expected", [
    ("so I think it depends", None),                    # the pronoun, not option I of ten
    ("I'm not sure, maybe B", "B"),
    ("C seems right. A quick check confirms it.", "C"),  # the article, not option A
    ("A is correct", "A"), ("I and J are both wrong, so H", "H"), ("It is I.", "I"),
    ("I'd go with A because it is larger", "A"),         # a capital A inside a sentence is the option
    ("I choose A since the others fail", "A"), ("It must be A given the data", "A"), ("I pick A as the best", "A"),
    ("A because it is larger", "A"), ("B seems wrong so I choose A for this reason", "A"),
])
def test_extract_letter_ignores_english_words(text, expected):
    assert extract_letter(text, 10) == expected


@pytest.mark.parametrize("text,expected", [
    ("so 18 dollars\n#### 1,234", "1,234"), ("We get \\boxed{42}.", "42"), ("ANSWER: 7", "7"),
    ("first 3 then 5 apples", "5"), ("The answer is $-12.5$", "-12.5"),
])
def test_extract_number(text, expected):
    assert extract_number(text).replace(" ", "") == expected


def test_number_scorer():
    s = Sample(id="1", input="", target="1234")
    assert score(Number(), s, "#### 1,234").value == 1.0
    assert score(Number(), s, "1233").value == 0.0
    assert score(Number(), s, "no number").extra["invalid"] == 1.0


def test_boxed_nested():
    assert boxed("x = \\boxed{\\frac{1}{2}} done") == "\\frac{1}{2}"


@pytest.mark.parametrize("pred,target,ok", [
    ("\\boxed{\\frac{1}{2}}", "\\frac12", True), ("\\boxed{0.5}", "\\frac{1}{2}", True),
    ("\\boxed{\\dfrac{3}{4}}", "\\frac{3}{4}", True), ("\\boxed{3}", "4", False),
    ("\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "\\left( 3, \\frac{\\pi}{2} \\right)", True),
])
def test_math_scorer(pred, target, ok):
    assert score(Math(), Sample(id="1", target=target), pred).value == (1.0 if ok else 0.0)


def test_text_scorers():
    s = Sample(id="1", target=["Paris", "paris, france"])
    assert score(Exact(), s, "Answer: Paris.").value == 1.0
    assert score(Includes(), s, "It is Paris, of course").value == 1.0
    assert score(Regex(r"capital is (\w+)"), s, "The capital is Paris").value == 1.0
    assert score(F1(), Sample(id="2", target="the big red dog"), "big red dog").value == 1.0


def test_choice_scorer_index_and_letter_targets():
    s = Sample(id="1", choices=["a", "b", "c"], target=1)
    assert score(Choice(), s, "Answer: B").value == 1.0
    s2 = Sample(id="2", choices=["a", "b", "c"], target="C")
    assert score(Choice(), s2, "(A)").value == 0.0


def test_topk():
    task = Task(name="t", dataset=[], kind="classify", labels=["cat", "dog", "fox"], label_ids=["n1", "n2", "n3"])
    ctx = SimpleNamespace(task=task)
    s = Sample(id="1", target="n2")
    r = asyncio.run(TopK(k=2)(s, Outcome(output=[0, 1, 2]), ctx))
    assert r.value == 0.0 and r.extra["top2"] == 1.0


RUST_PROMPT = "/// doc\nfn add(a: i64, b: i64) -> i64 {\n"


def test_splice_full_function_answer():
    answer = "fn add(a: i64, b: i64) -> i64 {\n    a + b\n}\n\nfn main() {}\n"
    prog = splice_completion(RUST_PROMPT, answer, ["\n}"])
    assert prog == RUST_PROMPT + "\n    a + b"


def test_splice_body_only_answer():
    prog = splice_completion(RUST_PROMPT, "    a + b\n}", ["\n}"])
    assert prog.endswith("    a + b")


def test_splice_renamed_parameters():
    answer = "fn add(x: i64, y: i64) -> i64 {\n    x + y\n}\n"
    prog = splice_completion(RUST_PROMPT, answer, ["\n}"])
    assert prog.count("fn add") == 1 and prog.endswith("    x + y")


def test_number_scorer_big_integers_are_exact():
    s = Sample(id="1", target="143746751770689640365")
    assert score(Number(), s, "143746751770689640365").value == 1.0
    assert score(Number(), s, "143746751770689640366").value == 0.0  # same float, different integer
