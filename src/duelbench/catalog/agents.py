"""Agent tasks: tool use over several turns.

* tool_math: arithmetic too large to do reliably in one's head, with a calculator
  tool. Measures whether a model uses tools when it should, and uses them correctly.
* bugfix: small Python projects with a bug; the agent explores, edits and runs the
  tests in a sandboxed workspace. Scored by hidden tests the agent never sees.

Both are generated or written for duelbench (no licence constraints) and are
deliberately small: they are examples of the two agent formats as much as
benchmarks. Heavier agent benchmarks (SWE-bench, Terminal-Bench) have their own
container harnesses (Harbor): run them there and compare with `duel import`.
"""

from __future__ import annotations

import ast
import math
import operator
import random

from ..registry import task
from ..scorers import Function, Number
from ..tasks.base import NO_ORACLE, Task
from ..types import Sample, Score, Tool

# --------------------------------------------------------------------- calculator

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt, "floor": math.floor,
          "ceil": math.ceil}


def safe_eval(expr: str):
    """Evaluate arithmetic only: numbers, + - * / // % **, parentheses and a few functions."""
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and (abs(b) > 1000 or (abs(a) > 1 and abs(b) * math.log10(abs(a) + 1)
                                                                   > 5000)):
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"not allowed: {ast.dump(node)[:60]}")

    return ev(ast.parse(expr, mode="eval"))


def calculator(expression: str) -> str:
    v = safe_eval(expression)
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        v = int(v)
    return str(v)


CALCULATOR = Tool("calculator", "Evaluate an arithmetic expression exactly, e.g. '48271 * 69621 % 2147483647'. "
                  "Supports + - * / // % ** ( ) abs round min max sqrt floor ceil.",
                  {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
                  calculator)


def _problems(n: int, seed: int) -> list[Sample]:
    rng = random.Random(f"tool_math|{seed}")
    out = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            a, b, c = rng.randint(10_000, 99_999), rng.randint(100, 999), rng.randint(1_000_000, 9_999_999)
            q = (f"A factory produces {a:,} parts per day for {b} days, then ships {c:,} parts. "
                 f"How many parts remain?")
            ans = a * b - c
        elif kind == 1:
            a, b, m = rng.randint(10**5, 10**6), rng.randint(10**5, 10**6), rng.randint(10**4, 10**5)
            q = f"What is the remainder when {a} multiplied by {b} is divided by {m}?"
            ans = (a * b) % m
        elif kind == 2:
            a, e, b = rng.randint(13, 97), rng.randint(7, 11), rng.randint(10**5, 10**6)
            q = f"Compute {a} to the power {e}, minus {b}."
            ans = a**e - b
        elif kind == 3:
            lo = rng.randint(100, 999)
            hi = lo + rng.randint(50, 150)
            q = f"What is the sum of the squares of all integers from {lo} to {hi} inclusive?"
            ans = sum(k * k for k in range(lo, hi + 1))
        else:
            nn, p, r = rng.randint(10**6, 10**7), rng.choice([7, 11, 13, 17]), rng.choice([19, 23, 29, 31])
            q = f"How many integers from 1 to {nn:,} inclusive are divisible by {p} or by {r} (or both)?"
            ans = nn // p + nn // r - nn // (p * r)
        out.append(Sample(id=f"tm{i:03d}", input=q, target=str(ans)))
    return out


@task("tool_math", tags=["agent", "tools"], description="40 arithmetic problems with a calculator tool")
def tool_math(n: int = 40, seed: int = 0) -> Task:
    return Task(name="tool_math", dataset=lambda: _problems(int(n), int(seed)), kind="agent",
                prompt="{{ input }}\n\nUse the calculator tool for any computation, then call submit with the "
                       "final number only.",
                tools=[CALCULATOR], scorer=Number(rel_tol=0.0, abs_tol=0.0),
                generate={"max_tokens": 4096, "temperature": 0.0}, max_turns=12,
                oracle=lambda s: s.target,
                description="Exact arithmetic on large numbers. Without the tool, even strong models make carry "
                            "errors; the secondary metrics show tool calls and tool errors per item.",
                source="generated by duelbench (seeded)", license="MIT", tags=["agent", "tools"], chance=0.0)


# --------------------------------------------------------------------- bug fixing in a workspace

BUGS = [
    {
        "id": "median",
        "readme": "statskit: small statistics helpers. `median(values)` must return the median of a non-empty "
                  "list of numbers (the mean of the two middle values when the length is even).",
        "files": {"statskit.py": "def median(values):\n    s = sorted(values)\n    return s[len(s) // 2]\n",
                  "test_statskit.py": "import unittest\nfrom statskit import median\n\n\nclass T(unittest.TestCase):\n"
                                      "    def test_odd(self):\n        self.assertEqual(median([3, 1, 2]), 2)\n\n"
                                      "    def test_even(self):\n        self.assertEqual(median([4, 1, 3, 2]), 2.5)\n"},
        "hidden": "import unittest\nfrom statskit import median\n\n\nclass H(unittest.TestCase):\n"
                  "    def test_all(self):\n        self.assertEqual(median([5]), 5)\n"
                  "        self.assertEqual(median([1, 2]), 1.5)\n        self.assertEqual(median([7, 1, 3]), 3)\n"
                  "        self.assertEqual(median([10, 2, 8, 4]), 6)\n        self.assertEqual(median([-1, -3]), -2)\n",
    },
    {
        "id": "roman",
        "readme": "romans: `to_roman(n)` converts an integer from 1 to 3999 to Roman numerals (subtractive notation: "
                  "4 is IV, 9 is IX, 40 is XL, 90 is XC, 400 is CD, 900 is CM).",
        "files": {"romans.py": "def to_roman(n):\n    out = ''\n    for value, sym in [(1000, 'M'), (500, 'D'), (100, 'C'),"
                               " (50, 'L'), (10, 'X'), (5, 'V'), (1, 'I')]:\n        while n >= value:\n"
                               "            out += sym\n            n -= value\n    return out\n",
                  "test_romans.py": "import unittest\nfrom romans import to_roman\n\n\nclass T(unittest.TestCase):\n"
                                    "    def test_simple(self):\n        self.assertEqual(to_roman(3), 'III')\n\n"
                                    "    def test_four(self):\n        self.assertEqual(to_roman(4), 'IV')\n"},
        "hidden": "import unittest\nfrom romans import to_roman\n\n\nclass H(unittest.TestCase):\n"
                  "    def test_all(self):\n        cases = {1: 'I', 9: 'IX', 14: 'XIV', 40: 'XL', 90: 'XC', 400: 'CD', "
                  "944: 'CMXLIV', 1994: 'MCMXCIV', 2026: 'MMXXVI', 3999: 'MMMCMXCIX'}\n"
                  "        for n, r in cases.items():\n            self.assertEqual(to_roman(n), r, n)\n",
    },
    {
        "id": "slugify",
        "readme": "slugs: `slugify(text)` turns a title into a URL slug: lowercase ASCII letters and digits separated "
                  "by single hyphens, no hyphen at the start or end. Accented letters lose their accent (é -> e).",
        "files": {"slugs.py": "import re\n\n\ndef slugify(text):\n    return re.sub(r'[^a-z0-9]', '-', text)\n",
                  "test_slugs.py": "import unittest\nfrom slugs import slugify\n\n\nclass T(unittest.TestCase):\n"
                                   "    def test_basic(self):\n        self.assertEqual(slugify('Hello World'), "
                                   "'hello-world')\n"},
        "hidden": "import unittest\nfrom slugs import slugify\n\n\nclass H(unittest.TestCase):\n"
                  "    def test_all(self):\n        self.assertEqual(slugify('  Hello,   World!  '), 'hello-world')\n"
                  "        self.assertEqual(slugify('Crème brûlée 2026'), 'creme-brulee-2026')\n"
                  "        self.assertEqual(slugify('a--b'), 'a-b')\n        self.assertEqual(slugify('ABC'), 'abc')\n",
    },
    {
        "id": "account",
        "readme": "bank: `Account.withdraw(amount)` must refuse to go below zero by raising ValueError and leave the "
                  "balance unchanged; `deposit` refuses non-positive amounts the same way.",
        "files": {"bank.py": "class Account:\n    def __init__(self, balance=0):\n        self.balance = balance\n\n"
                             "    def deposit(self, amount):\n        self.balance += amount\n\n"
                             "    def withdraw(self, amount):\n        self.balance -= amount\n",
                  "test_bank.py": "import unittest\nfrom bank import Account\n\n\nclass T(unittest.TestCase):\n"
                                  "    def test_overdraft(self):\n        a = Account(10)\n"
                                  "        with self.assertRaises(ValueError):\n            a.withdraw(20)\n"},
        "hidden": "import unittest\nfrom bank import Account\n\n\nclass H(unittest.TestCase):\n"
                  "    def test_all(self):\n        a = Account(10)\n        a.withdraw(4)\n"
                  "        self.assertEqual(a.balance, 6)\n        with self.assertRaises(ValueError):\n"
                  "            a.withdraw(7)\n        self.assertEqual(a.balance, 6)\n"
                  "        with self.assertRaises(ValueError):\n            a.deposit(0)\n"
                  "        with self.assertRaises(ValueError):\n            a.deposit(-5)\n        a.deposit(5)\n"
                  "        self.assertEqual(a.balance, 11)\n        a.withdraw(11)\n        self.assertEqual(a.balance, 0)\n",
    },
    {
        "id": "leap",
        "readme": "calendar_utils: `is_leap(year)` follows the Gregorian rules: divisible by 4, except centuries, "
                  "except every 400 years. `days_in_month(year, month)` uses it for February.",
        "files": {"calendar_utils.py": "def is_leap(year):\n    return year % 4 == 0\n\n\ndef days_in_month(year, month):\n"
                                       "    if month == 2:\n        return 29 if is_leap(year) else 28\n"
                                       "    return 30 if month in (4, 6, 9, 11) else 31\n",
                  "test_calendar_utils.py": "import unittest\nfrom calendar_utils import is_leap\n\n\n"
                                            "class T(unittest.TestCase):\n    def test_1900(self):\n"
                                            "        self.assertFalse(is_leap(1900))\n"},
        "hidden": "import unittest\nfrom calendar_utils import is_leap, days_in_month\n\n\nclass H(unittest.TestCase):\n"
                  "    def test_all(self):\n        for y, v in {2024: True, 2023: False, 1900: False, 2000: True, "
                  "2100: False, 2400: True}.items():\n            self.assertEqual(is_leap(y), v, y)\n"
                  "        self.assertEqual(days_in_month(2100, 2), 28)\n        self.assertEqual(days_in_month(2000, 2), 29)\n"
                  "        self.assertEqual(days_in_month(2023, 11), 30)\n",
    },
    {
        "id": "merge",
        "readme": "inventory: `merge_counts(a, b)` returns a NEW dict with the counts of both inventories added up "
                  "key by key; it must not modify its arguments.",
        "files": {"inventory.py": "def merge_counts(a, b):\n    for k, v in b.items():\n        a[k] = v\n    return a\n",
                  "test_inventory.py": "import unittest\nfrom inventory import merge_counts\n\n\n"
                                       "class T(unittest.TestCase):\n    def test_sum(self):\n"
                                       "        self.assertEqual(merge_counts({'x': 1}, {'x': 2}), {'x': 3})\n"},
        "hidden": "import unittest\nfrom inventory import merge_counts\n\n\nclass H(unittest.TestCase):\n"
                  "    def test_all(self):\n        a, b = {'x': 1, 'y': 2}, {'y': 3, 'z': 4}\n"
                  "        self.assertEqual(merge_counts(a, b), {'x': 1, 'y': 5, 'z': 4})\n"
                  "        self.assertEqual(a, {'x': 1, 'y': 2})\n        self.assertEqual(b, {'y': 3, 'z': 4})\n"
                  "        self.assertEqual(merge_counts({}, {}), {})\n",
    },
]

BUGFIX_PROMPT = """You are working in a small Python project (the current directory).

{readme}

The test suite fails (`python -m unittest`). Find and fix the bug in the source code, without editing the tests.
Use the tools to list, read and edit files and to run commands. When the code is correct, call submit with a one-line
summary of the fix."""


@task("bugfix", tags=["agent", "code", "sandbox"], description="6 small Python repos to fix, hidden tests",
      needs="Docker or macOS")
def bugfix() -> Task:
    def load():
        for b in BUGS:
            yield Sample(id=b["id"], input=b["readme"], target=None,
                         metadata={"hidden_files": {"test_hidden.py": b["hidden"]}, "files": b["files"]})

    def passed(sample, outcome):
        chk = outcome.extra.get("check") or {}
        return Score(1.0 if chk.get("passed") else 0.0, answer="pass" if chk.get("passed") else "fail",
                     explanation=None if chk.get("passed") else chk.get("output"),
                     extra={"tool_calls": float(outcome.extra.get("tool_calls", 0)),
                            "tool_errors": float(outcome.extra.get("tool_errors", 0))})

    return Task(name="bugfix", dataset=load, kind="agent",
                prompt=lambda s: BUGFIX_PROMPT.format(readme=s.input),
                workspace=lambda s: dict(s.metadata["files"]),
                sandbox={"image": "python:3.12-slim", "check": "python -m unittest -q test_hidden"},
                scorer=Function(passed), generate={"max_tokens": 4096, "temperature": 0.0}, max_turns=20,
                oracle=NO_ORACLE,
                description="Each item is a tiny Python project with one bug. The agent works in a sandbox (no "
                            "network) with bash, read_file and write_file; hidden tests decide.",
                source="written for duelbench", license="MIT", tags=["agent", "code"], chance=0.0,
                notes=["External coding agents (cmd: contestants with the agent capability) get a copy of the "
                       "workspace and the same hidden tests."])
