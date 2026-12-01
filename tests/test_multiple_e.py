"""MultiPL-E assembly: offline checks on synthetic prompts, and (with -m "docker and network")
hand-written answers compiled and run against the real HumanEval_0 tests of each language."""

import asyncio
from types import SimpleNamespace

import pytest
from multiple_e_answers import BAD, GOOD

from duelbench.scorers import splice_completion
from duelbench.types import Outcome

GO_PROMPT = 'package x_test\n\nimport (\n    "testing"\n    "fmt"\n)\n\n// doc\nfunc add(a int, b int) int {\n'
GO_ANSWER = ('package main\n\nimport (\n    "fmt"\n    "math"\n    "os"\n)\n\nfunc add(a int, b int) int {\n'
             '    return int(math.Round(float64(a + b)))\n}\n\nfunc main() {\n    fmt.Println(os.Args)\n}\n')


def test_go_imports_are_merged_only_when_used():
    prog = splice_completion(GO_PROMPT, GO_ANSWER, ["\nfunc", "struct", "\n// "], language="go")
    assert '"math"' in prog  # used by the kept function
    assert '"os"' not in prog  # only used by the answer's main, which is cut (Go rejects unused imports)
    assert "func main" not in prog and prog.rstrip().endswith("}")


def test_rust_use_lines_are_hoisted():
    prompt = "/// doc\nfn f(v: Vec<i32>) -> usize {\n"
    answer = "use std::collections::HashSet;\n\nfn f(v: Vec<i32>) -> usize {\n    v.iter().collect::<HashSet<_>>().len()\n}\n"
    prog = splice_completion(prompt, answer, ["\n}"], language="rust")
    assert prog.startswith("use std::collections::HashSet;\n") and prog.count("fn f") == 1


def test_blank_lines_do_not_cut_a_ruby_function():
    prompt = "# doc\ndef f(x)\n"
    answer = "def f(x)\n  y = x + 1\n\n  y * 2\nend\n"
    prog = splice_completion(prompt, answer, ["\nclass", "\ndef", "\n#", "\n\n"], language="ruby")
    assert "y * 2" in prog and prog.rstrip().endswith("end")


@pytest.mark.network
@pytest.mark.docker
@pytest.mark.parametrize("code", sorted(GOOD))
def test_real_multiple_e_programs_pass_and_fail(code):
    pytest.importorskip("datasets", reason="needs pip install 'duelbench[hf]'")
    from duelbench.registry import get_task
    from duelbench.sandbox import get_sandbox

    task = get_task(f"multipl_e:{code}")
    sample = next(s for s in task.load() if s.id == "HumanEval_0_has_close_elements")

    async def score(answer):
        sb = await get_sandbox("docker")
        await sb.prepare([task.scorer.language])

        async def sandbox():
            return sb

        return await task.scorer(sample, Outcome(output=answer, text=answer), SimpleNamespace(sandbox=sandbox))

    good = asyncio.run(score(GOOD[code]))
    assert good.value == 1.0, good.explanation
    bad = asyncio.run(score(BAD[code]))
    assert bad.value == 0.0
