import importlib.util
import json
import shutil
from pathlib import Path

from duelbench.cli import main as duel

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "results_index.py"
REPO = SCRIPT.parent.parent


def load_script():
    spec = importlib.util.spec_from_file_location("results_index", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_result(root: Path, run_dir: Path, rid: str, status: str):
    d = root / rid
    shutil.copytree(run_dir, d / "run")
    card = (REPO / "results" / "_template" / "RESULT.md").read_text(encoding="utf-8")
    card = card.replace("id: 2026-12-01-cnn-vs-clip-imagenetv2", f"id: {rid}")
    card = card.replace("status: submitted", f"status: {status}")
    card = card.replace("  - label: resnet50", "  - label: oracle").replace("  - label: clip", "  - label: random")
    (d / "RESULT.md").write_text(card, encoding="utf-8")


def test_results_index_builds_the_tables(tmp_cwd):
    assert duel(["run", "-t", str(REPO / "examples/tasks/capitals"), "-m", "oracle", "-m", "random",
                 "-q", "--out", "runs"]) == 0
    run_dir = next(Path("runs").iterdir())
    root = Path("results")
    root.mkdir()
    shutil.copy(REPO / "results" / "README.md", root / "README.md")
    shutil.copytree(REPO / "results" / "_template", root / "_template")
    make_result(root, run_dir, "2026-12-01-a", "validated")
    make_result(root, run_dir, "2026-12-02-b", "submitted")

    mod = load_script()
    assert mod.main(["--root", str(root), "--check"]) == 1          # out of date before
    assert mod.main(["--root", str(root)]) == 0
    assert mod.main(["--root", str(root), "--check"]) == 0
    text = (root / "README.md").read_text(encoding="utf-8")
    results = text.split("<!-- results:start")[1].split("<!-- results:end")[0]
    assert "[A CNN against zero-shot CLIP" in results and "oracle (image classifier)" in results
    assert results.index("2026-12-02-b") < results.index("2026-12-01-a")   # newest first
    assert "oracle > random" in results and "submitted" in results
    rankings = text.split("<!-- rankings:start")[1].split("<!-- rankings:end")[0]
    assert "### capitals (accuracy)" in rankings
    assert "2026-12-01-a" in rankings and "2026-12-02-b" not in rankings  # only validated results are ranked
    assert rankings.index("| 1 | oracle") < rankings.index("| 2 | random")
    assert json.loads((root / "2026-12-01-a" / "run" / "results.json").read_text())["tasks"]


def test_verdict_gap_is_stated_from_the_winners_side():
    mod = load_script()
    task = {"metric": "accuracy", "comparisons": [
        {"a": "think-off", "b": "think-on", "diff": -0.123, "lo": -0.171, "hi": -0.074,
         "verdict": {"winner": "think-on"}},
        {"a": "nomic", "b": "minilm", "diff": 0.022, "lo": 0.01, "hi": 0.033, "verdict": {"winner": "nomic"}},
    ]}
    lines = mod.verdict_lines(task)
    assert lines[0].startswith("think-on > think-off (+12.3") and lines[1].startswith("nomic > minilm (+")


def test_results_index_is_up_to_date():
    assert load_script().main(["--check"]) == 0
