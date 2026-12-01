import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "same_results.py"
spec = importlib.util.spec_from_file_location("same_results", SCRIPT)
same_results = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(same_results)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def test_float_noise_is_reproduced(tmp_path, capsys):
    write_json(tmp_path / "a.json", {"tasks": [{"corr": 0.4551967226552355}]})
    write_json(tmp_path / "b.json", {"tasks": [{"corr": 0.4551967226552357}]})
    assert same_results.main([str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 0
    assert capsys.readouterr().out.strip() == "numbers reproduced"


def test_real_difference_names_path(tmp_path, capsys):
    write_json(tmp_path / "a.json", {"tasks": [{"corr": 0.45}]})
    write_json(tmp_path / "b.json", {"tasks": [{"corr": 0.55}]})
    assert same_results.main([str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 1
    assert "$.tasks[0].corr" in capsys.readouterr().out
