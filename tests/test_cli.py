import json

from duelbench.cli import main


def test_doctor_lists_provider_preset_keys(monkeypatch, capsys):
    import duelbench.cli as cli

    monkeypatch.setenv("FIREWORKS_API_KEY", "set")
    async def no_docker():
        return False

    monkeypatch.setattr("duelbench.sandbox.docker_available", no_docker)
    monkeypatch.setattr("duelbench.sandbox.seatbelt_available", lambda: False)
    monkeypatch.setattr("duelbench.models.ollama.default_host", lambda: "http://127.0.0.1:1")
    cli.cmd_doctor(None)
    output = capsys.readouterr().out
    assert "✓ FIREWORKS_API_KEY" in output


def test_new_check_run_report(tmp_cwd, capsys):
    assert main(["new", "caps", "--kind", "generate"]) == 0
    assert main(["check", "tasks/caps"]) == 0
    assert main(["run", "-t", "tasks/caps", "-m", "oracle", "-m", "random", "-q", "--out", "runs"]) == 0
    run_dir = next((tmp_cwd / "runs").iterdir())
    res = json.loads((run_dir / "results.json").read_text())
    assert res["tasks"][0]["models"]["oracle"]["score"]["mean"] == 1.0
    assert main(["report", str(run_dir)]) == 0


def test_import_external_results(tmp_cwd):
    rows = ["task,model,sample_id,score"] + [f"t,a,{i},{int(i % 10 != 0)}" for i in range(100)] + \
           [f"t,b,{i},{int(i % 2 == 0)}" for i in range(100)]
    (tmp_cwd / "res.csv").write_text("\n".join(rows))
    assert main(["import", "res.csv", "--out", "runs"]) == 0
    run_dir = next((tmp_cwd / "runs").iterdir())
    res = json.loads((run_dir / "results.json").read_text())
    c = res["tasks"][0]["comparisons"][0]
    assert c["verdict"]["winner"] == "a" and c["n"] == 100


def test_unknown_task_message(tmp_cwd, capsys):
    assert main(["show", "no_such_task_xyz"]) == 2
    assert "unknown task" in capsys.readouterr().err


def test_versus_game_run(tmp_cwd):
    assert main(["run", "-t", "tictactoe", "-T", "openings=4", "-m", "oracle", "-m", "random", "-q",
                 "--out", "runs"]) == 0
    run_dir = next((tmp_cwd / "runs").iterdir())
    res = json.loads((run_dir / "results.json").read_text())
    pair = res["tasks"][0]["versus"]["pairs"][0]
    assert pair["games"] == 8 and pair["wins_b"] == 0


def test_check_names_the_items_the_oracle_fails(tmp_path):
    from duelbench.cli import _oracle_misses

    recs = [
        {"model": "oracle", "sample_id": "a", "score": 1.0},
        {"model": "oracle", "sample_id": "b", "score": 0.0, "explanation": "AssertionError\n  at line 3"},
        {"model": "oracle", "sample_id": "c", "score": 0.0, "error": None, "answer": "42"},
        {"model": "oracle", "sample_id": "d", "score": None, "scorer_error": "sandbox down"},
        {"model": "random", "sample_id": "b", "score": 0.0},
    ]
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert _oracle_misses(path) == [("b", "AssertionError at line 3"), ("c", "answer read: '42'")]
    assert _oracle_misses(tmp_path / "missing.jsonl") == []
