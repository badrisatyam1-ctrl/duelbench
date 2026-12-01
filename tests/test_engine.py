import asyncio
import json

from conftest import FakeModel

from duelbench.engine import Runner, RunOptions
from duelbench.models import create_model
from duelbench.report import build
from duelbench.scorers import Includes
from duelbench.tasks.base import Task
from duelbench.types import Sample

QUESTIONS = {f"q{i}": f"answer{i}" for i in range(60)}


def toy_task():
    return Task(name="toy", dataset=[Sample(id=k, input=k, target=v) for k, v in QUESTIONS.items()], scorer=Includes())


def run(models, tmp_path, **kw):
    opts = RunOptions(out_dir=tmp_path / "runs", quiet=True, progress=False, cache_path=tmp_path / "cache.sqlite", **kw)
    runner = Runner([toy_task()], models, opts)
    return asyncio.run(runner.run()), runner


def test_strong_beats_weak(tmp_path):
    strong = FakeModel("strong", answers=QUESTIONS, skill=0.95, label="strong")
    weak = FakeModel("weak", answers=QUESTIONS, skill=0.4, label="weak")
    d, _ = run([strong, weak], tmp_path)
    res = build(d)
    t = res["tasks"][0]
    assert t["models"]["strong"]["score"]["mean"] > t["models"]["weak"]["score"]["mean"]
    c = t["comparisons"][0]
    assert c["verdict"]["winner"] == "strong" and c["test"] == "McNemar exact"
    assert (d / "report.md").read_text().count("strong beats weak") == 1
    assert "application/json" in (d / "report.html").read_text()


def test_cache_makes_reruns_free(tmp_path):
    m = FakeModel("m", answers=QUESTIONS, label="m")
    run([m], tmp_path)
    first = m.calls
    m2 = FakeModel("m", answers=QUESTIONS, label="m")
    d, runner = run([m2], tmp_path)
    assert first == 60 and m2.calls == 0 and runner.cache.hits == 60


def test_retries_then_success(tmp_path):
    m = FakeModel("flaky", answers=QUESTIONS, fail_first=2, label="flaky")
    d, _ = run([m], tmp_path, max_retries=3)
    recs = [json.loads(line) for line in (d / "records.jsonl").read_text().splitlines()]
    assert all(r["error"] is None for r in recs)


def test_fatal_error_stops_the_model_and_counts_as_failures(tmp_path):
    bad = FakeModel("bad", fatal=True, label="bad")
    good = FakeModel("good", answers=QUESTIONS, label="good")
    d, runner = run([bad, good], tmp_path)
    assert "bad" in runner.dead
    res = build(d)
    assert res["tasks"][0]["models"]["bad"]["score"]["mean"] == 0.0
    assert res["tasks"][0]["models"]["good"]["score"]["mean"] == 1.0


def test_oracle_and_random_baselines(tmp_path):
    d, _ = run([create_model("oracle"), create_model("random")], tmp_path)
    t = build(d)["tasks"][0]
    assert t["models"]["oracle"]["score"]["mean"] == 1.0
    assert t["models"]["random"]["score"]["mean"] == 0.0


def test_epochs_give_noise_and_pass_at_k(tmp_path):
    m = FakeModel("m", answers=QUESTIONS, skill=0.5, label="m")
    opts = RunOptions(out_dir=tmp_path / "runs", quiet=True, progress=False, cache=False, epochs=3)

    class Stochastic(FakeModel):  # different answer at each attempt
        async def generate(self, req):
            self.n = getattr(self, "n", 0) + 1
            req.messages[-1].content += f" #{self.n}"
            return await super().generate(req)

    s = Stochastic("s", answers=QUESTIONS, skill=0.5, label="s")
    s.answers = {f"{k} #{i}": v for i in range(1, 400) for k, v in QUESTIONS.items()}
    runner = Runner([toy_task()], [s], opts)
    d = asyncio.run(runner.run())
    t = build(d)["tasks"][0]["models"]["s"]
    assert t["epochs"] == 3 and "pass@3" in t["pass_at_k"] and t["noise"]["epochs"] == 3
    del m


def test_verdict_names_the_winner_first_even_when_it_is_contestant_b(tmp_path):
    weak = FakeModel("weak", answers=QUESTIONS, skill=0.4, label="weak")
    strong = FakeModel("strong", answers=QUESTIONS, skill=0.95, label="strong")
    d, _ = run([weak, strong], tmp_path)  # the winner is the second contestant
    build(d)
    text = (d / "report.md").read_text()
    line = next(x for x in text.splitlines() if "strong beats weak" in x)
    assert "strong beats weak" in line and "weak beats strong" not in text
    # the winner's score comes first, and the gap is positive from its point of view
    assert line.index("strong beats weak") < line.index("% vs ")
    score_strong, score_weak = (float(x) for x in line.split(": ")[1].split(" (")[0].replace("%", "").split(" vs "))
    assert score_strong > score_weak
    assert "(+" in line and "(-" not in line


def test_contestant_that_failed_on_every_item_gives_no_verdict(tmp_path):
    broken = FakeModel("broken", label="broken")

    async def boom(req):
        from duelbench.models.base import ModelError
        raise ModelError("AttributeError: no attribute norm", retryable=False)

    broken.generate = boom
    good = FakeModel("good", answers=QUESTIONS, label="good")
    d, _ = run([broken, good], tmp_path, max_retries=0)
    res = build(d)
    c = res["tasks"][0]["comparisons"][0]
    assert c["verdict"]["winner"] is None and c["verdict"]["unreliable"] == ["broken"]
    text = (d / "report.md").read_text()
    assert "No verdict" in text and "good beats broken" not in text and "broken beats good" not in text
    assert res["summary"]["significant_wins"] == {"broken": 0, "good": 0}


def test_a_contestant_that_only_fails_some_items_still_loses_normally(tmp_path):
    flaky = FakeModel("flaky", answers=QUESTIONS, skill=0.2, label="flaky")
    good = FakeModel("good", answers=QUESTIONS, label="good")
    d, _ = run([flaky, good], tmp_path)
    c = build(d)["tasks"][0]["comparisons"][0]
    assert c["verdict"]["winner"] == "good" and "unreliable" not in c["verdict"]
