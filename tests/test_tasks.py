import json

from duelbench.catalog import code as code_catalog
from duelbench.engine import representativeness, select_samples
from duelbench.registry import get_task
from duelbench.tasks.base import Task, build_messages
from duelbench.types import Image, Sample
from duelbench.util import render


def test_render_dotted_and_missing():
    assert render("{{ a.b }} and {{ c }}", {"a": {"b": 1}, "c": "x"}) == "1 and x"
    try:
        render("{{ nope }}", {})
    except KeyError as e:
        assert "nope" in str(e)


def test_choice_prompt_appends_options_once():
    t = Task(name="t", dataset=[], kind="choice", prompt="Q: {{ input }}")
    s = Sample(id="1", input="2+2?", choices=["3", "4"], target="B")
    text = build_messages(t, s)[0].text()
    assert "A. 3" in text and "B. 4" in text and text.count("B. 4") == 1


def test_images_go_before_text():
    t = Task(name="t", dataset=[], prompt="What is this?")
    s = Sample(id="1", input=Image(data=b"\x89PNG\r\n\x1a\nxxxx"))
    m = build_messages(t, s)[0]
    assert isinstance(m.content, list) and isinstance(m.content[0], Image) and m.content[-1] == "What is this?"


def test_yaml_task(tmp_path):
    d = tmp_path / "caps"
    d.mkdir()
    (d / "task.yaml").write_text("name: caps\nprompt: 'Capital of {{ country }}?'\nscorer: includes\n")
    rows = [{"id": "fr", "country": "France", "answer": "Paris"}, {"id": "it", "country": "Italy", "answer": "Rome"}]
    (d / "data.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    task = get_task(str(d))
    samples = task.load()
    assert [s.id for s in samples] == ["fr", "it"]
    assert build_messages(task, samples[0])[0].text() == "Capital of France?"


def test_select_samples_is_seeded_and_stratified():
    t = Task(name="t", dataset=[], kind="classify", labels=[str(i) for i in range(10)], stratify="target")
    samples = [Sample(id=f"{c}-{k}", target=str(c)) for c in range(10) for k in range(20)]  # sorted by class
    a = select_samples(t, samples, 50, seed=1)
    b = select_samples(t, samples, 50, seed=1)
    assert [s.id for s in a] == [s.id for s in b]
    assert len({s.target for s in a}) == 10  # every class represented


def test_representativeness_warns_on_first_n_of_sorted_data():
    t = Task(name="t", dataset=[], kind="classify", labels=[str(i) for i in range(100)])
    samples = [Sample(id=f"{c}-{k}", target=str(c)) for c in range(100) for k in range(50)]
    first = select_samples(t, samples, 500, seed=0, mode="first")  # 10 classes only
    assert representativeness(t, first, len(samples)) is not None


def test_humaneval_plus_leaves_out_the_problem_that_cannot_be_graded(monkeypatch):
    rows = [{"task_id": f"HumanEval/{i}", "prompt": "def f(x):\n", "entry_point": "f", "test": "def check(c): ...",
             "canonical_solution": "    return x\n"} for i in (31, 32, 33)]
    monkeypatch.setattr(code_catalog, "hf_dataset", lambda *a, **k: rows)
    task = code_catalog.humaneval_plus()
    assert [s.id for s in task.load()] == ["HumanEval/31", "HumanEval/33"]
    assert any("HumanEval/32" in n for n in task.notes)


def test_imagenette_classes_are_the_ten_documented_ones():
    from duelbench.catalog import vision

    names = {c["wnid"]: c["name"] for c in vision.imagenet_classes()}
    assert len(set(vision.IMAGENETTE)) == 10
    assert [names[w] for w in vision.IMAGENETTE][-1] == "parachute"
    task = vision.imagenette()
    assert len(task.labels) == 10
    assert any("training" in n and "imagenet_v2" in n for n in task.notes)
