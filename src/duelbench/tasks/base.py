"""The Task: a dataset, a way to ask the model, and a way to score the answer."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from ..types import Image, Message, Sample, Tool, make_image
from ..util import LETTERS, format_choices, render, template_vars

KINDS = ("generate", "choice", "classify", "embed", "predict", "agent", "versus")

NO_ORACLE = object()  # Task.oracle value for tasks without a replayable gold output


@dataclass
class Task:
    """Everything needed to evaluate a model on one benchmark.

    kind decides how the model is asked:
      generate  chat/completion; the scorer reads the text
      choice    multiple choice; options are shown with letters A, B, C...
      classify  pick labels; native classifiers (timm, CLIP) and chat models both work
      embed     sentence pairs; similarity scored by a corpus metric (Spearman...)
      predict   anything else: the raw input goes to a py:/cmd: model
      agent     multi-turn tool use, optionally in a sandboxed workspace
      versus    two contestants play each other (games)
    """

    name: str
    dataset: Callable[[], Iterable[Sample]] | Iterable[Sample]
    kind: str = "generate"
    prompt: str | Callable[[Sample], Any] | None = None
    system: str | None = None
    scorer: Any = None
    pairwise: Any = None  # comparative scorer (LLM judge comparing two answers)
    metric: Any = None  # corpus-level metric: fn(predictions, targets) -> float
    metric_name: str = "accuracy"
    generate: dict[str, Any] = field(default_factory=dict)
    choice_instruction: str = "Answer with the letter of the correct option."
    tools: list[Tool] | None = None
    max_turns: int = 20
    epochs: int = 1
    labels: list[str] | None = None
    label_ids: list[str] | None = None
    stratify: str | None = None  # "target" or a metadata key: balanced subsets with --limit
    solver: Callable | None = None
    oracle: Callable[[Sample], Any] | None = None
    requires: set[str] = field(default_factory=set)
    description: str = ""
    source: str = ""
    license: str = ""
    citation: str = ""
    tags: list[str] = field(default_factory=list)
    version: str = "1"
    chance: float | None = None
    setup: Callable | None = None
    sandbox: dict[str, Any] | None = None
    game: Any = None
    workspace: Callable[[Sample], dict[str, str | bytes]] | None = None
    params: dict[str, Any] = field(default_factory=dict)
    higher_is_better: bool = True
    notes: list[str] = field(default_factory=list)
    redact: bool = False  # the dataset asks not to publish its items: reports show ids only

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"task '{self.name}': unknown kind '{self.kind}' (expected one of {KINDS})")
        self._samples: list[Sample] | None = None

    def load(self) -> list[Sample]:
        if self._samples is None:
            data = self.dataset() if callable(self.dataset) else self.dataset
            samples = list(data)
            seen: set[str] = set()
            for i, s in enumerate(samples):
                if not isinstance(s, Sample):
                    raise TypeError(f"task '{self.name}': dataset item {i} is {type(s).__name__}, not Sample")
                s.id = str(s.id)
                if s.id in seen:
                    raise ValueError(f"task '{self.name}': duplicate sample id '{s.id}'")
                seen.add(s.id)
            self._samples = samples
        return self._samples

    def info(self) -> dict:
        return {"name": self.name, "kind": self.kind, "description": self.description, "source": self.source,
                "license": self.license, "citation": self.citation, "version": self.version, "tags": self.tags,
                "epochs": self.epochs, "generate": self.generate, "params": self.params,
                "metric": self.metric_name, "chance": self.chance, "requires": sorted(self.requires),
                "notes": self.notes, "higher_is_better": self.higher_is_better, "redact": self.redact}


# --------------------------------------------------------------------- prompts


def sample_context(sample: Sample) -> dict:
    ctx: dict[str, Any] = {}
    if isinstance(sample.input, dict):
        ctx.update(sample.input)
    ctx.update(sample.metadata)
    ctx["input"] = sample.input if not isinstance(sample.input, Image) else ""
    ctx["id"] = sample.id
    ctx["target"] = sample.target
    if sample.choices:
        ctx["choices"] = format_choices(sample.choices)
        ctx["choices_list"] = sample.choices
        ctx["letters"] = ", ".join(LETTERS[: len(sample.choices)])
    return ctx


def sample_images(sample: Sample) -> list[Image]:
    imgs: list = []
    if isinstance(sample.input, Image):
        imgs.append(sample.input)
    elif isinstance(sample.input, dict):
        if isinstance(sample.input.get("image"), (Image, bytes, str)) and sample.input.get("image"):
            imgs.append(sample.input["image"])
        imgs += list(sample.input.get("images") or [])
    imgs += list(sample.metadata.get("images") or [])
    return [make_image(i) for i in imgs]


def build_messages(task: Task, sample: Sample) -> list[Message]:
    """Turn a sample into chat messages using the task's prompt."""
    if callable(task.prompt):
        out = task.prompt(sample)
    elif isinstance(task.prompt, str):
        out = render(task.prompt, sample_context(sample))
    elif isinstance(sample.input, list) and sample.input and all(isinstance(m, Message) for m in sample.input):
        out = list(sample.input)
    elif isinstance(sample.input, dict):
        out = str(sample.input.get("text") or sample.input.get("question") or sample.input.get("prompt") or "")
    elif isinstance(sample.input, Image):
        out = ""
    else:
        out = "" if sample.input is None else str(sample.input)

    if task.kind == "choice" and isinstance(out, str) and sample.choices and not callable(task.prompt):
        # a prompt function formats its own options; a template or no prompt gets them appended
        if task.prompt is None or "choices" not in template_vars(task.prompt):
            out = f"{out}\n\n{format_choices(sample.choices)}"
        if task.choice_instruction and task.choice_instruction not in out:
            out = f"{out}\n\n{task.choice_instruction}"

    if isinstance(out, str):
        imgs = sample_images(sample)
        messages = [Message("user", [*imgs, out] if imgs else out)]
    elif isinstance(out, Message):
        messages = [out]
    else:
        messages = list(out)
    if task.system and not any(m.role == "system" for m in messages):
        messages.insert(0, Message("system", task.system))
    return messages


def target_list(target: Any) -> list:
    if target is None:
        return []
    if isinstance(target, (list, tuple, set)):
        return list(target)
    return [target]


def target_letter(sample: Sample) -> str | None:
    t = sample.target
    if isinstance(t, int) and sample.choices and 0 <= t < len(sample.choices):
        return LETTERS[t]
    if isinstance(t, str) and len(t.strip()) == 1 and t.strip().upper() in LETTERS:
        return t.strip().upper()
    if isinstance(t, str) and sample.choices and t in sample.choices:
        return LETTERS[sample.choices.index(t)]
    return None


def target_index(task: Task, sample: Sample) -> int | None:
    """Index of the gold label in the task's label list (classify tasks)."""
    labels = task.labels or sample.choices or []
    t = sample.target
    if isinstance(t, int):
        return t if 0 <= t < len(labels) else None
    if isinstance(t, str):
        if task.label_ids and t in task.label_ids:
            return task.label_ids.index(t)
        low = [lab.lower() for lab in labels]
        if t.lower() in low:
            return low.index(t.lower())
    return None
