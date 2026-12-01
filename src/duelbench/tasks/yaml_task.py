"""Tasks written as a task.yaml next to a data file: no Python needed.

    name: capitals
    description: Capital cities
    kind: generate            # generate | choice | classify | predict
    dataset:
      path: data.jsonl        # or url: https://... , or hf: {repo: org/name, config: ..., split: test}
      fields: {input: question, target: answer}   # only if the columns are named differently
    prompt: "What is the capital of {{ country }}? Answer with the city only."
    scorer: includes          # exact | includes | regex | choice | number | math | f1 | code | judge | file.py:fn
    generate: {max_tokens: 32, temperature: 0}

Default column names: id, input/question/prompt/problem, target/answer/label,
choices/options, group, image (path relative to the yaml file).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ..scorers import Choice, Exact, PairwiseJudge, TopK, get_scorer
from ..types import Image, Sample, make_image
from .base import Task
from .data import fetch, hf_rows, read_rows

KNOWN_KEYS = {"name", "description", "kind", "dataset", "prompt", "system", "scorer", "generate", "epochs", "labels",
              "label_ids", "tags", "stratify", "choice_instruction", "chance", "version", "source", "license",
              "citation", "pairwise", "max_turns", "notes", "metric", "language", "timeout"}

DEFAULTS = {
    "id": ("id", "sample_id", "uid", "task_id", "qid"),
    "input": ("input", "question", "prompt", "problem", "text", "query"),
    "target": ("target", "answer", "label", "output", "expected", "solution"),
    "choices": ("choices", "options"),
    "group": ("group", "cluster"),
    "image": ("image", "image_path", "img"),
}


def peek_yaml(path: Path) -> dict:
    try:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}
    return {k: cfg.get(k) for k in ("name", "description", "tags") if cfg.get(k) is not None}


def _pick(row: dict, key: str, fields: dict) -> tuple[str | None, Any]:
    col = fields.get(key)
    if col:
        if col not in row:
            raise KeyError(f"column '{col}' (mapped to {key}) not found; columns: {sorted(row)}")
        return col, row[col]
    for c in DEFAULTS[key]:
        if c in row:
            return c, row[c]
    return None, None


def row_to_sample(row: dict, i: int, fields: dict, base: Path) -> Sample:
    _, sid = _pick(row, "id", fields)
    _, inp = _pick(row, "input", fields)
    _, target = _pick(row, "target", fields)
    _, choices = _pick(row, "choices", fields)
    _, group = _pick(row, "group", fields)
    img_col, img = _pick(row, "image", fields)
    meta = {k: v for k, v in row.items() if k != img_col}
    if isinstance(choices, str):
        choices = [c.strip() for c in choices.split("|")] if "|" in choices else None
    if img:
        if isinstance(img, str) and not img.startswith(("http://", "https://", "data:")):
            img = Image(path=str((base / img).resolve()))
        meta["images"] = [make_image(img)]
    if isinstance(target, str) and target.isdigit() and choices and fields.get("target_is_index"):
        target = int(target)
    return Sample(id=str(sid if sid not in (None, "") else i), input=inp, target=target,
                  choices=list(choices) if choices else None, metadata=meta,
                  group=None if group in (None, "") else str(group))


def load_yaml_task(path: str | Path, **params: Any) -> Task:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(cfg) - KNOWN_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)} (known: {sorted(KNOWN_KEYS)})")
    for k, v in params.items():  # -T key=value overrides
        if k == "variant":
            continue
        if k in ("max_tokens", "temperature"):
            cfg.setdefault("generate", {})[k] = v
        else:
            cfg[k] = v
    base = path.parent
    ds = cfg.get("dataset")
    if ds is None:
        for cand in ("data.jsonl", "data.json", "data.csv"):
            if (base / cand).exists():
                ds = {"path": cand}
                break
    if ds is None:
        raise ValueError(f"{path}: no dataset (add `dataset: {{path: data.jsonl}}`)")
    if isinstance(ds, str):
        ds = {"path": ds}
    fields = ds.get("fields") or {}

    def loader():
        if ds.get("path"):
            rows = read_rows(base / ds["path"])
        elif ds.get("url"):
            rows = read_rows(fetch(ds["url"], ds.get("filename"), ds.get("sha256")))
        elif ds.get("hf"):
            h = ds["hf"] if isinstance(ds["hf"], dict) else {"repo": ds["hf"]}
            rows = hf_rows(h["repo"], h.get("config"), h.get("split", "test"), revision=h.get("revision"))
        else:
            raise ValueError(f"{path}: dataset needs path, url or hf")
        for i, row in enumerate(rows):
            yield row_to_sample(row, i, fields, base)

    kind = cfg.get("kind", "generate")
    scorer_spec = cfg.get("scorer")
    if kind == "code" or (isinstance(scorer_spec, str) and scorer_spec == "code"):
        kind = "generate"
        scorer_spec = {"name": "code", "language": cfg.get("language", "python"),
                       **({"timeout": cfg["timeout"]} if cfg.get("timeout") else {})}
    scorer = get_scorer(scorer_spec, base_dir=str(base))
    if scorer is None:
        scorer = {"choice": Choice(), "classify": TopK()}.get(kind, Exact())
    gen = dict(cfg.get("generate") or {})
    task = Task(
        name=str(cfg.get("name") or base.name), dataset=loader, kind=kind, prompt=cfg.get("prompt"),
        system=cfg.get("system"), scorer=scorer, generate=gen, epochs=int(cfg.get("epochs", 1)),
        labels=cfg.get("labels"), label_ids=cfg.get("label_ids"), tags=list(cfg.get("tags") or []),
        stratify=cfg.get("stratify"), description=cfg.get("description", ""), source=cfg.get("source", ""),
        license=cfg.get("license", ""), citation=cfg.get("citation", ""), version=str(cfg.get("version", 1)),
        chance=cfg.get("chance"), max_turns=int(cfg.get("max_turns", 20)), notes=list(cfg.get("notes") or []),
        pairwise=PairwiseJudge() if cfg.get("pairwise") else None,
    )
    metric = str(cfg.get("metric") or "").lower()
    if metric.startswith("spearman"):
        from ..scorers import spearman_metric

        task.metric, task.metric_name, task.scorer = spearman_metric(), "spearman x100", None
    elif metric == "wer":
        from ..scorers import WER

        task.scorer, task.metric_name, task.higher_is_better = WER(), "wer", False
    if cfg.get("choice_instruction") is not None:
        task.choice_instruction = cfg["choice_instruction"]
    if kind == "choice" and task.chance is None:
        task.chance = None  # varies per item; computed from the data by `duel check`
    if scorer_spec and isinstance(scorer_spec, dict) and scorer_spec.get("name") == "code":
        lang = scorer.language

        async def setup(runner, lang=lang):
            sb = await runner.get_sandbox()
            await sb.prepare([lang])

        task.setup = setup
    return task
