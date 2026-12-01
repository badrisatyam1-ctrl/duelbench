"""Duel files: a whole comparison in one YAML file, easy to share and re-run.

    name: small-models-math
    models:
      - ollama:qwen3:1.7b?think=false
      - label: gemma
        spec: ollama:gemma3:1b
        params: {temperature: 0}
    tasks:
      - gsm8k
      - name: multipl_e:rust
      - name: tasks/my_task          # a local task directory
        params: {split: dev}
    limit: 200
    epochs: 1
    seed: 0
    judge: anthropic:claude-sonnet-5-5
    sandbox: auto
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

RUN_KEYS = {"limit", "epochs", "seed", "judge", "sandbox", "out", "name", "cache", "max_retries", "limit_mode"}


def load_duel_file(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(cfg) - RUN_KEYS - {"models", "tasks", "description"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    models = []
    for m in cfg.get("models") or []:
        if isinstance(m, str):
            models.append({"spec": m})
        elif isinstance(m, dict) and "spec" in m:
            models.append(m)
        else:
            raise ValueError(f"{path}: each model is a spec string or {{spec: ..., label: ..., params: ...}}")
    tasks = []
    for t in cfg.get("tasks") or []:
        if isinstance(t, str):
            tasks.append({"name": t, "params": {}})
        elif isinstance(t, dict) and "name" in t:
            name = t["name"]
            if not Path(name).is_absolute() and (path.parent / name).exists():
                name = str(path.parent / name)
            tasks.append({"name": name, "params": t.get("params") or {}})
        else:
            raise ValueError(f"{path}: each task is a name or {{name: ..., params: ...}}")
    return {"models": models, "tasks": tasks, **{k: cfg[k] for k in RUN_KEYS if k in cfg},
            "description": cfg.get("description")}
