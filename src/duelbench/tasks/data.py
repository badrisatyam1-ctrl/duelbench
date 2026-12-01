"""Loading data: local files (JSONL, JSON, CSV), URLs, and the Hugging Face Hub."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..util import data_dir, download, hf_token


def read_rows(path: str | Path) -> list[dict]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{n}: invalid JSON ({e})") from e
        return rows
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("data", "samples", "rows", "items"):
                if isinstance(data.get(key), list):
                    return data[key]
            raise ValueError(f"{path}: expected a list of objects (or {{'data': [...]}})")
        return data
    if suffix in (".csv", ".tsv"):
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ","))
    raise ValueError(f"{path}: unsupported data file (use .jsonl, .json, .csv or .tsv)")


def fetch(url: str, name: str | None = None, sha256: str | None = None) -> Path:
    """Download a file once into the duelbench cache."""
    fname = name or url.rstrip("/").split("/")[-1].split("?")[0]
    return download(url, data_dir("downloads") / fname, sha256=sha256)


class GatedDatasetError(RuntimeError):
    pass


def hf_dataset(repo: str, config: str | None = None, split: str = "test", *, revision: str | None = None,
               streaming: bool = False, image_columns: Iterable[str] = ()) -> Any:
    """A Hugging Face dataset (needs `pip install 'duelbench[hf]'`). Image columns are kept as
    raw bytes (no decoding), which is faster and keeps the original JPEG/PNG."""
    try:
        import datasets
    except ImportError as e:
        raise RuntimeError("this benchmark is on the Hugging Face Hub: pip install 'duelbench[hf]'") from e
    _quiet_hf()
    try:
        ds = datasets.load_dataset(repo, config, split=split, revision=revision, streaming=streaming,
                                   token=hf_token())
    except Exception as e:  # noqa: BLE001 - give an actionable message for the common cases
        msg = str(e)
        if "gated" in msg.lower() or "401" in msg or "403" in msg or "authenticat" in msg.lower():
            raise GatedDatasetError(
                f"'{repo}' is a gated dataset: accept its terms on https://huggingface.co/datasets/{repo} "
                "then log in (`hf auth login`, or set HF_TOKEN).") from e
        raise
    for col in image_columns:
        try:
            ds = ds.cast_column(col, datasets.Image(decode=False))
        except Exception:  # noqa: BLE001 - column absent in this config
            pass
    return ds


def hf_rows(repo: str, config: str | None = None, split: str = "test", **kw: Any) -> list[dict]:
    return list(hf_dataset(repo, config, split, **kw))


def _quiet_hf() -> None:
    """No progress bars or token warnings from the Hugging Face libraries in our output."""
    import logging

    try:
        import datasets

        datasets.disable_progress_bars()
        datasets.utils.logging.set_verbosity_error()
    except Exception:  # noqa: BLE001
        pass
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:  # noqa: BLE001
        pass
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
