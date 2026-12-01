"""Small helpers: paths, hashing, templating, downloads, text extraction."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

from .types import Image, Message

# --------------------------------------------------------------------- paths


def home_dir() -> Path:
    """Where duelbench keeps its cache (datasets, model outputs). Override with DUELBENCH_HOME."""
    root = os.environ.get("DUELBENCH_HOME")
    if root:
        p = Path(root).expanduser()
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        p = (Path(xdg) if xdg else Path.home() / ".cache") / "duelbench"
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir(*parts: str) -> Path:
    p = home_dir().joinpath("data", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------- JSON and hashing


def to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Image):
        return obj.to_json()
    if isinstance(obj, Message):
        return obj.to_json()
    if hasattr(obj, "to_json"):
        return obj.to_json()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return {"type": "bytes", "sha256": hashlib.sha256(obj).hexdigest(), "len": len(obj)}
    if dataclasses.is_dataclass(obj):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if hasattr(obj, "tolist"):  # numpy
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return repr(obj)


def stable_hash(obj: Any) -> str:
    data = json.dumps(to_jsonable(obj), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def truncate(text: Any, n: int = 2000) -> Any:
    if isinstance(text, str) and len(text) > n:
        return text[: n // 2] + f"\n[... {len(text) - n} characters cut ...]\n" + text[-n // 2 :]
    return text


# --------------------------------------------------------------------- templating

_VAR = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_\.]*)\s*\}\}")


class TemplateError(KeyError):
    pass


def lookup(ctx: dict, dotted: str) -> Any:
    cur: Any = ctx
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, (list, tuple)) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            raise TemplateError(dotted)
    return cur


def render(template: str, ctx: dict) -> str:
    """Replace {{ name }} or {{ a.b }} with values from ctx. Nothing else: no logic, no escaping."""

    def sub(m: re.Match) -> str:
        try:
            v = lookup(ctx, m.group(1))
        except TemplateError:
            raise TemplateError(f"template variable '{m.group(1)}' not found (available: {sorted(ctx)})") from None
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)

    return _VAR.sub(sub, template)


def template_vars(template: str) -> list[str]:
    return [m.group(1) for m in _VAR.finditer(template)]


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def format_choices(choices: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))


# --------------------------------------------------------------------- text extraction

_FENCE = re.compile(r"```[ \t]*([\w+#.\-]*)[^\n]*\n(.*?)(?:```|\Z)", re.S)


def extract_code(text: str, language: str | None = None) -> str:
    """Return the most relevant fenced code block (or the text itself if there is none).

    With several blocks, prefer the longest one tagged with the language, then the
    longest block overall: models often add a short usage example after the solution.
    """
    text = strip_thinking(text or "")
    blocks = [(m.group(1).lower(), m.group(2)) for m in _FENCE.finditer(text)]
    if not blocks:
        return text.strip()
    aliases = _LANG_TAGS.get((language or "").lower(), {(language or "").lower()})
    tagged = [b for tag, b in blocks if tag in aliases]
    pool = tagged or [b for _, b in blocks]
    return max(pool, key=len).strip("\n")


_LANG_TAGS = {
    "python": {"python", "py", "python3"},
    "javascript": {"javascript", "js", "node", "jsx"},
    "typescript": {"typescript", "ts", "tsx"},
    "rust": {"rust", "rs"},
    "go": {"go", "golang"},
    "cpp": {"cpp", "c++", "cc", "cxx"},
    "c": {"c", "h"},
    "java": {"java"},
    "ruby": {"ruby", "rb"},
    "php": {"php"},
    "bash": {"bash", "sh", "shell", "zsh"},
    "julia": {"julia", "jl"},
    "r": {"r"},
}

_THINK = re.compile(r"<(think|thinking|reasoning)>.*?(</\1>|\Z)", re.S | re.I)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks some reasoning models put in their answer."""
    return _THINK.sub("", text or "").strip()


# --------------------------------------------------------------------- downloads


def download(url: str, dest: Path, *, sha256: str | None = None, headers: dict | None = None,
             quiet: bool = False) -> Path:
    """Download once to dest (atomic), optionally checking a SHA-256."""
    dest = Path(dest)
    if dest.exists() and (sha256 is None or sha256_file(dest) == sha256):
        return dest
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    t0 = time.monotonic()
    with httpx.stream("GET", url, headers=headers or {}, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done = 0
        last = 0.0
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if not quiet and total > 20e6 and now - last > 2:
                    last = now
                    print(f"  downloading {dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB "
                          f"({done / max(now - t0, 1e-9) / 1e6:.1f} MB/s)", flush=True)
    if sha256 and sha256_file(tmp) != sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"checksum mismatch for {url}")
    tmp.replace(dest)
    return dest


def extract_archive(archive: Path, dest: Path) -> Path:
    """Extract a .tar(.gz) or .zip safely (no absolute paths, no '..', no links outside)."""
    dest = Path(dest)
    marker = dest / ".extracted"
    if marker.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    name = archive.name
    if name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(dest, filter="data")
            except TypeError:  # Python without extraction filters
                for m in tf.getmembers():
                    target = (dest / m.name).resolve()
                    if not str(target).startswith(str(root)) or m.issym() or m.islnk():
                        raise ValueError(f"unsafe path in archive: {m.name}") from None
                tf.extractall(dest)
    elif name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for m in zf.namelist():
                target = (dest / m).resolve()
                if not str(target).startswith(str(root)):
                    raise ValueError(f"unsafe path in archive: {m}")
            zf.extractall(dest)
    else:
        raise ValueError(f"unknown archive type: {archive}")
    marker.touch()
    return dest


def which(*names: str) -> str | None:
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    return None


def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    p = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
    if p.exists():
        return p.read_text().strip() or None
    return None
