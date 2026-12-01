"""Reports: results.json (numbers), report.md (for articles), report.html (to explore)."""

from __future__ import annotations

from pathlib import Path

from . import html, markdown, results


def build(run_dir: Path) -> dict:
    """(Re)compute statistics from a run directory and write all report files."""
    res = results.compute(Path(run_dir))
    results.save(run_dir, res)
    markdown.write(res, run_dir)
    html.write(res, run_dir)
    return res


__all__ = ["build", "results"]
