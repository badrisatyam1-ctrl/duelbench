"""Number formatting and plain-language verdicts shared by all report formats."""

from __future__ import annotations

import math
from typing import Any


def is_nan(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def pct_scale(task: dict) -> bool:
    """Accuracy-like scores live in [0, 1] and are shown as percentages."""
    return not task.get("corpus_metric") and task.get("kind") != "versus"


def score(task: dict, s: dict | None) -> str:
    if not s or is_nan(s.get("mean")):
        return "–"
    if pct_scale(task):
        m = f"{100 * s['mean']:.1f}%"
        if not is_nan(s.get("lo")) and not is_nan(s.get("hi")):
            return f"{m} [{100 * s['lo']:.1f}, {100 * s['hi']:.1f}]"
        return m
    m = f"{s['mean']:.1f}"
    if not is_nan(s.get("lo")) and not is_nan(s.get("hi")):
        return f"{m} [{s['lo']:.1f}, {s['hi']:.1f}]"
    return m


def diff(task: dict, c: dict) -> str:
    if is_nan(c.get("diff")):
        return "–"
    k = 100 if pct_scale(task) else 1
    unit = " pts" if pct_scale(task) else ""
    d = f"{k * c['diff']:+.1f}{unit}"
    if not is_nan(c.get("lo")) and not is_nan(c.get("hi")):
        d += f" [{k * c['lo']:+.1f}, {k * c['hi']:+.1f}]"
    return d


def pval(p: Any) -> str:
    if is_nan(p):
        return "–"
    if p < 0.001:
        return "< 0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}"


def seconds(x: Any) -> str:
    if is_nan(x):
        return "–"
    if x < 1:
        return f"{1000 * x:.0f} ms"
    if x < 120:
        return f"{x:.1f} s"
    return f"{x / 60:.1f} min"


def num(x: Any, digits: int = 0) -> str:
    if is_nan(x):
        return "–"
    return f"{x:,.{digits}f}"


def sentence(task: dict, c: dict) -> str:
    """A plain-language verdict for one comparison."""
    a, b = c["a"], c["b"]
    verdict = c.get("verdict") or {}
    if verdict.get("unreliable"):
        who = " and ".join(verdict["unreliable"])
        first = next((task.get("models", {}).get(m, {}).get("first_error") for m in verdict["unreliable"]
                      if task.get("models", {}).get(m, {}).get("first_error")), "")
        return (f"**No verdict** between {a} and {b} on {task['name']}: {who} failed on every item it was given, "
                f"so its score reflects a broken setup, not its ability" + (f" (first error: `{first[:160]}`)." if first
                                                                             else "."))
    w = verdict.get("winner")
    # the winner is always named, scored and signed first, whichever side it was on
    flip = bool(w) and w == b
    k = 100 if pct_scale(task) else 1
    unit = " points" if pct_scale(task) else ""
    ma, mb = (c.get("mean_b"), c.get("mean_a")) if flip else (c.get("mean_a"), c.get("mean_b"))
    if pct_scale(task):
        vs = f"{100 * ma:.1f}% vs {100 * mb:.1f}%" if not (is_nan(ma) or is_nan(mb)) else ""
    else:
        vs = f"{ma:.1f} vs {mb:.1f}" if not (is_nan(ma) or is_nan(mb)) else ""
    n = c.get("n")
    test = c.get("test", "")
    p = pval(c.get("p_holm", c.get("p_value")))
    sign = -1 if flip else 1
    diff = sign * c["diff"]
    ci = ""
    if not is_nan(c.get("lo")):
        lo, hi = (-c["hi"], -c["lo"]) if flip else (c["lo"], c["hi"])
        ci = f", 95% CI [{k * lo:+.1f}, {k * hi:+.1f}]"
    if w:
        loser = b if w == a else a
        txt = (f"**{w} beats {loser}** on {task['name']}: {vs} ({k * diff:+.1f}{unit}{ci}; "
               f"p {p if p.startswith('<') else '= ' + p}, {test}, Holm-adjusted; {n} items).")
    else:
        txt = (f"**No clear difference** between {a} and {b} on {task['name']}: {vs} "
               f"({k * c['diff']:+.1f}{unit}{ci}; p {p if p.startswith('<') else '= ' + p}; {n} items).")
        mde = c.get("mde")
        if not is_nan(mde) and mde:
            txt += f" With {n} items, only gaps larger than about ±{k * mde:.1f}{unit} are reliably detectable"
            need = c.get("n_needed")
            if need and need > (n or 0):
                txt += f"; about {need:,} items would be needed to settle a gap of {abs(k * c['diff']):.1f}{unit}"
            txt += "."
    if "wins_a" in c and "ties" in c:
        txt += f" Item by item: {a} better on {c['wins_a']}, {b} better on {c['wins_b']}, equal on {c['ties']}."
    return txt
