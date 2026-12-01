"""A short summary printed at the end of a run."""

from __future__ import annotations

from . import fmt


def show(results: dict, run_dir) -> None:
    try:
        from rich.console import Console
        from rich.table import Table
    except ImportError:  # pragma: no cover
        print(plain(results, run_dir))
        return
    con = Console(stderr=False)
    for t in results["tasks"]:
        if t.get("kind") == "versus":
            v = t.get("versus") or {}
            table = Table(title=f"{t['name']} (games)", title_justify="left")
            for col in ("A", "B", "games", "W/D/L for A", "A score", "Elo", "verdict"):
                table.add_column(col)
            for c in v.get("pairs", []):
                table.add_row(c["a"], c["b"], str(c["games"]), f"{c['wins_a']}/{c['draws']}/{c['wins_b']}",
                              f"{100 * c['score_a']:.0f}% [{100 * c['lo']:.0f}, {100 * c['hi']:.0f}]",
                              f"{c['elo_diff']:+.0f}", c["verdict"]["text"])
            con.print(table)
            continue
        table = Table(title=f"{t['name']} ({t['metric']}, {t.get('n_selected')} items)", title_justify="left")
        table.add_column("contestant")
        table.add_column("score [95% CI]")
        table.add_column("errors", justify="right")
        table.add_column("median latency", justify="right")
        for label, m in t["models"].items():
            table.add_row(label, fmt.score(t, m.get("score")), str(m["errors"]),
                          fmt.seconds((m.get("efficiency") or {}).get("latency_median_s")))
        con.print(table)
        for c in t.get("comparisons", []):
            w = c["verdict"]["winner"]
            style = "bold green" if w else "yellow"
            con.print(f"  {c['a']} − {c['b']}: {fmt.diff(t, c)}, p {fmt.pval(c.get('p_holm'))} → "
                      f"[{style}]{c['verdict']['text']}[/{style}]")
        for c in t.get("pairwise", []):
            con.print(f"  judge: {c['a']} {c['wins_a']} – {c['ties']} – {c['wins_b']} {c['b']} → "
                      f"{c['verdict']['text']}")
    for w in (results["run"].get("warnings") or [])[:8]:
        con.print(f"[yellow]⚠ {w}[/yellow]")
    con.print(f"\nReport: [bold]{run_dir}/report.html[/bold] (and report.md, results.json)")


def plain(results: dict, run_dir) -> str:
    out = []
    for t in results["tasks"]:
        out.append(f"{t['name']}:")
        for label, m in t.get("models", {}).items():
            out.append(f"  {label}: {fmt.score(t, m.get('score'))}")
        for c in t.get("comparisons", []):
            out.append(f"  {c['a']} - {c['b']}: {fmt.diff(t, c)} p {fmt.pval(c.get('p_holm'))} -> "
                       f"{c['verdict']['text']}")
    out.append(f"Report: {run_dir}/report.html")
    return "\n".join(out)
