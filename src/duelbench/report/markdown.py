"""report.md: the verdicts, the numbers behind them, and how they were obtained."""

from __future__ import annotations

from pathlib import Path

from . import fmt
from .results import read_jsonl

METHOD = """\
### How to read this report

* **Same items for everyone.** Every contestant answered exactly the same items, so each comparison is
  *paired*: it looks at item-level differences, which removes the variation due to item difficulty and is
  far more sensitive than comparing two overall scores (Miller, 2024).
* **Intervals.** `[lo, hi]` is a 95% confidence interval: the plausible range of the score over the whole
  population of similar items, not just these ones. Proportions use the Wilson interval; when items come in
  related groups (several questions on one passage, test cases of one problem), standard errors are
  clustered by group. Corpus-level metrics (Spearman, WER) use a percentile bootstrap.
* **Tests.** Binary scores are compared with the exact McNemar test (only items where the two contestants
  disagree carry information); other scores with a paired t-test; corpus metrics with a paired bootstrap;
  pairwise judgments and games with a sign test. All p-values in this report are adjusted for the number of
  comparisons made (Holm). A difference is called only when p < 0.05 after adjustment.
* **"No clear difference" is a result**, not a failure: it says the gap, if any, is smaller than what this
  many items can detect (the minimum detectable effect is given, at 80% power).
* **Errors count as failures** (a contestant that crashes does not get to skip hard items); they are listed
  separately. Items the scorer could not grade (sandbox failure) are excluded and counted.
* **Repeated attempts** (`--epochs`) average out sampling noise; the report then shows how much of the
  variance came from the model's randomness rather than from the choice of items (Wang, 2025).

References: E. Miller, *Adding Error Bars to Evals*, arXiv:2411.00640 (2024); S. Wang, *Measuring all the
noises of LLM evals*, arXiv:2512.21326 (2025); Q. McNemar, Psychometrika (1947); S. Holm, Scand. J. Stat.
(1979); E. B. Wilson, JASA (1927); B. Efron, *Bootstrap methods* (1979); M. Chen et al., *Evaluating Large
Language Models Trained on Code* (pass@k, 2021); S. Yao et al., *tau-bench* (pass^k, 2024).
"""


def _model_table(task: dict) -> list[str]:
    rows = ["| Contestant | " + task["metric"] + " [95% CI] | n | errors | invalid | truncated | median latency |"
            " out tokens | decode tok/s | wall time |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for label, m in task["models"].items():
        sec = m.get("secondary", {})
        eff = m.get("efficiency", {})
        inv = sec.get("invalid")
        rows.append(
            f"| {label} | {fmt.score(task, m.get('score'))} | {m['n']} | {m['errors']} | "
            f"{'–' if inv is None else f'{100 * inv:.0f}%'} | {100 * m.get('truncated', 0):.0f}% | "
            f"{fmt.seconds(eff.get('latency_median_s'))} | {fmt.num(eff.get('output_tokens_mean'))} | "
            f"{fmt.num(eff.get('decode_tok_s_median'), 1)} | {fmt.seconds(eff.get('wall_s'))} |")
    return rows


def _secondary(task: dict) -> list[str]:
    keys = sorted({k for m in task["models"].values() for k in m.get("secondary", {}) if k != "invalid"})
    if not keys:
        return []
    rows = ["", "Secondary metrics (means):", "", "| Contestant | " + " | ".join(keys) + " |",
            "|---|" + "---|" * len(keys)]
    for label, m in task["models"].items():
        sec = m.get("secondary", {})
        rows.append(f"| {label} | " + " | ".join(
            "–" if sec.get(k) is None else f"{100 * sec[k]:.1f}%" if 0 <= sec[k] <= 1 else f"{sec[k]:.2f}"
            for k in keys) + " |")
    return rows


def _disagreements(run_dir: Path, task: dict, records: list[dict], samples: dict, a: str, b: str,
                   k: int = 3) -> list[str]:
    ra = {r["sample_id"]: r for r in records if r["task"] == task["name"] and r["model"] == a and r["epoch"] == 0}
    rb = {r["sample_id"]: r for r in records if r["task"] == task["name"] and r["model"] == b and r["epoch"] == 0}
    only_a = [s for s in ra if s in rb and (ra[s].get("score") or 0) > (rb[s].get("score") or 0)]
    only_b = [s for s in ra if s in rb and (rb[s].get("score") or 0) > (ra[s].get("score") or 0)]
    out = []
    for title, ids, win, lose in ((f"{a} right, {b} wrong", only_a, ra, rb), (f"{b} right, {a} wrong", only_b, rb, ra)):
        if not ids:
            continue
        out += ["", f"<details><summary>{title}: {len(ids)} items (first {min(k, len(ids))} shown)</summary>", ""]
        for sid in ids[:k]:
            prompt = (samples.get((task["name"], sid)) or {}).get("prompt", "")
            out += [f"**{sid}** — target: `{str(win[sid].get('target'))[:120]}`", "",
                    "```text", str(prompt)[:700].replace("```", "'''"), "```",
                    f"- winner's answer: `{_shown(win[sid])}`",
                    f"- loser's answer: `{_shown(lose[sid])}`", ""]
        out += ["</details>"]
    return out


def _shown(r: dict) -> str:
    a = r.get("answer")
    if a in (None, "", "None"):
        a = r.get("error") or r.get("output")
    return " ".join(str(a).split())[:150].replace("`", "'")


def render(results: dict, run_dir: Path) -> str:
    run_dir = Path(run_dir)
    records = read_jsonl(run_dir / "records.jsonl")
    samples = {(s["task"], s["sample_id"]): s for s in read_jsonl(run_dir / "samples.jsonl")}
    run = results["run"]
    labels = [m["label"] for m in run.get("models") or []]
    title = " vs ".join(labels) if 1 < len(labels) <= 3 else ", ".join(labels)
    lines = [f"# Duel: {title}", "",
             f"Run of {run.get('created')} · duelbench {run.get('duelbench')} · status **{run.get('status')}** · "
             f"{fmt.seconds(run.get('duration_s'))}", ""]
    if run.get("status") != "complete":
        lines += ["> **Incomplete run**: the numbers below only cover what finished. Re-run the same command to "
                  "resume (finished work is cached).", ""]
    for w in run.get("warnings") or []:
        lines.append(f"> ⚠ {w}")
    if run.get("warnings"):
        lines.append("")

    # ---------------------------------------------------------------- verdicts
    lines += ["## Verdicts", ""]
    any_cmp = False
    for t in results["tasks"]:
        for c in t.get("comparisons", []):
            lines.append(f"- {fmt.sentence(t, c)}")
            any_cmp = True
        for c in t.get("pairwise", []):
            w = c["verdict"]["winner"]
            lines.append(f"- Judge on {t['name']}: {c['a']} preferred {c['wins_a']} times, {c['b']} {c['wins_b']} "
                         f"times, {c['ties']} ties → **{w + ' wins' if w else 'no clear preference'}** "
                         f"(p {fmt.pval(c['p_holm'])}); the judge agreed with itself after swapping the answers "
                         f"in {100 * c['consistency']:.0f}% of cases.")
            any_cmp = True
        for c in (t.get("versus") or {}).get("pairs", []):
            w = c["verdict"]["winner"]
            lines.append(f"- {t['name']}: {c['a']} vs {c['b']}: {c['wins_a']} wins, {c['draws']} draws, "
                         f"{c['wins_b']} losses over {c['games']} games (score {100 * c['score_a']:.0f}% "
                         f"[{100 * c['lo']:.0f}, {100 * c['hi']:.0f}], Elo {c['elo_diff']:+.0f}) → "
                         f"**{w + ' wins' if w else 'no clear winner'}** (p {fmt.pval(c['p_holm'])}).")
            any_cmp = True
    if not any_cmp:
        lines.append("Only one contestant: scores below, no comparison.")
    lines.append("")

    if len(results["tasks"]) > 1 and len(labels) >= 2:
        lines += ["| Task | metric | " + " | ".join(labels) + " | Δ (first two) | p (Holm) | verdict |",
                  "|---|---|" + "---|" * len(labels) + "---|---|---|"]
        for t in results["tasks"]:
            if t.get("kind") == "versus":
                continue
            cells = [fmt.score(t, (t["models"].get(lab) or {}).get("score")) for lab in labels]
            c = next((c for c in t.get("comparisons", []) if c["a"] == labels[0] and c["b"] == labels[1]), None)
            lines.append(f"| {t['name']} | {t['metric']} | " + " | ".join(cells) + " | "
                         f"{fmt.diff(t, c) if c else '–'} | {fmt.pval(c.get('p_holm')) if c else '–'} | "
                         f"{(c['verdict']['text']) if c else '–'} |")
        sb = results["summary"]
        lines += ["", "Significant wins: " + ", ".join(f"{m} {n}" for m, n in sb["significant_wins"].items())
                  + f" (out of {sb['decided'] + sb['undecided']} comparisons; {sb['undecided']} undecided).", ""]

    # ---------------------------------------------------------------- per task
    for t in results["tasks"]:
        lines += [f"## {t['name']}", ""]
        if t.get("description"):
            lines += [t["description"], ""]
        meta = []
        if t.get("source"):
            meta.append(f"source: {t['source']}")
        if t.get("license"):
            meta.append(f"license: {t['license']}")
        if t.get("n_selected") is not None:
            of = f" of {t['n_total']}" if t.get("n_total") else ""
            meta.append(f"{t['n_selected']}{of} items" + (f", {t['epochs']} epochs" if (t.get("epochs") or 1) > 1 else ""))
        if t.get("chance") is not None:
            meta.append(f"chance level {100 * t['chance']:.0f}%")
        if t.get("params"):
            meta.append("parameters " + ", ".join(f"{k}={v}" for k, v in t["params"].items()))
        if meta:
            lines += ["*" + " · ".join(meta) + "*", ""]
        for n in t.get("notes") or []:
            lines.append(f"> {n}")
        if t.get("notes"):
            lines.append("")
        if t.get("kind") == "versus":
            v = t.get("versus") or {}
            if v.get("pairs"):
                lines += ["| A | B | games | A wins | draws | B wins | A score [95% CI] | Elo diff | invalid moves "
                          "A/B | forfeits A/B |", "|---|---|---|---|---|---|---|---|---|---|"]
                for c in v["pairs"]:
                    lines.append(f"| {c['a']} | {c['b']} | {c['games']} | {c['wins_a']} | {c['draws']} | "
                                 f"{c['wins_b']} | {100 * c['score_a']:.1f}% [{100 * c['lo']:.1f}, "
                                 f"{100 * c['hi']:.1f}] | {c['elo_diff']:+.0f} | {c['invalid_a']}/{c['invalid_b']} "
                                 f"| {c['forfeits_a']}/{c['forfeits_b']} |")
            if v.get("ratings"):
                lines += ["", "Bradley-Terry ratings (Elo scale, mean 0):", "", "| Model | Elo [95% CI] |",
                          "|---|---|"]
                for r in sorted(v["ratings"], key=lambda r: -r["elo"]):
                    lines.append(f"| {r['model']} | {r['elo']:+.0f} [{r['lo']:+.0f}, {r['hi']:+.0f}] |")
            lines.append("")
            continue
        lines += _model_table(t)
        lines += _secondary(t)
        for label, m in t["models"].items():
            notes = []
            if m.get("errors"):
                notes.append(f"{m['errors']} errors (scored 0), first: `{m.get('first_error', '')[:160]}`")
            if m.get("not_run"):
                notes.append(f"{m['not_run']} items not run because the contestant was stopped (excluded)")
            if m.get("scorer_errors"):
                notes.append(f"{m['scorer_errors']} items not graded (excluded)")
            if m.get("refusals"):
                notes.append(f"{m['refusals']} refusals")
            if m.get("noise"):
                nz = m["noise"]
                notes.append(f"{100 * nz['prediction_noise_share']:.0f}% of the score variance comes from the "
                             f"model's randomness across {nz['epochs']} attempts")
            if m.get("pass_at_k"):
                notes.append(", ".join(f"{k} = {100 * v:.1f}%" for k, v in m["pass_at_k"].items()))
            if notes:
                lines.append(f"- {label}: " + "; ".join(notes))
        lines.append("")
        for c in t.get("comparisons", []):
            lines += [f"**{c['a']} vs {c['b']}**: {fmt.diff(t, c)}, p {fmt.pval(c.get('p_holm'))} "
                      f"(raw {fmt.pval(c.get('p_value'))}, {c.get('test')}) → {c['verdict']['text']}."]
            if c.get("corr") is not None:
                lines.append(f"Correlation between the two contestants' item scores: {c['corr']:.2f}.")
            if c.get("excluded"):
                lines.append(f"{c['excluded']} items without a score for one of them were left out of the pairing.")
            if not t.get("corpus_metric") and not t.get("redact"):
                lines += _disagreements(run_dir, t, records, samples, c["a"], c["b"])
            lines.append("")
        for c in t.get("pairwise", []):
            lines += [f"Judge preference {c['a']} vs {c['b']}: {100 * c['score_a']:.1f}% "
                      f"[{100 * c['lo']:.1f}, {100 * c['hi']:.1f}] (wins count 1, ties ½) over {c['n']} items.", ""]

    # ---------------------------------------------------------------- setup
    lines += ["## Setup", ""]
    for m in run.get("models") or []:
        extra = ", ".join(f"{k}={v}" for k, v in m.items() if k not in ("label", "capabilities") and v not in (None, {},
                                                                                                         []))
        lines.append(f"- **{m['label']}**: {extra}")
    if run.get("judge"):
        lines.append(f"- judge: {run['judge'].get('label')}")
    mach = run.get("machine") or {}
    lines += ["", f"Machine: {mach.get('cpu')} ({mach.get('cpu_count')} threads), {mach.get('memory_gb')} GB, "
                  f"{mach.get('os')}, Python {mach.get('python')}; accelerators: "
                  f"{', '.join(mach.get('gpus') or []) or 'none'}."]
    if run.get("sandbox"):
        sb = run["sandbox"]
        lines.append(f"Code sandbox: {sb.get('backend')} (network {sb.get('network', '–')}).")
    cache = run.get("cache") or {}
    lines.append(f"Model calls: {cache.get('new_calls', 0)} new, {cache.get('hits', 0)} from cache.")
    if run.get("skipped"):
        lines += ["", "Skipped: " + "; ".join(f"{s['model']} on {s['task']} ({s['reason']})" for s in run["skipped"])]
    if run.get("command"):
        lines += ["", "Reproduce:", "", "```bash", run["command"], "```"]
    lines += ["", METHOD]
    return "\n".join(lines) + "\n"


def write(results: dict, run_dir: Path) -> Path:
    path = Path(run_dir) / "report.md"
    path.write_text(render(results, run_dir), encoding="utf-8")
    return path
