"""From raw records to statistics: scores with confidence intervals, paired
comparisons, verdicts. Pure functions of the run directory, so a report can be
rebuilt at any time (`duel report RUN_DIR`)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .. import stats

ALPHA = 0.05


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line cut by a crash
    return out


def _median(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.median(xs)) if xs else None


def _quantile(xs: list[float], q: float) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.quantile(xs, q)) if xs else None


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def corpus_value(metric: str, preds: np.ndarray, targets: np.ndarray, edits=None, refs=None) -> float:
    if metric.startswith("spearman"):
        return stats.spearman(preds, targets) * 100
    if metric.startswith("pearson"):
        return stats.pearson(preds, targets) * 100
    if metric == "wer":
        return float(np.sum(edits) / max(np.sum(refs), 1)) * 100
    raise ValueError(metric)


def task_results(task_meta: dict, records: list[dict], model_order: list[str], timings: dict) -> dict:
    name = task_meta["name"]
    metric = task_meta.get("metric") or "accuracy"
    higher = task_meta.get("higher_is_better", metric != "wer")
    corpus = metric.startswith(("spearman", "pearson")) or metric == "wer"
    recs = [r for r in records if r["task"] == name]
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_model[r["model"]].append(r)
    groups = {}
    for r in recs:
        groups[r["sample_id"]] = r.get("group")
    targets: dict[str, float] = {}
    for r in recs:
        try:
            targets[r["sample_id"]] = float(r["target"])
        except (TypeError, ValueError):
            pass

    models: dict[str, dict] = {}
    per_sample: dict[str, dict[str, float]] = {}
    per_sample_aux: dict[str, dict[str, tuple]] = {}
    for label in [m for m in model_order if m in by_model] + [m for m in by_model if m not in model_order]:
        rs = by_model[label]
        epochs = max(r["epoch"] for r in rs) + 1
        scored = [r for r in rs if r.get("scorer_error") is None]
        values: dict[str, list[float]] = defaultdict(list)
        preds: dict[str, list[float]] = defaultdict(list)
        edits: dict[str, list[float]] = defaultdict(list)
        refs: dict[str, list[float]] = defaultdict(list)
        for r in scored:
            if r.get("score") is not None:
                values[r["sample_id"]].append(float(r["score"]))
            if r.get("prediction") is not None:
                preds[r["sample_id"]].append(float(r["prediction"]))
            m = r.get("metrics") or {}
            if "edits" in m:
                edits[r["sample_id"]].append(m["edits"])
                refs[r["sample_id"]].append(m["ref_words"])
        item_means = {sid: float(np.mean(v)) for sid, v in values.items()}
        per_sample[label] = item_means
        entry: dict[str, Any] = {"n": len(item_means), "records": len(rs), "epochs": epochs}
        if corpus:
            if metric == "wer":
                sids = sorted(edits)
                e = np.array([np.mean(edits[s]) for s in sids])
                rf = np.array([np.mean(refs[s]) for s in sids])
                val = corpus_value("wer", None, None, e, rf)
                lo, hi = stats.bootstrap_ci(lambda idx, e=e, rf=rf: corpus_value("wer", None, None, e[idx], rf[idx]),
                                            len(sids))
                per_sample_aux[label] = {s: (np.mean(edits[s]), np.mean(refs[s])) for s in sids}
            else:
                sids = sorted(s for s in preds if s in targets)
                p = np.array([np.mean(preds[s]) for s in sids])
                t = np.array([targets[s] for s in sids])
                val = corpus_value(metric, p, t)
                lo, hi = stats.bootstrap_ci(lambda idx, p=p, t=t: corpus_value(metric, p[idx], t[idx]), len(sids))
                per_sample_aux[label] = {s: (np.mean(preds[s]), targets[s]) for s in sids}
            entry["n"] = len(sids)
            entry["score"] = {"mean": val, "lo": lo, "hi": hi, "interval": "bootstrap"}
        else:
            sids = sorted(item_means)
            vals = [item_means[s] for s in sids]
            cl = [groups.get(s) for s in sids]
            use_cl = any(c is not None for c in cl) and len({c for c in cl}) < len(cl)
            ci = stats.mean_ci(vals, [c if c is not None else f"_{s}" for c, s in zip(cl, sids, strict=True)]
                               if use_cl else None)
            entry["score"] = {k: ci.get(k) for k in ("mean", "lo", "hi", "se", "interval")}
            if epochs >= 2 and values:
                k = min(len(v) for v in values.values())
                mat = np.array([v[:k] for v in values.values()])
                entry["noise"] = stats.variance_components(mat)
                if stats.is_binary(mat):
                    c = mat.sum(axis=1).astype(int)
                    entry["pass_at_k"] = {
                        f"pass@{k}": float(np.mean([stats.pass_at_k(k, int(ci_), k) for ci_ in c])),
                        f"pass^{k}": float(np.mean([stats.pass_hat_k(k, int(ci_), k) for ci_ in c])),
                    }
        errors = [r for r in rs if r.get("error") and not str(r["error"]).startswith("not run")]
        entry["errors"] = len(errors)
        entry["not_run"] = sum(1 for r in rs if str(r.get("error") or "").startswith("not run"))
        entry["scorer_errors"] = sum(1 for r in rs if r.get("scorer_error"))
        if errors:
            entry["first_error"] = str(errors[0]["error"])[:300]
        entry["truncated"] = sum(1 for r in rs if r.get("stop_reason") == "length") / max(len(rs), 1)
        entry["refusals"] = sum(1 for r in rs if r.get("stop_reason") == "refusal")
        sec: dict[str, list[float]] = defaultdict(list)
        for r in scored:
            for k, v in (r.get("metrics") or {}).items():
                if k not in ("edits", "ref_words", "exec_s"):
                    sec[k].append(v)
        entry["secondary"] = {k: float(np.mean(v)) for k, v in sec.items() if v}
        lat = [r.get("latency_s") for r in rs if not r.get("error") and r.get("calls")]
        out_tok = [(r.get("usage") or {}).get("output_tokens") for r in rs if not r.get("error")]
        in_tok = [(r.get("usage") or {}).get("input_tokens") for r in rs if not r.get("error")]
        tps = [(r.get("extra") or {}).get("decode_tok_s") for r in rs]
        entry["efficiency"] = {
            "latency_median_s": _median(lat), "latency_p90_s": _quantile(lat, 0.9),
            "output_tokens_mean": _mean(out_tok), "input_tokens_mean": _mean(in_tok),
            "decode_tok_s_median": _median([t for t in tps if t]),
            "calls_mean": _mean([r.get("calls") for r in rs]),
            "cached_share": (sum(r.get("cached_calls") or 0 for r in rs) / max(sum(r.get("calls") or 0 for r in rs), 1)),
            "wall_s": timings.get(name, {}).get(label),
            "reasoning_chars_mean": _mean([r.get("reasoning_chars") for r in rs if r.get("reasoning_chars")]),
        }
        models[label] = entry

    comparisons = []
    labels = list(models)
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            if corpus:
                sa, sb = per_sample_aux.get(a, {}), per_sample_aux.get(b, {})
                common = sorted(set(sa) & set(sb))
                if len(common) < 3:
                    continue
                if metric == "wer":
                    ea = np.array([sa[s][0] for s in common])
                    ra = np.array([sa[s][1] for s in common])
                    eb = np.array([sb[s][0] for s in common])
                    rb = np.array([sb[s][1] for s in common])

                    def fn(idx, ea=ea, ra=ra, eb=eb, rb=rb):
                        return (corpus_value("wer", None, None, ea[idx], ra[idx]),
                                corpus_value("wer", None, None, eb[idx], rb[idx]))
                else:
                    pa = np.array([sa[s][0] for s in common])
                    pb = np.array([sb[s][0] for s in common])
                    t = np.array([sa[s][1] for s in common])

                    def fn(idx, pa=pa, pb=pb, t=t):
                        return corpus_value(metric, pa[idx], t[idx]), corpus_value(metric, pb[idx], t[idx])
                cl = [groups.get(s) for s in common]
                res = stats.bootstrap_paired(fn, len(common), cl if any(c is not None for c in cl) else None)
                res["mean_a"], res["mean_b"] = res.pop("metric_a"), res.pop("metric_b")
            else:
                pa, pb = per_sample.get(a, {}), per_sample.get(b, {})
                common = sorted(set(pa) & set(pb))
                if not common:
                    continue
                cl = [groups.get(s) for s in common]
                use_cl = any(c is not None for c in cl) and len(set(cl)) < len(cl)
                res = stats.paired([pa[s] for s in common], [pb[s] for s in common],
                                   [c if c is not None else f"_{s}" for c, s in zip(cl, common, strict=True)]
                                   if use_cl else None)
                excluded = (set(pa) | set(pb)) - set(common)
                res["excluded"] = len(excluded)
            res.update(a=a, b=b)
            comparisons.append(res)

    out = {"name": name, "kind": task_meta.get("kind"), "metric": metric, "higher_is_better": higher,
           "corpus_metric": corpus, "n_selected": task_meta.get("n_selected"), "n_total": task_meta.get("n_total"),
           "epochs": task_meta.get("epochs"), "chance": task_meta.get("chance"),
           "description": task_meta.get("description"), "source": task_meta.get("source"),
           "license": task_meta.get("license"), "citation": task_meta.get("citation"),
           "notes": task_meta.get("notes") or [], "params": task_meta.get("params") or {},
           "redact": bool(task_meta.get("redact")), "models": models, "comparisons": comparisons}
    return out


def pairwise_results(task: str, rows: list[dict]) -> list[dict]:
    by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        if r["task"] == task and r.get("score_a") is not None:
            by_pair[(r["a"], r["b"])].append(r)
    out = []
    for (a, b), rs in by_pair.items():
        s = [r["score_a"] for r in rs]
        wins = sum(1 for r in rs if r["winner"] == "A")
        losses = sum(1 for r in rs if r["winner"] == "B")
        ci = stats.mean_ci(s)
        out.append({"a": a, "b": b, "n": len(rs), "wins_a": wins, "wins_b": losses, "ties": len(rs) - wins - losses,
                    "score_a": ci["mean"], "lo": ci["lo"], "hi": ci["hi"],
                    "p_value": stats.binom_two_sided(min(wins, losses), wins + losses),
                    "consistency": sum(1 for r in rs if r.get("consistent")) / len(rs),
                    "test": "sign test on decisive comparisons"})
    return out


def versus_results(task: str, rows: list[dict], order: list[str]) -> dict:
    rows = [r for r in rows if r["task"] == task and r.get("score_a") is not None]
    if not rows:
        return {}
    by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_pair[(r["a"], r["b"])].append(r)
    pairs = []
    for (a, b), rs in by_pair.items():
        s = [r["score_a"] for r in rs]
        ci = stats.mean_ci(s, [r["sample_id"] for r in rs])
        # a game score lies in [0, 1]: with few openings the t interval can leave that range
        for k, bound in (("lo", max), ("hi", min)):
            if ci[k] == ci[k]:
                ci[k] = bound(ci[k], 0.0 if k == "lo" else 1.0)
        wins = sum(1 for x in s if x == 1.0)
        losses = sum(1 for x in s if x == 0.0)
        draws = len(s) - wins - losses
        p = stats.binom_two_sided(min(wins, losses), wins + losses)
        pairs.append({
            "a": a, "b": b, "games": len(s), "wins_a": wins, "wins_b": losses, "draws": draws,
            "score_a": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "p_value": p,
            "elo_diff": stats.elo_from_score(ci["mean"]),
            "elo_lo": stats.elo_from_score(ci["lo"]) if ci["lo"] == ci["lo"] else None,
            "elo_hi": stats.elo_from_score(ci["hi"]) if ci["hi"] == ci["hi"] else None,
            "invalid_a": sum(r.get("invalid_a", 0) for r in rs), "invalid_b": sum(r.get("invalid_b", 0) for r in rs),
            "forfeits_a": sum(1 for r in rs if r.get("forfeit") == "a"),
            "forfeits_b": sum(1 for r in rs if r.get("forfeit") == "b"),
            "moves_mean": _mean([r.get("moves") for r in rs]),
        })
    players = [p for p in order if any(p in k for k in by_pair)]
    out: dict[str, Any] = {"pairs": pairs}
    if len(players) > 2:
        idx = {p: i for i, p in enumerate(players)}
        outcomes = [(idx[r["a"]], idx[r["b"]], r["score_a"]) for r in rows]
        bt = stats.bradley_terry_ci(len(players), outcomes)
        out["ratings"] = [{"model": p, "elo": bt["elo"][i], "lo": bt["lo"][i], "hi": bt["hi"][i]}
                          for i, p in enumerate(players)]
    return out


def verdict(c: dict, higher: bool, la: str, lb: str) -> dict:
    p = c.get("p_holm", c.get("p_value"))
    diff = c.get("diff")
    if p is None or diff is None or p != p or diff != diff:
        return {"winner": None, "text": "not enough data to compare"}
    better_a = diff > 0 if higher else diff < 0
    if p < ALPHA:
        w = la if better_a else lb
        return {"winner": w, "text": f"{w} is better"}
    return {"winner": None, "text": "no clear difference"}


def failed_everything(entry: dict | None) -> bool:
    """True when a contestant errored on every item it was given (a broken setup, not a weak model)."""
    if not entry or not entry.get("errors"):
        return False
    return entry["errors"] >= entry.get("records", 0) - entry.get("not_run", 0)


def compute(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    records = read_jsonl(run_dir / "records.jsonl")
    pairwise = read_jsonl(run_dir / "pairwise.jsonl")
    matches = read_jsonl(run_dir / "matches.jsonl")
    order = [m["label"] for m in meta.get("models", [])]
    tasks = []
    for t in meta.get("tasks", []):
        if t.get("kind") == "versus":
            tr = {"name": t["name"], "kind": "versus", "metric": "game score", "higher_is_better": True,
                  "n_selected": t.get("n_selected"), "description": t.get("description"), "source": t.get("source"),
                  "license": t.get("license"), "citation": t.get("citation"), "notes": t.get("notes") or [],
                  "params": t.get("params") or {}, "models": {}, "comparisons": [],
                  "versus": versus_results(t["name"], matches, order)}
        else:
            tr = task_results(t, records, order, meta.get("timings") or {})
            pw = pairwise_results(t["name"], pairwise)
            if pw:
                tr["pairwise"] = pw
        tasks.append(tr)
    # Holm correction over every comparison of the run (tasks x pairs x tests)
    family = []
    for tr in tasks:
        for c in tr.get("comparisons", []):
            family.append(c)
        for c in tr.get("pairwise", []):
            family.append(c)
        for c in (tr.get("versus") or {}).get("pairs", []):
            family.append(c)
    adj = stats.holm([c.get("p_value", float("nan")) for c in family])
    for c, p in zip(family, adj, strict=True):
        c["p_holm"] = p
    for tr in tasks:
        for c in tr.get("comparisons", []):
            c["verdict"] = verdict(c, tr["higher_is_better"], c["a"], c["b"])
            # a contestant that crashed on every item scores 0 because of its setup (missing dependency, bad
            # key, unreachable server), not because of its ability: announcing a winner would be misleading
            broken = [m for m in (c["a"], c["b"]) if failed_everything(tr["models"].get(m))]
            if broken:
                c["verdict"] = {"winner": None, "unreliable": broken,
                                "text": f"no verdict: {' and '.join(broken)} failed on every item"}
        for c in tr.get("pairwise", []):
            c["verdict"] = verdict({"p_holm": c["p_holm"], "diff": c["score_a"] - 0.5}, True, c["a"], c["b"])
        for c in (tr.get("versus") or {}).get("pairs", []):
            c["verdict"] = verdict({"p_holm": c["p_holm"], "diff": c["score_a"] - 0.5}, True, c["a"], c["b"])
    summary = scoreboard(tasks, order)
    return {"run": {k: meta.get(k) for k in ("duelbench", "created", "command", "status", "duration_s", "machine",
                                             "models", "judge", "warnings", "skipped", "stopped", "cache", "sandbox",
                                             "options")},
            "tasks": tasks, "summary": summary, "n_comparisons": len(family)}


def scoreboard(tasks: list[dict], order: list[str]) -> dict:
    wins: dict[str, int] = defaultdict(int)
    decided = 0
    undecided = 0
    for tr in tasks:
        for c in tr.get("comparisons", []) + tr.get("pairwise", []) + (tr.get("versus") or {}).get("pairs", []):
            w = (c.get("verdict") or {}).get("winner")
            if w:
                wins[w] += 1
                decided += 1
            else:
                undecided += 1
    return {"significant_wins": {m: wins.get(m, 0) for m in order}, "decided": decided, "undecided": undecided}


def save(run_dir: Path, results: dict) -> Path:
    from ..util import to_jsonable

    path = Path(run_dir) / "results.json"
    path.write_text(json.dumps(to_jsonable(results), indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")
    return path
