"""Statistics for comparing AI systems on the same items.

The approach follows the evaluation-statistics literature:

* E. Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model
  Evaluations", arXiv:2411.00640 (2024): treat items as a sample from a larger
  population, report standard errors, cluster them when items are related, and
  compare two models with *paired* per-item differences.
* S. Wang, "Measuring all the noises of LLM Evals", arXiv:2512.21326 (2025):
  separate prediction noise (sampling) from data noise (which items); averaging
  repeated predictions removes the former.
* Exact McNemar test and Bonett-Price interval for paired binary outcomes, Wilson
  interval for single proportions, percentile bootstrap for corpus-level metrics, Holm correction
  for multiple comparisons, Bradley-Terry ratings for tournaments, unbiased
  pass@k (Chen et al., 2021) and pass^k (Yao et al., 2024).

Only numpy and the standard library are used.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from statistics import NormalDist

import numpy as np

_N = NormalDist()
Z95 = _N.inv_cdf(0.975)
Z80 = _N.inv_cdf(0.80)


# --------------------------------------------------------------------- distributions


def _betacf(a: float, b: float, x: float, maxit: int = 400, eps: float = 3e-16) -> float:
    fpmin = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: float) -> float:
    """P(T > t) for Student's t with df degrees of freedom."""
    if math.isnan(t):
        return float("nan")
    if math.isinf(df) or df > 1e7:
        return 1.0 - _N.cdf(t)
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return tail if t >= 0 else 1.0 - tail


def t_ppf(q: float, df: float) -> float:
    """Inverse CDF of Student's t (bisection, accurate to ~1e-10)."""
    if math.isinf(df) or df > 1e7:
        return _N.inv_cdf(q)
    if q == 0.5:
        return 0.0
    lo, hi = -1e4, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1.0 - t_sf(mid, df) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-11:
            break
    return (lo + hi) / 2


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test of k successes out of n against p = 1/2."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
    return min(1.0, 2.0 * tail)


# --------------------------------------------------------------------- one system


def is_binary(x: np.ndarray) -> bool:
    return bool(x.size) and bool(np.all((x == 0) | (x == 1)))


def wilson(successes: float, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _clustered_var(e: np.ndarray, clusters: Sequence | None) -> tuple[float, int]:
    """Variance of the mean of residuals e, clustered (CR1) when clusters are given.

    Returns (variance of the mean, degrees of freedom). With one item per cluster
    this equals the classical s^2/n.
    """
    n = e.size
    if clusters is None:
        if n < 2:
            return float("nan"), 0
        return float(e.var(ddof=1) / n), n - 1
    _, inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
    sums = np.bincount(inv, weights=e)
    g = sums.size
    if g < 2:
        return float("nan"), 0
    return float(g / (g - 1) * np.sum(sums**2) / n**2), g - 1


def mean_ci(values: Sequence[float], clusters: Sequence | None = None, conf: float = 0.95) -> dict:
    """Mean with standard error and confidence interval.

    Binary scores without clusters get a Wilson interval; otherwise a t interval on
    the (possibly clustered) standard error.
    """
    x = np.asarray(values, dtype=float)
    keep = ~np.isnan(x)
    x = x[keep]
    if clusters is not None:
        clusters = np.asarray(clusters, dtype=object)[keep]
    n = int(x.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "se": float("nan"), "lo": float("nan"), "hi": float("nan")}
    mean = float(x.mean())
    var, df = _clustered_var(x - mean, clusters)
    se = math.sqrt(var) if var == var else float("nan")
    out = {"n": n, "mean": mean, "se": se, "df": df, "clustered": clusters is not None}
    if clusters is None and is_binary(x):
        out["lo"], out["hi"] = wilson(float(x.sum()), n, _N.inv_cdf(0.5 + conf / 2))
        out["interval"] = "Wilson"
    elif se == se and df > 0:
        h = t_ppf(0.5 + conf / 2, df) * se
        out["lo"], out["hi"] = mean - h, mean + h
        out["interval"] = "t (clustered)" if clusters is not None else "t"
    else:
        out["lo"] = out["hi"] = float("nan")
        out["interval"] = "n/a"
    return out


def variance_components(matrix: np.ndarray) -> dict:
    """Split the variance of item scores into data noise and prediction noise.

    `matrix` is items x epochs (repeated predictions on the same item). The share of
    prediction noise tells whether more epochs (cheap) or more items (expensive) would
    tighten the interval the most.
    """
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or m.shape[1] < 2 or m.shape[0] < 2:
        return {}
    k = m.shape[1]
    item_means = m.mean(axis=1)
    within = float(np.mean(m.var(axis=1, ddof=1)))  # average sampling variance of one prediction
    total = float(item_means.var(ddof=1))  # variance of item means (includes within / k)
    between = max(total - within / k, 0.0)
    pred_share = (within / k) / total if total > 0 else 0.0
    return {
        "epochs": k,
        "within_item_var": within,
        "between_item_var": between,
        "prediction_noise_share": pred_share,
    }


# --------------------------------------------------------------------- two systems


def paired(a: Sequence[float], b: Sequence[float], clusters: Sequence | None = None,
           conf: float = 0.95, tol: float = 1e-12) -> dict:
    """Compare two systems scored on the same items (a[i] and b[i] are the same item).

    Returns the mean difference a - b with its standard error, confidence interval
    and p-value (paired t, clustered if needed; exact McNemar for binary scores),
    win/tie/loss counts, the correlation between the two systems, and the minimum
    difference this many items could reliably detect (80 % power, 5 % level).
    """
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("paired comparison needs scores on the same items")
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    cl = None if clusters is None else np.asarray(clusters, dtype=object)[keep]
    n = int(x.size)
    d = x - y
    out: dict = {"n": n, "mean_a": float(x.mean()) if n else float("nan"),
                 "mean_b": float(y.mean()) if n else float("nan")}
    if n == 0:
        return out | {"diff": float("nan"), "p_value": float("nan")}
    diff = float(d.mean())
    var, df = _clustered_var(d - diff, cl)
    se = math.sqrt(var) if var == var else float("nan")
    wins = int(np.sum(d > tol))
    losses = int(np.sum(d < -tol))
    out.update(diff=diff, se=se, df=df, wins_a=wins, wins_b=losses, ties=n - wins - losses,
               clustered=cl is not None)
    if se == se and se > 0 and df > 0:
        tq = t_ppf(0.5 + conf / 2, df)
        out["lo"], out["hi"] = diff - tq * se, diff + tq * se
        tstat = diff / se
        out["p_t"] = 2.0 * t_sf(abs(tstat), df)
        out["mde"] = (Z95 + Z80) * se  # minimum detectable effect, 80 % power
        out["n_needed"] = (int(math.ceil(n * ((Z95 + Z80) * se / abs(diff)) ** 2))
                           if abs(diff) > tol else None)
    else:  # identical answers on every item, or a single item
        out["lo"] = out["hi"] = diff
        out["p_t"] = 1.0 if abs(diff) <= tol else float("nan")
        out["mde"] = float("nan")
        out["n_needed"] = None
    if n > 2 and x.std() > 0 and y.std() > 0:
        out["corr"] = float(np.corrcoef(x, y)[0, 1])
    if cl is None and is_binary(x) and is_binary(y):
        out["test"] = "McNemar exact"
        out["p_value"] = binom_two_sided(min(wins, losses), wins + losses)
        # Bonett-Price adjusted Wald interval for paired proportions: stays inside [-1, 1] and
        # does not collapse to a point when every item agrees (Bonett & Price, 2012)
        z = _N.inv_cdf(0.5 + conf / 2)
        p12, p21 = (wins + 1) / (n + 2), (losses + 1) / (n + 2)
        dd = p12 - p21
        h = z * math.sqrt(max(p12 + p21 - dd * dd, 0.0) / (n + 2))
        out["lo"], out["hi"] = max(-1.0, dd - h), min(1.0, dd + h)
        out["interval"] = "Bonett-Price"
    else:
        out["interval"] = "t (clustered)" if cl is not None else "t"
        if np.all((x >= 0) & (x <= 1)) and np.all((y >= 0) & (y <= 1)) and "lo" in out:
            out["lo"], out["hi"] = max(-1.0, out["lo"]), min(1.0, out["hi"])
        out["test"] = "paired t (clustered)" if cl is not None else "paired t"
        out["p_value"] = out["p_t"]
        out["p_sign"] = binom_two_sided(min(wins, losses), wins + losses)
    return out


def bootstrap_paired(metric: Callable[[np.ndarray], tuple[float, float]], n: int,
                     clusters: Sequence | None = None, n_boot: int = 2000, seed: int = 0,
                     conf: float = 0.95) -> dict:
    """Paired percentile bootstrap for corpus-level metrics (Spearman, WER, F1...).

    `metric(idx)` returns (metric_a, metric_b) computed on the items idx. Items (or
    clusters) are resampled with the same indices for both systems.
    """
    rng = np.random.default_rng(seed)
    full = np.arange(n)
    ma, mb = metric(full)
    if clusters is not None:
        cl = np.asarray(clusters, dtype=object).astype(str)
        uniq, inv = np.unique(cl, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(uniq.size)]
    diffs, a_s, b_s = [], [], []
    for _ in range(n_boot):
        if clusters is None:
            idx = rng.integers(0, n, n)
        else:
            pick = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[g] for g in pick])
        va, vb = metric(idx)
        if va == va and vb == vb:
            a_s.append(va)
            b_s.append(vb)
            diffs.append(va - vb)
    dd = np.asarray(diffs)
    alpha = (1 - conf) / 2
    if dd.size == 0:
        return {"n": n, "metric_a": ma, "metric_b": mb, "diff": ma - mb, "p_value": float("nan")}
    p = 2 * min(float(np.mean(dd <= 0)), float(np.mean(dd >= 0)))
    return {
        "n": n,
        "metric_a": ma,
        "metric_b": mb,
        "diff": ma - mb,
        "lo": float(np.quantile(dd, alpha)),
        "hi": float(np.quantile(dd, 1 - alpha)),
        "a_lo": float(np.quantile(a_s, alpha)),
        "a_hi": float(np.quantile(a_s, 1 - alpha)),
        "b_lo": float(np.quantile(b_s, alpha)),
        "b_hi": float(np.quantile(b_s, 1 - alpha)),
        "p_value": max(min(p, 1.0), 1.0 / dd.size),
        "test": f"paired bootstrap ({dd.size} resamples)",
    }


def bootstrap_ci(metric: Callable[[np.ndarray], float], n: int, clusters: Sequence | None = None,
                 n_boot: int = 2000, seed: int = 0, conf: float = 0.95) -> tuple[float, float]:
    res = bootstrap_paired(lambda idx: (metric(idx), 0.0), n, clusters, n_boot, seed, conf)
    return res.get("lo", float("nan")), res.get("hi", float("nan"))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adj = np.full(m, np.nan)
    running = 0.0
    valid = int(np.sum(~np.isnan(p)))
    for rank, i in enumerate(order):
        if np.isnan(p[i]):
            continue
        running = max(running, min(1.0, (valid - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


# --------------------------------------------------------------------- repeated attempts


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n attempts with c successes (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def pass_hat_k(n: int, c: int, k: int) -> float:
    """pass^k: probability that k attempts all succeed (Yao et al., tau-bench, 2024)."""
    if k > n:
        return float("nan")
    return math.comb(c, k) / math.comb(n, k)


# --------------------------------------------------------------------- tournaments


def elo_from_score(s: float) -> float:
    """Elo difference implied by an expected score s in (0, 1)."""
    s = min(max(s, 1e-6), 1 - 1e-6)
    return -400.0 * math.log10(1.0 / s - 1.0)


def bradley_terry(n_players: int, outcomes: Sequence[tuple[int, int, float]], prior: float = 0.5,
                  iters: int = 2000, tol: float = 1e-10) -> np.ndarray:
    """Bradley-Terry strengths on the Elo scale (mean 0).

    outcomes: (i, j, s) with s the score of i against j (1 win, 0.5 draw, 0 loss).
    `prior` adds that many virtual draws between every pair so that a player who lost
    every game keeps a finite rating. Fitted with Hunter's MM algorithm (2004).
    """
    w = np.zeros(n_players)
    games = np.zeros((n_players, n_players))
    for i, j, s in outcomes:
        w[i] += s
        w[j] += 1.0 - s
        games[i, j] += 1
        games[j, i] += 1
    if prior > 0:
        off = ~np.eye(n_players, dtype=bool)
        games = games + 2 * prior * off
        w = w + prior * (n_players - 1)
    p = np.ones(n_players)
    for _ in range(iters):
        denom = np.array([np.sum(games[i] / (p[i] + p)) - games[i, i] / (2 * p[i])
                          for i in range(n_players)])
        new = np.where(denom > 0, w / np.where(denom > 0, denom, 1), p)
        new = new / np.exp(np.mean(np.log(np.maximum(new, 1e-300))))
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    elo = 400.0 * np.log10(np.maximum(p, 1e-300))
    return elo - elo.mean()


def bradley_terry_ci(n_players: int, outcomes: Sequence[tuple[int, int, float]], n_boot: int = 500,
                     seed: int = 0, conf: float = 0.95) -> dict:
    base = bradley_terry(n_players, outcomes)
    rng = np.random.default_rng(seed)
    outs = list(outcomes)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(outs), len(outs))
        boots.append(bradley_terry(n_players, [outs[i] for i in idx]))
    b = np.asarray(boots)
    alpha = (1 - conf) / 2
    return {"elo": base.tolist(), "lo": np.quantile(b, alpha, axis=0).tolist(),
            "hi": np.quantile(b, 1 - alpha, axis=0).tolist()}


# --------------------------------------------------------------------- correlations


def rankdata(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (like scipy.stats.rankdata)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    sx = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return pearson(rankdata(np.asarray(x)), rankdata(np.asarray(y)))
