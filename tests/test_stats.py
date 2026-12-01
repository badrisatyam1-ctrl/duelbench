import math

import numpy as np
import pytest

from duelbench import stats


def test_wilson_known_value():
    lo, hi = stats.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)


def test_binomial_two_sided():
    assert stats.binom_two_sided(0, 5) == pytest.approx(0.0625)
    assert stats.binom_two_sided(2, 10) == pytest.approx(0.109375)
    assert stats.binom_two_sided(5, 10) == 1.0
    assert stats.binom_two_sided(0, 0) == 1.0


def test_student_t():
    assert stats.t_ppf(0.975, 10) == pytest.approx(2.2281, abs=1e-4)
    assert stats.t_ppf(0.975, 1) == pytest.approx(12.706, abs=1e-3)
    assert stats.t_sf(2.2281, 10) == pytest.approx(0.025, abs=1e-4)
    assert stats.t_ppf(0.975, math.inf) == pytest.approx(1.95996, abs=1e-5)


def test_mean_ci_binary_uses_wilson_and_continuous_uses_t():
    b = stats.mean_ci([1, 0, 1, 1, 0, 1, 1, 1, 0, 1])
    assert b["interval"] == "Wilson" and b["mean"] == 0.7
    c = stats.mean_ci([1.0, 2.0, 3.0, 4.0])
    assert c["interval"] == "t"
    assert c["hi"] - c["mean"] == pytest.approx(stats.t_ppf(0.975, 3) * np.std([1, 2, 3, 4], ddof=1) / 2)


def test_singleton_clusters_equal_classical_se():
    x = [0.2, 0.5, 0.9, 0.4, 0.7]
    a = stats.mean_ci(x)
    b = stats.mean_ci(x, clusters=list("abcde"))
    assert b["se"] == pytest.approx(a["se"])


def test_clustering_widens_correlated_items():
    x = [1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    groups = ["a", "a", "a", "b", "b", "b", "c", "c", "c", "d", "d", "d"]
    assert stats.mean_ci(x, groups)["se"] > stats.mean_ci(np.array(x, float) + 1e-9)["se"]


def test_paired_mcnemar_and_identical():
    a = [1] * 8 + [0] * 12
    b = [0] * 8 + [0] * 12
    r = stats.paired(a, b)
    assert r["test"] == "McNemar exact"
    assert r["p_value"] == pytest.approx(2 * 0.5**8)
    assert r["wins_a"] == 8 and r["wins_b"] == 0 and r["ties"] == 12
    same = stats.paired([1, 0, 1], [1, 0, 1])
    assert same["diff"] == 0 and same["p_value"] == 1.0


def test_paired_continuous_and_mde():
    rng = np.random.default_rng(0)
    base = rng.normal(size=200)
    r = stats.paired(base + 0.5, base + rng.normal(scale=0.1, size=200))
    assert r["test"] == "paired t" and r["p_value"] < 1e-10
    assert r["mde"] == pytest.approx((stats.Z95 + stats.Z80) * r["se"])


def test_pass_at_k():
    assert stats.pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert stats.pass_at_k(10, 3, 10) == 1.0
    assert stats.pass_at_k(10, 0, 5) == 0.0
    assert stats.pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_bradley_terry_two_players():
    outcomes = [(0, 1, 1.0)] * 80 + [(0, 1, 0.0)] * 20
    elo = stats.bradley_terry(2, outcomes, prior=0.0)
    assert elo[0] - elo[1] == pytest.approx(400 * math.log10(4), rel=1e-3)
    assert stats.elo_from_score(0.8) == pytest.approx(400 * math.log10(4), rel=1e-6)


def test_spearman_and_rankdata():
    assert stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert stats.rankdata(np.array([3, 1, 3])).tolist() == [2.5, 1.0, 2.5]


def test_variance_components():
    m = np.array([[1, 1], [0, 0], [1, 0], [0, 1]], float)
    v = stats.variance_components(m)
    assert v["epochs"] == 2 and 0 < v["prediction_noise_share"] <= 1


def test_bootstrap_is_reproducible():
    x = np.arange(50, dtype=float)
    y = x + np.random.default_rng(1).normal(size=50)

    def metric(idx):
        return float(np.mean(x[idx])), float(np.mean(y[idx]))

    a = stats.bootstrap_paired(metric, 50, n_boot=300, seed=3)
    b = stats.bootstrap_paired(metric, 50, n_boot=300, seed=3)
    assert a == b and a["lo"] <= a["diff"] <= a["hi"]


def test_bonett_price_interval_for_paired_binary():
    a, b = [1] * 12, [0] * 12  # perfect separation: the interval must not collapse to a point
    r = stats.paired(a, b)
    assert r["interval"] == "Bonett-Price" and r["hi"] <= 1.0 and 0.5 < r["lo"] < 1.0
    # n12 = 15, n21 = 5, n = 60: the formula of Bonett & Price (2012), computed by hand
    a = [1] * 15 + [0] * 5 + [1] * 20 + [0] * 20
    b = [0] * 15 + [1] * 5 + [1] * 20 + [0] * 20
    r = stats.paired(a, b)
    p12, p21 = 16 / 62, 6 / 62
    half = 1.959964 * ((p12 + p21 - (p12 - p21) ** 2) / 62) ** 0.5
    assert r["lo"] == pytest.approx(p12 - p21 - half, abs=1e-6) and r["hi"] == pytest.approx(p12 - p21 + half, abs=1e-6)


def test_game_score_intervals_stay_between_0_and_1():
    from duelbench.report.results import versus_results

    rows = [{"task": "g", "a": "x", "b": "y", "sample_id": str(i // 2), "score_a": s, "winner": "A"}
            for i, s in enumerate([1, 1, 1, 1, 0, 0, 0.5, 0.5])]
    pair = versus_results("g", rows, ["x", "y"])["pairs"][0]
    assert 0.0 <= pair["lo"] <= pair["score_a"] <= pair["hi"] <= 1.0
