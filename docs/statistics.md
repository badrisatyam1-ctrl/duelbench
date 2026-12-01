# Statistics

duelbench's job is to say whether a difference between contestants is real. This page lists what is
computed and why. All of it lives in `src/duelbench/stats.py` (numpy only) and `src/duelbench/report/results.py`.

## The population view

A benchmark's items are treated as a sample from a larger population of similar items (Miller, 2024). A score
of 71% on 200 items is an estimate of the score on that population, with an uncertainty that shrinks with the
number of items, not with the number of runs. This is why a model that "wins" by two points on 200 items has
usually not won anything.

## One contestant

Per item, the score is the average over epochs (1 when `--epochs` is not used).

| Situation | Interval |
|---|---|
| binary scores, independent items | Wilson score interval (good coverage near 0% and 100%, unlike the normal approximation) |
| other scores, independent items | mean ± t(0.975, n−1) · s/√n |
| items in groups (`Sample.group`) | clustered standard error, CR1: SE² = G/(G−1) · Σ_g (Σ_{i∈g} (x_i − x̄))² / n², with G−1 degrees of freedom |
| corpus-level metric (Spearman, WER) | percentile bootstrap, 2,000 resamples of items (of groups when there are groups) |

Groups matter when items are correlated: several questions on the same passage, several test inputs of the same
ARC puzzle, the two sides of the same game opening. Ignoring them makes intervals too narrow, sometimes by a
factor of 2 or 3 (Miller, 2024).

## Two contestants

Every contestant answers the same items, so comparisons are **paired**: they work on the per-item differences
d_i = a_i − b_i. Item difficulty cancels out, which makes the comparison far more sensitive than comparing two
independent intervals (if the two intervals overlap, the difference can still be significant).

| Scores | Test | Interval of the difference |
|---|---|---|
| binary, independent items | exact McNemar test: a two-sided binomial test on the discordant items (A right and B wrong, or the reverse) | Bonett-Price adjusted interval for paired proportions (stays within ±100 points, never collapses to a point) |
| continuous or grouped | paired t-test on d_i, with a clustered SE when there are groups | d̄ ± t · SE(d) |
| corpus-level metric | paired bootstrap: items (or groups) are resampled with the same indices for both contestants; p = 2·min(P(Δ* ≤ 0), P(Δ* ≥ 0)) | percentile interval of Δ* |

The report also gives the win/tie/loss counts per item and the correlation between the two contestants' item
scores (a high correlation is what makes pairing pay off).

**Minimum detectable effect.** With a 5% two-sided test and 80% power, the smallest true difference these items
can reliably detect is MDE ≈ (z₀.₉₇₅ + z₀.₈₀) · SE(d) ≈ 2.8 · SE(d). When the verdict is "no clear difference",
the report states the MDE and the number of items that would be needed to detect the observed gap,
n · (MDE / |d̄|)².

## A worked example

Two contestants answer the same 200 questions. A gets 120 right (60%), B gets 112 (56%).

**Looked at separately**, the Wilson intervals are A [53.1, 66.5] and B [49.1, 62.7]. They overlap, which says
little either way.

**Looked at item by item**:

| | B right | B wrong |
|---|---|---|
| **A right** | 100 | 20 |
| **A wrong** | 12 | 68 |

The 168 items where they agree (both right or both wrong) carry no information about which is better. The
32 where they disagree do: A wins 20, B wins 12. If A and B were equally good, each of those 32 would be a
coin toss; 20 or more heads (or 12 or fewer) out of 32 happens with probability p = 0.22 (exact McNemar test).
That is not unusual enough to call.

The standard error of the difference, computed from the per-item differences, is 2.8 points; treating the
two scores as independent would give 4.9 points. Pairing removes the variation due to item difficulty, which
is why it detects smaller gaps. The minimum detectable effect is 2.8 × 2.8 ≈ 7.9 points, and about
200 × (7.9 / 4)² ≈ 781 items would be needed to detect a true 4-point gap reliably. The report says:

> **No clear difference** between A and B on my_task: 60.0% vs 56.0% (+4.0 points, 95% CI [-1.7, +9.6];
> p = 0.22; 200 items). With 200 items, only gaps larger than about ±7.9 points are reliably detectable; about
> 781 items would be needed to settle a gap of 4.0 points. Item by item: A better on 20, B better on 12, equal
> on 168.

Had the split been 30 against 12 (A at 65%), p would be 0.008 and the verdict "A beats B".

## Many comparisons

Comparing several contestants on several tasks multiplies the chances of a false "win". All p-values of a run
(every pair, every task, every judge comparison and game pairing) are adjusted together with the Holm method,
which controls the family-wise error rate without assuming independence. A verdict is called when the adjusted
p-value is below 0.05.

## Repeated attempts

With `--epochs K`, each item is answered K times (each attempt is cached separately).

- The main score averages the attempts per item, which removes most of the sampling noise from the comparison
  (Wang, 2025).
- **Variance components**: the variance of item means is split into data noise (which items) and prediction
  noise (the model's randomness, σ²_within / K). A large prediction-noise share means more epochs are a cheap
  way to narrower intervals; a small one means only more items help.
- For binary scores: **pass@k**, the probability that at least one of k attempts succeeds, with the unbiased
  estimator 1 − C(n−c, k) / C(n, k) (Chen et al., 2021), and **pass^k**, the probability that all k attempts
  succeed, C(c, k) / C(n, k), a measure of reliability used for agents (Yao et al., 2024).

Note that most APIs are not deterministic even at temperature 0, and some current models no longer accept a
temperature at all; epochs measure this instead of hiding it.

## Judges

LLM judges are used for open answers (SimpleQA, HLE, your own `scorer: judge`). Known biases (Zheng et al., 2023)
and the counter-measures:

- **position bias**: a pairwise comparison is asked twice with the answers swapped; if the verdict flips, it
  counts as a tie, and the report gives the share of consistent verdicts;
- **verbosity bias**: the default instructions state that length is not quality;
- **self-preference**: the report warns when the judge is also a contestant.

Pairwise preferences are summarised as a win rate (ties count ½) with its interval, and tested with a sign
test on the decisive comparisons.

## Games

Each opening is played twice with the sides swapped, so first-move advantage cancels out. The score is
wins + ½ draws, with an interval clustered by opening. The Elo difference implied by a score s is
−400 · log₁₀(1/s − 1). With more than two contestants, Bradley-Terry strengths are fitted with Hunter's MM
algorithm (2004), with one virtual draw per pair for stability, and bootstrapped for intervals.

## Choosing items

`--limit N` draws a seeded random subset, stratified by class or category when the task defines one, then keeps
the dataset order. It never takes "the first N": many datasets are sorted (by class, by subject, by difficulty)
and their first items are not representative. For classification tasks the report warns when a subset covers
less than half of the classes it could cover.

## Where each number is computed

The formulas live in [`stats.py`](../src/duelbench/stats.py) (numpy and the standard library only, so the
code reads like the formulas); [`report/results.py`](../src/duelbench/report/results.py) decides which
formula applies and assembles `results.json`.

| Number in the report | Function |
|---|---|
| score and interval of one contestant | `results.task_results` → `stats.mean_ci` (→ `wilson`, or `_clustered_var` + `t_ppf`) |
| corpus metric and its interval | `results.corpus_value` + `stats.bootstrap_ci` |
| difference, interval, p-value, MDE, items needed, win/tie/loss, correlation | `stats.paired` (McNemar via `binom_two_sided`, Bonett-Price, or paired t) |
| corpus-metric comparison | `stats.bootstrap_paired` |
| Holm-adjusted p-values | `stats.holm`, applied once over the whole run in `results.compute` |
| verdict | `results.verdict` (adjusted p < 0.05 and the sign of the difference) |
| verdict sentence | `report/fmt.sentence` |
| noise decomposition | `stats.variance_components` |
| pass@k, pass^k | `stats.pass_at_k`, `stats.pass_hat_k` |
| judge preferences | `results.pairwise_results` |
| games, Elo, Bradley-Terry | `results.versus_results` → `stats.elo_from_score`, `stats.bradley_terry_ci` |

The choices that are easy to miss (the Holm family is the whole run, the MDE is computed before adjustment,
epochs at temperature 0 measure nothing on deterministic backends...) are listed in
[debugging.md](debugging.md#known-limitations-and-sharp-edges).

## What these numbers do not tell

- They generalise to *similar items*, not to other tasks, other prompts or other domains.
- They cannot detect contamination: a model may have seen public test items during training. Prefer recent
  items (AIME 2026 over AIME 2025), private items (your own tasks), or both.
- Prompt and parsing choices change scores. duelbench uses the reference implementations' prompts and reports
  unreadable answers separately, but other harnesses may give different absolute numbers; comparisons between
  contestants run with the same harness are the robust part.
- Timings are those of your machine, with its load at the time; contestants sharing the machine run one after
  the other so they do not disturb each other.

## References

- E. Miller, *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*, arXiv:2411.00640, 2024.
- S. Wang, *Measuring all the noises of LLM evals*, arXiv:2512.21326, 2025.
- Q. McNemar, *Note on the sampling error of the difference between correlated proportions or percentages*, Psychometrika 12, 1947.
- E. B. Wilson, *Probable inference, the law of succession, and statistical inference*, JASA 22, 1927.
- S. Holm, *A simple sequentially rejective multiple test procedure*, Scandinavian Journal of Statistics 6, 1979.
- A. C. Cameron, D. L. Miller, *A Practitioner's Guide to Cluster-Robust Inference*, Journal of Human Resources 50, 2015.
- B. Efron, R. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.
- M. Chen et al., *Evaluating Large Language Models Trained on Code*, arXiv:2107.03374, 2021 (pass@k).
- S. Yao et al., *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains*, arXiv:2406.12045, 2024 (pass^k).
- L. Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, NeurIPS 2023.
- D. R. Hunter, *MM algorithms for generalized Bradley-Terry models*, Annals of Statistics 32, 2004.
- D. G. Bonett, R. M. Price, *Adjusted Wald confidence interval for a difference of binomial proportions based on paired data*, Journal of Educational and Behavioral Statistics 37, 2012.
