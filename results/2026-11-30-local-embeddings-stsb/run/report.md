# Duel: nomic vs embeddinggemma vs minilm

Run of 2026-11-30T14:16:03 · duelbench 0.1.0 · status **complete** · 10.4 s

## Verdicts

- **No clear difference** between nomic and embeddinggemma on stsb: 84.2 vs 84.9 (-0.6, 95% CI [-1.9, +0.6]; p = 0.35; 1379 items).
- **nomic beats minilm** on stsb: 84.2 vs 82.0 (+2.2, 95% CI [+1.0, +3.3]; p = 0.002, paired bootstrap (2000 resamples), Holm-adjusted; 1379 items).
- **embeddinggemma beats minilm** on stsb: 84.9 vs 82.0 (+2.8, 95% CI [+1.3, +4.3]; p = 0.002, paired bootstrap (2000 resamples), Holm-adjusted; 1379 items).

## stsb

How well the cosine similarity of two sentence embeddings follows human similarity ratings (0 to 5, rescaled), measured by Spearman's rank correlation.

*source: https://huggingface.co/datasets/sentence-transformers/stsb · license: see the dataset card · 1379 of 1379 items*

| Contestant | spearman x100 [95% CI] | n | errors | invalid | truncated | median latency | out tokens | decode tok/s | wall time |
|---|---|---|---|---|---|---|---|---|---|
| nomic | 84.2 [82.3, 85.9] | 1379 | 0 | – | 0% | 96 ms | – | – | 1.4 s |
| embeddinggemma | 84.9 [83.0, 86.4] | 1379 | 0 | – | 0% | 212 ms | – | – | 620 ms |
| minilm | 82.0 [79.8, 84.0] | 1379 | 0 | – | 0% | 25 ms | – | – | 1.4 s |

**nomic vs embeddinggemma**: -0.6 [-1.9, +0.6], p 0.35 (raw 0.35, paired bootstrap (2000 resamples)) → no clear difference.

**nomic vs minilm**: +2.2 [+1.0, +3.3], p 0.002 (raw < 0.001, paired bootstrap (2000 resamples)) → nomic is better.

**embeddinggemma vs minilm**: +2.8 [+1.3, +4.3], p 0.002 (raw 0.001, paired bootstrap (2000 resamples)) → embeddinggemma is better.

## Setup

- **nomic**: backend=ollama, name=nomic-embed-text, host=http://ollama:11434, family=nomic-bert, parameter_size=137M, quantization_level=F16, format=gguf, digest=0a109f422b47
- **embeddinggemma**: backend=ollama, name=embeddinggemma:300m, host=http://ollama:11434, family=gemma3, parameter_size=307.58M, quantization_level=BF16, format=gguf, digest=85462619ee72
- **minilm**: backend=st, name=sentence-transformers/all-MiniLM-L6-v2, device=cpu, batch_size=32, device_name=Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz, load_s=7.0, params_m=22.7

Machine: Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz (8 threads), 7.3 GB, Linux 7.0.0-43-generic, Python 3.12.16; accelerators: none.
Model calls: 0 new, 4137 from cache.

Reproduce:

```bash
duel run /duels/embeddings-stsb.yaml --name fondateur-embeddings-stsb --out runs -q
```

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

