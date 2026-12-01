# Duel: resnet50 vs clip vs qwen3.5-0.8b

Run of 2026-11-30T14:16:46 · duelbench 0.1.0 · status **complete** · 87.4 min

## Verdicts

- **resnet50 beats clip** on imagenet_v2: 68.6% vs 52.7% (+15.9 points, 95% CI [+12.7, +19.0]; p < 0.001, McNemar exact, Holm-adjusted; 1000 items). Item by item: resnet50 better on 219, clip better on 60, equal on 721.
- **resnet50 beats qwen3.5-0.8b** on imagenet_v2: 68.6% vs 28.0% (+40.6 points, 95% CI [+36.9, +44.1]; p < 0.001, McNemar exact, Holm-adjusted; 1000 items). Item by item: resnet50 better on 455, qwen3.5-0.8b better on 49, equal on 496.
- **clip beats qwen3.5-0.8b** on imagenet_v2: 52.7% vs 28.0% (+24.7 points, 95% CI [+21.0, +28.3]; p < 0.001, McNemar exact, Holm-adjusted; 1000 items). Item by item: clip better on 324, qwen3.5-0.8b better on 77, equal on 599.

## imagenet_v2

A fresh test set collected like the original ImageNet validation set; models typically lose 10 to 15 points compared with ImageNet, which measures how well they generalise.

*source: https://huggingface.co/datasets/vaishaal/ImageNetV2 · license: MIT · 1000 of 10000 items · chance level 0%*

> Vision-language chat models answer by letter when there are at most 26 classes; with more, they are asked to name the object as precisely as they can, and the name is matched to the classes by words (then spelling). This favours specialised classifiers: a chat model that answers 'fish' or 'dog' loses an item whose class is a species or a breed.

| Contestant | top-1 accuracy [95% CI] | n | errors | invalid | truncated | median latency | out tokens | decode tok/s | wall time |
|---|---|---|---|---|---|---|---|---|---|
| resnet50 | 68.6% [65.7, 71.4] | 1000 | 0 | – | 0% | 148 ms | – | – | 1.1 s |
| clip | 52.7% [49.6, 55.8] | 1000 | 0 | – | 0% | 108 ms | – | – | 560 ms |
| qwen3.5-0.8b | 28.0% [25.3, 30.9] | 1000 | 1 | – | 0% | 4.0 s | 3 | – | 87.3 min |

Secondary metrics (means):

| Contestant | top5 |
|---|---|
| resnet50 | 86.8% |
| clip | 81.7% |
| qwen3.5-0.8b | 38.9% |
- qwen3.5-0.8b: 1 errors (scored 0), first: `qwen3.5-0.8b: HTTP 400: {"error":{"code":400,"message":"request (4122 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"excee`

**resnet50 vs clip**: +15.9 pts [+12.7, +19.0], p < 0.001 (raw < 0.001, McNemar exact) → resnet50 is better.
Correlation between the two contestants' item scores: 0.46.

<details><summary>resnet50 right, clip wrong: 219 items (first 3 shown)</summary>

**6/f5bc92b3e594b3f0cb9929fc10490c640dd71c4e** — target: `n01498041`

```text
[1 image(s)]

```
- winner's answer: `stingray`
- loser's answer: `eel`

**25/2bdca7a45ba443b0d20a22b3f5c3768fb9790618** — target: `n01629819`

```text
[1 image(s)]

```
- winner's answer: `fire salamander`
- loser's answer: `smooth newt`

**27/3bf19ae6cec1bf4e08f9b84fc77058d51e9750d2** — target: `n01631663`

```text
[1 image(s)]

```
- winner's answer: `newt`
- loser's answer: `smooth newt`

</details>

<details><summary>clip right, resnet50 wrong: 60 items (first 3 shown)</summary>

**74/1d325c2b49420e6b2fe61de3ed139b4ad20f7d37** — target: `n01773797`

```text
[1 image(s)]

```
- winner's answer: `European garden spider`
- loser's answer: `yellow garden spider`

**80/6441a1ca5bea2b5c3b6340c9f4e4cdbff00c3c96** — target: `n01795545`

```text
[1 image(s)]

```
- winner's answer: `black grouse`
- loser's answer: `dog sled`

**118/be99c1ad97de4b32d7a4a3604bfed9fc3cd38ac0** — target: `n01978287`

```text
[1 image(s)]

```
- winner's answer: `Dungeness crab`
- loser's answer: `American lobster`

</details>

**resnet50 vs qwen3.5-0.8b**: +40.6 pts [+36.9, +44.1], p < 0.001 (raw < 0.001, McNemar exact) → resnet50 is better.
Correlation between the two contestants' item scores: 0.19.

<details><summary>resnet50 right, qwen3.5-0.8b wrong: 455 items (first 3 shown)</summary>

**0/58fbc3e79ef15162b7726de04e98c90bb91a3055** — target: `n01440764`

```text
[1 image(s)]

```
- winner's answer: `tench`
- loser's answer: `harp`

**1/9ff1575e93c4fd785e1565e964bbe829712959e2** — target: `n01443537`

```text
[1 image(s)]

```
- winner's answer: `goldfish`
- loser's answer: `snoek fish`

**4/be6dee1d0ae696dfe8f5be894bf2115dfa7805b4** — target: `n01494475`

```text
[1 image(s)]

```
- winner's answer: `hammerhead shark`
- loser's answer: `tiger shark`

</details>

<details><summary>qwen3.5-0.8b right, resnet50 wrong: 49 items (first 3 shown)</summary>

**3/d4bbd61a1a54b47db14b3762758a1c6cbf0de018** — target: `n01491361`

```text
[1 image(s)]

```
- winner's answer: `tiger shark`
- loser's answer: `hammerhead shark`

**33/daf62196ba4bdcfa518b5834ada66dbb7ad7c87f** — target: `n01664065`

```text
[1 image(s)]

```
- winner's answer: `loggerhead sea turtle`
- loser's answer: `shield`

**96/33b7cbdda161923aae81d23fdb738787bf136c57** — target: `n01843383`

```text
[1 image(s)]

```
- winner's answer: `toucan`
- loser's answer: `hornbill`

</details>

**clip vs qwen3.5-0.8b**: +24.7 pts [+21.0, +28.3], p < 0.001 (raw < 0.001, McNemar exact) → clip is better.
Correlation between the two contestants' item scores: 0.25.

<details><summary>clip right, qwen3.5-0.8b wrong: 324 items (first 3 shown)</summary>

**0/58fbc3e79ef15162b7726de04e98c90bb91a3055** — target: `n01440764`

```text
[1 image(s)]

```
- winner's answer: `tench`
- loser's answer: `harp`

**1/9ff1575e93c4fd785e1565e964bbe829712959e2** — target: `n01443537`

```text
[1 image(s)]

```
- winner's answer: `goldfish`
- loser's answer: `snoek fish`

**4/be6dee1d0ae696dfe8f5be894bf2115dfa7805b4** — target: `n01494475`

```text
[1 image(s)]

```
- winner's answer: `hammerhead shark`
- loser's answer: `tiger shark`

</details>

<details><summary>qwen3.5-0.8b right, clip wrong: 77 items (first 3 shown)</summary>

**3/d4bbd61a1a54b47db14b3762758a1c6cbf0de018** — target: `n01491361`

```text
[1 image(s)]

```
- winner's answer: `tiger shark`
- loser's answer: `hammerhead shark`

**6/f5bc92b3e594b3f0cb9929fc10490c640dd71c4e** — target: `n01498041`

```text
[1 image(s)]

```
- winner's answer: `stingray`
- loser's answer: `eel`

**25/2bdca7a45ba443b0d20a22b3f5c3768fb9790618** — target: `n01629819`

```text
[1 image(s)]

```
- winner's answer: `fire salamander`
- loser's answer: `smooth newt`

</details>

## Setup

- **resnet50**: backend=timm, name=resnet50.a1_in1k, device=cpu, batch_size=32, device_name=Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz, load_s=3.03, params_m=25.6
- **clip**: backend=clip, name=openai/clip-vit-base-patch32, device=cpu, batch_size=32, device_name=Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz, load_s=2.62, params_m=151.3
- **qwen3.5-0.8b**: backend=ollama, name=qwen3.5:0.8b, host=http://ollama:11434, family=qwen35, parameter_size=752.39M, quantization_level=Q8_0, format=gguf, digest=de63045f2975

Machine: Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz (8 threads), 7.3 GB, Linux 7.0.0-43-generic, Python 3.12.16; accelerators: none.
Model calls: 999 new, 2000 from cache.

Reproduce:

```bash
duel run /duels/vision-imagenetv2.yaml --name fondateur-vision-imagenetv2 --out runs -q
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

