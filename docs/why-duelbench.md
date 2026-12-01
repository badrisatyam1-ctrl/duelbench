# Why duelbench, and what it adds

## The question it answers

Most evaluation tools answer *"what is this model's score on this benchmark?"*. The question people actually
need answered is usually different: **is A better than B on this task, by how much, and how sure can we be?**
Choosing between two models, two quantisations, two prompts or a fine-tune and its base; checking a claim
that a method "improves by 1.5 points".

Two scores side by side do not answer it. On 200 questions, 60% against 56% looks like a win; the paired
test on those same items gives p = 0.22, and the gap would need about 780 items to be detected reliably (the
worked example is in [statistics.md](statistics.md#a-worked-example)). duelbench is built around that
comparison: it runs every contestant on exactly the same items, records every answer, and ends each comparison
with a verdict that says either who wins, or that the data cannot tell, and how many items it would take.

## What already exists

An honest map, as of late 2026. duelbench is not the first tool to do any single one of these things.

| Need | Existing tools |
|---|---|
| reproduce official benchmark numbers for LLMs | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), [lighteval](https://github.com/huggingface/lighteval), [Inspect](https://github.com/UKGovernmentBEIS/inspect_ai) (which also supports epochs and clustered standard errors), [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) for multimodal models |
| large agent benchmarks in containers | [Harbor](https://github.com/harbor-framework/harbor) (Terminal-Bench, SWE-bench) |
| paired statistics on results you already have | [evalci](https://arxiv.org/abs/2607.04429), [errorbars](https://pypi.org/project/errorbars/) (reads lm-eval and Inspect logs), [evalconfidence](https://pypi.org/project/evalconfidence/) (a layer over Inspect) |
| paired comparison of two evaluation runs, inside an evaluation framework | NVIDIA NeMo Evaluator's [`nel compare`](https://docs.nvidia.com/nemo/evaluator/latest/tutorials/compare) (McNemar test, with an "inconclusive" verdict) |
| models playing each other | [Kaggle Game Arena](https://blog.google/technology/ai/kaggle-game-arena/) (chess, poker, Werewolf), [TextArena](https://arxiv.org/abs/2504.11442) (text games, TrueSkill ratings) |

The statistical method itself comes from the literature (Miller, 2024, *Adding Error Bars to Evals*;
Wang, 2025, *Measuring all the noises of LLM evals*; see [statistics.md](statistics.md#references)). duelbench
does not invent new statistics.

## What duelbench adds

1. **One paired analysis across kinds of AI.** Tasks build typed requests (generate, classify, embed,
   predict) instead of talking to a model, and every adapter answers them natively or by emulation. A ResNet,
   a zero-shot CLIP and a vision-language chat model are compared on the *same* photos; a sentence-embedding
   model against an API's embeddings; a coding-agent CLI against a tool-calling loop on the same hidden tests;
   any other system through a Python function (`py:`) or a program speaking JSON (`cmd:`). The tools above
   are organised by model family. Studies comparing specialised and generalist models on the same items exist
   (for example on ImageNet, [arXiv:2603.06578](https://arxiv.org/abs/2603.06578)), but each builds its own
   one-off pipeline; we have not found a general harness that does it.
2. **Running and judging in one tool, with the safeguards on by default.** The same items for everyone,
   guaranteed by construction; seeded subsets, stratified when the data has classes or categories, never
   "the first N"; errors scored as failures and listed apart; standard errors clustered when items are
   related; all p-values of a run adjusted together; the minimum detectable effect and the number of items
   needed written into the verdict sentence; with repeated attempts, the share of variance due to the model's
   own randomness, pass@k and pass^k.
3. **Checks on the task, not only on the models.** `duel check` runs an oracle (it must score 100%) and a
   random contestant (it must stay at chance). A task whose scorer rejects correct answers or accepts
   anything is caught before any model is run.
4. **Your own data in two files.** A `task.yaml` and a `data.jsonl`: private items are the most reliable
   protection against training-set contamination, and the comparison that matters is usually on your data.
5. **The same statistics on other tools' results.** `duel import` takes per-item scores from any harness
   (lm-evaluation-harness and Inspect logs, Harbor runs) and produces the same paired report.

## What it is not

- **Not a leaderboard** and not a way to reproduce official numbers: use the reference harnesses for that.
  Prompts in the catalog follow the reference implementations but absolute scores can differ from published
  ones; comparisons between contestants run with the same harness are the robust part.
- **The catalog is a convenience, not the contribution.** It wraps public benchmarks so a duel can start in
  one command. Several are saturated for frontier models (GSM8K, ARC-Challenge, HumanEval+; GPQA Diamond is
  close), and public items may have been seen in training. The two agent tasks are small demonstrations of the
  formats (6 and 40 items). Large agent benchmarks belong in their own harnesses, then in `duel import`.
- **Not a human-preference arena.** Pairwise comparisons are made by an LLM judge, with position swapping
  and a self-preference warning, not by people.

## Uses for researchers

- **Checking a claimed improvement.** Run both systems on the same items, or import their per-item results,
  and read the Holm-adjusted verdict and the minimum detectable effect. A "no clear difference" verdict with
  its MDE is a reportable result.
- **Planning an evaluation.** Run 100 items first; the report gives the gap this many items can detect and
  how many would settle the observed gap. Decide from that whether to run more items or more epochs (the
  noise decomposition says which is cheaper).
- **Cross-paradigm comparisons.** Specialised classifiers against generalist models on the same items
  (`imagenet_v2` with `timm:`, `clip:` and a vision chat model), embeddings from different families, agents
  of different designs.
- **Inference settings.** The same model under two quantisations, two thinking budgets, two serving stacks:
  the paired design is exactly suited to small, real differences.
- **Measuring non-determinism.** Repeated attempts on APIs that offer no temperature control, and the share
  of the variance they contribute.
- **Benchmark design.** Per-item records make it easy to measure how correlated two models are, how many
  items discriminate between them, and how much clustering widens the intervals.

## What you can share

A run folder is a complete record: the exact command, the duelbench version, the machine, each contestant's
configuration (and for Ollama the weights' digest), the selected item ids, the prompts as sent, every reply,
every score, and the report. Sharing it lets someone else recompute every number (`duel report`) or rerun
the same items. For datasets that ask not to be published (GPQA, HLE), the reports show item ids only.

## Status

Version 0.1, alpha: formats may still change. The statistics are tested against known values, the adapters
against mocked servers, the macOS sandbox (Seatbelt) by probes for network, file and home-folder access; the
Docker sandbox tests (`pytest -m docker`) run in continuous integration. The known limitations are listed in
[debugging.md](debugging.md#known-limitations-and-sharp-edges).
