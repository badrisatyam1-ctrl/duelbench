# duelbench

**Any AI against any other, on the same items, with statistics that say who really wins.**

A head-to-head benchmark to compare AI models: LLMs (local with Ollama, llama.cpp or vLLM, or through an
API), vision models, embedding models, agents, small specialised networks, your own Python
function. If it can answer, it can duel. duelbench is made for the comparisons between
AIs of different kinds, on the hardware you actually own, and for results anyone can check.

[![ci](https://github.com/cyyyp100/duelbench/actions/workflows/ci.yml/badge.svg)](https://github.com/cyyyp100/duelbench/actions/workflows/ci.yml) ![license: MIT](https://img.shields.io/badge/license-MIT-blue) ![python: 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) ![status: alpha](https://img.shields.io/badge/status-alpha-orange) ![local AI first](https://img.shields.io/badge/local%20AI-first-blueviolet) [![results: welcome](https://img.shields.io/badge/results-welcome-brightgreen)](https://github.com/cyyyp100/duelbench/blob/main/results/README.md) [![PRs: welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/cyyyp100/duelbench/blob/main/CONTRIBUTING.md)

[Quick start](#quick-start) · [Community results](https://github.com/cyyyp100/duelbench/blob/main/results/README.md) · [Let's test them together](#lets-test-them-together) · [Documentation](https://github.com/cyyyp100/duelbench/blob/main/docs/README.md)

```text
$ duel run -t examples/tasks/capitals -m oracle -m "lookup=py:examples/models/keyword_classifier.py:Echo"

capitals (accuracy, 12 items)
 contestant   score [95% CI]         errors   median latency
 oracle       100.0% [75.8, 100.0]   0        –
 lookup       8.3% [1.5, 35.4]       0        0 ms
  oracle − lookup: +91.7 pts [+49.3, +100.0], p < 0.001 → oracle is better
```

(This example from `examples/` needs no model. Swap the contestants for `ollama:qwen3:1.7b`,
`openai:gpt-5-mini`, `timm:resnet50.a1_in1k`... and the task for one of the catalog.)

duelbench runs every contestant on exactly the same items, records every answer, and compares them
*item by item*: confidence intervals, exact paired tests, multiple-comparison correction, and a plain
sentence such as "no clear difference: with 200 items, only gaps above ±6.6 points are detectable". The
contestants can be very different kinds of AI on the same task: a CNN against a vision-language model on
ImageNet, a 1B local model against a frontier API, a coding agent CLI against a tool-calling loop, two LLMs
playing Connect Four.

## Why another evaluation tool?

Excellent harnesses already exist, each focused on one family of models or one kind of task:
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) and
[lighteval](https://github.com/huggingface/lighteval) for LLM benchmarks,
[Inspect](https://github.com/UKGovernmentBEIS/inspect_ai) for LLM and agent evaluations,
[lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) for multimodal models,
[Harbor](https://github.com/harbor-framework/harbor) for containerised agent benchmarks such as
Terminal-Bench and SWE-bench, [timm](https://github.com/huggingface/pytorch-image-models) for image
classifiers. They answer "what is this model's score?". A few tools add paired statistics on top of results
you already have; [docs/why-duelbench.md](https://github.com/cyyyp100/duelbench/blob/main/docs/why-duelbench.md) maps them honestly.

duelbench answers a different question: **is A better than B on this task, by how much, and how sure can we be?**

| You want to… | Use |
|---|---|
| reproduce an official leaderboard number for an LLM | lm-evaluation-harness, lighteval, Inspect |
| run SWE-bench or Terminal-Bench with their own containers | Harbor (then `duel import` the per-task results) |
| decide between two (or five) models, prompts, quantisations or settings, with error bars | **duelbench** |
| compare AIs of different kinds on the same items (classifier vs VLM, API vs local, agent vs agent) | **duelbench** |
| test models on your own data in a few minutes, with a verdict you can publish | **duelbench** |

## Features

- **Paired statistics by default**: Wilson intervals, clustered standard errors, exact McNemar test, paired
  bootstrap for corpus metrics, Holm correction, minimum detectable effect, pass@k and pass^k, separation of
  prediction noise from data noise, Bradley-Terry ratings for tournaments
  ([method](https://github.com/cyyyp100/duelbench/blob/main/docs/statistics.md)).
- **Any kind of AI**: chat LLMs and VLMs (OpenAI-compatible servers and providers, Anthropic, Ollama,
  transformers), image classifiers (timm), zero-shot CLIP/SigLIP, embedding models, and anything else through
  a Python function or a program speaking JSON (`py:` and `cmd:` contestants) ([contestants](https://github.com/cyyyp100/duelbench/blob/main/docs/contestants.md)).
- **Task types**: open answers, multiple choice, classification, embeddings, code execution, tool-using agents,
  agents working in a sandboxed workspace, two-player games.
- **A catalog of current benchmarks**, downloaded on first use: GSM8K, MMLU-Pro, ARC-Challenge, GPQA Diamond,
  AIME 2025/2026, MATH-500, SimpleQA Verified, Humanity's Last Exam, HumanEval+, MBPP+, MultiPL-E (11
  languages), ImageNet, ImageNetV2, Imagenette, MMMU, ARC-AGI-2, STS-B, agent and game tasks
  ([catalog](https://github.com/cyyyp100/duelbench/blob/main/docs/tasks.md)).
- **Your own task in two files**: a `task.yaml` and a `data.jsonl`. `duel check` verifies it (an oracle
  must reach 100%, random answers must stay at chance level) ([writing tasks](https://github.com/cyyyp100/duelbench/blob/main/docs/writing-tasks.md)).
- **Safe code execution**: model-written programs run in a fresh Docker container without network, or under
  macOS Seatbelt on Macs without Docker ([sandbox](https://github.com/cyyyp100/duelbench/blob/main/docs/sandbox.md)).
- **Fast and robust**: concurrent API calls, automatic batching for local models, GPU detection (CUDA, Apple
  MPS, CPU), retries with back-off, a persistent cache of every model output (re-runs are free, interrupted
  runs resume), errors recorded rather than fatal.
- **Reports for humans**: `report.md` with verdict sentences ready for an article, a self-contained
  `report.html` with charts and an item-by-item explorer of every answer, and `results.json`.

## Install

```bash
pip install duelbench            # core: API and Ollama contestants, YAML tasks, reports
pip install "duelbench[hf]"      # + benchmarks hosted on the Hugging Face Hub (most of the catalog)
pip install "duelbench[vision]"  # + timm and CLIP/SigLIP classifiers (PyTorch)
pip install "duelbench[all]"     # everything (also transformers, sentence-transformers, math-verify)
pip install "duelbench[anthropic]"  # the Anthropic backend (official SDK)
```

Python 3.11 or later. On a Linux machine without an NVIDIA GPU, install the CPU build of PyTorch first to avoid
downloading the CUDA libraries: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.
Latest development version: `pip install "duelbench @ git+https://github.com/cyyyp100/duelbench"`. From a clone:
`uv venv && uv pip install -e ".[all,dev]"`.

## Quick start

```bash
duel doctor                              # what this machine offers: GPU, Docker, Ollama, API keys
duel tasks                               # the catalog
duel run -t arc_challenge -m oracle -m random --limit 100      # the pipeline, no model needed
duel run -t arc_challenge --limit 200 \
    -m small=ollama:qwen3:1.7b?think=false -m big=openai:gpt-5-mini
```

Each run writes a folder `runs/<date>-<name>/` with `report.html`, `report.md`, `results.json`, every
record (`records.jsonl`) and the exact command to reproduce it. A whole comparison can live in a file:

```yaml
# duel.yaml
name: small-models
models:
  - qwen=ollama:qwen3:1.7b?think=false
  - label: gemma
    spec: ollama:gemma3:1b
tasks: [gsm8k, arc_challenge, humaneval_plus, multipl_e:rs]
limit: 200
```

```bash
duel run duel.yaml
```

## Contestants

`[label=]backend:name[?option=value&...]`

| Spec | What |
|---|---|
| `ollama:qwen3:1.7b?think=false` | a local model served by Ollama (CPU, CUDA or Apple Metal) |
| `openai:gpt-5-mini` | OpenAI (`OPENAI_API_KEY`) |
| `anthropic:claude-opus-5-5?effort=high` | Anthropic (`ANTHROPIC_API_KEY`, `pip install "duelbench[anthropic]"`) |
| `gemini:…`, `openrouter:…`, `groq:…`, `together:…`, `mistral:…`, `deepseek:…`, `xai:…`, `fireworks:…` | providers with an OpenAI-compatible API |
| `vllm:…`, `sglang:…`, `llamacpp:…`, `lmstudio:…`, `mlx:…` | local servers (`base_url=` to point elsewhere) |
| `timm:convnext_tiny.fb_in22k_ft_in1k` | a timm image classifier, on the best available device |
| `clip:openai/clip-vit-base-patch32` | zero-shot classification with CLIP or SigLIP |
| `hf:Qwen/Qwen3-0.6B` | a transformers chat model |
| `st:sentence-transformers/all-MiniLM-L6-v2` | an embedding model |
| `py:my_package.module:predict` | your own Python function or class: any kind of AI |
| `cmd:python my_model.py` | any program reading JSON on stdin and writing JSON on stdout, or an agent CLI |
| `oracle`, `random`, `constant:42` | reference contestants for calibration |

Generation settings in the spec (`temperature`, `max_tokens`, `top_p`, `seed`) override the task's.
Each contestant's exact configuration (and, for Ollama, the weights' digest) is recorded in the report.
Details, GPU notes and recipes in [docs/contestants.md](https://github.com/cyyyp100/duelbench/blob/main/docs/contestants.md).

## Your own task

```bash
duel new my_task --kind choice     # creates tasks/my_task/task.yaml and data.jsonl
```

```yaml
# tasks/my_task/task.yaml
name: my_task
description: Questions from our support tickets
kind: choice                  # generate | choice | classify | code | ...
dataset:
  path: data.jsonl            # also: url: …, or hf: {repo: org/name, split: test}
prompt: |
  {{ question }}

  {{ choices }}
scorer: choice                # exact | includes | regex | number | math | f1 | code | judge | file.py:function
generate: {max_tokens: 1024, temperature: 0}
```

```jsonl
{"id": "t1", "question": "Which plan includes SSO?", "choices": ["Free", "Team", "Enterprise"], "answer": "C"}
```

```bash
duel check tasks/my_task           # oracle at 100%? random at chance level? prompts render?
duel run -t tasks/my_task -m … -m …
```

Tasks can also be Python functions (custom loading, solvers and scorers), or come from an installed plugin
package. See [docs/writing-tasks.md](https://github.com/cyyyp100/duelbench/blob/main/docs/writing-tasks.md).

## Reading the results

Every comparison ends with one of three verdicts, after Holm correction over all the comparisons of the run:
*A is better*, *B is better*, or *no clear difference*. The last one comes with the smallest gap this number of
items could have detected and how many items would settle the observed gap. The report also gives, per
contestant: errors (counted as failures, listed apart), unreadable answers, truncated outputs, refusals,
latency, tokens, decoding speed and wall time; with `--epochs`, pass@k, pass^k and the share of variance that
comes from the model's own randomness. The method, with references, is in [docs/statistics.md](https://github.com/cyyyp100/duelbench/blob/main/docs/statistics.md).

## Code, agents and the sandbox

Code tasks and workspace agents run model-written code. duelbench never runs it directly on your machine:
by default each program runs in a fresh Docker container with no network, a read-only image, memory, CPU and
process limits, an unprivileged user and no host directory mounted; on a Mac without Docker it uses Apple's
Seatbelt sandbox. Running without isolation needs both `--sandbox local` and `--allow-unsafe-exec`. Read
[docs/sandbox.md](https://github.com/cyyyp100/duelbench/blob/main/docs/sandbox.md) and [SECURITY.md](https://github.com/cyyyp100/duelbench/blob/main/SECURITY.md) before evaluating code you would not run
yourself.

## Results from other tools

`duel import results.csv` (columns `task, model, sample_id, score`, optionally `epoch, group`) applies the same
paired statistics and reports to results produced elsewhere, for example per-sample logs of
lm-evaluation-harness or Inspect, or Harbor runs of Terminal-Bench. `duel compare RUN_A RUN_B` merges runs made
at different times on the same items.

## Reproducibility

The report records the duelbench version, the exact command, the machine and accelerators, every
contestant's configuration, the selected item ids and the sandbox images. `--limit` picks a seeded random
subset (stratified by class or category when the task defines one), never "the first N", which can be badly
unrepresentative when a dataset is sorted. Model outputs are cached in `~/.cache/duelbench` (set
`DUELBENCH_HOME` to move it): run the same command again to resume an interrupted run.

## Community results

[`results/`](https://github.com/cyyyp100/duelbench/blob/main/results/README.md) collects duels run by anyone: each one is a folder with its question, its
verdict and the raw records, so every number can be recomputed and every answer read. To add yours: fork,
run a duel, open a pull request; each result is reviewed before it is merged. The guide also lists
[duels we would love to see](https://github.com/cyyyp100/duelbench/blob/main/results/README.md#duels-we-would-love-to-see).

## Let's test them together

I'm into local AI: models that run on the machine in front of you, not in a data centre. And what excites
me most right now is not the next chatbot. It's the new generation of models that are **not LLMs** and still
do impressive things locally: tiny recursive reasoning networks that take on ARC puzzles with a few million
parameters, vision and speech models that run comfortably on a CPU, compact embedding models, specialised
networks that beat models a hundred times their size on their own task. They are rarely put side by side
with LLMs on the same items, with error bars. That is what duelbench is for: test lots of AIs, LLMs or not
(especially not), and compare everything.

I run my own duels on a 4-core laptop with 8 GB of RAM. If you have other hardware (a GPU, a Mac, a
Raspberry Pi), other models or other ideas, your results are exactly what is missing. Come and test with me:

- **Propose a duel**: which AIs, on what, and why it would be interesting:
  [open an issue](https://github.com/cyyyp100/duelbench/issues/new/choose).
- **Share a result**: fork, run, open a pull request ([how](https://github.com/cyyyp100/duelbench/blob/main/results/README.md#submit-a-result)).
- **Discuss and argue**: methods, prompts, whether a benchmark measures what it claims, which architectures
  will matter on small machines. [Discussions](https://github.com/cyyyp100/duelbench/discussions) are open for that; disagreement backed by
  evidence is very welcome.
- **Plug in your AI**: a Python function or any program that reads and writes JSON is enough
  ([contestants](https://github.com/cyyyp100/duelbench/blob/main/docs/contestants.md)).

Francophone ? On peut aussi discuter en français.

## Project status and contributing

Alpha: the formats may still change. Contributions of tasks, backends and scorers are welcome, see
[CONTRIBUTING.md](https://github.com/cyyyp100/duelbench/blob/main/CONTRIBUTING.md). Run the tests with `pytest` (and `pytest -m docker` where Docker is
available). How it works inside, how each benchmark is built, debugging and the known limitations:
[docs/](https://github.com/cyyyp100/duelbench/blob/main/docs/README.md).

## License

Code: MIT, see [LICENSE](https://github.com/cyyyp100/duelbench/blob/main/LICENSE). Published results (the `results/` folder): CC BY 4.0, see [results/LICENSE](https://github.com/cyyyp100/duelbench/blob/main/results/LICENSE). Datasets are not redistributed: each task downloads its data from the original
source on first use, and its own license and terms apply (several are research-only or gated).
