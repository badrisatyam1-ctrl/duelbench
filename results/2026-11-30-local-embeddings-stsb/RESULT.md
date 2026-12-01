---
id: 2026-11-30-local-embeddings-stsb
title: "Three local embedding models on STS-B, on a laptop CPU"
question: "On a CPU-only laptop, which of three small local embedding models best matches human similarity ratings on STS-B, and at what speed?"
author: "cyyyp100"
date: 2026-11-30
duelbench: 0.1.0
status: validated
reproduces: null
tasks: [stsb]
items: 1379
contestants:
  - label: nomic
    spec: ollama:nomic-embed-text
    kind: embedding model
    weights: https://ollama.com/library/nomic-embed-text (digest 0a109f422b47, 137M parameters, F16)
  - label: embeddinggemma
    spec: ollama:embeddinggemma:300m
    kind: embedding model
    weights: https://ollama.com/library/embeddinggemma (digest 85462619ee72, 308M parameters, BF16)
  - label: minilm
    spec: st:sentence-transformers/all-MiniLM-L6-v2
    kind: embedding model
    weights: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 (23M parameters)
hardware: "Intel Core i5-1035G1 laptop (4 cores, 8 threads), 8 GB RAM, no GPU, power limit 12 W"
data: public
---

# Three local embedding models on STS-B, on a laptop CPU

## Question

Small embedding models are what people run locally for search and retrieval. On an ordinary laptop with no GPU,
does the larger and newer model (EmbeddingGemma, 308M parameters) match human judgements of sentence similarity
better than the popular nomic-embed-text (137M) and the tiny all-MiniLM-L6-v2 (23M), and what does each cost
in time?

## Plan

Fixed before the run: these three contestants, the whole STS-B test split (1,379 sentence pairs, so no
sampling), seed 0, one epoch, no instruction prefix for any model (each sentence embedded as is), score =
Spearman correlation x100 between the cosine similarity and the human rating.

Exploratory runs before this one: on 24 November 2026, nomic against MiniLM on a random 300 pairs, to check the
setup (nomic 81.7, MiniLM 79.1, p = 0.04). It is not part of this result.

## Setup

- Command: `duel run duel.yaml` (the duel file is in this folder).
- Ollama on the same machine (CPU only, container limited to 4 GB). MiniLM through sentence-transformers on CPU.
- The machine runs at a constant 12 W power limit (PL1 = PL2), so speeds are those of a quiet, slow laptop.
- The embeddings were computed earlier the same day by the same code (an earlier start of this series was
  stopped to fix an unrelated part of duelbench, the classification of images by chat models); this run reads
  them from duelbench's cache (`Model calls: 0 new` in the report). The median latencies are those of the
  original calls; the wall times in the report are those of the cached run and mean nothing.

## Verdicts

- **No clear difference** between nomic and embeddinggemma on stsb: 84.2 vs 84.9 (-0.6, 95% CI [-1.9, +0.6]; p = 0.35; 1379 items).
- **nomic beats minilm** on stsb: 84.2 vs 82.0 (+2.2, 95% CI [+1.0, +3.3]; p = 0.002, paired bootstrap (2000 resamples), Holm-adjusted; 1379 items).
- **embeddinggemma beats minilm** on stsb: 84.9 vs 82.0 (+2.8, 95% CI [+1.3, +4.3]; p = 0.002, paired bootstrap (2000 resamples), Holm-adjusted; 1379 items).

## What we see

| Model | Spearman x100 [95% CI] | Parameters | Median time per sentence pair |
|---|---|---|---|
| embeddinggemma | 84.9 [83.0, 86.4] | 308M | 212 ms |
| nomic | 84.2 [82.3, 85.9] | 137M | 96 ms |
| minilm | 82.0 [79.8, 84.0] | 23M | 25 ms |

- The two larger models are tied: EmbeddingGemma's 0.6-point lead is well inside the noise of 1,379 pairs, even
  with a paired test. Twice the parameters and twice the time bought nothing measurable here.
- Both beat MiniLM by 2 to 3 points, and that gap is real (p = 0.002 after correction for the three
  comparisons).
- MiniLM is 4 times faster than nomic and 8 times faster than EmbeddingGemma on this CPU. For a local search
  index on a laptop, the choice is a trade: 2 to 3 points of correlation against a 4 to 8 times longer
  indexing time.

## Limits

- No instruction prefixes. nomic-embed-text and EmbeddingGemma are trained with task prefixes (for example
  `search_query: ` for nomic, `task: sentence similarity | query: ` for EmbeddingGemma), which can change their
  scores. All three were used bare, as most people call them through Ollama; a duel with prefixes is a
  different question.
- One task. STS-B is short English sentences from news, captions and forums; retrieval of long documents, other
  languages or code may rank these models differently.
- Public benchmark: STS-B has been public since 2017 and may be in the training data of these models.
- Speed was measured inside a benchmark run, not with the isolated measurement method of a dedicated benchmark;
  the ratios between models are meaningful, the absolute times less so. Ollama models and MiniLM go through
  different software stacks.
- STS-B's licence is not stated by its distributors. The run files published here contain no sentence (only
  pair ids, human scores and cosine similarities).

## Reproduce

```bash
pip install "duelbench[embeddings]"     # sentence-transformers for MiniLM
ollama pull nomic-embed-text && ollama pull embeddinggemma:300m
duel run duel.yaml
```

About 8 minutes on this laptop (Ollama models 2 to 5 minutes each, MiniLM 30 seconds), less than 1 GB of
downloads.
