---
id: 2026-11-30-qwen3-thinking-gsm8k
title: "Does thinking pay on a laptop? Qwen3 1.7B with and without thinking on GSM8K"
question: "On a CPU-only laptop, how much does Qwen3 1.7B's thinking mode improve its GSM8K accuracy, and what does it cost in time?"
author: "cyyyp100"
date: 2026-11-30
duelbench: 0.1.0
status: validated
reproduces: null
tasks: [gsm8k]
items: 300
contestants:
  - label: think-off
    spec: ollama:qwen3:1.7b?think=false&max_tokens=8192&num_ctx=10240
    kind: language model
    weights: https://ollama.com/library/qwen3 (tag 1.7b, digest 8f68893c685c, 2.0B parameters, Q4_K_M)
  - label: think-on
    spec: ollama:qwen3:1.7b?think=true&max_tokens=8192&num_ctx=10240
    kind: language model
    weights: https://ollama.com/library/qwen3 (tag 1.7b, digest 8f68893c685c, 2.0B parameters, Q4_K_M)
hardware: "Intel Core i5-1035G1 laptop (4 cores, 8 threads), 8 GB RAM, no GPU, power limit 12 W"
data: public
---

# Does thinking pay on a laptop? Qwen3 1.7B with and without thinking on GSM8K

## Question

Small "thinking" models can write out a long chain of reasoning before they answer. On a GPU this costs
seconds; on an ordinary laptop CPU it can cost minutes per question. With the very same weights, how many more
grade-school maths problems does Qwen3 1.7B solve when it thinks, and how much longer does it take?

## Plan

Fixed before the run: one model (Qwen3 1.7B, Ollama's default Q4_K_M build) in its two modes, `think=false`
and `think=true`; 300 GSM8K test problems drawn by duelbench with seed 0; one epoch; duelbench's GSM8K prompt
(step by step, last line `ANSWER: <number>`) and its default greedy decoding (temperature 0) for both modes;
the same output cap for both, 8,192 tokens, with a 10,240-token context; score = exact numeric match with the
reference answer. An answer that does not finish within the cap counts as wrong.

Exploratory run before this one, not part of this result: on 24 November 2026, Qwen3 1.7B without thinking
against Llama 3.2 3B on 40 GSM8K problems, to check the setup.

## Setup

- Command: `duel run duel.yaml` (the duel file is in this folder).
- Ollama on the same machine (CPU only, container limited to 4 GB), one request at a time.
- The machine runs at a constant 12 W power limit (PL1 = PL2).
- Earlier the same day, a first start of this run stopped after 11 thinking answers: one thought ran past
  duelbench's default wait of 10 minutes per request. The wait was raised to 30 minutes (`request_timeout`,
  which only says how long to wait and does not change any answer) and the run restarted. The 300 answers
  without thinking and the first 11 with thinking come from that start through the cache, made by the same code
  and settings (`Model calls: 289 new, 311 from cache` in the report).

## Verdicts

- **think-on beats think-off** on gsm8k: 88.7% vs 76.3% (+12.3 points, 95% CI [+7.4, +17.1]; p < 0.001, McNemar exact, Holm-adjusted; 300 items). Item by item: think-off better on 11, think-on better on 48, equal on 241.

## What we see

| Mode | Accuracy [95% CI] | Mean output tokens | Median time per problem | Mean time per problem | Total for 300 |
|---|---|---|---|---|---|
| think-off | 76.3% [71.2, 80.8] | 247 | 17 s | 18 s | 1.5 h |
| think-on | 88.7% [84.6, 91.8] | 1,633 | 83 s | 199 s | 16.6 h |

- Thinking helps clearly: it fixes 48 problems the plain mode gets wrong and breaks 11 it gets right, a net
  gain of 12 points (about half of the plain mode's errors).
- The cost is much larger than the gain: 6.6 times more tokens on average, and 11 times more time in total.
  Time grows faster than tokens because a CPU writes long answers more slowly (about 13 tokens per second for a
  typical answer, under 5 on average for an 8,000-token one).
- The time is concentrated on a few problems. Half of them take under 83 seconds, but 22 of the 300 take more
  than 10 minutes, and the slowest took about an hour. Five thoughts reached the 8,192-token cap without giving
  an answer; they count as wrong (two of them were problems the plain mode solved).
- A long thought is a bad sign: the problems thinking gets right use a median of about 1,000 tokens, the ones it
  gets wrong about 3,100.
- The two modes' item scores are only moderately correlated (0.37): thinking does not simply solve the same
  problems plus a few more.

## Limits

- One small model. A larger model, or another family, may gain more or less from thinking.
- Greedy decoding for both modes, which is duelbench's default for GSM8K so that answers are repeatable. Qwen's
  model card recommends sampling instead (temperature 0.6, top-p 0.95 when thinking; 0.7 and 0.8 without) and
  warns that greedy decoding can make thinking loop. Some of the five truncated thoughts may be such loops
  (duelbench keeps the length of the thought, not its text, so this cannot be checked here). With the
  recommended settings the thinking mode may do somewhat better, the plain mode too.
- The cap decides part of the result: a larger cap would turn some truncated thoughts into answers, at more
  than 30 minutes each on this machine. At most 5 problems (1.7 points) are concerned.
- 300 of the 1,319 test problems. Enough to separate the two modes; the confidence intervals give the
  uncertainty on each score.
- Public benchmark: GSM8K has been public since 2021 and Qwen3 was trained on a lot of maths, so both absolute
  scores may be inflated. The comparison between two modes of the same weights is less affected.
- Speeds were measured inside a benchmark run on a slow CPU, one request at a time. On a GPU every number in the
  time columns would be far smaller; the ratio between the modes is the useful part.

## Reproduce

```bash
ollama pull qwen3:1.7b
duel run duel.yaml
```

About 18 hours on this laptop (16.6 of them for the thinking mode), 1.4 GB for the model.
