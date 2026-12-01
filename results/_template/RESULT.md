---
# Copy this file to results/<YYYY-MM-DD>-<short-name>/RESULT.md and fill it in.
# The header is read by people and, later, by tools: keep the keys, replace the values.
id: 2026-12-01-cnn-vs-clip-imagenetv2
title: "A CNN against zero-shot CLIP on ImageNetV2, on a laptop CPU"
question: "On a CPU-only laptop, is a ResNet-50 more accurate than zero-shot CLIP ViT-B/32 on ImageNetV2?"
author: "<your GitHub handle>"
date: 2026-12-01
duelbench: 0.1.0                  # as recorded in run/run.json
status: submitted                 # submitted | validated | reproduced | contested | withdrawn
reproduces: null                  # the id of the result this one reproduces, if any
tasks: [imagenet_v2]
items: 1000                       # per task, and epochs if more than 1
contestants:
  - label: resnet50
    spec: timm:resnet50.a1_in1k
    kind: image classifier        # LLM | vision-language model | image classifier | zero-shot classifier |
                                  # embedding model | speech model | agent | reasoning network | program | ...
    weights: https://huggingface.co/timm/resnet50.a1_in1k
  - label: clip
    spec: clip:openai/clip-vit-base-patch32
    kind: zero-shot classifier
    weights: https://huggingface.co/openai/clip-vit-base-patch32
hardware: "4-core laptop CPU, 8 GB RAM, no GPU"
data: public                      # public | private data
---

# A CNN against zero-shot CLIP on ImageNetV2, on a laptop CPU

## Question

One or two sentences: what you wanted to decide, and why it matters to someone. Write it before running.

## Plan

What was fixed before the run: contestants, tasks, number of items, seed, epochs, generation settings
(`max_tokens`, temperature, thinking). Exploratory runs made before this one, if any.

## Setup

- Command: `duel run duel.yaml` (the duel file is in this folder).
- Anything that is not in `run/run.json`: how a `py:` or `cmd:` contestant was built, the quantisation of a
  local model, the server version, environment variables that matter.

## Verdicts

Paste the "Verdicts" section of `run/report.md`, unchanged.

## What we see

What the numbers say, in plain words. Look at the items where the contestants disagree (the report lists a
few): are the differences about knowledge, format, truncation, a scorer problem? What surprised you?

## Limits

What this result does not show: other prompts, other items, other settings, other hardware; possible
contamination of public items; anything unusual during the run (warnings, retries, stopped contestants).

## Reproduce

```bash
duel run duel.yaml
```

Expected run time on this hardware, and what someone needs (packages, API keys, disk space for models and
data).
