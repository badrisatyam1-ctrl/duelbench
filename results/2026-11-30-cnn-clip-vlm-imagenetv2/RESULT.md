---
id: 2026-11-30-cnn-clip-vlm-imagenetv2
title: "A CNN, zero-shot CLIP and a small vision-language model on ImageNetV2, on a laptop CPU"
question: "On a CPU-only laptop, how do three kinds of image AI compare on the same 1,000 ImageNetV2 photos: a CNN trained on ImageNet, a zero-shot CLIP and a 0.8B vision-language chat model?"
author: "cyyyp100"
date: 2026-11-30
duelbench: 0.1.0
status: validated
reproduces: null
tasks: [imagenet_v2]
items: 1000
contestants:
  - label: resnet50
    spec: timm:resnet50.a1_in1k
    kind: image classifier
    weights: https://huggingface.co/timm/resnet50.a1_in1k (25.6M parameters)
  - label: clip
    spec: clip:openai/clip-vit-base-patch32
    kind: zero-shot classifier
    weights: https://huggingface.co/openai/clip-vit-base-patch32 (151M parameters)
  - label: qwen3.5-0.8b
    spec: ollama:qwen3.5:0.8b?think=false
    kind: vision-language model
    weights: https://ollama.com/library/qwen3.5 (tag 0.8b, digest de63045f2975, Q8_0)
hardware: "Intel Core i5-1035G1 laptop (4 cores, 8 threads), 8 GB RAM, no GPU, power limit 12 W"
data: public
---

# A CNN, zero-shot CLIP and a small vision-language model on ImageNetV2, on a laptop CPU

## Question

Three kinds of model can label a photo on a laptop: a classifier trained for exactly this (ResNet-50), a
zero-shot model that compares the photo with the class names (CLIP), and a small chat model that looks at the
photo and says what it sees (Qwen3.5 0.8B). On the same photos, how far apart are they, and what does each cost
in time?

## Plan

Fixed before the run: these three contestants, ImageNetV2 matched-frequency (photos collected after ImageNet,
so that none of these models has seen them), 1,000 photos drawn by duelbench with seed 0 and stratified by
class (one per class), one epoch, Qwen3.5 without thinking (`think=false`), score = top-1 accuracy (top-5 as a
secondary metric).

Exploratory runs before this one, not part of this result: on 24 and 25 November 2026, the same kinds of model on
Imagenette (10 classes) to check the setup. Earlier on 30 November, two starts of this run were stopped after a
few hundred photos: they showed that duelbench's matching of a chat model's free answer to the 1,000 class names
was wrong ("shark" was matched to "hare", "bird" to "Briard") and that the prompt did not ask for a precise
name. Both were fixed in duelbench, and with a version number in the cache key, before this run. ResNet-50's and
CLIP's predictions come from those earlier starts through the cache (their code did not change); all of
Qwen3.5's answers are new.

## Setup

- Command: `duel run duel.yaml` (the duel file is in this folder).
- ResNet-50 and CLIP run through PyTorch on the CPU. CLIP compares each photo with `a photo of a {class name}.`
  for the 1,000 classes.
- Qwen3.5 0.8B runs in Ollama on the same machine. With 1,000 classes there are too many to list, so it is asked
  to name the main object as precisely as it can (species, breed, exact kind of object), and duelbench matches
  the name to the class names by words, then spelling (see the task notes in `run/report.md`).
- The machine runs at a constant 12 W power limit.

## Verdicts

- **resnet50 beats clip** on imagenet_v2: 68.6% vs 52.7% (+15.9 points, 95% CI [+12.7, +19.0]; p < 0.001, McNemar exact, Holm-adjusted; 1000 items). Item by item: resnet50 better on 219, clip better on 60, equal on 721.
- **resnet50 beats qwen3.5-0.8b** on imagenet_v2: 68.6% vs 28.0% (+40.6 points, 95% CI [+36.9, +44.1]; p < 0.001, McNemar exact, Holm-adjusted; 1000 items). Item by item: resnet50 better on 455, qwen3.5-0.8b better on 49, equal on 496.
- **clip beats qwen3.5-0.8b** on imagenet_v2: 52.7% vs 28.0% (+24.7 points, 95% CI [+21.0, +28.3]; p < 0.001, McNemar exact, Holm-adjusted; 1000 items). Item by item: clip better on 324, qwen3.5-0.8b better on 77, equal on 599.

## What we see

| Model | Top-1 [95% CI] | Top-5 | Median time per photo |
|---|---|---|---|
| resnet50 | 68.6% [65.7, 71.4] | 86.8% | 0.15 s |
| clip | 52.7% [49.6, 55.8] | 81.7% | 0.11 s |
| qwen3.5-0.8b | 28.0% [25.3, 30.9] | 38.9% | 4.0 s |

- The specialised classifier wins clearly. Its score is in the expected range: ImageNet-trained models
  typically lose 10 to 15 points on ImageNetV2 compared with ImageNet. CLIP's zero-shot score is a little below
  published figures, which average 80 prompt templates per class where duelbench uses one.
- CLIP is 16 points behind on top-1 but only 5 behind on top-5: it often has the right class among its first
  guesses and picks a neighbour (a newt for a salamander, one garden spider for another).
- The chat model is 25 to 40 points behind and about 30 times slower per photo. Its errors are mostly about
  precision, not sight: it says "dog" (33 times), "snake", "cat", "car", "spider", where ImageNet asks for a
  breed or a species. When it does name a species it is often right (it gets 49 photos that ResNet-50 misses,
  for example a toucan that ResNet-50 calls a hornbill).
- The three models fail on different photos (correlations of item scores 0.19 to 0.46): they are not simply
  better or worse versions of each other.

## Limits

- This compares the models *as used here*. The chat model's score depends on the prompt and on duelbench's
  matching of its free answer to 1,000 class names; another prompt, a larger model, or showing it a short list
  of candidate classes would score differently. The task notes say so: the format favours specialised
  classifiers.
- The prompt's example ("golden retriever rather than dog") was echoed: Qwen3.5 answered "golden retriever" 15
  times, and at most one of those photos is a golden retriever. This costs it at most about 1.4 points and does
  not change any verdict, but a prompt without a concrete example may do slightly better.
- One photo (item `289/…`) was too large for Qwen3.5's 4,096-token context in Ollama and returned an error; it
  is counted as a failure, as duelbench does for every error.
- ResNet-50 (`a1_in1k`) was trained on ImageNet-1k; ImageNetV2 photos are new, but the classes and the way they
  were collected are the same, which is the point of the dataset. CLIP and Qwen3.5 were trained on web data
  that may include similar photos.
- 1,000 photos, one per class: enough to separate these three models, not to compare them class by class.
- Speeds were measured inside a benchmark run; ResNet-50 and CLIP process 32 photos at a time, the chat model
  one at a time through a local server. The ratios are indicative.

## Reproduce

```bash
pip install "duelbench[vision]"         # timm, transformers, PyTorch
ollama pull qwen3.5:0.8b
duel run duel.yaml
```

About 1.5 hours on this laptop (the chat model takes almost all of it; ResNet-50 and CLIP need a few minutes
each), and 1.3 GB for ImageNetV2, downloaded on the first run.
