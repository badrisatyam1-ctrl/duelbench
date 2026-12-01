# Changelog

## 0.1.0 (2026-12-01)

First public version.

- Engine: paired runs of any number of contestants, concurrency per backend, sequential execution of
  contestants sharing the machine, persistent output cache, retries with back-off, early stop of broken
  contestants, epochs.
- Statistics: Wilson and clustered intervals, McNemar exact and paired t tests, paired bootstrap, Holm
  correction, minimum detectable effect, pass@k, pass^k, variance components, Bradley-Terry ratings.
- Backends: OpenAI-compatible (OpenAI, vLLM, SGLang, llama.cpp, LM Studio, mlx, OpenRouter, Groq, Together,
  Mistral, DeepSeek, Gemini, xAI, Fireworks), Anthropic, Ollama, timm, CLIP/SigLIP, transformers,
  sentence-transformers, Python functions, external commands and agent CLIs, oracle/random/constant baselines.
- Tasks: GSM8K, MMLU-Pro, ARC-Challenge, GPQA Diamond, AIME 2025/2026, MATH-500, SimpleQA (Verified and
  original), Humanity's Last Exam, HumanEval+, MBPP+, MultiPL-E (11 languages), Imagenette, ImageNet,
  ImageNetV2, MMMU, ARC-AGI-2, STS-B, tool_math, bugfix, tic-tac-toe, Connect Four; YAML and Python tasks.
- Sandboxes: Docker, macOS Seatbelt, explicit unsafe local mode. The Go image carries a pre-built standard
  library cache (a test went from about 60 s to 1.5 s on a 1 GHz CPU, where it used to hit the time limit).
- Reports: Markdown, self-contained HTML with an item explorer, JSON; `duel import` and `duel compare`.
  The winner is always named, scored and signed first; a contestant that failed on every item (a missing
  dependency, a bad key) gets "No verdict" instead of a win by default.
- Chat models classifying among more than 26 classes (ImageNet) are asked for the most precise name, and
  their answer is matched to the labels by words before spelling (a generic "shark" used to be matched to
  "hare", "bird" to "Briard"). The version of this method is part of the cache key, so a change to it is
  never hidden by rankings cached the old way.
- Imagenette documents that 97% of its photos carry ImageNet training-set file names (do not use it to rank
  ImageNet-trained models; `imagenet_v2` is the open alternative).
- Community results (CC BY 4.0, `results/LICENSE`): `results/` with the submission rules, the review process and a result card template;
  pull request and issue templates (propose a duel, add an AI or a task, bug report).
- `scripts/results_index.py` generates the table of community results and a ranking per task from the
  result folders; the CI checks that `results/README.md` is up to date.
- Repository: CI with read-only permissions and pinned actions (Python 3.11 to 3.14), release workflow
  publishing to PyPI through trusted publishing, Dependabot for the actions, `CITATION.cff`.
- Documentation: internals (`docs/architecture.md`), how the catalog is built (`docs/inside-the-catalog.md`),
  debugging and known limitations (`docs/debugging.md`), positioning (`docs/why-duelbench.md`).
