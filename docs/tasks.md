# Task catalog

`duel tasks` lists what is installed (built-in, plugins, and `./tasks/`); `duel show <task>` prints a task's
details and example prompts; `duel check <task>` verifies it with the oracle and random baselines. How each
task is built, where its items and gold answers come from and how replies are scored:
[inside-the-catalog.md](inside-the-catalog.md).

Datasets are downloaded from their original source on first use, into `~/.cache/duelbench` or the Hugging Face
cache, and are never redistributed. Their own license and terms apply. Gated datasets need you to accept their
terms on the Hugging Face page, then `hf auth login` (or `HF_TOKEN`).

## Language models

| Task | Items | Metric | Source, license | Notes |
|---|---|---|---|---|
| `gsm8k` | 1,319 | exact numeric answer | openai/gsm8k, MIT | saturated for frontier models, useful for small ones |
| `mmlu_pro[:category]` | 12,032 | 10-option multiple choice | TIGER-Lab/MMLU-Pro, MIT | zero-shot chain of thought; subsets stratified by category |
| `arc_challenge` | 1,172 | multiple choice | allenai/ai2_arc, CC BY-SA 4.0 | grade-school science, challenge set |
| `gpqa_diamond` | 198 | 4-option multiple choice | Idavidrein/gpqa, CC BY 4.0, **gated** | options shuffled with a fixed seed; items never shown in reports |
| `aime:2026`, `aime:2025` | 30 each | integer in `\boxed{}` | MathArena, CC BY-NC-SA 4.0 | use `--epochs 4`; reasoning models need a large `max_tokens` |
| `math500` | 500 | LaTeX answer equivalence | HuggingFaceH4/MATH-500, MIT | `pip install "duelbench[math]"` for math-verify |
| `simpleqa:verified`, `simpleqa:original` | 1,000 / 4,326 | judge: correct / incorrect / not attempted | Google DeepMind / OpenAI, MIT | needs `--judge`; abstention is reported |
| `hle:text`, `hle:all` | ~2,150 / 2,500 | judge | cais/hle, MIT, **gated** | Humanity's Last Exam; needs `--judge`; items never shown |

## Code

Model-written code runs in the sandbox (see [sandbox.md](sandbox.md)). Score: pass@1, the share of problems whose
program passes all tests.

| Task | Items | Languages | Source, license |
|---|---|---|---|
| `humaneval_plus` | 163 | Python | evalplus/humanevalplus, Apache-2.0 |
| `mbpp_plus` | 378 | Python | evalplus/mbppplus, Apache-2.0 |
| `multipl_e:<lang>` | ~160 | `rs` `go` `js` `ts` `cpp` `java` `rb` `php` `sh` `jl` `r` | nuprl/MultiPL-E, MIT |

MultiPL-E prompts end with an open function signature written for completion models. For chat models,
duelbench asks for the complete function, splices it into the original prompt, cuts it at MultiPL-E's stop
tokens and appends the original tests: the program is the one MultiPL-E would build, compiled and run with the
same commands (`rustc`, `go test`, `javac` + `java -ea` with javatuples, `g++ -std=c++17`, `tsc`...).

## Vision

Any contestant able to classify takes part: timm models (outputs mapped to the task's classes by WordNet id),
zero-shot CLIP/SigLIP, and vision-language chat models (they pick a letter among at most 26 classes, or name the
object as precisely as they can when there are more, matched to the class names by words, then spelling).

| Task | Items | Classes | Source, license |
|---|---|---|---|
| `imagenette` | 3,925 | 10 | fast.ai Imagenette (99 MB), Apache-2.0, images from ImageNet |
| `imagenet_v2` | 10,000 | 1,000 | ImageNetV2 matched-frequency (1.3 GB), MIT |
| `imagenet` | 50,000 (streams `-T pool=5000`) | 1,000 | ILSVRC/imagenet-1k, ImageNet terms, **gated** |
| `mmmu[:subject]` | 900 | — | MMMU/MMMU validation: college-level questions on images, 30 subjects |

**Imagenette is contaminated for ImageNet-trained models.** 3,791 of its 3,925 photos (97%) carry ImageNet
*training-set* file names, so a model trained on ImageNet-1k (timm's ResNets, ViTs...) has seen them; ResNet-50
`a1_in1k` scores about 100%. Use `imagenette` to check that a setup works, or to compare models that were not
trained on ImageNet (CLIP, vision-language models). To rank ImageNet-trained models, use `imagenet_v2`. The warning is
repeated in the task notes of every report.

## Reasoning puzzles

| Task | Items | Metric | Source |
|---|---|---|---|
| `arc_agi_2` | 167 test inputs (120 puzzles) | exact grid | arcprize/ARC-AGI-2 public evaluation, Apache-2.0; `--epochs 2` gives the official pass@2 |

## Agents

| Task | Items | What | Needs |
|---|---|---|---|
| `tool_math` | 40 (seeded) | exact arithmetic on large numbers with a calculator tool | tool calling (native, or a text protocol for other models) |
| `bugfix` | 6 | fix a small Python project in a sandboxed workspace (bash, read_file, write_file); hidden tests | Docker or macOS |

External coding agents (`cmd:` contestants with the agent capability) receive a copy of the workspace and are
judged by the same hidden tests. For large agent benchmarks (SWE-bench, Terminal-Bench, OSWorld), use their
container harness ([Harbor](https://github.com/harbor-framework/harbor)) and compare the per-task results with
`duel import`.

## Games

| Task | Kind | What |
|---|---|---|
| `tictactoe`, `connect4` | versus | contestants play each other from random openings (`-T openings=20`), both sides of each |
| `tictactoe_solo`, `connect4_solo` | solo | each contestant plays both sides against an engine (`-T opponent=minimax` or `random`); reported as `tictactoe_vs_minimax`, `connect4_vs_random`... |

The `oracle` contestant plays the engine's best move and `random` a random legal move, which makes
`duel run -t connect4 -m <model> -m oracle -m random` a quick ladder.

## Embeddings

| Task | Items | Metric | Source |
|---|---|---|---|
| `stsb` | 1,379 sentence pairs | Spearman correlation × 100 between cosine similarity and human scores | sentence-transformers/stsb |

## Not included (yet)

IFEval (needs its instruction checkers), LiveCodeBench (its private tests are stored as pickles, which
duelbench refuses to load), BFCL, τ²-bench and ARC-AGI-3 (interactive environments with their own SDKs),
speech tasks (use a `py:` contestant with a `predict` task and the `wer` scorer). Contributions welcome.
