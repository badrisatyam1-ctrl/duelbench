# Inside the catalog: where the items, the answers and the scores come from

This page answers three questions about the built-in benchmarks:

1. **What is a task, concretely?** A Python function that returns a `Task` object.
2. **Who wrote the questions and the correct answers?** For almost every task, the authors of the original
   dataset. duelbench downloads their data and wraps it; it does not invent questions or answers. The
   exceptions (`tool_math`, `bugfix`, the games and the examples) are listed below with how they are made.
3. **How does a model's reply become a score?** A scorer extracts the answer from the reply (the last number,
   the chosen letter, the code block...) and compares it with the gold answer, or runs it.

[tasks.md](tasks.md) is the list for users; this page is how each entry is built.

## A task is a function

Here is the whole GSM8K task ([`catalog/text.py`](../src/duelbench/catalog/text.py)), with comments:

```python
@task("gsm8k", tags=["llm", "math"], description="Grade-school maths word problems (1,319, numeric answer)",
      needs="duelbench[hf]")                 # registers the function under the name "gsm8k"; runs nothing yet
def gsm8k() -> Task:
    def load():                              # called later, by task.load(), when a run needs the items
        for i, r in enumerate(hf_dataset("openai/gsm8k", "main", "test")):    # download from the Hub, once
            target = r["answer"].split("####")[-1].strip().replace(",", "")    # the dataset's own answer
            yield Sample(id=str(i), input=r["question"], target=target)

    return Task(
        name="gsm8k", dataset=load, kind="generate",
        prompt=("Solve the following math problem step by step. The last line of your response should be of the "
                "form \"ANSWER: $ANSWER\" (without quotes) where $ANSWER is the answer to the problem.\n\n"
                "{{ input }}"),                # {{ input }} is replaced by the sample's question
        scorer=Number(),                       # how to read and check the reply
        generate={"max_tokens": 2048, "temperature": 0.0},   # default settings (a contestant can override them)
        oracle=lambda s: f"ANSWER: {s.target}",              # what a perfect model would write (for duel check)
        description=..., source=..., license="MIT", citation=..., tags=["llm", "math"], chance=0.0)
```

Every catalog task has this shape. The fields that matter:

| Field | Meaning |
|---|---|
| `dataset` | a function yielding `Sample(id, input, target, choices, metadata, group)`; it downloads on first use |
| `kind` | how the model is asked: `generate`, `choice`, `classify`, `embed`, `predict`, `agent`, `versus` |
| `prompt` | a template with `{{ name }}` placeholders, or a function `sample -> str | list[Message]` |
| `scorer` | an object or function `(sample, outcome, ctx) -> Score` |
| `oracle` | a function returning what a perfect model would answer, or `NO_ORACLE` |
| `generate` | default `max_tokens`, `temperature`... |
| `stratify` | the metadata column used to balance `--limit` subsets |
| `group` (on samples) | items that are not independent (same puzzle, same opening): intervals are clustered |
| `redact` | the dataset asks not to publish its items: reports show ids only |
| `chance` | the score of random guessing, shown in reports |
| `setup` | prepares resources before timing starts (sandbox images for code tasks) |

A task in YAML ([writing-tasks.md](writing-tasks.md)) is turned into exactly the same object by
[`yaml_task.py`](../src/duelbench/tasks/yaml_task.py).

## Where each task's items and answers come from

"Gold answer" is what the `target` of each sample is set to. Data is fetched from the source on first use
and never shipped with duelbench.

### Language models ([`catalog/text.py`](../src/duelbench/catalog/text.py))

| Task | Items from | Gold answer | Scorer | Notes on the adaptation |
|---|---|---|---|---|
| `gsm8k` | `openai/gsm8k`, config `main`, split `test` (1,319) | the number after `####` in the dataset's worked solution, commas removed | `Number` | |
| `mmlu_pro[:category]` | `TIGER-Lab/MMLU-Pro`, `test` (12,032) | the letter of `answer_index` | `Choice` | 10 options; subsets stratified by `category` |
| `arc_challenge` | `allenai/ai2_arc`, `ARC-Challenge`, `test` (1,172) | the position of `answerKey` among the dataset's labels, as a letter | `Choice` | the dataset uses `A-D` or `1-4`; both become `A-D` |
| `gpqa_diamond` | `Idavidrein/gpqa`, `gpqa_diamond` (the whole set is the `train` split, 198) | the letter where the correct answer lands after shuffling | `Choice` | the dataset stores the correct answer and three wrong ones in separate columns; duelbench shuffles them with a fixed seed per question (`random.Random("gpqa|<record id>")`), the same for every contestant and every run; items are redacted |
| `aime:2026`, `aime:2025` | `MathArena/aime_2026`, `MathArena/aime_2025`, `train` (30 each) | the integer `answer` | `Number` | |
| `math500` | `HuggingFaceH4/MATH-500`, `test` (500) | the LaTeX `answer` | `Math` | stratified by `subject` |
| `simpleqa:verified` | the CSV of `google/simpleqa-verified` (1,000) | `answer` | `Judge` | needs `--judge` |
| `simpleqa:original` | OpenAI's `simple_qa_test_set.csv` (4,326) | `answer` | `Judge` | |
| `hle:text`, `hle:all` | `cais/hle`, `test` | `answer` | `Judge` with the HLE grading instructions | `text` drops the items with an image; the system prompt (exact answer or multiple choice) follows the HLE repository; items are redacted |

The prompts follow the zero-shot chain-of-thought form of the reference implementations (OpenAI
simple-evals for the multiple-choice template, MathArena for AIME, the HLE repository for HLE): the model may
reason, then must end with a stated format (`ANSWER: ...`, `Answer: $LETTER`, `\boxed{}`). If you want to
claim a number comparable with an official one, compare the prompt printed by `duel show <task>` with the
reference implementation first: small prompt differences move absolute scores.

### Code ([`catalog/code.py`](../src/duelbench/catalog/code.py))

Code tasks have no gold *answer*: they have **tests**. A reply passes if the program built from it exits
with code 0 in the sandbox.

| Task | Items from | Tests | How the program is built from the reply | Oracle |
|---|---|---|---|---|
| `humaneval_plus` | `evalplus/humanevalplus` (163 of 164: HumanEval/32 is left out, its published test rejects every answer, the reference solution included) | the dataset's `test` field (EvalPlus's extended tests) and `check(<entry point>)` | the code block of the reply; if it does not contain `def <entry point>`, it is treated as a body and put under the prompt's signature; then the tests | the prompt + the dataset's `canonical_solution` |
| `mbpp_plus` | `evalplus/mbppplus` (378) | the dataset's `test` field, after its `test_imports` | imports + the code block + the tests | the dataset's reference `code` |
| `multipl_e:<lang>` | `nuprl/MultiPL-E`, config `humaneval-<lang>` (about 160) | the dataset's `tests` | `splice_completion` (below) + the tests | none: MultiPL-E ships no reference solutions, so `duel check` cannot validate these tasks; `tests/multiple_e_answers.py` holds hand-written solutions used by the Docker tests instead |

MultiPL-E was designed for completion models: the prompt ends with an open function signature, the model
continues it, the continuation is cut at the first "stop token" (a line that starts a new top-level
definition), and the tests are appended. Chat models instead write the whole function in a code block.
[`splice_completion`](../src/duelbench/scorers/code.py) rebuilds the program MultiPL-E would have built:

1. find the prompt's signature line in the reply and keep what follows it (or, if the model renamed
   parameters, find the line that defines the same function name);
2. cut that body at the first stop token;
3. glue it after the original prompt, and add imports the reply declared that the prompt lacks (Rust `use`,
   Go imports actually used, Java `import`, C++ `#include`...), so a model is not penalised for formatting;
4. append the original tests, then compile and run with the same commands as MultiPL-E's container
   ([`sandbox/languages.py`](../src/duelbench/sandbox/languages.py)).

This step is the most heuristic part of the catalog. `tests/test_multiple_e.py` covers the known cases.

### Vision ([`catalog/vision.py`](../src/duelbench/catalog/vision.py), [`catalog/multimodal.py`](../src/duelbench/catalog/multimodal.py))

| Task | Items from | Gold answer | Notes |
|---|---|---|---|
| `imagenette` | fast.ai's `imagenette2-160.tgz` (validation folder, 3,925 photos) | the folder name, a WordNet id such as `n01440764` | the 10 class names come from the bundled `data/imagenet_classes.json` |
| `imagenet_v2` | `vaishaal/ImageNetV2`, matched-frequency archive (10,000) | the folder number `k` → the k-th WordNet id of ImageNet-1k | |
| `imagenet` | `ILSVRC/imagenet-1k`, `validation`, streamed (`-T pool=5000` first images) | the dataset's `label` index → WordNet id | gated |
| `mmmu[:subject]` | `MMMU/MMMU`, one config per subject, `validation` (900) | `answer`: a letter for multiple choice, a text otherwise | images `image_1` to `image_7` are sent before the text; letters are scored with `Choice`, open answers with `Includes`; needs a model that sees images |

Classification items carry the WordNet id as target and the task carries the label names and ids. That is
what lets very different models answer the same item:

- **timm** models output 1,000 logits (more for ImageNet-21k models). [`Timm._mapping`](../src/duelbench/models/local.py) maps
  each of the task's WordNet ids to the model's output index, so a 22k-class model or a 10-class task works;
- **CLIP / SigLIP** compare the image with the text `a photo of a {label}.` for every label and rank by
  similarity;
- **chat models** get the image and the labels as lettered options (up to 26), or, for 1,000 classes, are
  asked to name the object as precisely as they can (species, breed, exact kind of object); the name is
  matched to the labels by words first, spelling last
  ([`generative_classify`](../src/duelbench/models/base.py)): a label named whole wins if it contains the
  answer's head noun ("a laptop computer on a desk" -> laptop computer, but "barn owl" is an owl, not a barn),
  then labels sharing words with the answer ("shark" goes to the shark classes), and only then the closest spelling, so a
  generic answer is not turned into an unrelated label that looks alike ("bird" is never matched to
  "Briard" while a label containing "bird" exists). Plurals and spacing ("barber shop", "barbershop") do not
  matter. The task notes warn that this still favours specialised classifiers: a chat model loses the item
  whenever it answers less precisely than the label.

### Reasoning, embeddings ([`catalog/puzzles.py`](../src/duelbench/catalog/puzzles.py), [`catalog/embeddings.py`](../src/duelbench/catalog/embeddings.py))

| Task | Items from | Gold answer | Notes |
|---|---|---|---|
| `arc_agi_2` | the GitHub archive of `arcprize/ARC-AGI-2`, `data/evaluation/*.json` (120 puzzles, 167 test inputs) | the puzzle's test output grid | each test input is an item, grouped by puzzle; the reply's last grid of digits (or JSON list of lists) must match exactly |
| `stsb` | `sentence-transformers/stsb`, `test` (1,379 pairs) | the human similarity score | no per-item right or wrong: the metric is the Spearman correlation between the cosine similarities and the human scores, over the whole set |

### Made for duelbench ([`catalog/agents.py`](../src/duelbench/catalog/agents.py), [`catalog/games.py`](../src/duelbench/catalog/games.py))

These have no external source, so here is exactly how they are produced.

**`tool_math`** (40 items by default): generated by `_problems(n, seed)`. Five question templates rotate
(parts remaining after production and shipping, a product modulo a number, a power minus a number, a sum of
squares over a range, a count of multiples by inclusion-exclusion). The numbers are drawn with
`random.Random("tool_math|<seed>")`, so the same seed always gives the same 40 questions. The gold answer is
computed by Python with exact integer arithmetic in the same function. The model gets a `calculator` tool
(an arithmetic evaluator that parses the expression and allows only numbers, operators and a few functions;
it never calls `eval`) and must `submit` the number. Scored with `Number(rel_tol=0, abs_tol=0)`: exact.

**`bugfix`** (6 items): six tiny Python projects written by hand in the `BUGS` list (a median, Roman
numerals, a slug function, a bank account, leap years, merging dictionaries). Each has:

- the buggy source file and a visible test file that fails, both copied into the agent's workspace;
- a **hidden** test file (`test_hidden.py`), added to the workspace only after the agent has finished.

The score is 1 if `python -m unittest -q test_hidden` passes in a `python:3.12-slim` sandbox. There is no
oracle. With six items the confidence interval is very wide: this task demonstrates the workspace-agent
format more than it measures anything.

**Games** (`tictactoe`, `connect4`, and their `_solo` versions): there is no gold answer. Each item is an
**opening**: a few random legal moves (by default 2 for tic-tac-toe and 4 for Connect Four in the `versus`
tasks, 1 and 2 in the `_solo` tasks), drawn with a seeded generator and rejected if the game is already over ([`opening_samples`](../src/duelbench/tasks/games.py)).
The score is the game's result: 1 win, ½ draw, 0 loss. In `versus` tasks contestants play each other, both
sides of each opening. In `_solo` tasks each contestant plays both sides against an engine: minimax with
alpha-beta pruning ([`minimax_move`](../src/duelbench/tasks/games.py)), searching the whole tree for
tic-tac-toe (perfect play) and 4 moves deep for Connect Four, or random legal moves with `-T opponent=random`.
The `oracle` contestant plays the engine's move, `random` a random legal move. Note: a `_solo` task appears
in reports as `tictactoe_vs_minimax` (or `_vs_random`), not `tictactoe_solo`.

**Examples** (`examples/tasks/capitals`, `examples/tasks/unit_conversion.py`): 12 hand-written capital
questions, and a generated unit-conversion task showing a Python task with a parameter.

## From a reply to a score

Every scorer first removes `<think>...</think>` (and `<thinking>`, `<reasoning>`) blocks from the reply
([`util.strip_thinking`](../src/duelbench/util.py)); an unclosed block removes everything after it, so a
reply cut in the middle of its reasoning scores 0. Then:

| Scorer | How it reads the reply ([`scorers/match.py`](../src/duelbench/scorers/match.py)) | Correct when |
|---|---|---|
| `Number` | the number after the last `####`; else the last `\boxed{...}`; else after the last `answer:` / `final answer is` (also `réponse`); else the last number in the text | integers: exactly equal (any size); otherwise within a relative tolerance of 1e-6. No number found → 0 and `invalid` = 1 |
| `Choice` | [`extract_letter`](../src/duelbench/models/base.py), in this order: `Answer: X` / `answer is X` / `\boxed{X}` (last one); a lone letter on the first or last line; the last `(X)`; the last standalone capital letter that is a valid option | the letter equals the gold letter. No letter → 0 and `invalid` = 1 |
| `Math` | the last `\boxed{...}` (balanced braces), else after `final answer` | `math-verify` says equivalent (if installed), else equal after normalising LaTeX (`\dfrac`→`\frac`, spaces, `\left`, units in `\text{}`...) or numerically equal |
| `Exact` | the text after the last `Answer:` line, or the whole reply | equal to a target after lower-casing, removing punctuation and articles |
| `Includes` | the whole reply, normalised the same way | a target appears in it |
| `TopK` | the ranking returned by the classifier | top-1 is the gold class; top-5 is a secondary metric |
| `Code` | the longest code block tagged with the language, else the longest code block, else the whole reply ([`extract_code`](../src/duelbench/util.py)) | the assembled program exits with 0 in the sandbox within the timeout |
| `Judge` | the judge model reads the question, the reference answer and the reply, and must end with `GRADE: ...` | `CORRECT`; an unreadable grade scores 0 and counts as `judge_invalid` |
| `GridMatch` (ARC) | the last fenced block, else the text: the last JSON list of lists, or the last block of lines made of digits | the grid equals the target exactly; `right_shape` is a secondary metric |

The extracted answer is stored in each record (`answer`), next to the raw reply (`output`), so you can
always check what the scorer understood.

## What `duel check` proves, and what it does not

`duel check <task>` runs two contestants that need no model:

- **`oracle`** answers with the gold answer, in the format the task's `oracle` function writes (for GSM8K,
  `ANSWER: 18`). It must score 100%. If not, the scorer rejects a correct answer, or the data is broken
  (a target in a format the scorer cannot read, a class that is not in the label list...).
- **`random`** answers at random (a random letter, a random ranking, an empty string for open answers). It
  must stay near the chance level. If not, the scorer accepts too much.

What it does **not** prove:

- that the scorer accepts every correct format a real model might use (the oracle writes one format only):
  read a few records of a real run, especially the items scored 0, and the `invalid` share;
- that the gold answers are right: published datasets contain label errors (ImageNet and MMLU are known
  examples). duelbench takes the dataset's answers as they are;
- that the prompt is the one of the reference implementation (see above).

Tasks with a judge (`simpleqa`, `hle`) cannot be checked this way, because `duel check` has no judge: it
reports their items as not graded.

## Versions and reproducibility

The report records the selected item ids, the prompts as rendered (`samples.jsonl`) and every reply. It does
not pin the dataset version: catalog tasks download the current version of each Hugging Face dataset, and a
dataset can change upstream. A YAML task can pin one (`hf: {repo: ..., revision: <commit>}`); for a result
you publish, note the dataset revision you used.
