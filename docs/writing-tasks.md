# Writing tasks

A task is three things: **items** (a dataset of samples), **a way to ask** (a prompt and a kind), and **a way to
score** (a scorer). Start from a template:

```bash
duel new my_task --kind generate      # or choice, classify, code
duel check tasks/my_task              # loads the data, renders prompts, runs the oracle and random baselines
duel show tasks/my_task -n 3          # prints three prompts as the models will see them
```

Tasks in `./tasks/<name>/task.yaml` are found automatically (`duel tasks` lists them); any other path works too
(`-t path/to/task.yaml` or `-t path/to/dir`).

## task.yaml

```yaml
name: support_faq                  # defaults to the directory name
description: Questions customers really ask
kind: generate                     # generate | choice | classify | code | predict
dataset:
  path: data.jsonl                 # .jsonl, .json, .csv or .tsv, relative to this file
  # url: https://example.org/data.csv          (downloaded once into the cache)
  # hf: {repo: org/name, config: default, split: test}
  fields: {input: question, target: answer}   # only if your columns have other names
prompt: |
  Answer the customer's question in one sentence.

  Question: {{ question }}
system: You are a support agent for ACME.     # optional
scorer: judge                      # see the scorer list below
generate:
  max_tokens: 512
  temperature: 0
epochs: 1                          # attempts per item (overridden by --epochs)
stratify: category                 # with --limit, draw a subset balanced over this column
tags: [custom, support]
source: internal
license: proprietary
```

### Columns

Each line of the data file is one item. Recognised columns (or map yours with `fields`):

| Column | Meaning |
|---|---|
| `id` | unique id (defaults to the line number) |
| `input` / `question` / `prompt` / `problem` / `text` | what the model is asked |
| `target` / `answer` / `label` / `expected` | the gold answer; a list means "any of these" |
| `choices` / `options` | multiple-choice options (a list); the target is then a letter, an index or the option text |
| `group` | items sharing a group are correlated (e.g. same passage): intervals are clustered |
| `image` | a path (relative to task.yaml) or URL of an image given to the model |

Every column is available in the prompt as `{{ column }}` (dotted access works: `{{ meta.topic }}`). For
multiple choice, `{{ choices }}` renders `A. … / B. …`; if the prompt does not use it, the options and the
instruction "Answer with the letter of the correct option." are appended.

The template language is deliberately minimal: `{{ name }}` substitution and nothing else. For anything more,
write the task in Python.

### Kinds

| Kind | The model is asked to | Default scorer |
|---|---|---|
| `generate` | answer freely | `exact` (after an `Answer:` line if there is one) |
| `choice` | pick a lettered option | `choice` |
| `classify` | pick one of `labels:` (images or text) | `topk` (top-1, plus top-5 as a secondary metric) |
| `code` | write a program; `language: rust` and a `tests` column appended after the code | `code` |
| `predict` | anything: the raw input goes to a `py:` or `cmd:` contestant | set one |

### Scorers

| Name | Scores | Options |
|---|---|---|
| `exact` | normalised exact match (case, punctuation, articles) against any target | `ignore_case`, `strip_punct` |
| `includes` | a target appears in the answer | `ignore_case` |
| `regex` | extract with a regular expression, then exact match | `pattern`, `group` |
| `choice` | the option letter the model chose | |
| `number` | the final number (`#### 42`, `\boxed{42}`, `Answer: 42`, else the last number); integers exactly | `rel_tol`, `abs_tol` |
| `math` | LaTeX answer in `\boxed{}`, equivalence with math-verify when installed | |
| `f1` | token-level F1 (SQuAD) | |
| `topk` | rank of the gold class | `k` |
| `code` | runs the program in the sandbox, 1 if it exits with 0 | `language`, `timeout` |
| `judge` | an LLM judge grades CORRECT / INCORRECT / NOT_ATTEMPTED (needs `--judge`) | `template`, `grades` |
| `wer` | word error rate (corpus-level) | |
| `file.py:function` | your function `f(sample, outcome) -> bool \| float \| dict` | |

Add `pairwise: true` to also have the judge compare the contestants' answers two by two (both orders), which
suits open-ended tasks without a single correct answer.

## Python tasks

Write a file in `./tasks/` (or anywhere, then `-t file.py`):

```python
from duelbench import Sample, Task, task
from duelbench.scorers import Number

@task("unit_conversion", tags=["custom"], description="Convert units without a calculator")
def unit_conversion(n: int = 100):
    def load():
        for i in range(n):
            km = 3 + i * 7
            yield Sample(id=str(i), input=f"How many metres are {km} km?", target=str(km * 1000))

    return Task(name="unit_conversion", dataset=load, kind="generate",
                prompt="{{ input }} Answer with the number only.", scorer=Number(),
                generate={"max_tokens": 64, "temperature": 0}, oracle=lambda s: s.target)
```

Parameters of the factory become task parameters: `duel run -t unit_conversion -T n=50 ...`. A task named
`name:variant` receives the variant as `variant=`.

Useful `Task` fields beyond the YAML ones: `prompt` may be a function returning a string or a list of
`Message` (with images: `Message("user", [Image(path=...), "question"])`); `solver` replaces how the model is
asked (an async function `(task, sample, model, ctx) -> Outcome`, with `ctx.generate(model, request)` going
through the cache and retries); `metric` sets a corpus-level metric; `oracle` returns what a perfect model would
answer (or `NO_ORACLE`); `redact=True` keeps items out of reports when the dataset asks for it; `setup` prepares
resources (for instance sandbox images) before timing starts.

Agent tasks: `kind="agent"` with `tools=[Tool(name, description, json_schema, fn)]`; add
`workspace=lambda s: {"file.py": "..."}` and `sandbox={"image": "python:3.12-slim", "check": "python -m unittest"}`
for a sandboxed workspace whose hidden files (`sample.metadata["hidden_files"]`) are added before the check runs.
See `src/duelbench/catalog/agents.py`.

## Sharing tasks as a package

Publish a package with an entry point, and `duel tasks` picks it up once installed:

```toml
[project.entry-points."duelbench.tasks"]
my_benchmark = "my_package.tasks:my_benchmark"
```

## Checklist before trusting a task

- `duel check` passes: the oracle scores 100% (the scorer accepts correct answers) and random stays near chance
  (the scorer does not accept anything).
- `duel show` prompts read well, and the expected answer format is stated in the prompt.
- Enough items: with 100 binary items, the 95% interval is about ±10 points; with 1,000, about ±3. The report's
  minimum detectable effect tells you whether a comparison could have been decided at all.
- Items are not public if you want to measure models that may have trained on them.
