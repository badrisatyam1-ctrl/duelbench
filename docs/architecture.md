# How duelbench works inside

This page follows one run from the command line to the report, and names the file and function that does
each step. Read it with the code open: every section points to where things happen.

## The pipeline in one picture

```text
duel run -t gsm8k -m A -m B --limit 200
  │
  │  cli.py: cmd_run
  ├─► registry.get_task("gsm8k")        → a Task (dataset loader, prompt, scorer, oracle...)
  ├─► models.create_model("A"), ("B")   → two Model objects (adapters)
  └─► engine.Runner(tasks, models, options).run()
        │
        ├─ task.load()                   → list[Sample]          (download once, then cached on disk)
        ├─ select_samples(...)           → the same subset for everyone (seeded, stratified)
        ├─ for each contestant, for each sample (and epoch):
        │     solvers.solve(task, sample, model, ctx)
        │        build_messages(task, sample)  → the prompt (list of Message)
        │        GenerateRequest / ClassifyRequest / EmbedRequest / PredictRequest
        │        Runner.call(model, kind, request)   → cache lookup, else model.generate(...), retries
        │        → Outcome (text, output, usage, latency, errors...)
        │     task.scorer(sample, outcome, ctx)      → Score (value 0..1, extracted answer, extras)
        │     → one line in records.jsonl
        │
        └─ report.build(run_dir)
              results.compute: per-item scores → intervals, paired tests, Holm, verdicts → results.json
              markdown.write → report.md      html.write → report.html      terminal.show → the summary
```

Three ideas carry the whole design:

1. **Typed requests.** A task never talks to a model directly. It builds a request of one of four types
   (generate, classify, embed, predict) and every adapter knows how to answer each type, natively or by
   emulation. This is what lets a ResNet and a chat model answer the same ImageNet item.
2. **Everything is recorded, statistics come after.** The run writes raw records only. The statistics are a
   pure function of the run folder (`report/results.py`), so you can recompute or change them at any time
   with `duel report RUN_DIR`, without calling a model again.
3. **Every model call is cached.** Re-running a command, adding a contestant or resuming after a crash never
   pays twice for an answer that is already known.

## Module map

All paths are under [`src/duelbench/`](../src/duelbench/).

| File | Role |
|---|---|
| [`cli.py`](../src/duelbench/cli.py) | the `duel` command: one function `cmd_<name>` per sub-command |
| [`config.py`](../src/duelbench/config.py) | reads duel files (`duel run duel.yaml`) |
| [`registry.py`](../src/duelbench/registry.py) | finds tasks: built-in catalog, plugins, `./tasks/`, paths; the `@task` decorator |
| [`types.py`](../src/duelbench/types.py) | the data types everything exchanges: `Sample`, `Message`, `Image`, requests, results, `Outcome`, `Score` |
| [`engine.py`](../src/duelbench/engine.py) | `Runner`: sample selection, scheduling, cache, retries, failure policy, records |
| [`cache.py`](../src/duelbench/cache.py) | the SQLite cache of model outputs |
| [`stats.py`](../src/duelbench/stats.py) | the statistics, numpy only (see [statistics.md](statistics.md)) |
| `tasks/` | what a task is and how a model is asked |
| ├ [`base.py`](../src/duelbench/tasks/base.py) | the `Task` dataclass, `build_messages` (sample → prompt), gold-answer helpers |
| ├ [`solvers.py`](../src/duelbench/tasks/solvers.py) | one solver per task kind, the `oracle` and `random` baselines, `incapable` (can this contestant take this task?) |
| ├ [`yaml_task.py`](../src/duelbench/tasks/yaml_task.py) | turns a `task.yaml` + data file into a `Task` |
| ├ [`data.py`](../src/duelbench/tasks/data.py) | reading JSONL/JSON/CSV, downloads, the Hugging Face Hub |
| ├ [`agent.py`](../src/duelbench/tasks/agent.py) | the tool-use loop, the text protocol, workspaces, external agent CLIs |
| └ [`games.py`](../src/duelbench/tasks/games.py) | game rules, the minimax engine, matches between contestants |
| `models/` | one adapter per kind of backend |
| ├ [`__init__.py`](../src/duelbench/models/__init__.py) | parsing a spec (`label=backend:name?opt=v`), the `BACKENDS` table, `create_model` |
| ├ [`base.py`](../src/duelbench/models/base.py) | the `Model` base class, `ModelError`, chat-model classification, letter extraction |
| ├ [`openai_compat.py`](../src/duelbench/models/openai_compat.py) | OpenAI and every server speaking its protocol (vLLM, llama.cpp, Gemini, OpenRouter...) |
| ├ [`anthropic.py`](../src/duelbench/models/anthropic.py) | Anthropic through the official SDK |
| ├ [`ollama.py`](../src/duelbench/models/ollama.py) | Ollama's native API (exact timings, weights digest) |
| ├ [`local.py`](../src/duelbench/models/local.py) | PyTorch models in-process: timm, CLIP/SigLIP, transformers, sentence-transformers; the micro-batcher |
| ├ [`external.py`](../src/duelbench/models/external.py) | `cmd:` (any program speaking JSON) and `py:` (any Python function or class) |
| ├ [`baselines.py`](../src/duelbench/models/baselines.py) | `oracle`, `random`, `constant:` |
| └ [`http.py`](../src/duelbench/models/http.py) | HTTP status codes → retryable or fatal errors |
| `scorers/` | turning an answer into a number |
| ├ [`match.py`](../src/duelbench/scorers/match.py) | exact, includes, regex, choice, number, math, f1, topk, wer, custom functions |
| ├ [`code.py`](../src/duelbench/scorers/code.py) | running code against tests; the MultiPL-E splicing |
| └ [`judge.py`](../src/duelbench/scorers/judge.py) | LLM judges, pointwise and pairwise |
| `sandbox/` | where model-written code runs (see [sandbox.md](sandbox.md)) |
| `report/` | `results.py` (numbers), `markdown.py`, `html.py`, `terminal.py`, `fmt.py` (verdict sentences), `progress.py` |
| `catalog/` | the built-in benchmarks, one module per domain (see [inside-the-catalog.md](inside-the-catalog.md)) |
| [`device.py`](../src/duelbench/device.py), [`util.py`](../src/duelbench/util.py) | GPU choice, machine description; templating, hashing, downloads, safe archive extraction |

## The data types

Defined in [`types.py`](../src/duelbench/types.py). They are small dataclasses that can be turned into JSON,
which is what makes caching and resuming possible.

| Type | What it holds | Made by | Used by |
|---|---|---|---|
| `Sample` | one item: `id`, `input` (text, dict, image, messages), `target` (gold answer, or a list of acceptable ones), `choices`, `metadata`, `group` | the task's dataset loader | everything |
| `Message`, `Image` | a chat message; its content is a string or a list mixing strings and images | `build_messages` | adapters |
| `GenerateRequest` | messages + `max_tokens`, `temperature`, `top_p`, `stop`, `seed`, `tools`, `extra` (provider-specific fields) | solvers | `Model.generate` |
| `ClassifyRequest` | an input (image or text), the label names, their ids (WordNet ids for ImageNet), `k` | `solve_classify` | `Model.classify` |
| `EmbedRequest` | a list of texts | `solve_embed` | `Model.embed` |
| `PredictRequest` | the raw input, for anything else | `solve_predict` | `Model.predict` (`py:` and `cmd:`) |
| `GenerateResult`... | the answer: text, reasoning, tool calls, stop reason, tokens, latency | adapters | solvers |
| `Outcome` | everything one contestant produced for one item, possibly over several calls (an agent episode, a game) | solvers | scorers, records |
| `Score` | `value` (usually 0 or 1), the extracted `answer`, an `explanation`, `extra` (numbers become secondary metrics) | scorers | records |

Each request has a `key()` method: the JSON form used to build the cache key. Images enter the key by their
SHA-256 and their path, not their bytes.

## Step by step

### 1. Finding the task

[`registry.get_task(spec, **params)`](../src/duelbench/registry.py) accepts four forms:

- a catalog name, with an optional variant: `gsm8k`, `aime:2026`, `multipl_e:rs` (the variant is passed to
  the factory as `variant=`);
- a directory containing `task.yaml`, or the YAML file itself → [`yaml_task.load_yaml_task`](../src/duelbench/tasks/yaml_task.py);
- a Python file, `file.py` or `file.py:name`, that defines a task with `@task`;
- any name registered by an installed plugin (entry point group `duelbench.tasks`).

A catalog task is a plain Python function decorated with `@task(...)` that returns a `Task`. The decorator
only stores the function in a dictionary (`_TASKS`); the function runs when the task is requested, with the
`-T key=value` parameters as arguments. Nothing is downloaded at that point: `Task.dataset` is a function
that is called later, by `task.load()`.

### 2. Building the contestants

[`models.create_model(spec)`](../src/duelbench/models/__init__.py) splits `label=backend:name?a=1&b=x` with
`parse_spec`, looks the backend up in `BACKENDS` (or in plugins, group `duelbench.models`), and builds the
adapter. Options named `temperature`, `top_p`, `max_tokens`, `seed` become the contestant's own generation
settings (`model.params`); `Model.merged` applies them over the task's settings for every request. Everything
after `cmd:` is a shell command, so a `cmd:` contestant takes no `?options` (use a duel file).

Each adapter declares `capabilities` (`generate`, `vision`, `tools`, `classify`, `embed`, `predict`,
`agent`) and a `default_concurrency` (how many requests it may have in flight). Ollama reads its real
capabilities from the server in `start()`.

### 3. Choosing the items

[`engine.select_samples`](../src/duelbench/engine.py):

- `--ids a,b,c` → exactly those items;
- no `--limit`, or a limit above the dataset size → every item;
- `--first` → the first N (kept for debugging; usually a bad idea, since many datasets are sorted);
- otherwise a random subset drawn with `random.Random(f"{seed}|{task name}")`, so the same command always
  gives the same items. If the task sets `stratify` (a metadata column, or `"target"` for classes), the
  draw goes round-robin over the strata, so a 100-item subset of MMLU-Pro covers all 14 categories.

Every contestant gets this same list. That is the paired design the statistics rely on. The list is
written to `samples.jsonl` (with the prompt as rendered, unless the task is `redact`ed) and the ids to
`run.json`.

### 4. Scheduling

In [`Runner.run`](../src/duelbench/engine.py), for each task:

- contestants are grouped by `model.resource()`. Everything that computes on this machine (PyTorch models,
  Ollama on localhost, servers on localhost, `py:`, `cmd:`) shares the group `this-machine`; a server elsewhere on
  the local network (private address, Docker or LAN name: `is_local_host` in `openai_compat.py`) is a group of its
  own, as is each Ollama host; each remote API contestant is a group of its own;
- groups run at the same time, and contestants inside a group run **one after the other**. So two local
  models never compete for the CPU, GPU or memory (their timings stay honest), while APIs are queried in
  parallel;
- inside one contestant, items and epochs run concurrently, limited by an `asyncio.Semaphore` of size
  `model.concurrency` (1 for Ollama and local servers, 8 for OpenAI and Anthropic, 64 for PyTorch models so
  that batches fill up; `--concurrency` overrides it).

Before the first item, `task.setup(runner)` prepares what needs preparing (for code tasks: pulling or
building the sandbox images), so that this time is not counted in the measurements.

### 5. Asking the model: solvers

[`solvers.solve`](../src/duelbench/tasks/solvers.py) picks how to ask, in this order:

1. the contestant is `oracle` or `random` → it answers from the gold answer or at random, without any call;
2. the task has its own `solver` (games against an engine do) → that function;
3. otherwise the solver of the task's `kind`:

| kind | What happens |
|---|---|
| `generate`, `choice` | `build_messages` renders the prompt (for `choice`, the options are appended as `A. ... B. ...` unless the prompt already shows them), one `GenerateRequest`, the reply text is the outcome |
| `classify` | one `ClassifyRequest` with the task's labels; a native classifier ranks the labels, a chat model gets them as lettered options (26 at most) or names the object, matched to the labels by words, then spelling ([`generative_classify`](../src/duelbench/models/base.py)) |
| `embed` | the two texts of the pair in one `EmbedRequest`; the outcome is the cosine similarity of the two vectors |
| `predict` | the raw input in a `PredictRequest`, for `py:` and `cmd:` contestants |
| `agent` | the loop in [`agent.run_agent`](../src/duelbench/tasks/agent.py): send messages and tools, run the tool calls the model asks for, send back the results, until the model answers, calls `submit`, or reaches `max_turns`. Models without native tool calling get a text protocol (`Action:` / `Action Input:` / `Final Answer:`). With a `workspace`, the files live in a sandbox session and the model gets `bash`, `read_file`, `write_file`; at the end the task's hidden check runs there |
| `versus` | handled by `Runner.run_versus` (step 8), not by `solve` |

[`solvers.incapable`](../src/duelbench/tasks/solvers.py) checks first whether the contestant can take the
task at all (a text-only model on an image task, a classifier on a chat task). If not, it is skipped for that
task and the report says why.

### 6. Calling the model: cache and retries

Every call goes through [`Runner.call`](../src/duelbench/engine.py):

1. If the contestant was stopped earlier, raise `Aborted` (the item becomes "not run").
2. Compute the cache key: SHA-256 of `{model fingerprint, call kind, request.key(), epoch}`. The fingerprint
   ([`Model.fingerprint`](../src/duelbench/models/base.py)) is the backend, the name, the generation
   settings and the options that can change the answer; options that only change speed or location
   (`api_key`, `concurrency`, `device`, `batch_size`, `host`...) are left out. Ollama adds the weights'
   digest, so a re-pulled model does not reuse old answers. Baselines are never cached.
3. Cache hit → return the stored result, marked `cached=True`.
4. Otherwise call the adapter. A `ModelError(retryable=True)` (timeout, connection error, HTTP 408/409/425/429
   or 5xx) is retried up to `--max-retries` times (default 4), waiting 1, 2, 4, 8 s plus jitter, or the
   server's `Retry-After` (at most 120 s). A non-retryable error is raised at once.
5. Store the result in the cache.

The epoch is part of the key, so `--epochs 4` makes four distinct calls per item. Note that the request
itself is identical across epochs: a deterministic backend at temperature 0 gives four identical answers.

### 7. Scoring and the failure policy

[`Runner.run_sample`](../src/duelbench/engine.py) turns the outcome into a score and a record:

| What happened | Score | Why |
|---|---|---|
| normal answer | whatever the scorer returns | |
| the model call failed (after retries) | **0** (or excluded for corpus metrics) | a contestant that crashes on hard items must not get a better score by skipping them; errors are counted apart |
| the contestant was stopped before this item | excluded ("not run") | it was never attempted |
| the scorer or the sandbox failed | excluded, counted as `scorer_errors` | not the contestant's fault |
| `oracle` on a task without a gold output (`NO_ORACLE`) | excluded | |

A contestant is stopped (`Runner.dead`) when an error is marked `fatal` (bad API key, unknown model, missing
capability) or after `fail_after = 8` errors in a row. Its remaining items are "not run".

Each record is appended to `records.jsonl` and flushed immediately, so a crash loses at most the item in
progress.

### 8. Judges and games

- **Pairwise judging** (`task.pairwise`, for example `pairwise: true` in a YAML task): after all contestants
  have answered, [`Runner.run_pairwise`](../src/duelbench/engine.py) reads their epoch-0 outputs back from
  `records.jsonl` and asks the `--judge` model to compare every pair of answers on every item, twice, with the
  order swapped ([`PairwiseJudge.compare`](../src/duelbench/scorers/judge.py)). Results go to `pairwise.jsonl`.
- **Games** (`kind="versus"`): [`Runner.run_versus`](../src/duelbench/engine.py) plays every pair of
  contestants, one pair at a time, on every opening, once with each side
  ([`games.play_match`](../src/duelbench/tasks/games.py)). Each move is one `GenerateRequest` showing the
  rules, the board, the history and the legal moves; an illegal or unreadable move gets two more tries (the
  second and third at temperature 0.7), then the game is forfeited. Results go to `matches.jsonl`.

### 9. The report

[`report.build(run_dir)`](../src/duelbench/report/__init__.py) reads the run folder only:

1. [`results.compute`](../src/duelbench/report/results.py): for each task and contestant, average the epochs
   per item, compute the interval; for each pair, compare item by item on the items both have a score for;
   then adjust every p-value of the run together (Holm) and write a verdict for each comparison. Details in
   [statistics.md](statistics.md).
2. `results.json`, then `report.md` ([`markdown.py`](../src/duelbench/report/markdown.py)), `report.html`
   ([`html.py`](../src/duelbench/report/html.py), self-contained, with an item-by-item explorer), and the
   terminal summary ([`terminal.py`](../src/duelbench/report/terminal.py)). The verdict sentences come from
   [`fmt.sentence`](../src/duelbench/report/fmt.py).

## The run folder

`runs/<YYYYMMDD-HHMMSS>-<name>/`. A re-run creates a new folder; thanks to the cache it costs nothing for the
answers already known. An interrupted folder stays as it is, marked `"status": "interrupted"`.

| File | Content |
|---|---|
| `run.json` | duelbench version, the exact command, options, machine (CPU, memory, GPUs), each contestant's `describe()` (backend, options, device, Ollama digest, dropped parameters...), each task's `info()` plus `n_total`, `n_selected`, `epochs` and the selected `sample_ids`, then at the end: status, duration, warnings, skipped and stopped contestants, wall time per task and contestant, cache hits, sandbox description. Rewritten atomically during the run |
| `run.log` | what was printed: retries, warnings, tracebacks of broken items |
| `samples.jsonl` | one line per selected item: `task`, `sample_id`, `group`, the rendered `prompt`, `target`, `choices`, `metadata` |
| `records.jsonl` | one line per contestant × item × epoch (below) |
| `pairwise.jsonl` | one line per judge comparison: `a`, `b`, `sample_id`, `winner` (A, B or tie), `score_a`, `consistent`, the two raw `verdicts` |
| `matches.jsonl` | one line per game: `a`, `b`, `sample_id` (the opening), `a_first`, `score_a`, `moves`, `invalid_a`, `invalid_b`, `forfeit`, `history`, the `final` board |
| `results.json` | every number of the report |
| `report.md`, `report.html` | the reports |

A record (`records.jsonl`), with the fields you will look at most:

```json
{"task": "gsm8k", "model": "small", "sample_id": "0", "epoch": 0, "group": null,
 "score": 1.0, "answer": "18", "target": "18",
 "output": "Janet's ducks lay 16 eggs... ANSWER: 18", "reasoning_chars": null,
 "explanation": null, "error": null, "scorer_error": null, "stop_reason": "stop",
 "metrics": {"invalid": 0.0}, "usage": {"input_tokens": 112, "output_tokens": 164},
 "latency_s": 3.21, "wall_s": 3.22, "calls": 1, "cached_calls": 0,
 "extra": {"decode_tok_s": 61.0, "model_version": "qwen3:1.7b"}}
```

`answer` is what the scorer extracted, `output` the raw text (cut to 6,000 characters, keeping the start and
the end), `metrics` the scorer's secondary numbers. Agent records also carry the last 40 messages of the
`transcript`.

## The cache

[`cache.py`](../src/duelbench/cache.py): one SQLite table `outputs(key, model, kind, value, created)` in
`~/.cache/duelbench/cache.sqlite` (or `$DUELBENCH_HOME/cache.sqlite`; `$XDG_CACHE_HOME` is honoured). Datasets
downloaded by duelbench go to `~/.cache/duelbench/data/`; Hugging Face datasets stay in the Hugging Face cache.

What changes the key, and therefore triggers new calls: the prompt (any change to the template or the data),
the generation settings, the contestant's options, the epoch, the Ollama weights. What does not: the scorer,
the statistics, the report. So after fixing a scorer, **run the same command again**: every answer comes from
the cache and is scored anew. `duel report` alone only recomputes the statistics from the existing records.

`duel cache` shows the size per contestant; `duel cache --clear <label>` removes one contestant's answers.

## The command line

| Command | Function | Does |
|---|---|---|
| `duel run` | `cmd_run` | builds tasks and contestants, runs, builds the report; exit code 1 if the run did not complete |
| `duel report DIR` | `cmd_report` | recomputes statistics and reports from a run folder |
| `duel tasks [--tag]` | `cmd_tasks` | lists registered tasks |
| `duel show TASK -n 3` | `cmd_show` | loads the data and prints prompts exactly as a model receives them |
| `duel check TASK` | `cmd_check` | runs `oracle` and `random` on 50 items without cache: the oracle must reach 100%, random must stay near chance |
| `duel new NAME --kind` | `cmd_new` | writes a `task.yaml` and a `data.jsonl` template |
| `duel models` | `cmd_models` | prints the spec cheat sheet |
| `duel doctor` | `cmd_doctor` | GPU, PyTorch device, optional packages, Docker, Seatbelt, Ollama, API keys |
| `duel cache [--clear]` | `cmd_cache` | cache statistics, clearing |
| `duel compare A B` | `cmd_compare` | merges run folders (same tasks and items) into a new one and reports it |
| `duel import FILE` | `cmd_import` | turns a CSV/JSONL of `task, model, sample_id, score[, epoch, group]` into a run folder and reports it |

Set `DUELBENCH_DEBUG=1` to see the full Python traceback instead of a one-line `error:` message.

## Where to extend

| You want to add | Write | Register in |
|---|---|---|
| a benchmark | a `@task` factory in `catalog/<domain>.py` | `CATALOG_MODULES` in `registry.py` if it is a new module; [docs/tasks.md](tasks.md) |
| a task without touching duelbench | a `task.yaml` or a `@task` file in `./tasks/`, or a package | entry point `duelbench.tasks` |
| a kind of model | a `Model` subclass in `models/` | `BACKENDS` in `models/__init__.py`, or entry point `duelbench.models` |
| a scorer | a `Scorer` subclass (or any `f(sample, outcome)`) in `scorers/match.py` | `SCORERS` (for YAML names) |
| a statistic | a function in `stats.py`, tested against a known value | used in `report/results.py`, shown in `markdown.py`, `html.py` |
| a programming language | a `Language(...)` in `sandbox/languages.py` | `_add(...)` |
| a game | a `Game` subclass in `tasks/games.py` | `GAMES`, and a factory in `catalog/games.py` |

[debugging.md](debugging.md) explains how to test each change.
