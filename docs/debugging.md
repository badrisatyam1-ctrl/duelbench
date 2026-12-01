# Debugging and improving duelbench

How to find out why a score looks wrong, how to test a change, and the limitations to know before you trust
a number. [architecture.md](architecture.md) explains the pieces named here.

## The toolkit

| Question | Command |
|---|---|
| What can this machine run? | `duel doctor` |
| What exactly does the model receive? | `duel show <task> -n 3` (add `-T key=value` for parameters) |
| Does the scorer accept correct answers and reject random ones? | `duel check <task>` |
| Try on a handful of items | `duel run -t <task> -m <model> --limit 5`, or `--ids id1,id2` for specific items |
| See the full Python error | `DUELBENCH_DEBUG=1 duel run ...` |
| What happened during the run? | `runs/<run>/run.log` (retries, warnings, tracebacks of broken items) |
| Recompute the statistics after editing `stats.py` or `report/` | `duel report runs/<run>` |
| Re-score after editing a scorer or a task's scoring | run **the same command again**: the answers come from the cache, the scoring is new |
| Force new model calls | `--no-cache`, or `duel cache --clear <label>` |

A run that "does nothing" is usually waiting on a model: the progress bar shows one line per task and
contestant, and `run.log` shows retries as they happen.

## Reading a run folder

Everything is plain JSON lines, readable with a few lines of Python. Run these from the run folder.

```python
import json
recs = [json.loads(l) for l in open("records.jsonl")]

# all failures of one contestant, with the reason
for r in recs:
    if r["model"] == "small" and r["score"] == 0:
        print(r["sample_id"], "| answer:", r["answer"], "| error:", r["error"], "| stop:", r["stop_reason"])

# items where two contestants disagree (epoch 0)
by = {(r["model"], r["sample_id"]): r for r in recs if r["epoch"] == 0}
ids = {sid for (_, sid) in by}
for sid in sorted(ids):
    a, b = by.get(("small", sid)), by.get(("big", sid))
    if a and b and a["score"] != b["score"]:
        print(sid, a["score"], b["score"], "|", a["answer"], "vs", b["answer"])

# replies the scorer could not read (no number, no letter...)
print([r["sample_id"] for r in recs if (r.get("metrics") or {}).get("invalid") == 1.0])
```

The prompt each item was given is in `samples.jsonl`; the full numbers of the report in `results.json`.
`report.html` has an item explorer that shows the same thing with filters.

## Symptoms and causes

| Symptom | Likely cause | Where to look |
|---|---|---|
| a contestant scores 0 everywhere | it was stopped (bad key, model not pulled), or every reply is unreadable | the report's warnings; `error` and `answer` in the records; `duel show` to check the prompt states the answer format |
| high `invalid` share | the reply does not end in the expected format (`ANSWER: ...`, `Answer: X`, `\boxed{}`) | a few `output` fields; the prompt; the extraction rules in [inside-the-catalog.md](inside-the-catalog.md#from-a-reply-to-a-score) |
| high `truncated` share | `max_tokens` too small, typically for reasoning models: the reply was cut before the answer | `stop_reason: "length"`; raise it with `-p max_tokens=16000` or `?max_tokens=` on the contestant |
| `reasoning_chars` large and `output` empty | the model spent its whole budget thinking | same as above; for Ollama, `?think=false` |
| the oracle does not reach 100% in `duel check` | the scorer rejects the format the oracle writes, or targets are malformed | the failing items in the check's temporary run: rerun the oracle with `duel run -t <task> -m oracle --limit 50` and read its records |
| random scores far above chance | the scorer accepts too much (for example `includes` with a one-letter target) | the scorer; `chance` in the task |
| "skip X on Y: cannot see images" | the contestant lacks a capability the task needs | `capabilities` in the report's setup section; declare them with `?capabilities=generate,vision` on an OpenAI-compatible server, or with `options: {capabilities: ...}` in a duel file for `cmd:` |
| "N items not scored because the sandbox failed" | Docker is not running, an image failed to pull, a toolchain is missing (Seatbelt) | `duel doctor`; `scorer_error` in the records |
| code tasks all fail with a compile error | the model's code block was not extracted as expected, or MultiPL-E splicing went wrong | `explanation` in the records (the end of the compiler output); rebuild the program by hand with `splice_completion` |
| an API contestant is "stopped after 8 errors in a row" | rate limit not covered by retries, wrong model name, server down | `first_error` in the report; lower `--concurrency`; raise `--max-retries` |
| a re-run gives different answers | the model is not deterministic (most APIs, and current Claude models, which accept no temperature), or the cache was off | `cached_calls` in the records; use `--epochs` to measure this variation instead of hiding it |
| a chat model classifying images: a re-run after editing `generative_classify` reuses old rankings | the cache stores its final ranking, keyed by `GENERATIVE_CLASSIFY_VERSION` | bump that constant in [`models/base.py`](../src/duelbench/models/base.py) with any change to the prompt or the matching |
| a re-run gives the same answers after the provider updated the model | the cache key is built from the model *name*: the old answers are reused | `model_version` in the records; `duel cache --clear <label>` |
| "no clear difference" although one score is higher | the gap is below what this many items can detect | the minimum detectable effect in the verdict; more items, or `--epochs` if the prediction noise share is high |

## Debugging inside Python

The engine can be driven without the command line, which is the easiest way to step through it with a
debugger:

```python
import asyncio
from pathlib import Path
from duelbench.engine import Runner, RunOptions
from duelbench.models import create_model
from duelbench.registry import get_task
from duelbench.report import build

task = get_task("examples/tasks/capitals")
models = [create_model("oracle"), create_model("py:examples/models/keyword_classifier.py:Echo", label="lookup")]
run_dir = asyncio.run(Runner([task], models, RunOptions(out_dir=Path("runs"), limit=5)).run())
results = build(run_dir)
```

To look at one item in isolation:

```python
from duelbench.tasks.base import build_messages
s = task.load()[0]
print(build_messages(task, s))        # the exact messages
```

## Testing a change

```bash
pytest                 # fast tests: no network, no Docker (about 75 tests)
pytest -m docker       # sandbox tests: every language, no network inside the container
pytest -m "docker and network"   # MultiPL-E programs against the real tests
scripts/validate.sh    # all of the above plus `duel check` on the catalog (maintainers, needs Docker and Internet)
ruff check src tests
```

| Test file | Covers | Pattern to copy |
|---|---|---|
| `tests/test_stats.py` | every statistic against a textbook value or another library's output | compute by hand or with SciPy once, hard-code the expected number |
| `tests/test_scorers.py` | extraction of letters, numbers, `\boxed{}`, math equivalence, top-k, MultiPL-E splicing | a list of (reply, expected answer) pairs with `pytest.mark.parametrize` |
| `tests/test_engine.py` | the paired run, cache, retries, fatal errors, baselines, epochs | `FakeModel` from `tests/conftest.py`: a contestant that answers correctly with a given probability, can fail N times or fatally |
| `tests/test_models.py` | request and response formats of the adapters | `httpx.MockTransport`: a fake server function that checks the request body and returns a canned response |
| `tests/test_tasks.py` | templating, prompts, YAML tasks, sample selection | |
| `tests/test_multiple_e.py` | import hoisting and splicing per language; real MultiPL-E programs (Docker) | `tests/multiple_e_answers.py` |
| `tests/test_sandbox.py` | Seatbelt blocks network and home folder; Docker runners per language | |
| `tests/test_games.py` | rules, minimax against random, reproducible openings | |
| `tests/test_cli.py` | `new` → `check` → `run` → `report`, `import`, games | the `tmp_cwd` fixture (isolated folder and cache) |

Rules that keep results trustworthy:

- a change to `stats.py` comes with a test against a known value;
- a change to a scorer comes with replies it must accept **and** replies it must reject;
- a new task passes `duel check` (oracle 100%, random near chance) before anything else;
- a change to an adapter is tested with a mocked server, never against a paid API in the test suite.

## Known limitations and sharp edges

These are behaviours of the current version (0.1) worth knowing before you publish a number. Several are
candidates for fixes; contributions welcome.

**Statistics**

- **The Holm family is the whole run.** Every comparison of a run (all pairs, all tasks, judge and game
  pairings) is adjusted together. Adding a task or a contestant therefore makes every other verdict more
  conservative, and can turn "A is better" into "no clear difference". Decide the set of comparisons before
  looking at results, and keep exploratory runs separate from the one you report.
- **The minimum detectable effect is computed at the unadjusted 5% level.** With many comparisons, the gap
  needed to reach significance after Holm is larger than the MDE the report states.
- **Interval and test are separate procedures for paired binary scores**: the Bonett-Price interval and the
  exact McNemar p-value. Near the threshold, the interval can exclude 0 while the verdict says "no clear
  difference", or the reverse. The verdict always follows the Holm-adjusted p-value.
- **Bradley-Terry intervals resample individual games**, not openings, so with several contestants the
  rating intervals can be somewhat too narrow. Pairwise game comparisons are clustered by opening.
- **Errors count as 0, but stopped contestants do not.** Items a stopped contestant never attempted are
  excluded, and comparisons use only items both contestants have a score for (the report gives how many were
  left out). A contestant that dies half-way is compared on the first half only.
- **For corpus metrics (STS-B Spearman, WER), a failed item is excluded**, not penalised.
- **A contestant that failed on every item gets "No verdict".** A crash on all items (missing dependency, bad
  key, unreachable server) is a broken setup, not a weak model: the report says so and names the first error
  instead of announcing that the other contestant wins. A contestant that fails on only some items is still
  scored 0 on them and can lose normally.

**Epochs and the cache**

- **`--epochs` only measures something if the model samples.** The request is identical across epochs (only
  the cache key differs), so a deterministic backend at temperature 0 (Ollama, a local server) returns the
  same reply K times and the prediction-noise share is 0. Use a temperature above 0 for meaningful epochs.
- **Cached re-runs report the original latencies**, which are stored with each answer; only `wall_s` is new.
- **The cache trusts model names.** If a provider changes the model behind a name, cached answers stay. The
  `model_version` the API returns is recorded; clear that contestant's cache when it changes.

**Scoring**

- **The last-resort letter extraction is a guess.** When a reply has no explicit `Answer: X`, no `(X)` and no
  lone letter on its first or last line, `extract_letter` takes the last standalone capital letter that is a
  valid option. The pronoun "I" ("I think", "I'm") and the article "A" at the start of a sentence ("A quick
  check") are skipped, so a reply ending "...so I think it depends" is `invalid`, not option I. Other prose can still be misread, and such a
  guess is not flagged. The catalog prompts ask for a final `Answer: $LETTER` line, which avoids this in
  practice; check the `answer` field when a model ignores it.
- **Chat models classifying images among many classes** answer in free text, matched to the labels by words then
  spelling ([`_rank_by_text`](../src/duelbench/models/base.py)); read the `output` of the items scored 0 to see
  whether the model was wrong or only less precise than the label.
- **Chat models classifying images** are asked with fixed settings (`max_tokens=1024`, temperature 0), not
  the task's `generate` settings: a reasoning vision model can be cut before its answer.
- **The pairwise judge reads the stored outputs**: epoch 0 only, and replies longer than 6,000 characters
  are shown with their middle cut out.
- **`duel check` cannot check judge tasks** (`simpleqa`, `hle`): it has no `--judge` option.

**Reproducibility**

- **Redaction covers the reports, not the raw files.** For GPQA and HLE, `report.md` shows item ids only, but
  `samples.jsonl` and `records.jsonl` still hold the gold answers and the replies, and `report.html` embeds
  the gold answers. Strip them before publishing a run ([results/README.md](../results/README.md#datasets-that-must-not-be-published)).
- **Catalog datasets are not pinned to a revision** (see [inside-the-catalog.md](inside-the-catalog.md#versions-and-reproducibility)).
- **Timings are those of the machine at the time.** Local contestants run one after the other so they do not
  disturb each other, but nothing isolates the run from other programs on the machine.
- **Prompts are close to, not guaranteed identical to, the reference implementations.** Comparisons between
  contestants run with duelbench are the robust part; absolute scores may differ from official leaderboards.
