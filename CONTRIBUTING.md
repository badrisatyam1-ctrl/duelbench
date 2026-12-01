# Contributing

Thanks for helping. Results, duel ideas, tasks, backends, scorers and fixes are all welcome.

## Submitting a result

A result is a folder in `results/` with its question, its verdict and the raw run files. The whole procedure,
the rules and how results are reviewed: [results/README.md](results/README.md).

## Proposing a duel, discussing

Open a "Propose a duel" issue for a comparison you would like to see (and say whether you will run it), or
start a discussion for questions, ideas and debates about methods and results.

## Development setup

```bash
git clone <your fork> && cd duelbench
uv venv && uv pip install -e ".[dev,hf]"      # or: python -m venv .venv && pip install -e ".[dev,hf]"
pytest                                        # fast tests, no network, no Docker
pytest -m docker                              # sandbox tests (needs Docker; pulls a few images; MultiPL-E ones need .[hf])
ruff check src tests
```

## Adding a built-in task

1. Write a factory in the right module of `src/duelbench/catalog/` and register it with `@task(...)`.
2. Load the data from its original source on first use (`hf_dataset`, `fetch`); never commit dataset files.
3. Give the task its `description`, `source`, `license` and `citation`, and an `oracle` when a gold answer can
   be replayed (or `NO_ORACLE`).
4. Run `duel check <task>`: the oracle must score 100% and the random baseline must sit at chance level.
5. Add the task to `docs/tasks.md`.

Respect the dataset's terms: if it asks that items are not published (GPQA, HLE), set `redact=True` so reports
show item ids only.

## Adding a backend

Subclass `duelbench.models.base.Model`, declare `capabilities`, implement the methods you support (`generate`,
`classify`, `embed`, `predict`), raise `ModelError(retryable=...)` on failures, and register it in
`duelbench/models/__init__.py` (or ship it as a plugin with an entry point in the `duelbench.models` group).
Test the request format against a mocked HTTP transport (see `tests/test_models.py`).

## Statistics

Changes to `stats.py` need a test against a known value (a textbook example or another library's output).

## Pull requests

Keep them focused, add tests, update the documentation and `CHANGELOG.md`.
