<!-- Thanks for contributing. Keep the section that applies, delete the other. -->

## What this pull request does

<!-- One or two sentences. For a result: the question it answers and the verdict. -->

## If it adds a result (see results/README.md)

- [ ] a folder `results/<YYYY-MM-DD>-<short-name>/` with `RESULT.md`, `duel.yaml` and `run/`
- [ ] the question and the plan were written before running; this is the planned run (exploratory runs are mentioned in the card)
- [ ] no `--first`, no `--ids` without a stated reason; `"status": "complete"` in `run.json`
- [ ] `duel report` on a copy of `run/` reproduces `results.json` exactly (step 5 of the guide)
- [ ] no API key, token or personal path in the files
- [ ] items of GPQA, HLE or non-redistributable datasets are stripped
- [ ] under 50 MB, `records.jsonl` gzipped if it is above 5 MB
- [ ] `status: submitted` in `RESULT.md`, and `python scripts/results_index.py` was run (it updates `results/README.md`)
- [ ] I agree that the result card and run files are published under CC BY 4.0

## If it changes the code or the docs

- [ ] tests added or updated, `pytest` and `ruff check src tests` pass
- [ ] a new task passes `duel check`; a statistic is tested against a known value
- [ ] the documentation and `CHANGELOG.md` are updated
