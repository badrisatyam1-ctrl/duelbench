# duelbench documentation

## Reading order

**To use duelbench**

1. [../README.md](../README.md): install, quick start, the main ideas.
2. [contestants.md](contestants.md): how to name the AIs you compare (`ollama:`, `openai:`, `timm:`, `py:`, `cmd:`...).
3. [tasks.md](tasks.md): the built-in benchmarks.
4. [writing-tasks.md](writing-tasks.md): your own task in two files, or in Python.
5. [statistics.md](statistics.md): how to read a verdict, with a worked example.
6. [sandbox.md](sandbox.md): how model-written code is isolated.

**To understand, debug or extend it**

1. [architecture.md](architecture.md): one run followed from the command line to the report; which file does
   what; the run folder and the cache.
2. [inside-the-catalog.md](inside-the-catalog.md): how each built-in task is made, where its questions and
   gold answers come from, how a reply becomes a score.
3. [debugging.md](debugging.md): tools, symptoms and causes, testing a change, known limitations.
4. [../CONTRIBUTING.md](../CONTRIBUTING.md): development setup and the rules for contributions.

**To share results**

- [../results/README.md](../results/README.md): the community results, the rules, how to submit one and how
  it is reviewed.

**To decide whether it fits your research**

- [why-duelbench.md](why-duelbench.md): the question it answers, what already exists, what it adds, what it
  is not.

## Glossary

| Word | Meaning |
|---|---|
| task | a set of items, a way to ask a model, and a way to score its reply |
| item, sample | one question or input (`Sample`): `input`, `target` (the gold answer), optional `choices`, `group`, `metadata` |
| contestant | one AI system under test, named by a spec such as `ollama:qwen3:1.7b` |
| backend, adapter | the class that talks to one kind of AI (`models/`) |
| capability | what a contestant can do: `generate`, `vision`, `tools`, `classify`, `embed`, `predict`, `agent` |
| kind | how a task asks: `generate`, `choice`, `classify`, `embed`, `predict`, `agent`, `versus` |
| request, result | the typed message sent to a contestant and its answer (`GenerateRequest`, `ClassifyResult`...) |
| solver | the code that turns an item into requests and collects the outcome (`tasks/solvers.py`) |
| outcome | everything a contestant produced for one item |
| scorer | turns an outcome into a score, usually 0 or 1 |
| oracle, random | reference contestants: the gold answer, and random answers; used by `duel check` |
| epoch | one more attempt on every item (`--epochs`) |
| group, cluster | items that are not independent (same passage, same puzzle, same opening) |
| paired comparison | comparing two contestants item by item on the same items |
| Holm correction | the adjustment of all p-values of a run for the number of comparisons |
| MDE | minimum detectable effect: the smallest gap these items could reliably detect |
| run folder | `runs/<date>-<name>/`: everything a run produced |
