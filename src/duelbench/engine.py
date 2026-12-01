"""The engine: runs every contestant on the same samples and records everything.

Design points:
* paired design: all contestants get exactly the same samples (and epochs);
* asynchronous: API models are called concurrently; local models that share a
  device or a server run one after the other (no interference, honest timings);
* every model call goes through the cache: re-runs, resumes and extra contestants
  cost nothing for what is already known;
* failures are data: an error is recorded and scored as a failure, reported apart;
  a model that keeps failing (or has a bad key) is stopped early.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from . import __version__
from .cache import Cache
from .models import Model, ModelError, create_model
from .scorers import SandboxFailure, as_score
from .tasks.base import Task, build_messages, target_index
from .tasks.solvers import incapable, public_extra, solve
from .types import (
    ClassifyResult,
    EmbedResult,
    GenerateResult,
    Outcome,
    PredictResult,
    Sample,
    Score,
)
from .util import to_jsonable, truncate

RESULT_TYPES = {"generate": GenerateResult, "classify": ClassifyResult, "embed": EmbedResult,
                "predict": PredictResult}


@dataclass
class RunOptions:
    limit: int | None = None
    epochs: int | None = None
    seed: int = 0
    out_dir: Path = Path("runs")
    name: str | None = None
    cache: bool = True
    cache_path: Path | None = None
    sandbox: str = "auto"
    allow_unsafe_exec: bool = False
    sandbox_cpus: float = 1.0
    judge: str | None = None
    max_retries: int = 4
    fail_after: int = 8
    limit_mode: str = "random"  # random | first
    sample_ids: list[str] | None = None
    progress: bool = True
    quiet: bool = False
    command: str | None = None
    extra: dict = field(default_factory=dict)


class Aborted(RuntimeError):
    pass


# --------------------------------------------------------------------- sample selection


def select_samples(task: Task, samples: list[Sample], limit: int | None, seed: int, mode: str = "random",
                   ids: list[str] | None = None) -> list[Sample]:
    if ids:
        wanted = set(ids)
        return [s for s in samples if s.id in wanted]
    if limit is None or limit >= len(samples):
        return samples
    rng = random.Random(f"{seed}|{task.name}")
    if mode == "first":
        return samples[:limit]
    if task.stratify:
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(samples):
            key = s.target if task.stratify == "target" else s.metadata.get(task.stratify)
            buckets[json.dumps(to_jsonable(key), sort_keys=True)].append(i)
        order = sorted(buckets)
        rng.shuffle(order)
        for k in order:
            rng.shuffle(buckets[k])
        picked: list[int] = []
        while len(picked) < limit:
            progressed = False
            for k in order:
                if buckets[k] and len(picked) < limit:
                    picked.append(buckets[k].pop())
                    progressed = True
            if not progressed:
                break
        return [samples[i] for i in sorted(picked)]
    idx = sorted(rng.sample(range(len(samples)), limit))
    return [samples[i] for i in idx]


def representativeness(task: Task, chosen: list[Sample], total: int) -> str | None:
    """Warn when a subset of a classification task covers few of its classes."""
    if task.kind not in ("classify", "choice") or not task.labels or len(chosen) >= total:
        return None
    classes = {target_index(task, s) for s in chosen}
    expected = min(len(chosen), len(task.labels))
    if expected >= 10 and len(classes) < 0.5 * expected:
        return (f"the {len(chosen)} selected samples cover only {len(classes)} of {len(task.labels)} classes: "
                "results may not represent the whole task")
    return None


# --------------------------------------------------------------------- context given to solvers and scorers


class SampleContext:
    def __init__(self, runner: Runner, task: Task, model: Model, epoch: int):
        self.runner = runner
        self.task = task
        self.model = model
        self.epoch = epoch

    async def generate(self, model, req):
        return await self.runner.call(model, "generate", req, self.epoch)

    async def classify(self, model, req):
        return await self.runner.call(model, "classify", req, self.epoch)

    async def embed(self, model, req):
        return await self.runner.call(model, "embed", req, self.epoch)

    async def predict(self, model, req):
        return await self.runner.call(model, "predict", req, self.epoch)

    async def sandbox(self):
        return await self.runner.get_sandbox()

    @property
    def judge(self) -> Model | None:
        return self.runner.judge

    def prompt_text(self, sample: Sample) -> str:
        return self.runner.prompt_text(self.task, sample)

    def log(self, msg: str) -> None:
        self.runner.log(msg)


# --------------------------------------------------------------------- the runner


class Runner:
    def __init__(self, tasks: list[Task], models: list[Model], options: RunOptions):
        if not tasks:
            raise ValueError("no task to run")
        if not models:
            raise ValueError("no contestant: give at least one --model")
        labels = [m.label for m in models]
        dup = {x for x in labels if labels.count(x) > 1}
        if dup:
            raise ValueError(f"two contestants share the label {sorted(dup)}: give them names (name=spec)")
        self.tasks = tasks
        self.models = models
        self.opts = options
        self.cache = Cache(options.cache_path, enabled=options.cache)
        self.judge: Model | None = create_model(options.judge) if options.judge else None
        self._sandbox = None
        self._sandbox_lock = asyncio.Lock()
        self.dead: dict[str, str] = {}  # label -> reason it was stopped
        self.warnings: list[str] = []
        self.skipped: list[dict] = []
        self._prompt_cache: dict[tuple[str, str], str] = {}
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = options.name or "-vs-".join(_slug(m.label) for m in models[:3])
        self.dir = Path(options.out_dir) / f"{stamp}-{_slug(name)[:60]}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._files: dict[str, Any] = {}
        self.calls = 0

    # -- infrastructure -------------------------------------------------------------

    def log(self, msg: str) -> None:
        with open(self.dir / "run.log", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")
        if not self.opts.quiet:
            print(msg, file=sys.stderr, flush=True)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        self.log(f"WARNING: {msg}")

    def write(self, kind: str, record: dict) -> None:
        f = self._files.get(kind)
        if f is None:
            f = self._files[kind] = open(self.dir / f"{kind}.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        f.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")
        f.flush()

    async def get_sandbox(self):
        async with self._sandbox_lock:
            if self._sandbox is None:
                from .sandbox import get_sandbox

                self._sandbox = LimitedSandbox(await get_sandbox(self.opts.sandbox, self.opts.allow_unsafe_exec,
                                                                 self.opts.sandbox_cpus),
                                               self.opts.extra.get("sandbox_jobs"))
                if not self._sandbox.isolated:
                    self.warn("model-written code runs WITHOUT isolation (--sandbox local)")
            return self._sandbox

    def prompt_text(self, task: Task, sample: Sample) -> str:
        key = (task.name, sample.id)
        if key not in self._prompt_cache:
            try:
                msgs = build_messages(task, sample)
                text = "\n\n".join(f"[{m.role}] {m.text()}" if m.role != "user" else m.text() for m in msgs)
                if any(m.images() for m in msgs):
                    text = f"[{sum(len(m.images()) for m in msgs)} image(s)]\n" + text
            except Exception:  # noqa: BLE001
                text = str(sample.input)[:2000]
            self._prompt_cache[key] = text
        return self._prompt_cache[key]

    # -- model calls ----------------------------------------------------------------

    async def call(self, model: Model, kind: str, req: Any, epoch: int):
        if model.label in self.dead:
            raise Aborted(self.dead[model.label])
        key = None
        if self.cache.enabled and not getattr(model, "is_baseline", False):
            key = Cache.key(model.fingerprint(), model.cache_kind(kind), req.key(), epoch)
            hit = self.cache.get(key)
            if hit is not None:
                res = RESULT_TYPES[kind].from_json(hit)
                res.cached = True
                return res
        fn = getattr(model, kind)
        delay = 1.0
        for attempt in range(self.opts.max_retries + 1):
            try:
                res = await fn(req)
                break
            except ModelError as e:
                if e.fatal or not e.retryable or attempt == self.opts.max_retries:
                    raise
                wait = getattr(e, "retry_after", None) or (delay + random.random())
                self.log(f"  retry {attempt + 1}/{self.opts.max_retries} for {model.label} in {wait:.0f}s: {e}")
                await asyncio.sleep(min(wait, 120))
                delay = min(delay * 2, 60)
        self.calls += 1
        if key:
            self.cache.put(key, model.label, kind, res.to_json())
        return res

    # -- one sample ------------------------------------------------------------------

    async def run_sample(self, task: Task, model: Model, sample: Sample, epoch: int, state: dict) -> dict:
        ctx = SampleContext(self, task, model, epoch)
        t0 = time.perf_counter()
        outcome: Outcome
        try:
            outcome = await solve(task, sample, model, ctx)
        except Aborted as e:
            outcome = Outcome(error=f"not run: {e}")
        except ModelError as e:
            outcome = Outcome(error=str(e))
            if e.fatal:
                self.dead[model.label] = str(e)
                self.warn(f"{model.label} stopped: {e}")
        except Exception as e:  # noqa: BLE001 - a broken sample must not stop the run
            outcome = Outcome(error=f"{type(e).__name__}: {e}")
            self.log(traceback.format_exc(limit=3))
        scorer_error = None
        score: Score
        if outcome.error and outcome.error.startswith("not run"):
            score = Score(None, explanation=outcome.error)  # never attempted: excluded, reported apart
        elif outcome.error:
            score = Score(None if task.metric is not None else 0.0, explanation=outcome.error)
        elif outcome.extra.get("no_oracle"):
            score = Score(None, explanation="no gold output to replay for this task")
        elif task.scorer is None:
            score = Score(None)
        else:
            try:
                score = as_score(await task.scorer(sample, outcome, ctx))
            except SandboxFailure as e:
                scorer_error = f"sandbox: {e}"
                score = Score(None, explanation=scorer_error)
                state["sandbox_failures"] = state.get("sandbox_failures", 0) + 1
            except Exception as e:  # noqa: BLE001
                scorer_error = f"{type(e).__name__}: {e}"
                score = Score(None, explanation=scorer_error)
                self.log(traceback.format_exc(limit=3))
        # consecutive failures: stop a model that is clearly broken
        if outcome.error and not outcome.error.startswith("not run"):
            state["consecutive"] = state.get("consecutive", 0) + 1
            if state["consecutive"] >= self.opts.fail_after and model.label not in self.dead:
                self.dead[model.label] = f"{state['consecutive']} errors in a row, last: {outcome.error}"
                self.warn(f"{model.label} stopped on {task.name}: {self.dead[model.label]}")
        else:
            state["consecutive"] = 0
        rec = {
            "task": task.name, "model": model.label, "sample_id": sample.id, "epoch": epoch,
            "group": sample.group, "score": score.value,
            "answer": truncate(score.answer if isinstance(score.answer, str) else to_jsonable(score.answer), 300),
            "explanation": truncate(score.explanation, 1500),
            "target": truncate(to_jsonable(sample.target), 500),
            "output": truncate(outcome.text if outcome.text is not None else to_jsonable(outcome.output), 6000),
            "reasoning_chars": len(outcome.reasoning or "") or None,
            "metrics": {k: float(v) for k, v in score.extra.items() if isinstance(v, (int, float, bool))},
            "prediction": outcome.output if task.metric is not None and isinstance(outcome.output, (int, float))
            else None,
            "usage": outcome.usage.to_json(), "latency_s": round(outcome.latency_s, 4),
            "wall_s": round(time.perf_counter() - t0, 4), "calls": outcome.calls,
            "cached_calls": outcome.cached_calls, "stop_reason": outcome.stop_reason, "error": outcome.error,
            "scorer_error": scorer_error,
            "extra": truncate_extra(public_extra(outcome.extra)),
        }
        if outcome.transcript and task.kind == "agent":
            rec["transcript"] = [truncate_extra(m.to_json(), 1500) for m in outcome.transcript[-40:]]
        self.write("records", rec)
        return rec

    # -- one model on one task --------------------------------------------------------

    async def run_model(self, task: Task, model: Model, samples: list[Sample], epochs: int, progress) -> None:
        if model.label in self.dead:
            self.skipped.append({"task": task.name, "model": model.label, "reason": self.dead[model.label]})
            return
        reason = incapable(model, task, samples)
        if reason:
            self.skipped.append({"task": task.name, "model": model.label, "reason": reason})
            self.warn(f"skip {model.label} on {task.name}: {reason}")
            return
        state: dict = {}
        sem = asyncio.Semaphore(max(1, model.concurrency))
        bar = progress.add(f"{task.name} · {model.label}", len(samples) * epochs)
        t_start = time.perf_counter()

        async def one(sample: Sample, epoch: int) -> None:
            async with sem:
                await self.run_sample(task, model, sample, epoch, state)
                progress.advance(bar)

        jobs = [one(s, e) for e in range(epochs) for s in samples]
        await asyncio.gather(*jobs)
        progress.done(bar)
        self.timings.setdefault(task.name, {})[model.label] = round(time.perf_counter() - t_start, 2)
        if state.get("sandbox_failures"):
            self.warn(f"{task.name} · {model.label}: {state['sandbox_failures']} items not scored "
                      "because the sandbox failed")

    # -- pairwise judging and games ---------------------------------------------------

    async def run_pairwise(self, task: Task, samples: list[Sample]) -> None:
        if self.judge is None:
            self.warn(f"{task.name}: pairwise judging skipped (no --judge)")
            return
        outputs: dict[str, dict[str, Outcome]] = defaultdict(dict)
        path = self.dir / "records.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["task"] == task.name and r["epoch"] == 0 and not r.get("error"):
                outputs[r["model"]][r["sample_id"]] = Outcome(output=r["output"], text=r["output"])
        labels = [m.label for m in self.models if m.label in outputs]
        ctx = SampleContext(self, task, self.judge, 0)
        sem = asyncio.Semaphore(max(1, self.judge.concurrency))

        async def one(a: str, b: str, s: Sample) -> None:
            if s.id not in outputs[a] or s.id not in outputs[b]:
                return
            async with sem:
                try:
                    res = await task.pairwise.compare(ctx, s, outputs[a][s.id], outputs[b][s.id])
                except Exception as e:  # noqa: BLE001
                    res = {"error": f"{type(e).__name__}: {e}"}
            self.write("pairwise", {"task": task.name, "a": a, "b": b, "sample_id": s.id, "group": s.group, **res})

        jobs = [one(a, b, s) for i, a in enumerate(labels) for b in labels[i + 1 :] for s in samples]
        await asyncio.gather(*jobs)

    async def run_versus(self, task: Task, samples: list[Sample], progress) -> None:
        from .tasks.games import play_match

        live = [m for m in self.models if m.label not in self.dead and not incapable(m, task, samples)]
        pairs = [(a, b) for i, a in enumerate(live) for b in live[i + 1 :]]
        if not pairs:
            self.warn(f"{task.name}: a game needs two contestants")
            return
        bar = progress.add(f"{task.name} · matches", len(pairs) * len(samples) * 2)
        for a, b in pairs:  # one pairing at a time: both players share the machine fairly
            sem = asyncio.Semaphore(max(1, min(a.concurrency, b.concurrency)))

            async def one(s: Sample, a_first: bool, a=a, b=b, sem=sem) -> None:
                async with sem:
                    ctx_a = SampleContext(self, task, a, 0)
                    ctx_b = SampleContext(self, task, b, 0)
                    try:
                        res = await play_match(task, s, (a, ctx_a), (b, ctx_b), a_first)
                    except Exception as e:  # noqa: BLE001
                        res = {"error": f"{type(e).__name__}: {e}", "score_a": None}
                        self.log(traceback.format_exc(limit=3))
                    self.write("matches", {"task": task.name, "a": a.label, "b": b.label, "sample_id": s.id,
                                           "group": s.id, "a_first": a_first, **res})
                    progress.advance(bar)

            await asyncio.gather(*[one(s, af) for s in samples for af in (True, False)])
        progress.done(bar)

    # -- the whole run -----------------------------------------------------------------

    async def start_models(self) -> None:
        everyone = list(self.models) + ([self.judge] if self.judge else [])
        for m in everyone:
            try:
                await m.start()
            except ModelError as e:
                self.dead[m.label] = str(e)
                self.warn(f"{m.label} could not start: {e}")
            except Exception as e:  # noqa: BLE001
                self.dead[m.label] = f"{type(e).__name__}: {e}"
                self.warn(f"{m.label} could not start: {type(e).__name__}: {e}")
        if self.judge and self.judge.label in self.dead:
            raise RuntimeError(f"the judge could not start: {self.dead[self.judge.label]}")
        if all(m.label in self.dead for m in self.models):
            raise RuntimeError("no contestant could start:\n" + "\n".join(f"  {k}: {v}" for k, v in self.dead.items()))
        if self.judge and any(self.judge.fingerprint() == m.fingerprint() for m in self.models):
            self.warn("the judge is also a contestant: LLM judges tend to prefer their own answers")

    async def run(self) -> Path:
        from .device import machine_info
        from .report.progress import Progress

        t0 = time.perf_counter()
        self.timings: dict = {}
        meta: dict[str, Any] = {
            "duelbench": __version__, "created": datetime.now().isoformat(timespec="seconds"),
            "command": self.opts.command, "options": to_jsonable({k: v for k, v in vars(self.opts).items()
                                                                  if k not in ("extra",)}),
            "machine": machine_info(), "status": "running",
        }
        self._save_meta(meta)
        status = "complete"
        progress = Progress(enabled=self.opts.progress and not self.opts.quiet)
        try:
            await self.start_models()
            meta["models"] = [m.describe() for m in self.models]
            meta["judge"] = self.judge.describe() if self.judge else None
            meta["tasks"] = []
            for task in self.tasks:
                samples_all = task.load()
                chosen = select_samples(task, samples_all, self.opts.limit, self.opts.seed, self.opts.limit_mode,
                                        self.opts.sample_ids)
                if not chosen:
                    self.warn(f"{task.name}: no sample selected")
                    continue
                epochs = int(self.opts.epochs or task.epochs or 1)
                warn = representativeness(task, chosen, len(samples_all))
                if warn:
                    self.warn(f"{task.name}: {warn}")
                info = task.info() | {"n_total": len(samples_all), "n_selected": len(chosen), "epochs": epochs,
                                      "sample_ids": [s.id for s in chosen]}
                meta["tasks"].append(info)
                self._save_meta(meta)
                for s in chosen:
                    prompt = ("[not shown: this dataset asks not to publish its items]" if task.redact
                              else truncate(self.prompt_text(task, s), 4000))
                    self.write("samples", {"task": task.name, "sample_id": s.id, "group": s.group,
                                           "prompt": prompt,
                                           "target": truncate(to_jsonable(s.target), 1000),
                                           "choices": None if task.redact else s.choices,
                                           "metadata": {} if task.redact else truncate_extra(s.metadata, 300)})
                if task.setup is not None:
                    await task.setup(self)
                self.log(f"== {task.name}: {len(chosen)} samples x {epochs} epoch(s), "
                         f"{len(self.models)} contestant(s)")
                if task.kind == "versus":
                    await self.run_versus(task, chosen, progress)
                    continue
                groups: dict[str, list[Model]] = defaultdict(list)
                for m in self.models:
                    groups[m.resource() or f"api:{m.label}"].append(m)

                async def run_group(ms: list[Model], task=task, chosen=chosen, epochs=epochs) -> None:
                    for m in ms:
                        await self.run_model(task, m, chosen, epochs, progress)

                await asyncio.gather(*(run_group(ms) for ms in groups.values()))
                if task.pairwise is not None and len(self.models) >= 2:
                    await self.run_pairwise(task, chosen)
        except (KeyboardInterrupt, asyncio.CancelledError):
            status = "interrupted"
            self.warn("interrupted: results below cover what finished (re-run the same command to resume)")
        finally:
            progress.stop()
            for f in self._files.values():
                f.close()
            self._files.clear()
            for m in self.models + ([self.judge] if self.judge else []):
                try:
                    await m.close()
                except Exception:  # noqa: BLE001
                    pass
            meta.update(status=status, duration_s=round(time.perf_counter() - t0, 1),
                        warnings=self.warnings, skipped=self.skipped, stopped=self.dead, timings=self.timings,
                        cache={"hits": self.cache.hits, "misses": self.cache.misses, "new_calls": self.calls,
                               "path": str(self.cache.path) if self.cache.enabled else None},
                        sandbox=self._sandbox.describe() if self._sandbox else None)
            meta.setdefault("models", [m.describe() for m in self.models])
            self._save_meta(meta)
            self.cache.close()
        return self.dir

    def _save_meta(self, meta: dict) -> None:
        tmp = self.dir / "run.json.tmp"
        tmp.write_text(json.dumps(to_jsonable(meta), indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.dir / "run.json")


class LimitedSandbox:
    """Caps how many sandboxed programs run at once (each one is a container or a process)."""

    def __init__(self, inner, jobs: int | None = None):
        import os

        self.inner = inner
        self.isolated = inner.isolated
        self.name = inner.name
        self.sem = asyncio.Semaphore(int(jobs or max(1, (os.cpu_count() or 2) // 2)))

    async def prepare(self, languages):
        await self.inner.prepare(languages)

    async def run(self, *args, **kw):
        async with self.sem:
            return await self.inner.run(*args, **kw)

    async def session(self, *args, **kw):
        return await self.inner.session(*args, **kw)

    def describe(self) -> dict:
        return self.inner.describe()


def truncate_extra(d: Any, n: int = 800) -> Any:
    if isinstance(d, dict):
        return {k: truncate_extra(v, n) for k, v in d.items()}
    if isinstance(d, list):
        return [truncate_extra(v, n) for v in d[:200]]
    if isinstance(d, str):
        return truncate(d, n)
    return to_jsonable(d)


def _slug(s: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-") or "run"
