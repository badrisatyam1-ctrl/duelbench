"""Command line: `duel <command>` (also installed as `duelbench`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import __version__

EXAMPLES = """examples:
  duel run -t gsm8k -m ollama:qwen3:1.7b -m ollama:gemma3:1b --limit 100
  duel run -t multipl_e:rust -m openai:gpt-5-mini -m anthropic:claude-haiku-5-5
  duel run -t imagenette -m timm:resnet50.a1_in1k -m clip:openai/clip-vit-base-patch32
  duel run duels/my-duel.yaml
  duel tasks              list the built-in tasks
  duel new my_task        scaffold a task (task.yaml + data.jsonl)
  duel check my_task      verify a task with the oracle and random baselines
  duel doctor             what this machine can run (GPU, Docker, Ollama, keys)
"""


def _kv(items: list[str] | None) -> dict[str, Any]:
    from .models import _coerce

    out: dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected key=value, got '{it}'")
        k, v = it.split("=", 1)
        out[k.strip()] = _coerce(v.strip())
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="duel", description="Pit AI systems against each other on any task, with "
                                "paired statistics.", epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"duelbench {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run contestants on tasks and report who wins")
    r.add_argument("duel_file", nargs="?", help="a duel YAML file (models, tasks, options)")
    r.add_argument("-t", "--task", action="append", default=[], help="task name, name:variant, or path (repeatable)")
    r.add_argument("-m", "--model", action="append", default=[], help="contestant spec, [label=]backend:name[?opts]")
    r.add_argument("-T", "--task-param", action="append", default=[], metavar="KEY=VALUE",
                   help="parameter for the task(s), e.g. -T split=dev")
    r.add_argument("-p", "--param", action="append", default=[], metavar="KEY=VALUE",
                   help="generation setting for every contestant, e.g. -p max_tokens=2048")
    r.add_argument("--limit", type=int, help="number of items per task (a seeded random subset)")
    r.add_argument("--first", action="store_true", help="with --limit, take the first items instead of a random subset")
    r.add_argument("--ids", help="comma-separated sample ids to run")
    r.add_argument("--epochs", type=int, help="attempts per item (measures sampling noise, enables pass@k)")
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--judge", help="model spec of the LLM judge for tasks that need one")
    r.add_argument("--sandbox", default=None, choices=["auto", "docker", "seatbelt", "local"],
                   help="where model-written code runs (default auto)")
    r.add_argument("--allow-unsafe-exec", action="store_true", help="allow --sandbox local (no isolation)")
    r.add_argument("--sandbox-jobs", type=int, help="sandboxed programs run in parallel (default: half the cores)")
    r.add_argument("--concurrency", type=int, help="requests in flight per contestant (overrides defaults)")
    r.add_argument("--out", default=None, help="directory for run folders (default ./runs)")
    r.add_argument("--name", help="name of the run folder")
    r.add_argument("--no-cache", action="store_true", help="ignore and do not fill the output cache")
    r.add_argument("--max-retries", type=int, default=None)
    r.add_argument("--quiet", "-q", action="store_true")

    rp = sub.add_parser("report", help="rebuild the reports of a run folder")
    rp.add_argument("run_dir")

    t = sub.add_parser("tasks", help="list available tasks")
    t.add_argument("--tag", help="only tasks with this tag (llm, code, vision, agent, game...)")

    s = sub.add_parser("show", help="describe a task and print example prompts")
    s.add_argument("task")
    s.add_argument("-T", "--task-param", action="append", default=[], metavar="KEY=VALUE")
    s.add_argument("-n", type=int, default=2, help="examples to print")

    c = sub.add_parser("check", help="sanity-check a task: the oracle must score 100%%, random gives chance level")
    c.add_argument("task")
    c.add_argument("-T", "--task-param", action="append", default=[], metavar="KEY=VALUE")
    c.add_argument("--limit", type=int, default=50)
    c.add_argument("--sandbox", default="auto", choices=["auto", "docker", "seatbelt", "local"])
    c.add_argument("--allow-unsafe-exec", action="store_true")

    n = sub.add_parser("new", help="scaffold a new task in ./tasks/NAME")
    n.add_argument("name")
    n.add_argument("--kind", default="generate", choices=["generate", "choice", "classify", "code"])
    n.add_argument("--dir", default="tasks")

    sub.add_parser("models", help="how to name contestants (backends and options)")
    sub.add_parser("doctor", help="check what this machine can run")

    ca = sub.add_parser("cache", help="show or clear the cache of model outputs")
    ca.add_argument("--clear", nargs="?", const="", metavar="MODEL", help="clear everything, or one model")

    cm = sub.add_parser("compare", help="merge run folders (same tasks and items) into one comparison")
    cm.add_argument("run_dirs", nargs="+")
    cm.add_argument("--out", default="runs")

    im = sub.add_parser("import", help="compare results produced elsewhere (CSV/JSONL: task, model, sample_id, "
                                       "score[, epoch, group])")
    im.add_argument("file")
    im.add_argument("--out", default="runs")
    im.add_argument("--name", default=None)
    return p


# --------------------------------------------------------------------- run


def cmd_run(args) -> int:
    from .config import load_duel_file
    from .engine import Runner, RunOptions
    from .models import create_model
    from .registry import get_task
    from .report import build
    from .report.terminal import show

    cfg: dict[str, Any] = {"models": [], "tasks": []}
    if args.duel_file:
        cfg = load_duel_file(args.duel_file)
    model_cfgs = cfg["models"] + [{"spec": s} for s in args.model]
    task_cfgs = cfg["tasks"] + [{"name": t, "params": {}} for t in args.task]
    if not task_cfgs:
        raise SystemExit("no task: give -t TASK (see `duel tasks`) or a duel file")
    if not model_cfgs:
        raise SystemExit("no contestant: give -m MODEL (see `duel models`), e.g. -m oracle -m random")
    tparams = _kv(args.task_param)
    gen = _kv(args.param)
    bad = sorted(set(gen) - {"max_tokens", "temperature", "top_p", "seed"})
    if bad:
        raise SystemExit(f"-p only sets max_tokens, temperature, top_p or seed (got {bad}); backend options go "
                         "in the model spec, e.g. -m 'ollama:qwen3:1.7b?think=false'")
    tasks = [get_task(t["name"], **{**t.get("params", {}), **tparams}) for t in task_cfgs]
    models = []
    for m in model_cfgs:
        params = {**gen, **(m.get("params") or {})}
        models.append(create_model(m["spec"], label=m.get("label"), params=params, options=m.get("options"),
                                   concurrency=args.concurrency or m.get("concurrency")))
    opts = RunOptions(
        limit=args.limit if args.limit is not None else cfg.get("limit"),
        epochs=args.epochs if args.epochs is not None else cfg.get("epochs"),
        seed=args.seed if args.seed is not None else int(cfg.get("seed", 0)),
        out_dir=Path(args.out or cfg.get("out") or "runs"), name=args.name or cfg.get("name"),
        cache=not args.no_cache and cfg.get("cache", True) is not False,
        sandbox=args.sandbox or cfg.get("sandbox", "auto"), allow_unsafe_exec=args.allow_unsafe_exec,
        judge=args.judge or cfg.get("judge"),
        max_retries=args.max_retries if args.max_retries is not None else int(cfg.get("max_retries", 4)),
        limit_mode="first" if args.first else cfg.get("limit_mode", "random"),
        sample_ids=[s.strip() for s in args.ids.split(",")] if args.ids else None,
        quiet=args.quiet, command="duel " + " ".join(shlex.quote(a) for a in sys.argv[1:]),
        extra={"sandbox_jobs": args.sandbox_jobs},
    )
    runner = Runner(tasks, models, opts)
    try:
        run_dir = asyncio.run(runner.run())
    except KeyboardInterrupt:
        run_dir = runner.dir
    results = build(run_dir)
    if not args.quiet:
        show(results, run_dir)
    else:
        print(run_dir)
    return 0 if results["run"].get("status") == "complete" else 1


# --------------------------------------------------------------------- other commands


def cmd_report(args) -> int:
    from .report import build
    from .report.terminal import show

    res = build(Path(args.run_dir))
    show(res, args.run_dir)
    return 0


def cmd_tasks(args) -> int:
    import shutil

    from rich.console import Console
    from rich.markup import escape
    from rich.table import Table

    from .registry import all_tasks

    entries = all_tasks()
    table = Table(show_lines=False, box=None, pad_edge=False)
    table.add_column("task")
    table.add_column("variants")
    table.add_column("tags")
    table.add_column("description")
    table.add_column("needs")
    for name in sorted(entries):
        e = entries[name]
        if args.tag and args.tag not in e.tags:
            continue
        table.add_row(escape(name), escape(", ".join(e.variants[:6]) + (" …" if len(e.variants) > 6 else "")),
                      escape(", ".join(e.tags)), escape(e.description), escape(e.needs))
    Console(width=max(shutil.get_terminal_size((150, 20)).columns, 120)).print(table)
    print("\nRun one:  duel run -t <task> -m <model> -m <model> --limit 50     Inspect one:  duel show <task>")
    return 0


def cmd_show(args) -> int:
    from .registry import get_task
    from .tasks.base import build_messages

    task = get_task(args.task, **_kv(args.task_param))
    info = task.info()
    print(f"{task.name}  ({task.kind})\n")
    for k in ("description", "source", "license", "citation", "metric", "chance", "generate", "params", "notes"):
        if info.get(k):
            print(f"  {k}: {info[k]}")
    samples = task.load()
    print(f"\n  {len(samples)} items\n")
    for s in samples[: args.n]:
        print(f"--- {s.id}  (target: {str(s.target)[:200]!r})")
        for m in build_messages(task, s):
            imgs = m.images()
            print(f"[{m.role}]" + (f" ({len(imgs)} image(s))" if imgs else ""))
            print(m.text()[:2500])
        print()
    return 0


def _oracle_misses(path: Path) -> list[tuple[str, str]]:
    """Items where the oracle (the gold answer replayed) did not get full marks, with the reason."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("model") != "oracle" or r.get("score") is None or r["score"] >= 1:
            continue
        why = r.get("error") or r.get("explanation") or f"answer read: {r.get('answer')!r}"
        why = " ".join(str(why).split())
        out.append((str(r.get("sample_id")), why[-300:]))
    return out


def cmd_check(args) -> int:
    from .engine import Runner, RunOptions
    from .models import create_model
    from .registry import get_task
    from .report.results import compute

    task = get_task(args.task, **_kv(args.task_param))
    problems = []
    try:
        samples = task.load()
    except Exception as e:  # noqa: BLE001
        print(f"✗ the dataset does not load: {type(e).__name__}: {e}")
        return 1
    print(f"✓ dataset loads: {len(samples)} items")
    if task.scorer is None and task.metric is None:
        problems.append("no scorer")
    with tempfile.TemporaryDirectory() as tmp:
        opts = RunOptions(limit=args.limit, out_dir=Path(tmp), cache=False, quiet=True, progress=False,
                          sandbox=args.sandbox, allow_unsafe_exec=args.allow_unsafe_exec)
        runner = Runner([task], [create_model("oracle"), create_model("random")], opts)
        run_dir = asyncio.run(runner.run())
        res = compute(run_dir)
        misses = _oracle_misses(run_dir / "records.jsonl")
    t = res["tasks"][0] if res["tasks"] else None
    if t is not None and t.get("kind") == "versus":
        pairs = (t.get("versus") or {}).get("pairs") or []
        if not pairs:
            print("✗ no game was played")
            return 1
        c = pairs[0]
        print(f"✓ {c['games']} games played: oracle (engine) {c['wins_a']} wins, {c['draws']} draws, "
              f"{c['wins_b']} losses against random")
        return 0
    if t is None or not t.get("models"):
        print("✗ nothing was scored")
        return 1
    o = t["models"].get("oracle", {}).get("score", {}).get("mean")
    r = t["models"].get("random", {}).get("score", {}).get("mean")
    top = 1.0 if not t.get("corpus_metric") else 100.0
    if task.game is not None:
        print(f"• the engine-playing oracle scores {o:.3g} (against perfect play, a draw (0.5) is the best result)")
    elif o is None or o != o:
        print("– oracle: not applicable for this task (no gold output to replay)")
    elif abs(o - top) < 1e-9:
        print(f"✓ oracle scores {o:.3g} (perfect): the scorer accepts correct answers")
    else:
        problems.append(f"the oracle scores {o:.3g} instead of {top:g}: some correct answers are rejected")
        print(f"✗ oracle scores {o:.3g}, expected {top:g}")
        if not t.get("corpus_metric"):
            for sid, why in misses[:10]:
                print(f"    {sid}: {why}")
            if len(misses) > 10:
                print(f"    ... and {len(misses) - 10} more")
    if r is not None:
        chance = task.chance
        print(f"• random baseline: {r:.3g}" + (f" (chance level {chance:.3g})" if chance is not None else ""))
    for label, m in t["models"].items():
        if m.get("errors"):
            problems.append(f"{label}: {m['errors']} errors, first: {m.get('first_error')}")
        if m.get("scorer_errors"):
            problems.append(f"{label}: {m['scorer_errors']} items could not be scored")
    if problems:
        print("\nProblems:\n  - " + "\n  - ".join(problems))
        return 1
    print("\nThe task looks sound. Next: duel run -t", args.task, "-m <model> -m <model> --limit 50")
    return 0


TEMPLATES = {
    "generate": ("prompt: |\n  {{ question }}\n  Answer with the answer only.\nscorer: includes\n"
                 "generate:\n  max_tokens: 256\n  temperature: 0\n",
                 [{"id": "1", "question": "What is the capital of France?", "answer": "Paris"},
                  {"id": "2", "question": "How many legs does a spider have?", "answer": ["8", "eight"]}]),
    "choice": ("kind: choice\nprompt: |\n  {{ question }}\n\n  {{ choices }}\nscorer: choice\n"
               "generate:\n  max_tokens: 512\n  temperature: 0\n",
               [{"id": "1", "question": "Which planet is the largest?", "choices": ["Mars", "Jupiter", "Venus"],
                 "answer": "B"}]),
    "classify": ("kind: classify\nlabels: [positive, negative]\nscorer: topk\n",
                 [{"id": "1", "input": "I loved this film.", "answer": "positive"},
                  {"id": "2", "input": "A waste of two hours.", "answer": "negative"}]),
    "code": ("kind: code\nlanguage: python\nprompt: |\n  Write a Python function `{{ entry_point }}`: {{ question }}\n"
             "  Answer with one ```python code block.\ngenerate:\n  max_tokens: 1024\n  temperature: 0\n",
             [{"id": "1", "question": "return the sum of a list of numbers", "entry_point": "total",
               "tests": "assert total([1, 2, 3]) == 6\nassert total([]) == 0\n", "answer": ""}]),
}


def cmd_new(args) -> int:
    root = Path(args.dir) / args.name
    if root.exists():
        raise SystemExit(f"{root} already exists")
    root.mkdir(parents=True)
    body, rows = TEMPLATES[args.kind]
    (root / "task.yaml").write_text(
        f"name: {args.name}\ndescription: Describe what this task measures.\ntags: [custom]\n"
        f"dataset:\n  path: data.jsonl\n{body}", encoding="utf-8")
    with open(root / "data.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Created {root}/task.yaml and {root}/data.jsonl\n\nNext:\n  1. put your items in data.jsonl "
          f"(one JSON object per line)\n  2. duel check {root}\n  3. duel run -t {root} -m <model> -m <model>")
    return 0


MODELS_HELP = """Contestant specs: [label=]backend:name[?option=value&...]

  ollama:qwen3:1.7b?think=false         local Ollama (OLLAMA_HOST), CPU / CUDA / Apple Metal
  openai:gpt-5-mini                     OpenAI (OPENAI_API_KEY)
  anthropic:claude-opus-5-5?effort=high Anthropic (ANTHROPIC_API_KEY; pip install 'duelbench[anthropic]')
  gemini:gemini-3-flash                 Google, OpenAI-compatible endpoint (GEMINI_API_KEY)
  openrouter:<model> groq:<model> together:<model> mistral:<model> deepseek:<model> xai:<model> fireworks:<model>
  vllm:<model> sglang:<model> llamacpp:<model> lmstudio:<model> mlx:<model>
  llamafile:<model> jan:<model> koboldcpp:<model>                         local servers (base_url=...)
  timm:resnet50.a1_in1k                 image classifier (pip install 'duelbench[vision]'), device=auto|cuda|mps|cpu
  clip:openai/clip-vit-base-patch32     zero-shot image classifier (CLIP or SigLIP)
  hf:Qwen/Qwen3-0.6B                    transformers chat model (pip install 'duelbench[transformers]')
  st:sentence-transformers/all-MiniLM-L6-v2   embeddings (pip install 'duelbench[embeddings]')
  py:package.module:function            your Python function or class (any kind of AI)
  cmd:python my_model.py                any program speaking JSON on stdin/stdout, or an agent CLI
  oracle | random | constant:<text>     reference contestants

Common options: base_url, api_key_env, concurrency, temperature, max_tokens, seed, device, batch_size, think
(Ollama), effort (Anthropic), capabilities=generate,vision,... (cmd/openai). Name a contestant with label=spec.
"""


def cmd_models(args) -> int:
    print(MODELS_HELP)
    return 0


def cmd_doctor(args) -> int:
    import importlib.util
    import platform

    from .device import machine_info
    from .sandbox import docker_available, seatbelt_available
    from .util import hf_token, home_dir
    from .models.openai_compat import PRESETS

    info = machine_info()
    print(f"duelbench {__version__} · Python {platform.python_version()} · {info['os']} · {info['cpu']} · "
          f"{info['memory_gb']} GB")
    print("accelerators:", ", ".join(info["gpus"]) or "none detected (CPU only)")
    if importlib.util.find_spec("torch"):
        try:
            from .device import device_name, torch_device

            d = torch_device("auto")
            print(f"PyTorch device: {d} ({device_name(d)})")
        except Exception as e:  # noqa: BLE001
            print(f"PyTorch: {e}")
    print("\noptional packages:")
    for mod, extra in (("datasets", "hf"), ("torch", "vision"), ("timm", "vision"), ("transformers", "vision"),
                       ("sentence_transformers", "embeddings"), ("anthropic", "anthropic"),
                       ("math_verify", "math")):
        ok = importlib.util.find_spec(mod) is not None
        print(f"  {'✓' if ok else '·'} {mod:22s}{'' if ok else f'  pip install duelbench[{extra}]'}")
    print("\ncode sandbox:")
    dock = asyncio.run(docker_available())
    print(f"  {'✓' if dock else '·'} Docker")
    print(f"  {'✓' if seatbelt_available() else '·'} Seatbelt (macOS)")
    from .models.ollama import default_host

    host = default_host()
    try:
        import httpx

        r = httpx.get(f"{host}/api/tags", timeout=3)
        names = [m["name"] for m in r.json().get("models", [])]
        print(f"\nOllama at {host}: {len(names)} models" + (f" ({', '.join(names[:6])}{' …' if len(names) > 6 else ''})"
                                                         if names else ""))
    except Exception:  # noqa: BLE001
        print(f"\nOllama: not reachable at {host}")
    print("\nAPI keys (environment):")
    key_vars = list(dict.fromkeys(
        [key for _, key in PRESETS.values() if key] + ["ANTHROPIC_API_KEY"]
    ))
    for k in key_vars:
        print(f"  {'✓' if os.environ.get(k) else '·'} {k}")
    print(f"  {'✓' if hf_token() else '·'} Hugging Face token (needed for gated datasets: GPQA, HLE, ImageNet)")
    print(f"\ncache: {home_dir()}")
    return 0


def cmd_cache(args) -> int:
    from .cache import Cache

    c = Cache()
    if args.clear is not None:
        n = c.clear(args.clear or None)
        print(f"removed {n} cached outputs")
    else:
        st = c.stats()
        print(f"{st['path']}: {st['entries']} outputs, {st['bytes'] / 1e6:.1f} MB")
        for model, count in st["models"]:
            print(f"  {count:7d}  {model}")
    c.close()
    return 0


def _new_run_dir(out: str, name: str) -> Path:
    from datetime import datetime

    d = Path(out) / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_compare(args) -> int:
    from .report import build
    from .report.results import read_jsonl
    from .report.terminal import show

    dirs = [Path(d) for d in args.run_dirs]
    metas = [json.loads((d / "run.json").read_text(encoding="utf-8")) for d in dirs]
    out = _new_run_dir(args.out, "merged")
    models, seen = [], set()
    for m in metas:
        for x in m.get("models") or []:
            if x["label"] not in seen:
                seen.add(x["label"])
                models.append(x)
    tasks: dict[str, dict] = {}
    for m in metas:
        for t in m.get("tasks") or []:
            tasks.setdefault(t["name"], t)
    merged = {**metas[0], "models": models, "tasks": list(tasks.values()), "status": "complete",
              "command": "duel compare " + " ".join(args.run_dirs),
              "warnings": [w for m in metas for w in (m.get("warnings") or [])], "timings": {}}
    for m in metas:
        for task, tm in (m.get("timings") or {}).items():
            merged["timings"].setdefault(task, {}).update(tm)
    (out / "run.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    for kind in ("records", "samples", "pairwise", "matches"):
        rows, keys = [], set()
        for d in dirs:
            for r in read_jsonl(d / f"{kind}.jsonl"):
                key = json.dumps([r.get("task"), r.get("model"), r.get("a"), r.get("b"), r.get("sample_id"),
                                  r.get("epoch"), r.get("a_first")])
                if key not in keys:
                    keys.add(key)
                    rows.append(r)
        if rows:
            with open(out / f"{kind}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res = build(out)
    show(res, out)
    return 0


def cmd_import(args) -> int:
    from .report import build
    from .report.terminal import show
    from .tasks.data import read_rows

    rows = read_rows(args.file)
    need = {"task", "model", "sample_id", "score"}
    if not rows or not need <= set(rows[0]):
        raise SystemExit(f"{args.file}: needs the columns {sorted(need)} (optional: epoch, group, target, output)")
    out = _new_run_dir(args.out, args.name or Path(args.file).stem)
    models = list(dict.fromkeys(r["model"] for r in rows))
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    meta = {"duelbench": __version__, "status": "complete", "command": f"duel import {args.file}",
            "models": [{"label": m, "backend": "imported", "name": m} for m in models],
            "tasks": [{"name": t, "kind": "generate", "metric": "score", "higher_is_better": True,
                       "n_selected": len({r['sample_id'] for r in rows if r['task'] == t}),
                       "n_total": len({r['sample_id'] for r in rows if r['task'] == t}), "epochs": 1,
                       "description": f"imported from {args.file}"} for t in tasks]}
    (out / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            score = r["score"]
            score = None if score in ("", None) else float(score)
            f.write(json.dumps({"task": r["task"], "model": r["model"], "sample_id": str(r["sample_id"]),
                                "epoch": int(r.get("epoch") or 0), "group": r.get("group") or None, "score": score,
                                "target": r.get("target"), "output": r.get("output"), "answer": r.get("answer"),
                                "usage": {}, "calls": 0, "metrics": {}}) + "\n")
    res = build(out)
    show(res, out)
    return 0


COMMANDS = {"run": cmd_run, "report": cmd_report, "tasks": cmd_tasks, "show": cmd_show, "check": cmd_check,
            "new": cmd_new, "models": cmd_models, "doctor": cmd_doctor, "cache": cmd_cache, "compare": cmd_compare,
            "import": cmd_import}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.cmd](args) or 0
    except (KeyError, ValueError, TypeError, RuntimeError, FileNotFoundError) as e:
        if os.environ.get("DUELBENCH_DEBUG"):
            raise
        msg = e.args[0] if isinstance(e, KeyError) and e.args else e
        print(f"error: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
