"""Where tasks come from.

1. Built-in catalog (duelbench.catalog.*).
2. Plugins: any installed package declaring an entry point in the group
   ``duelbench.tasks`` (``name = "package.module:factory"``).
3. Local tasks: a directory with a ``task.yaml`` (or a ``.py`` file using @task),
   given by path or found in ``./tasks/``.

A task is named ``name`` or ``name:variant`` (``multipl_e:rust``, ``aime:2026``);
extra parameters come from ``-T key=value``.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

CATALOG_MODULES = ["text", "code", "vision", "multimodal", "puzzles", "agents", "games", "embeddings"]


@dataclass
class TaskEntry:
    name: str
    factory: Callable[..., Any]
    description: str = ""
    tags: list[str] = field(default_factory=list)
    variants: list[str] = field(default_factory=list)
    origin: str = "builtin"
    needs: str = ""  # extras / credentials, shown by `duel tasks`


_TASKS: dict[str, TaskEntry] = {}
_loaded = {"catalog": False, "plugins": False, "local": set()}


def task(name: str | None = None, *, description: str = "", tags: list[str] | tuple = (),
         variants: list[str] | tuple = (), needs: str = ""):
    """Register a task factory: a function returning a Task (it may take parameters)."""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        n = name or fn.__name__
        doc = description or (inspect.getdoc(fn) or "").split("\n")[0]
        _TASKS[n] = TaskEntry(n, fn, doc, list(tags), list(variants), _origin(fn), needs)
        return fn

    return deco


def _origin(fn: Callable) -> str:
    mod = getattr(fn, "__module__", "") or ""
    return "builtin" if mod.startswith("duelbench.catalog") else mod


def load_catalog() -> None:
    if _loaded["catalog"]:
        return
    _loaded["catalog"] = True
    for m in CATALOG_MODULES:
        importlib.import_module(f"duelbench.catalog.{m}")


def load_plugins() -> list[str]:
    errors = []
    if _loaded["plugins"]:
        return errors
    _loaded["plugins"] = True
    try:
        eps = entry_points(group="duelbench.tasks")
    except Exception:  # noqa: BLE001
        return errors
    for ep in eps:
        try:
            obj = ep.load()
            if callable(obj) and ep.name not in _TASKS:
                _TASKS[ep.name] = TaskEntry(ep.name, obj, (inspect.getdoc(obj) or "").split("\n")[0], [], [],
                                            f"plugin:{ep.value}")
        except Exception as e:  # noqa: BLE001
            errors.append(f"plugin {ep.name}: {e}")
    return errors


def load_local(root: Path | None = None) -> None:
    """Register every task found under ./tasks (task.yaml directories and .py files)."""
    root = Path(root or Path.cwd() / "tasks")
    key = str(root.resolve())
    if key in _loaded["local"] or not root.is_dir():
        return
    _loaded["local"].add(key)
    for yml in sorted(root.glob("*/task.yaml")) + sorted(root.glob("*/task.yml")):
        from .tasks.yaml_task import peek_yaml

        info = peek_yaml(yml)
        name = info.get("name") or yml.parent.name
        if name not in _TASKS:
            _TASKS[name] = TaskEntry(name, _yaml_factory(yml), info.get("description", ""), info.get("tags", []),
                                     [], f"local:{yml.parent}")
    for py in sorted(root.glob("*.py")) + sorted(root.glob("*/task.py")):
        import_file(py)


def _yaml_factory(path: Path) -> Callable[..., Any]:
    def factory(**params: Any):
        from .tasks.yaml_task import load_yaml_task

        return load_yaml_task(path, **params)

    return factory


def import_file(path: Path) -> Any:
    path = Path(path).resolve()
    mod_name = f"duelbench_local_{abs(hash(str(path)))}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def all_tasks() -> dict[str, TaskEntry]:
    load_catalog()
    load_plugins()
    load_local()
    return dict(_TASKS)


def get_task(spec: str, **params: Any):
    """Build a task from 'name', 'name:variant', a task directory/yaml, or 'file.py[:name]'."""
    from .tasks.base import Task

    p = Path(spec)
    if p.suffix in (".yaml", ".yml") or (p.is_dir() and ((p / "task.yaml").exists() or (p / "task.yml").exists())):
        from .tasks.yaml_task import load_yaml_task

        return load_yaml_task(p if p.suffix else (p / "task.yaml" if (p / "task.yaml").exists() else p / "task.yml"),
                              **params)
    file_part, _, attr = spec.partition(".py:") if ".py:" in spec else (spec, "", "")
    if spec.endswith(".py") or ".py:" in spec:
        path = Path(file_part + ".py" if ".py:" in spec else spec)
        before = set(_TASKS)
        module = import_file(path)
        new = [n for n in _TASKS if n not in before] or [n for n, e in _TASKS.items() if e.origin == module.__name__]
        if attr:
            if attr not in _TASKS:
                obj = getattr(module, attr, None)
                if obj is None:
                    raise KeyError(f"{path} defines no task '{attr}'")
                return _instantiate(attr, obj, params)
            return _instantiate(attr, _TASKS[attr].factory, params)
        if len(new) == 1:
            return _instantiate(new[0], _TASKS[new[0]].factory, params)
        found = [n for n in dir(module) if isinstance(getattr(module, n), Task)]
        if len(found) == 1:
            return getattr(module, found[0])
        raise KeyError(f"{path} defines {len(new) or len(found)} tasks: say which one with {path}:<name>")
    name, _, variant = spec.partition(":")
    entries = all_tasks()
    if name not in entries:
        close = [n for n in entries if name.lower() in n.lower()]
        hint = f" Did you mean: {', '.join(close[:5])}?" if close else " See `duel tasks`."
        raise KeyError(f"unknown task '{name}'.{hint}")
    if variant:
        params = {"variant": variant, **params}
    return _instantiate(name, entries[name].factory, params)


def _instantiate(name: str, factory: Any, params: dict):
    from .tasks.base import Task

    if isinstance(factory, Task):
        return factory
    sig = inspect.signature(factory)
    accepts_kw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    unknown = [k for k in params if k not in sig.parameters and not accepts_kw]
    if unknown:
        allowed = [k for k in sig.parameters]
        raise TypeError(f"task '{name}' has no parameter {unknown} (parameters: {allowed or 'none'})")
    t = factory(**params)
    if not isinstance(t, Task):
        raise TypeError(f"task factory '{name}' returned {type(t).__name__}, not a Task")
    t.params = {**t.params, **params}
    return t
