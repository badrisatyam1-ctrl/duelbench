"""Universal adapters: any program (cmd:) or any Python function or class (py:).

These are how *any* kind of AI joins a duel: a speech model, a robot policy, a
rule-based system, a remote service, a coding agent CLI...

Command protocol (one-shot, the default): the request is written as JSON on stdin
({"kind": "generate", "request": {...}}) and the program prints a JSON answer on
stdout ({"text": "..."} / {"label": "cat"} / {"ranking": [3, 1]} / {"vectors": [...]}
/ {"output": ...}); plain text on stdout is accepted for generate. With
``persistent=true`` the program is started once and exchanges one JSON object per
line, which avoids reloading a model for every request.

Agent protocol (tasks with a workspace): the command is run in the workspace with
{instruction} and {workspace} substituted (shell-quoted) and the environment
variables DUELBENCH_INSTRUCTION / DUELBENCH_WORKSPACE; whatever it leaves in the
workspace is then tested by the task.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import inspect
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any

from ..types import (
    ClassifyRequest,
    ClassifyResult,
    EmbedRequest,
    EmbedResult,
    GenerateRequest,
    GenerateResult,
    Image,
    PredictRequest,
    PredictResult,
    ToolCall,
    Usage,
)
from ..util import to_jsonable
from .base import LOCAL_MACHINE, CapabilityError, Model, ModelError


def request_to_json(req: Any) -> dict:
    """JSON view of a request; images become data URLs so any language can read them."""

    def conv(v: Any) -> Any:
        if isinstance(v, Image):
            return {"type": "image", "data_url": v.data_url(), "path": v.path}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        return v

    if isinstance(req, GenerateRequest):
        msgs = []
        for m in req.messages:
            content = m.content if isinstance(m.content, str) else [conv(p) for p in m.content]
            d = {"role": m.role, "content": content}
            if m.tool_calls:
                d["tool_calls"] = [c.to_json() for c in m.tool_calls]
            if m.tool_call_id:
                d["tool_call_id"] = m.tool_call_id
            msgs.append(d)
        return {"messages": msgs, "max_tokens": req.max_tokens, "temperature": req.temperature,
                "stop": req.stop, "seed": req.seed, "tools": [t.schema() for t in req.tools or []],
                "extra": req.extra}
    if isinstance(req, ClassifyRequest):
        return {"input": conv(req.input), "labels": req.labels, "label_ids": req.label_ids, "k": req.k}
    if isinstance(req, EmbedRequest):
        return {"texts": req.texts, "purpose": req.purpose}
    if isinstance(req, PredictRequest):
        return {"input": conv(req.input), "task": req.task, "metadata": to_jsonable(req.metadata)}
    raise TypeError(type(req))


def _kind(req: Any) -> str:
    return {GenerateRequest: "generate", ClassifyRequest: "classify", EmbedRequest: "embed",
            PredictRequest: "predict"}[type(req)]


def result_from_value(req: Any, value: Any, latency: float) -> Any:
    """Turn what an external model returned into the matching result object."""
    if isinstance(value, (GenerateResult, ClassifyResult, EmbedResult, PredictResult)):
        if value.latency_s is None:
            value.latency_s = latency
        return value
    usage = Usage.from_json(value.get("usage")) if isinstance(value, dict) and isinstance(value.get("usage"), dict) \
        else Usage()
    if isinstance(req, GenerateRequest):
        if isinstance(value, dict):
            calls = [ToolCall(id=c.get("id") or f"call{i}", name=c["name"], arguments=c.get("arguments") or {})
                     for i, c in enumerate(value.get("tool_calls") or [])]
            return GenerateResult(text=str(value.get("text", "")), tool_calls=calls,
                                  stop_reason=value.get("stop_reason") or ("tool_calls" if calls else "stop"),
                                  usage=usage, latency_s=latency, reasoning=value.get("reasoning"))
        return GenerateResult(text="" if value is None else str(value), stop_reason="stop", latency_s=latency)
    if isinstance(req, ClassifyRequest):
        v = value
        if isinstance(v, dict):
            v = v.get("ranking", v.get("labels", v.get("label", v.get("index"))))
        if isinstance(v, (str, int)):
            v = [v]
        ranking: list[int] = []
        for x in v or []:
            if isinstance(x, int) and 0 <= x < len(req.labels):
                ranking.append(x)
            elif isinstance(x, str):
                low = [lab.lower() for lab in req.labels]
                if x.lower() in low:
                    ranking.append(low.index(x.lower()))
                elif req.label_ids and x in req.label_ids:
                    ranking.append(req.label_ids.index(x))
        return ClassifyResult(ranking=ranking or [-1], latency_s=latency, usage=usage)
    if isinstance(req, EmbedRequest):
        vecs = value.get("vectors") if isinstance(value, dict) else value
        return EmbedResult(vectors=[list(map(float, v)) for v in vecs], latency_s=latency, usage=usage)
    out = value.get("output", value) if isinstance(value, dict) and "output" in value else value
    return PredictResult(output=out, latency_s=latency, usage=usage)


# --------------------------------------------------------------------- cmd:


class Command(Model):
    backend = "cmd"
    default_concurrency = 1

    def __init__(self, name: str, **kw: Any):
        super().__init__(name, **kw)
        caps = self.options.get("capabilities", "generate,vision,classify,embed,predict,agent")
        self.capabilities = set(str(caps).replace(" ", "").split(","))
        self.persistent = str(self.options.get("persistent", "false")).lower() == "true"
        self.cwd = self.options.get("cwd")
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        if self.persistent and kw.get("concurrency") is None:
            self.concurrency = 1

    def _env(self, extra: dict | None = None) -> dict:
        env = dict(os.environ)
        env.update({k: str(v) for k, v in (self.options.get("env") or {}).items()})
        env.update(extra or {})
        return env

    async def _oneshot(self, payload: dict) -> Any:
        proc = await asyncio.create_subprocess_shell(
            self.name, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, cwd=self.cwd, env=self._env())
        try:
            out, err = await asyncio.wait_for(proc.communicate(json.dumps(payload).encode()), self.timeout)
        except TimeoutError:
            proc.kill()
            raise ModelError(f"{self.label}: command timed out after {self.timeout:.0f}s", retryable=True) from None
        if proc.returncode != 0:
            raise ModelError(f"{self.label}: exit code {proc.returncode}: {err.decode(errors='replace')[-800:]}")
        text = out.decode(errors="replace").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    async def _persistent(self, payload: dict) -> Any:
        async with self._lock:
            if self._proc is None or self._proc.returncode is not None:
                self._proc = await asyncio.create_subprocess_shell(
                    self.name, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=None, cwd=self.cwd, env=self._env(), limit=64 * 1024 * 1024)
            assert self._proc.stdin and self._proc.stdout
            self._proc.stdin.write((json.dumps(payload) + "\n").encode())
            await self._proc.stdin.drain()
            try:
                line = await asyncio.wait_for(self._proc.stdout.readline(), self.timeout)
            except TimeoutError:
                self._proc.kill()
                self._proc = None
                raise ModelError(f"{self.label}: no answer after {self.timeout:.0f}s", retryable=True) from None
            if not line:
                self._proc = None
                raise ModelError(f"{self.label}: the program exited", retryable=True)
            text = line.decode(errors="replace").strip()
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return text

    async def _call(self, req: Any) -> Any:
        kind = _kind(req)
        if kind not in self.capabilities:
            raise CapabilityError(f"{self.label} does not declare the '{kind}' capability")
        payload = {"kind": kind, "request": request_to_json(req)}
        t0 = time.perf_counter()
        value = await (self._persistent(payload) if self.persistent else self._oneshot(payload))
        return result_from_value(req, value, time.perf_counter() - t0)

    async def generate(self, req: GenerateRequest) -> GenerateResult:
        return await self._call(self.merged(req))

    async def classify(self, req: ClassifyRequest) -> ClassifyResult:
        return await self._call(req)

    async def embed(self, req: EmbedRequest) -> EmbedResult:
        return await self._call(req)

    async def predict(self, req: PredictRequest) -> PredictResult:
        return await self._call(req)

    async def run_agent(self, instruction: str, workspace: Path, timeout: float) -> dict:
        """Run an external agent CLI inside a workspace directory."""
        cmd = self.name.replace("{instruction}", shlex.quote(instruction)).replace(
            "{workspace}", shlex.quote(str(workspace)))
        env = self._env({"DUELBENCH_INSTRUCTION": instruction, "DUELBENCH_WORKSPACE": str(workspace)})
        t0 = time.perf_counter()
        proc = await asyncio.create_subprocess_shell(cmd, stdin=asyncio.subprocess.PIPE,
                                                     stdout=asyncio.subprocess.PIPE,
                                                     stderr=asyncio.subprocess.STDOUT, cwd=workspace, env=env,
                                                     start_new_session=True)
        try:
            out, _ = await asyncio.wait_for(proc.communicate(instruction.encode()), timeout)
            timed_out = False
        except TimeoutError:
            proc.kill()
            out, timed_out = b"", True
        return {"output": out.decode(errors="replace")[-20000:], "exit_code": proc.returncode,
                "timed_out": timed_out, "latency_s": time.perf_counter() - t0}

    def resource(self) -> str | None:
        return LOCAL_MACHINE

    async def close(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._proc.kill()


# --------------------------------------------------------------------- py:


def load_object(target: str) -> Any:
    """'package.module:attr' or 'path/to/file.py:attr'."""
    mod_name, _, attr = target.rpartition(":")
    if not mod_name:
        raise ValueError(f"expected module:attribute or file.py:attribute, got {target!r}")
    if mod_name.endswith(".py") or "/" in mod_name or os.sep in mod_name:
        path = Path(mod_name).expanduser().resolve()
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault(path.stem, module)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_name)
    obj = module
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


class PythonModel(Model):
    """A function `f(request)` or a class with generate/classify/embed/predict methods."""

    backend = "py"
    default_concurrency = 4

    def __init__(self, name: str, **kw: Any):
        super().__init__(name, **kw)
        self.obj: Any = None
        self.capabilities = {"generate", "vision", "classify", "embed", "predict", "tools"}

    async def start(self) -> None:
        if self.obj is not None:
            return
        target = load_object(self.name)
        if inspect.isclass(target):
            kwargs = {k: v for k, v in self.options.items() if k not in ("capabilities",)}
            self.obj = target(**kwargs) if kwargs else target()
            caps = {m for m in ("generate", "classify", "embed", "predict") if hasattr(self.obj, m)}
            if hasattr(self.obj, "generate"):
                caps |= {"vision", "tools"}
            self.capabilities = caps
            if hasattr(self.obj, "start"):
                r = self.obj.start()
                if inspect.isawaitable(r):
                    await r
        else:
            self.obj = target

    def resource(self) -> str | None:
        return LOCAL_MACHINE

    async def _call(self, method: str, req: Any) -> Any:
        await self.start()
        if hasattr(self.obj, method):
            fn = getattr(self.obj, method)  # an object with one method per capability
        else:
            fn = self.obj  # a plain function handles every kind of request
        if not callable(fn):
            raise CapabilityError(f"{self.label} has no {method}()")
        t0 = time.perf_counter()
        if inspect.iscoroutinefunction(fn):
            value = await fn(req)
        else:
            value = await asyncio.to_thread(fn, req)
        return result_from_value(req, value, time.perf_counter() - t0)

    async def generate(self, req: GenerateRequest) -> GenerateResult:
        return await self._call("generate", self.merged(req))

    async def classify(self, req: ClassifyRequest) -> ClassifyResult:
        return await self._call("classify", req)

    async def embed(self, req: EmbedRequest) -> EmbedResult:
        return await self._call("embed", req)

    async def predict(self, req: PredictRequest) -> PredictResult:
        return await self._call("predict", req)
