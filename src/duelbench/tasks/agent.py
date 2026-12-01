"""Agents: a model that calls tools over several turns, optionally inside a sandboxed
workspace (a directory with files it can read, edit and run commands in).

* Models with native tool calling (OpenAI-compatible, Anthropic, Ollama...) use it.
* Other models get a plain-text protocol (Action / Action Input / Final Answer).
* External agent programs (cmd: contestants with the agent capability, e.g. a coding
  agent CLI) work on a copy of the workspace; the task then tests what they left.
After the episode, a workspace task runs its hidden check (for example the test
suite) in the sandbox; the scorer reads that result.
"""

from __future__ import annotations

import inspect
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..types import Message, Outcome, Sample, Tool, ToolCall
from ..util import strip_thinking, truncate
from .base import Task, build_messages
from .solvers import generate_request, public_extra

SUBMIT = Tool("submit", "Give your final answer and end the task.",
              {"type": "object", "properties": {"answer": {"type": "string", "description": "the final answer"}},
               "required": ["answer"]})

TEXT_PROTOCOL = """You can use tools. To call one, reply with exactly these two lines and nothing after them:
Action: <tool name>
Action Input: <a JSON object with the arguments>
You will then receive an Observation. When you know the final answer, reply with:
Final Answer: <your answer>

Tools:
{tools}"""


def workspace_tools(session) -> list[Tool]:
    async def bash(command: str) -> str:
        r = await session.exec(command, timeout=120)
        status = "timed out" if r.timed_out else f"exit code {r.exit_code}"
        return truncate(f"[{status}]\n{r.stdout}{('[stderr]' + chr(10) + r.stderr) if r.stderr else ''}", 6000)

    async def read_file(path: str) -> str:
        try:
            return truncate(await session.read(path), 12000)
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"

    async def write_file(path: str, content: str) -> str:
        await session.write(path, content)
        return f"wrote {len(content)} characters to {path}"

    return [
        Tool("bash", "Run a shell command in the workspace (no network). Returns exit code and output.",
             {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}, bash),
        Tool("read_file", "Read a text file of the workspace.",
             {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}, read_file),
        Tool("write_file", "Create or overwrite a text file of the workspace with the given content.",
             {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
              "required": ["path", "content"]}, write_file),
    ]


async def call_tool(tool: Tool | None, call: ToolCall) -> str:
    if tool is None:
        return f"error: unknown tool '{call.name}'"
    if tool.fn is None:
        return "ok"
    args = call.arguments if isinstance(call.arguments, dict) else {}
    if "_raw" in args:
        return f"error: the arguments are not valid JSON: {args['_raw'][:200]}"
    try:
        sig = inspect.signature(tool.fn)
        accepted = {k: v for k, v in args.items() if k in sig.parameters} if not any(
            p.kind == p.VAR_KEYWORD for p in sig.parameters.values()) else args
        missing = [p for p, spec in sig.parameters.items() if spec.default is spec.empty and p not in accepted
                   and spec.kind not in (spec.VAR_KEYWORD, spec.VAR_POSITIONAL)]
        if missing:
            return f"error: missing argument(s) {missing}"
        value = tool.fn(**accepted)
        if inspect.isawaitable(value):
            value = await value
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    except Exception as e:  # noqa: BLE001 - the model sees the error and may recover
        return f"error: {type(e).__name__}: {e}"


_ACTION = re.compile(r"Action:\s*`?([A-Za-z_][\w\-]*)`?\s*\n+\s*Action Input:\s*(.*)", re.S)


def parse_text_call(text: str) -> tuple[ToolCall | None, str | None]:
    """(tool call, final answer) from a reply that follows the text protocol."""
    t = strip_thinking(text)
    m = _ACTION.search(t)
    if m:
        raw = m.group(2).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        start, end = raw.find("{"), raw.rfind("}")
        args: dict[str, Any]
        try:
            args = json.loads(raw[start : end + 1]) if start >= 0 else {}
        except json.JSONDecodeError:
            args = {"_raw": raw[:500]}
        return ToolCall(id=f"text{abs(hash(t)) % 10**8}", name=m.group(1), arguments=args), None
    f = re.search(r"Final Answer:\s*(.*)", t, re.S)
    if f:
        return None, f.group(1).strip()
    return None, t.strip()


def _tool_list(tools: list[Tool]) -> str:
    lines = []
    for tl in tools:
        props = tl.parameters.get("properties", {})
        args = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in props.items())
        lines.append(f"- {tl.name}({args}): {tl.description}")
    return "\n".join(lines)


async def run_agent(task: Task, sample: Sample, model, ctx) -> Outcome:
    if task.workspace is not None and "agent" in model.capabilities and hasattr(model, "run_agent"):
        return await run_external_agent(task, sample, model, ctx)
    out = Outcome(transcript=[])
    session = None
    tools = list(task.tools or [])
    if task.workspace is not None:
        sb = await ctx.sandbox()
        session = await sb.session(task.workspace(sample), image=(task.sandbox or {}).get("image"))
        tools += workspace_tools(session)
    tools.append(SUBMIT)
    by_name = {tl.name: tl for tl in tools}
    messages = build_messages(task, sample)
    native = "tools" in model.capabilities
    if not native:
        proto = TEXT_PROTOCOL.format(tools=_tool_list(tools))
        if messages and messages[0].role == "system":
            messages[0] = Message("system", messages[0].text() + "\n\n" + proto)
        else:
            messages.insert(0, Message("system", proto))
    final: str | None = None
    n_tool_calls = 0
    tool_errors = 0
    try:
        for _turn in range(task.max_turns):
            req = generate_request(task, list(messages))
            if native:
                req.tools = tools
            res = await ctx.generate(model, req)
            out.absorb(res)
            meta = {"anthropic_content": res.extra["anthropic_content"]} if "anthropic_content" in res.extra else {}
            if native:
                calls = list(res.tool_calls)
                answer = None if calls else strip_thinking(res.text)
            else:
                call, answer = parse_text_call(res.text)
                calls = [call] if call else []
            messages.append(Message("assistant", res.text, tool_calls=calls or None, meta=meta))
            if res.stop_reason == "refusal":
                out.stop_reason = "refusal"
                final = res.text
                break
            if not calls:
                final = answer
                out.stop_reason = "answer"
                break
            for call in calls:
                n_tool_calls += 1
                if call.name == "submit":
                    final = str(call.arguments.get("answer", ""))
                    result = "submitted"
                else:
                    result = await call_tool(by_name.get(call.name), call)
                    if result.startswith("error:"):
                        tool_errors += 1
                if native:
                    messages.append(Message("tool", result, tool_call_id=call.id, name=call.name))
                else:
                    messages.append(Message("user", f"Observation: {result}"))
            if final is not None:
                out.stop_reason = "submit"
                break
        else:
            out.stop_reason = "max_turns"
        if session is not None and (task.sandbox or {}).get("check"):
            out.extra["check"] = await _check(task, sample, session)
    finally:
        if session is not None:
            await session.close()
    out.output = final
    out.text = final if final is not None else (messages[-1].text() if messages else "")
    out.transcript = messages
    out.extra.update(tool_calls=n_tool_calls, tool_errors=tool_errors, turns=out.calls,
                     native_tools=native, **public_extra({}))
    return out


async def _check(task: Task, sample: Sample, session) -> dict:
    hidden = (sample.metadata.get("hidden_files") or {}) if isinstance(sample.metadata, dict) else {}
    for name, content in hidden.items():
        await session.write(name, content)
    cmd = task.sandbox["check"]
    r = await session.exec(cmd, timeout=float(task.sandbox.get("check_timeout", 120)))
    return {"passed": r.ok, "exit_code": r.exit_code, "timed_out": r.timed_out, "output": r.tail(1500)}


async def run_external_agent(task: Task, sample: Sample, model, ctx) -> Outcome:
    msgs = build_messages(task, sample)
    instruction = "\n\n".join(m.text() for m in msgs if m.role in ("system", "user"))
    tmp = Path(tempfile.mkdtemp(prefix="duelbench-ws-"))
    out = Outcome()
    try:
        for name, content in task.workspace(sample).items():
            p = tmp / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content.encode() if isinstance(content, str) else content)
        res = await model.run_agent(instruction, tmp, float((task.sandbox or {}).get("agent_timeout", 1800)))
        out.calls, out.latency_s = 1, res["latency_s"]
        out.text = out.output = res["output"]
        out.stop_reason = "timeout" if res["timed_out"] else "answer"
        files = {str(p.relative_to(tmp)): p.read_bytes() for p in tmp.rglob("*")
                 if p.is_file() and ".git" not in p.parts and p.stat().st_size < 5_000_000}
        if (task.sandbox or {}).get("check"):
            sb = await ctx.sandbox()
            session = await sb.session(files, image=(task.sandbox or {}).get("image"))
            try:
                out.extra["check"] = await _check(task, sample, session)
            finally:
                await session.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out
