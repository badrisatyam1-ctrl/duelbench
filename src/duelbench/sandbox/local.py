"""NO ISOLATION: run in a subprocess, in a temporary directory, with limits where the
OS allows them. Only for code you trust (--sandbox local --allow-unsafe-exec)."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from . import ExecResult, Sandbox
from .languages import Language
from .seatbelt import SeatbeltSession, _env, _local_command, _run_proc, check_toolchain


def _limits(memory_mb: int, cpu_s: int):
    def apply() -> None:  # runs in the child (POSIX)
        try:
            import resource

            if sys.platform.startswith("linux"):
                resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 1024 * 1024,) * 2)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        except (ImportError, ValueError, OSError):
            pass

    return apply


class LocalSandbox(Sandbox):
    name = "local"
    isolated = False

    def describe(self) -> dict:
        return {"backend": "local", "isolated": False, "warning": "no isolation"}

    async def prepare(self, languages: list[Language]) -> None:
        for lang in languages:
            problem = check_toolchain(lang)
            if problem:
                raise RuntimeError(problem)

    async def run(self, files, command, *, language=None, timeout=30, memory_mb=None, env=None, stdin=None):
        problem = check_toolchain(language)
        if problem:
            return ExecResult(None, "", problem, 0.0, error=problem)
        work = Path(tempfile.mkdtemp(prefix="duelbench-local-"))
        try:
            for name, content in files.items():
                p = (work / name).resolve()
                if not str(p).startswith(str(work.resolve())):
                    raise ValueError(f"file outside the work directory: {name}")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(content.encode() if isinstance(content, str) else content)
            cmd = _local_command(command, language)
            envs = _env(work, {**(language.env if language else {}), **(env or {})})
            envs = {k: v.replace("/tmp/", str(work / ".tmp") + "/") for k, v in envs.items()}
            mem = int(memory_mb or (language.memory_mb if language else 1024))
            if os.name == "posix":
                import asyncio
                import time

                t0 = time.perf_counter()
                proc = await asyncio.create_subprocess_exec(
                    "/bin/sh", "-c", cmd, cwd=work, env=envs, stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True,
                    preexec_fn=_limits(mem, int(timeout) + 1))
                try:
                    out, err = await asyncio.wait_for(proc.communicate(stdin or b""), timeout)
                    timed_out = False
                except TimeoutError:
                    import signal

                    timed_out = True
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    out, err = await proc.communicate()
                return ExecResult(proc.returncode, out.decode(errors="replace")[-20000:],
                                  err.decode(errors="replace")[-20000:], time.perf_counter() - t0, timed_out)
            return await _run_proc(["cmd", "/c", cmd], work, envs, timeout, stdin)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    async def session(self, files, *, language=None, image=None, memory_mb=2048):
        work = Path(tempfile.mkdtemp(prefix="duelbench-agent-"))
        s = _LocalSession(work, language)
        for name, content in files.items():
            await s.write(name, content)
        return s


class _LocalSession(SeatbeltSession):
    async def exec(self, command: str, timeout: float = 60) -> ExecResult:
        cmd = command.replace("python3 ", f"'{sys.executable}' ")
        return await _run_proc(["/bin/sh", "-c", cmd], self.work, _env(self.work, None), timeout, None)
