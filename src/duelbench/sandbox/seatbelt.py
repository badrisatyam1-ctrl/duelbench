"""macOS Seatbelt sandbox (sandbox-exec) for machines without Docker.

The program runs with the host toolchains, but:
  * no network at all;
  * it can write only inside its own temporary directory;
  * it cannot read the user's home folder, except the toolchain directories it needs
    (the Python running duelbench, ~/.rustup, ~/.cargo...).
There is no memory limit on macOS; wall-clock and CPU-time limits apply.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

from . import ExecResult, Sandbox, Session
from .languages import Language

_HOME_TOOLCHAINS = (".rustup", ".cargo", ".local/share/uv/python", ".pyenv", ".nvm", ".bun", ".deno", "go",
                    ".sdkman", ".juliaup", ".julia", ".gem", ".rbenv", ".volta")


def _sb_quote(p: str) -> str:
    return '"' + p.replace("\\", "\\\\").replace('"', '\\"') + '"'


def profile(work: Path) -> str:
    home = Path.home().resolve()
    readable = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), Path(sys.exec_prefix).resolve(),
                Path(sys.executable).resolve().parent.parent}
    for p in list(readable):
        if not str(p).startswith(str(home)):
            readable.discard(p)
    for d in _HOME_TOOLCHAINS:
        if (home / d).exists():
            readable.add((home / d).resolve())
    allow_home = "\n".join(f"  (subpath {_sb_quote(str(p))})" for p in sorted(readable))
    w = _sb_quote(str(work.resolve()))
    return f"""(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write*
  (subpath {w})
  (literal "/dev/null") (literal "/dev/zero") (literal "/dev/dtracehelper")
  (regex #"^/dev/tty") (regex #"^/dev/fd/"))
(deny file-read-data (subpath {_sb_quote(str(home))}))
(allow file-read-data
  (subpath {w})
{allow_home})
"""


def _env(work: Path, extra: dict | None) -> dict:
    keep = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TERM") if k in os.environ}
    tmp = work / ".tmp"
    tmp.mkdir(exist_ok=True)
    keep.update({"HOME": str(work), "TMPDIR": str(tmp), "PYTHONDONTWRITEBYTECODE": "1"})
    keep.update(extra or {})
    return keep


def _local_command(command: str, language: Language | None) -> str:
    """Use the host toolchain: the language's local command, or this Python for python3."""
    if language and language.local_run and command.strip() == language.run.strip():
        return language.local_run.replace("{python}", _q(sys.executable))
    for prefix in ("python3 ", "python "):
        if command.startswith(prefix):
            return _q(sys.executable) + " " + command[len(prefix):]
    return command


def _q(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


async def _run_proc(argv: list[str], cwd: Path, env: dict, timeout: float, stdin: bytes | None) -> ExecResult:
    t0 = time.perf_counter()
    proc = await asyncio.create_subprocess_exec(*argv, cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                                                start_new_session=True)
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin or b""), timeout)
        timed_out = False
    except TimeoutError:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = await proc.communicate()
    return ExecResult(proc.returncode, out.decode(errors="replace")[-20000:], err.decode(errors="replace")[-20000:],
                      time.perf_counter() - t0, timed_out)


def check_toolchain(language: Language | None) -> str | None:
    if language is None:
        return None
    missing = [b for b in language.local_bins if shutil.which(b) is None]
    if language.name == "java" or missing:
        what = ", ".join(missing) or "javac + javatuples"
        return f"{language.name} is not installed on this machine ({what}); use Docker for this language"
    return None


class SeatbeltSandbox(Sandbox):
    name = "seatbelt"

    def __init__(self, root: Path | None = None):
        self.root = Path(root or tempfile.gettempdir()).resolve()

    def describe(self) -> dict:
        return {"backend": "seatbelt", "isolated": True, "network": "none", "memory_limit": False,
                "python": sys.executable}

    async def prepare(self, languages: list[Language]) -> None:
        for lang in languages:
            problem = check_toolchain(lang)
            if problem:
                raise RuntimeError(problem)

    async def run(self, files, command, *, language=None, timeout=30, memory_mb=None, env=None, stdin=None):
        problem = check_toolchain(language)
        if problem:
            return ExecResult(None, "", problem, 0.0, error=problem)
        work = Path(tempfile.mkdtemp(prefix="duelbench-sbx-", dir=self.root))
        try:
            for name, content in files.items():
                p = (work / name).resolve()
                if not str(p).startswith(str(work.resolve())):
                    raise ValueError(f"file outside the sandbox: {name}")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(content.encode() if isinstance(content, str) else content)
            cmd = _local_command(command, language)
            cpu = int(timeout) + 1
            argv = ["sandbox-exec", "-p", profile(work), "/bin/sh", "-c", f"ulimit -t {cpu}; {cmd}"]
            envs = _env(work, {**(language.env if language else {}), **(env or {})})
            envs = {k: v.replace("/tmp/", str(work / ".tmp") + "/") for k, v in envs.items()}
            return await _run_proc(argv, work, envs, timeout, stdin)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    async def session(self, files, *, language=None, image=None, memory_mb=2048):
        work = Path(tempfile.mkdtemp(prefix="duelbench-agent-", dir=self.root))
        s = SeatbeltSession(work, language)
        for name, content in files.items():
            await s.write(name, content)
        return s


class SeatbeltSession(Session):
    def __init__(self, work: Path, language: Language | None):
        self.work = work
        self.language = language

    async def exec(self, command: str, timeout: float = 60) -> ExecResult:
        cmd = command.replace("python3 ", _q(sys.executable) + " ").replace("python ", _q(sys.executable) + " ")
        argv = ["sandbox-exec", "-p", profile(self.work), "/bin/sh", "-c", f"ulimit -t {int(timeout) + 1}; {cmd}"]
        return await _run_proc(argv, self.work, _env(self.work, None), timeout, None)

    async def write(self, path: str, content: str | bytes) -> None:
        p = (self.work / path.lstrip("/").removeprefix("work/")).resolve()
        if not str(p).startswith(str(self.work.resolve())):
            raise ValueError(f"path outside the workspace: {path}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode() if isinstance(content, str) else content)

    async def read(self, path: str) -> str:
        p = (self.work / path.lstrip("/").removeprefix("work/")).resolve()
        if not str(p).startswith(str(self.work.resolve())):
            raise ValueError(f"path outside the workspace: {path}")
        return p.read_text(errors="replace")

    async def close(self) -> None:
        shutil.rmtree(self.work, ignore_errors=True)
