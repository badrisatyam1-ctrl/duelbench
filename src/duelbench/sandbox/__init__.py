"""Running untrusted code (model-written programs, agent commands) safely.

Backends, chosen with --sandbox (default: auto):

  docker    a fresh container per run: no network, read-only image, memory, CPU and
            process limits, unprivileged user, no host directory mounted. Files go in
            and out through stdin/stdout. Recommended everywhere Docker exists.
  seatbelt  macOS without Docker: the program runs on the host under Apple's
            sandbox-exec with network denied, writes confined to a temporary
            directory and the home folder unreadable (except the toolchains).
            Weaker than a container (no memory limit). Uses the host toolchains.
  local     NO ISOLATION, a plain subprocess in a temporary directory. Only with
            --allow-unsafe-exec, for code you trust.
"""

from __future__ import annotations

import asyncio
import platform
import shutil
from dataclasses import dataclass

from .languages import LANGUAGES, Language, get_language, supported


@dataclass
class ExecResult:
    exit_code: int | None
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False
    error: str | None = None  # the sandbox itself failed (not the program)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.error is None

    def tail(self, n: int = 1500) -> str:
        text = (self.stderr or "") + ("\n" if self.stderr and self.stdout else "") + (self.stdout or "")
        return text[-n:]


class Session:
    """A persistent workspace for an agent (one per sample)."""

    async def exec(self, command: str, timeout: float = 60) -> ExecResult:  # pragma: no cover
        raise NotImplementedError

    async def write(self, path: str, content: str | bytes) -> None:  # pragma: no cover
        raise NotImplementedError

    async def read(self, path: str) -> str:  # pragma: no cover
        raise NotImplementedError

    async def close(self) -> None:  # pragma: no cover
        raise NotImplementedError


class Sandbox:
    name = "base"
    isolated = True

    async def prepare(self, languages: list[Language]) -> None:
        """Pull or build what the languages need, before any timing starts."""

    async def run(self, files: dict[str, str | bytes], command: str, *, language: Language | None = None,
                  timeout: float = 30, memory_mb: int | None = None, env: dict | None = None,
                  stdin: bytes | None = None) -> ExecResult:  # pragma: no cover
        raise NotImplementedError

    async def session(self, files: dict[str, str | bytes], *, language: Language | None = None,
                      image: str | None = None, memory_mb: int = 2048) -> Session:  # pragma: no cover
        raise NotImplementedError

    def describe(self) -> dict:
        return {"backend": self.name, "isolated": self.isolated}


async def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        proc = await asyncio.create_subprocess_exec("docker", "info", "--format", "{{.ServerVersion}}",
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, _ = await asyncio.wait_for(proc.communicate(), 20)
        return proc.returncode == 0 and bool(out.strip())
    except (TimeoutError, OSError):
        return False


def seatbelt_available() -> bool:
    return platform.system() == "Darwin" and shutil.which("sandbox-exec") is not None


async def get_sandbox(kind: str = "auto", allow_unsafe: bool = False, cpus: float = 1.0) -> Sandbox:
    kind = (kind or "auto").lower()
    if kind in ("auto", "docker"):
        if await docker_available():
            from .docker import DockerSandbox

            return DockerSandbox(cpus=cpus)
        if kind == "docker":
            raise RuntimeError("Docker is not available (is the daemon running and are you allowed to use it?)")
    if kind in ("auto", "seatbelt"):
        if seatbelt_available():
            from .seatbelt import SeatbeltSandbox

            return SeatbeltSandbox()
        if kind == "seatbelt":
            raise RuntimeError("sandbox-exec (Seatbelt) exists only on macOS")
    if kind in ("auto", "local"):
        if allow_unsafe:
            from .local import LocalSandbox

            return LocalSandbox()
        raise RuntimeError(
            "no sandbox available to run model-written code: install Docker (Linux, macOS, Windows), "
            "or use macOS (Seatbelt). To run it without isolation anyway, pass --sandbox local --allow-unsafe-exec.")
    raise ValueError(f"unknown sandbox '{kind}' (auto, docker, seatbelt, local)")


__all__ = ["LANGUAGES", "ExecResult", "Language", "Sandbox", "Session", "get_language", "get_sandbox", "supported"]
