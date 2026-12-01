"""Docker sandbox: one throw-away container per run, nothing shared with the host."""

from __future__ import annotations

import asyncio
import io
import tarfile
import time
import uuid

from . import ExecResult, Sandbox, Session
from .languages import Language

SECURITY = [
    "--network", "none",
    "--read-only",
    "--tmpfs", "/tmp:rw,exec,nosuid,size=512m",
    "--tmpfs", "/work:rw,exec,nosuid,size=256m,mode=1777",
    "--security-opt", "no-new-privileges",
    "--cap-drop", "ALL",
    "--pids-limit", "256",
    "--user", "65534:65534",
    "-e", "HOME=/tmp",
    "-w", "/work",
]


def make_tar(files: dict[str, str | bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, content in files.items():
            data = content.encode() if isinstance(content, str) else content
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755 if name.endswith((".sh", ".bin")) else 0o644
            info.mtime = int(time.time())
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


async def _docker(*args: str, stdin: bytes | None = None, timeout: float = 600) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec("docker", *args, stdin=asyncio.subprocess.PIPE if stdin else None,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await asyncio.wait_for(proc.communicate(stdin), timeout)
    return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")


class DockerSandbox(Sandbox):
    name = "docker"

    def __init__(self, cpus: float = 1.0):
        self.cpus = cpus
        self.images: dict[str, str] = {}  # image -> digest, for the report
        self._ready: set[str] = set()
        self._lock = asyncio.Lock()

    async def ensure_image(self, image: str, dockerfile: str | None = None) -> None:
        async with self._lock:
            if image in self._ready:
                return
            code, out, _ = await _docker("image", "inspect", "--format", "{{.Id}} {{json .RepoDigests}}", image)
            if code != 0:
                if dockerfile:
                    print(f"  building sandbox image {image} (once)...", flush=True)
                    code, _, err = await _docker("build", "-t", image, "-", stdin=dockerfile.encode(), timeout=1800)
                else:
                    print(f"  pulling sandbox image {image} (once)...", flush=True)
                    code, _, err = await _docker("pull", image, timeout=1800)
                if code != 0:
                    raise RuntimeError(f"could not get Docker image {image}: {err[-800:]}")
                code, out, _ = await _docker("image", "inspect", "--format", "{{.Id}} {{json .RepoDigests}}", image)
            self.images[image] = out.strip()[:120]
            self._ready.add(image)

    async def prepare(self, languages: list[Language]) -> None:
        for lang in languages:
            await self.ensure_image(lang.image, lang.dockerfile)

    def describe(self) -> dict:
        return {"backend": "docker", "isolated": True, "network": "none", "cpus": self.cpus, "images": self.images}

    async def run(self, files, command, *, language=None, timeout=30, memory_mb=None, env=None, stdin=None):
        image = language.image if language else "debian:bookworm-slim"
        await self.ensure_image(image, language.dockerfile if language else None)
        mem = int(memory_mb or (language.memory_mb if language else 1024))
        name = f"duelbench-{uuid.uuid4().hex[:12]}"
        envs: list[str] = []
        for k, v in {**(language.env if language else {}), **(env or {})}.items():
            envs += ["-e", f"{k}={v}"]
        payload = make_tar(files)
        script = f"tar -xf - -C /work && {command}"
        if stdin is not None:
            payload_name = ".stdin"
            payload = make_tar({**files, payload_name: stdin})
            script = f"tar -xf - -C /work && ( {command} ) < /work/{payload_name}"
        args = ["run", "--rm", "-i", "--name", name, "--memory", f"{mem}m", "--memory-swap", f"{mem}m",
                "--cpus", str(self.cpus), *SECURITY, *envs, image, "sh", "-c", script]
        t0 = time.perf_counter()
        proc = await asyncio.create_subprocess_exec("docker", *args, stdin=asyncio.subprocess.PIPE,
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(payload), timeout + 15)  # + container start-up
            timed_out = False
        except TimeoutError:
            timed_out = True
            await _docker("kill", name, timeout=30)
            try:
                out, err = await asyncio.wait_for(proc.communicate(), 30)
            except TimeoutError:
                proc.kill()
                out, err = b"", b""
        dt = time.perf_counter() - t0
        code = proc.returncode
        err_s = err.decode(errors="replace")
        if code == 125 or "docker: Error response from daemon" in err_s:
            return ExecResult(None, "", err_s[-2000:], dt, False, error=f"docker failed: {err_s[-300:]}")
        if code == 137 and not timed_out:
            err_s += "\n[killed: out of memory?]"
        return ExecResult(code, out.decode(errors="replace")[-20000:], err_s[-20000:], dt, timed_out)

    async def session(self, files, *, language=None, image=None, memory_mb=2048):
        img = image or (language.image if language else "python:3.12-slim")
        await self.ensure_image(img, language.dockerfile if language and not image else None)
        name = f"duelbench-agent-{uuid.uuid4().hex[:12]}"
        envs: list[str] = []
        for k, v in (language.env if language else {}).items():
            envs += ["-e", f"{k}={v}"]
        code, _, err = await _docker("run", "-d", "--name", name, "--memory", f"{memory_mb}m", "--memory-swap",
                                     f"{memory_mb}m", "--cpus", str(self.cpus), *SECURITY, *envs, img,
                                     "sleep", "86400", timeout=120)
        if code != 0:
            raise RuntimeError(f"could not start sandbox container: {err[-500:]}")
        s = DockerSession(name)
        if files:
            await s.put(files)
        return s


class DockerSession(Session):
    def __init__(self, name: str):
        self.name = name

    async def put(self, files: dict[str, str | bytes]) -> None:
        code, _, err = await _docker("exec", "-i", self.name, "tar", "-xf", "-", "-C", "/work",
                                     stdin=make_tar(files), timeout=120)
        if code != 0:
            raise RuntimeError(f"could not copy files into the sandbox: {err[-300:]}")

    async def exec(self, command: str, timeout: float = 60) -> ExecResult:
        t0 = time.perf_counter()
        wrapped = f"timeout -s KILL {int(max(timeout, 1))} sh -c {_q(command)}"
        try:
            code, out, err = await _docker("exec", "-w", "/work", self.name, "sh", "-c", wrapped,
                                           timeout=timeout + 30)
        except TimeoutError:
            return ExecResult(None, "", "timed out", time.perf_counter() - t0, True)
        return ExecResult(code, out[-20000:], err[-20000:], time.perf_counter() - t0, timed_out=code == 137)

    async def write(self, path: str, content: str | bytes) -> None:
        await self.put({path.lstrip("/").removeprefix("work/"): content})

    async def read(self, path: str) -> str:
        code, out, err = await _docker("exec", "-w", "/work", self.name, "cat", "--", path, timeout=60)
        if code != 0:
            raise FileNotFoundError(err.strip() or path)
        return out

    async def close(self) -> None:
        await _docker("rm", "-f", self.name, timeout=60)


def _q(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"
