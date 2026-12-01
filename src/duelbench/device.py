"""Hardware detection: pick the best accelerator automatically (CUDA, Apple MPS, CPU)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from functools import lru_cache


def torch_device(requested: str | None = "auto") -> str:
    """Return a torch device string. 'auto' prefers CUDA (or ROCm), then Apple MPS, then CPU."""
    import torch

    req = (requested or "auto").lower()
    if req != "auto":
        if req.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        if req == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested but is not available (Apple Silicon + recent PyTorch needed)")
        return req
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def torch_dtype(device: str, requested: str | None = "auto"):
    import torch

    req = (requested or "auto").lower()
    table = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "fp16": torch.float16,
             "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}
    if req in table:
        return table[req]
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def device_name(device: str) -> str:
    try:
        import torch

        if device.startswith("cuda"):
            return torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    if device == "mps":
        return f"Apple GPU ({cpu_name()})"
    return cpu_name()


@lru_cache(maxsize=1)
def cpu_name() -> str:
    system = platform.system()
    try:
        if system == "Darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=5).stdout.strip()
            if out:
                return out
        elif system == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def memory_gb() -> float | None:
    try:
        if platform.system() == "Darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout
            return int(out) / 1e9
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 1e6
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def gpus() -> list[str]:
    """Accelerators visible without importing torch (for `duel doctor`)."""
    found = []
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout
            found += [f"NVIDIA {line.strip()}" for line in out.splitlines() if line.strip()]
        except subprocess.SubprocessError:
            pass
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        found.append(f"Apple GPU via Metal/MPS ({cpu_name()})")
    if shutil.which("rocm-smi"):
        found.append("AMD GPU (ROCm)")
    return found


def machine_info() -> dict:
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "memory_gb": round(memory_gb() or 0, 1) or None,
        "gpus": gpus(),
        "python": platform.python_version(),
    }
