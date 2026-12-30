"""Pick a training device and batch size that fit the machine running the script."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DevicePlan:
    device: str  # value passed to Ultralytics: "0", "0,1", "mps" or "cpu"
    kind: str  # "cuda", "mps" or "cpu"
    description: str
    batch: int
    workers: int
    amp: bool


def _cuda_plan(torch: Any) -> DevicePlan:
    count = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    vram_gb = min(torch.cuda.get_device_properties(i).total_memory for i in range(count)) / 1e9
    # Per-GPU batch at 1280 px for a medium model; Ultralytics splits it across GPUs.
    per_gpu = 4 if vram_gb < 10 else 8 if vram_gb < 20 else 16
    return DevicePlan(
        device=",".join(str(i) for i in range(count)),
        kind="cuda",
        description=f"{count}x CUDA ({', '.join(names)}, {vram_gb:.0f} GB min VRAM)",
        batch=per_gpu * count,
        workers=8,
        amp=True,
    )


def select_device(requested: str = "auto", torch_module: Any | None = None) -> DevicePlan:
    """Return the best available device, or the one explicitly requested."""
    torch = torch_module
    if torch is None:
        import torch as torch_import

        torch = torch_import

    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    if requested == "auto":
        requested = "cuda" if cuda_ok else "mps" if mps_ok else "cpu"

    if requested == "cuda":
        if not cuda_ok:
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        return _cuda_plan(torch)
    if requested == "mps":
        if not mps_ok:
            raise RuntimeError("MPS was requested but this machine has no Apple GPU backend")
        # 8 GB unified-memory Macs need a small batch; AMP on MPS is not reliable.
        return DevicePlan("mps", "mps", "Apple Silicon GPU (MPS)", batch=4, workers=2, amp=False)
    if requested == "cpu":
        return DevicePlan("cpu", "cpu", "CPU only (slow; use for smoke tests)", 2, 2, False)
    raise ValueError(f"Unknown device {requested!r}; use auto, cuda, mps or cpu")
