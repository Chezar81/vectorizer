"""Detect CPU and GPU capabilities available to this process."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_DRM_PATH = Path("/sys/class/drm")


@dataclass(frozen=True)
class GpuInfo:
    """One display/compute GPU the host reports."""

    name: str
    backend: str  # cuda | metal | opencl | unknown
    memory_mib: int | None = None
    usable: bool = False
    notes: str = ""
    device_id: int | None = None


@dataclass(frozen=True)
class HardwareProfile:
    """Snapshot of host compute resources relevant to vectorization."""

    cpu_logical: int
    cpu_physical: int
    ram_mib: int | None
    platform: str
    gpus: tuple[GpuInfo, ...] = ()
    cupy_available: bool = False
    cupy_notes: str = ""
    warnings: tuple[str, ...] = ()

    @property
    def usable_cuda(self) -> bool:
        return any(g.usable and g.backend == "cuda" for g in self.gpus) and self.cupy_available

    @property
    def best_gpu(self) -> GpuInfo | None:
        usable = [g for g in self.gpus if g.usable and g.backend == "cuda"]
        if not usable:
            return None
        usable.sort(key=lambda g: (g.memory_mib or 0), reverse=True)
        return usable[0]

    def summary(self) -> str:
        ram = f"{self.ram_mib} MiB RAM" if self.ram_mib else "RAM unknown"
        parts = [
            f"{self.cpu_physical}C/{self.cpu_logical}T CPU",
            ram,
        ]
        if self.gpus:
            gpu_bits = []
            for gpu in self.gpus:
                state = "ready" if gpu.usable else "present"
                mem = f", {gpu.memory_mib} MiB" if gpu.memory_mib else ""
                gpu_bits.append(f"{gpu.name} ({gpu.backend}, {state}{mem})")
            parts.append("; ".join(gpu_bits))
        else:
            parts.append("no discrete GPU reported")
        if self.cupy_available:
            parts.append("CuPy available")
        return " · ".join(parts)


def probe_hardware(*, force: bool = False, include_gpu: bool = True) -> HardwareProfile:
    """Return a cached hardware snapshot. Pass force=True to re-probe."""
    if force:
        _probe_hardware_cached.cache_clear()
    return _probe_hardware_cached(include_gpu)


@lru_cache(maxsize=2)
def _probe_hardware_cached(include_gpu: bool) -> HardwareProfile:
    warnings: list[str] = []
    logical = os.cpu_count() or 1
    physical = _physical_cpu_count(logical)
    try:
        logical = min(logical, len(os.sched_getaffinity(0))) or 1
    except (AttributeError, OSError):
        pass
    physical = min(physical, logical)
    ram_mib = _ram_mib()
    gpus: list[GpuInfo] = []
    cuda_gpus: list[GpuInfo] = []
    cupy_notes = ""
    if include_gpu:
        cuda_gpus, cupy_notes = _probe_cupy()
        gpus.extend(cuda_gpus)
        if not cuda_gpus:
            gpus.extend(_probe_nvidia(warnings))
        gpus.extend(_probe_linux_graphics(warnings))
        gpus.extend(_probe_metal(warnings))
    cupy_ok = any(g.usable for g in cuda_gpus)
    unique: dict[tuple[str, str, int | None], GpuInfo] = {}
    for gpu in gpus:
        unique[(gpu.backend, gpu.name, gpu.device_id)] = gpu
    return HardwareProfile(
        cpu_logical=logical,
        cpu_physical=physical,
        ram_mib=ram_mib,
        platform=platform.platform(),
        gpus=tuple(unique.values()),
        cupy_available=cupy_ok,
        cupy_notes=cupy_notes,
        warnings=tuple(warnings),
    )


def _physical_cpu_count(logical: int) -> int:
    cpuinfo = Path("/proc/cpuinfo")
    try:
        text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return max(1, logical // 2) if logical > 1 else 1
    cores: set[tuple[str, str]] = set()
    phys = "0"
    core = "0"
    for line in text.splitlines():
        if line.startswith("physical id"):
            phys = line.split(":", 1)[1].strip()
        elif line.startswith("core id"):
            core = line.split(":", 1)[1].strip()
            cores.add((phys, core))
    if cores:
        return max(1, len(cores))
    return max(1, logical // 2) if logical > 1 else 1


def _ram_mib() -> int | None:
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        if page > 0 and pages > 0:
            return int((page * pages) / (1024 * 1024))
    except (AttributeError, ValueError, OSError):
        pass
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, timeout=2
            )
            return int(int(out.strip()) / (1024 * 1024))
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
    return None


def _probe_nvidia(warnings: list[str]) -> list[GpuInfo]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.check_output(
            [
                smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        warnings.append(f"Could not inspect NVIDIA devices with nvidia-smi ({exc}).")
        return []
    gpus: list[GpuInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0] or "NVIDIA GPU"
        try:
            mem = int(float(parts[1]))
        except ValueError:
            mem = None
        gpus.append(
            GpuInfo(
                name=name,
                backend="cuda",
                memory_mib=mem,
                usable=False,
                notes=f"driver {parts[2]}" if len(parts) > 2 and parts[2] else "",
            )
        )
    return gpus


def _probe_linux_graphics(warnings: list[str]) -> list[GpuInfo]:
    if platform.system() != "Linux":
        return []
    devices: list[GpuInfo] = []
    for card in _DRM_PATH.glob("card[0-9]*"):
        if not card.name[4:].isdigit():
            continue
        try:
            vendor = (card / "device/vendor").read_text(encoding="ascii").strip().lower()
            device = (card / "device/device").read_text(encoding="ascii").strip()
        except OSError as exc:
            warnings.append(f"Could not inspect graphics device {card.name}: {exc}")
            continue
        name = {"0x1002": "AMD", "0x8086": "Intel"}.get(vendor)
        if name:
            devices.append(GpuInfo(
                name=f"{name} GPU ({card.name}, PCI {device})",
                backend="unknown",
                notes="GPU compute is not implemented for this device.",
            ))
    return devices


def _probe_metal(warnings: list[str]) -> list[GpuInfo]:
    if platform.system() != "Darwin":
        return []
    try:
        output = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            text=True, timeout=5, stderr=subprocess.STDOUT,
        )
        data = json.loads(output)
        if not isinstance(data, dict) or not isinstance(data.get("SPDisplaysDataType"), list):
            raise ValueError("unexpected graphics information")
        displays = data.get("SPDisplaysDataType", [])
        return [
            GpuInfo(
                name=str(item.get("sppci_model") or item.get("_name") or "macOS GPU"),
                backend="metal",
                notes="Metal raster kernels are not implemented yet.",
            )
            for item in displays if isinstance(item, dict)
        ]
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError) as exc:
        warnings.append(f"Could not inspect macOS graphics devices: {exc}")
        return []


def _probe_cupy() -> tuple[list[GpuInfo], str]:
    try:
        import cupy  # type: ignore
    except (ImportError, OSError) as exc:
        return [], f"CuPy not available ({type(exc).__name__})."
    if cupy.cuda.runtime.is_hip:
        return [], "CuPy ROCm is not supported by the CUDA acceleration path."
    try:
        device_count = int(cupy.cuda.runtime.getDeviceCount())
    except (RuntimeError, OSError) as exc:
        return [], f"CuPy import ok but CUDA runtime failed ({exc})."
    if device_count < 1:
        return [], "CuPy imported but no CUDA device is visible."
    devices: list[GpuInfo] = []
    for device_id in range(device_count):
        try:
            props = cupy.cuda.runtime.getDeviceProperties(device_id)
            raw_name = props["name"]
            name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            with cupy.cuda.Device(device_id):
                cupy.zeros((4,), dtype=cupy.float32)
                cupy.cuda.get_current_stream().synchronize()
            devices.append(GpuInfo(
                name=name,
                backend="cuda",
                memory_mib=int(props["totalGlobalMem"]) // (1024 * 1024),
                usable=True,
                device_id=device_id,
            ))
        except (RuntimeError, MemoryError, OSError) as exc:
            devices.append(GpuInfo(
                name=f"CUDA device {device_id}",
                backend="cuda",
                usable=False,
                notes=f"CUDA device test failed: {exc}",
                device_id=device_id,
            ))
    return devices, f"CuPy {getattr(cupy, '__version__', '?')} · {device_count} device(s)"
