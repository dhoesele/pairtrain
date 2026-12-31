"""Local hardware inventory. No training packages are required on Linux."""

import os
import re
import subprocess
from pathlib import Path


def _read(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _number(path):
    value = _read(path)
    return int(value) if value.isdecimal() else None


def _cpu():
    logical = os.cpu_count()
    available = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else logical
    )
    topology = Path("/sys/devices/system/cpu")
    cores = {_read(p) for p in topology.glob("cpu[0-9]*/topology/thread_siblings_list")}
    cores.discard("")
    physical = len(cores) or None
    if physical is None:
        try:
            import psutil
        except ImportError:
            pass
        else:
            physical = psutil.cpu_count(logical=False)
    return {
        "physical_cores": physical,
        "logical_cpus": logical,
        "available_cpus": available,
    }


def _limits(root, membership):
    """A parent cgroup can impose a tighter limit than the current group."""
    for line in membership.splitlines():
        _, controllers, relative = line.split(":", 2)
        if not controllers:
            base, maximum, usage = root, "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            base, maximum, usage = (
                root / "memory",
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
            )
        else:
            continue
        path = base / relative.lstrip("/")
        if ".." in path.parts:
            path = base
        while True:
            limit = _number(path / maximum)
            if limit is not None:
                used = _number(path / usage)
                if used is None:
                    raise ValueError(
                        "Cannot determine available RAM under the system memory limit."
                    )
                yield limit, max(0, limit - used)
            if path == base:
                break
            path = path.parent


def ram():
    info = _read(Path("/proc/meminfo"))
    fields = {
        k: int(v) * 1024
        for k, v in re.findall(r"^(MemTotal|MemAvailable):\s+(\d+)", info, re.MULTILINE)
    }
    if "MemTotal" in fields and "MemAvailable" in fields:
        total, available = fields["MemTotal"], fields["MemAvailable"]
    else:
        try:
            import psutil
        except ImportError as error:
            raise ValueError(
                "Cannot check available RAM. Install psutil on systems without /proc/meminfo."
            ) from error
        memory = psutil.virtual_memory()
        total, available = memory.total, memory.available
    limit, usable = total, available
    for maximum, remaining in _limits(
        Path("/sys/fs/cgroup"), _read(Path("/proc/self/cgroup"))
    ):
        limit = min(limit, maximum)
        usable = min(usable, remaining)
    return {
        "total_bytes": total,
        "available_bytes": available,
        "limit_bytes": limit,
        "usable_bytes": usable,
    }


def _command(*args):
    try:
        return subprocess.check_output(
            args, stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""


def _other_gpus(cuda_vendor):
    # A display GPU can exist even with a CPU-only PyTorch installation.
    found_nvidia = cuda_vendor == "nvidia"
    if cuda_vendor != "nvidia":
        rows = _command(
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        )
        for line in rows.splitlines():
            fields = line.rsplit(", ", 2)
            if len(fields) == 3 and all(s.isdigit() for s in fields[1:]):
                found_nvidia = True
                yield {
                    "name": fields[0],
                    "total_bytes": int(fields[1]) << 20,
                    "free_bytes": int(fields[2]) << 20,
                    "cuda_index": None,
                }
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        if not card.name[4:].isdigit():
            continue
        device = card / "device"
        vendor = _read(device / "vendor")
        if (vendor == "0x10de" and found_nvidia) or (
            vendor == "0x1002" and cuda_vendor == "amd"
        ):
            continue
        total = _number(device / "mem_info_vram_total")
        used = _number(device / "mem_info_vram_used")
        free = max(0, total - used) if total is not None and used is not None else None
        name = _read(device / "product_name") or _command(
            "lspci", "-s", device.resolve().name
        )
        yield {
            "name": name.partition(": ")[2] or name or card.name,
            "total_bytes": total,
            "free_bytes": free,
            "cuda_index": None,
        }


def system_info(torch=None):
    gpus = []
    vendor = None
    if torch is not None and torch.cuda.is_available():
        vendor = "amd" if torch.version.hip else "nvidia"
        for i in range(torch.cuda.device_count()):
            try:
                free, total = torch.cuda.mem_get_info(i)
                gpus.append(
                    {
                        "name": torch.cuda.get_device_name(i),
                        "total_bytes": total,
                        "free_bytes": free,
                        "cuda_index": i,
                    }
                )
            except RuntimeError as error:
                gpus.append(
                    {
                        "name": f"GPU {i}",
                        "cuda_index": i,
                        "total_bytes": None,
                        "free_bytes": None,
                        "error": str(error),
                    }
                )
    gpus.extend(_other_gpus(vendor))
    return {"cpu": _cpu(), "ram": ram(), "gpus": gpus}


def inventory():
    try:
        import torch
    except ImportError:
        torch = None
    return system_info(torch)


def training_gpu(system):
    gpu = next((g for g in system["gpus"] if g["cuda_index"] == 0), None)
    if gpu is None:
        raise ValueError(
            "CUDA unavailable. Use --device cpu or GPU-enabled PyTorch. "
            "Run pairtrain system to inspect detected devices."
        )
    if gpu["free_bytes"] is None:
        raise ValueError(
            f"Cannot check free VRAM on {gpu['name']}. {gpu.get('error', '')}"
        )
    return gpu


def describe(system):
    def gib(value):
        return "unknown" if value is None else f"{value / 2**30:.2f} GiB"

    cpu, memory = system["cpu"], system["ram"]
    lines = [
        (
            f"CPU  {cpu['physical_cores'] or 'unknown'} physical cores, "
            f"{cpu['logical_cpus']} logical, {cpu['available_cpus']} available"
        ),
        f"RAM  {gib(memory['usable_bytes'])} usable of {gib(memory['total_bytes'])}",
    ]
    for gpu in system["gpus"]:
        index = gpu["cuda_index"]
        label = f"cuda:{index}" if index is not None else "outside PyTorch"
        lines.append(
            f"GPU  {gpu['name']} ({label}), VRAM {gib(gpu['free_bytes'])} free "
            f"of {gib(gpu['total_bytes'])}"
        )
    if not system["gpus"]:
        lines.append("GPU  none detected")
    return "\n".join(lines)
