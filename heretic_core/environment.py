"""Local hardware, OS, and execution environment discovery."""

from __future__ import annotations

import os
import platform
import shutil
import socket
from pathlib import Path
from typing import Any


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def _cpu_topology() -> tuple[int, int]:
    logical = os.cpu_count() or 1
    physical = logical
    try:
        cores: set[tuple[str, str]] = set()
        phys_id = "0"
        core_id = ""
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                core_id = line.split(":", 1)[1].strip()
                cores.add((phys_id, core_id))
        if cores:
            physical = len(cores)
    except OSError:
        pass
    return physical, logical


def _memory_info_gb() -> tuple[float, float]:
    total_kb = 0
    avail_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    except OSError:
        pass
    return round(total_kb / (1024 * 1024), 1), round(avail_kb / (1024 * 1024), 1)


def _os_pretty_name() -> str:
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return f"{platform.system()} {platform.release()}"


def collect_environment(app_home: Path, model_cfg: dict[str, Any]) -> dict[str, Any]:
    phys_cores, log_threads = _cpu_topology()
    mem_total_gb, mem_avail_gb = _memory_info_gb()
    target = app_home if app_home.exists() else Path.home()
    disk = shutil.disk_usage(str(target))
    return {
        "hostname": socket.gethostname(),
        "os": _os_pretty_name(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_physical_cores": phys_cores,
        "cpu_logical_threads": log_threads,
        "gpu_acceleration": "CPU-only (llama.cpp native SIMD)",
        "ram_total_gb": mem_total_gb,
        "ram_available_gb": mem_avail_gb,
        "disk_free_gb": round(disk.free / (1024**3), 1),
        "cwd": os.getcwd(),
        "model_display_name": model_cfg.get("display_name", "Qwen 2.5 Coder 7B (Heretic)"),
        "model_quantization": model_cfg.get("quantization", "Q4_K_M"),
        "ctx_size": int(model_cfg.get("default_ctx_size", 4096)),
        "default_threads": int(model_cfg.get("default_threads", max(1, phys_cores))),
    }


def format_environment_summary(env: dict[str, Any]) -> str:
    return (
        f"Host: {env['hostname']} | OS: {env['os']} (kernel {env['kernel']}, {env['arch']})\n"
        f"Hardware: {env['cpu_model']} ({env['cpu_physical_cores']}C/{env['cpu_logical_threads']}T, "
        f"{env['gpu_acceleration']})\n"
        f"Memory: {env['ram_available_gb']} GiB available / {env['ram_total_gb']} GiB total | "
        f"Disk free: {env['disk_free_gb']} GiB\n"
        f"Runtime: active context window {env['ctx_size']} tokens, current shell dir: {env['cwd']}"
    )
