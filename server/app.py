#!/usr/bin/env python3
"""ArkForge localhost server.

Standard library only: http.server + Server-Sent Events. It creates and
manages .arkmodel files, streams training telemetry, and serves the dashboard.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import math
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
import datasets as ds  # noqa: E402
import sizing  # noqa: E402
import tokenizer as tokmod  # noqa: E402

VERSION = "1.8.1"
CORE = ROOT / "bin" / "arkforge-core"


def ensure_core_fresh() -> bool:
    """Build the C engine when sources are newer than the binary."""
    sources = [ROOT / "Makefile", *sorted((ROOT / "core").glob("*.c")),
               *sorted((ROOT / "core").glob("*.h"))]
    try:
        newest = max(p.stat().st_mtime for p in sources if p.exists())
        stale = (not CORE.exists()) or CORE.stat().st_mtime < newest
    except (OSError, ValueError):
        stale = not CORE.exists()
    if not stale:
        return CORE.exists()
    try:
        proc = subprocess.run(["make", "-s", "core"], cwd=ROOT,
                              capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            log(f"core auto-rebuild failed: {proc.stderr[-400:]}")
        return CORE.exists()
    except Exception as exc:
        log(f"core auto-rebuild skipped: {exc}")
        return CORE.exists()
WEB = ROOT / "web"
DEFAULT_HOME = Path(os.environ.get("ARKFORGE_HOME", str(Path.home() / ".arkforge")))
HOME = DEFAULT_HOME
MODELS = HOME / "models"
SCOPE_CACHE = HOME / "scope_cache"
REGISTRY = HOME / "registry.json"
HARDWARE_CFG = HOME / "hardware.cfg"
_STATE = {"registry": None}
_GPU_CACHE = {"at": 0.0, "info": None}
STARTER = ROOT / "data" / "starter_corpus.txt"
CPU_MAX = max(1, os.cpu_count() or 1)
DEFAULT_THREADS = max(1, min(2, CPU_MAX // 2 or 1))
PASSWORD = ""
SERVER_ENTRY = Path(__file__).resolve()
SERVER_ARGS = list(sys.argv[1:])
GIT_REMOTE = "origin"
GIT_BRANCH = "main"
_UPDATE_LOCK = threading.Lock()
_VERSION_CACHE = {"at": 0.0, "info": None}

PRESETS = {
    "tiny": {
        "id": "tiny", "label": "Instant Demo", "core": "tiny",
        "virtual": "~1M", "disk": "~1 MB", "ram": "<20 MB",
        "blurb": "A tiny FP32 demo with a character tokenizer. Finishes in seconds and the loss visibly drops.",
        "vocab": 256, "steps": 300, "ctx": 64, "loops": 1, "batch": 4,
        "lr": 0.0005, "curriculum": False, "stage_steps": 100,
    },
    "pocket": {
        "id": "pocket", "label": "Pocket Phone", "core": "pocket",
        "virtual": "~500M", "disk": "~40 MB", "ram": "<80 MB",
        "blurb": "Fits a phone. 11 physical layers folded 3x, 1.58-bit ternary storage.",
        "vocab": 1024, "steps": 200, "ctx": 256, "loops": 1, "batch": 1,
        "lr": 0.02, "curriculum": True, "stage_steps": 60,
    },
    "potato": {
        "id": "potato", "label": "Potato Laptop", "core": "potato",
        "virtual": "~2B", "disk": "~120 MB", "ram": "<150 MB",
        "blurb": "The 4 GB laptop sweet spot. 15 physical layers folded 4x.",
        "vocab": 1024, "steps": 300, "ctx": 256, "loops": 1, "batch": 1,
        "lr": 0.02, "curriculum": True, "stage_steps": 80,
    },
    "deep": {
        "id": "deep", "label": "Hyper-Folded 10B", "core": "deep",
        "virtual": "~10B", "disk": "~34 MB", "ram": "<80 MB",
        "blurb": "24 physical layers folded 64x with O(1) loop jumping. Compact ternary brain, huge virtual depth.",
        "vocab": 1024, "steps": 300, "ctx": 64, "loops": 1, "batch": 1,
        "lr": 0.02, "curriculum": True, "stage_steps": 80,
    },
}

_TOKENIZER_CACHE: dict[tuple[str, int], object] = {}
_TOKENIZER_LOCK = threading.Lock()


def log(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def configure(home: Path) -> None:
    global HOME, MODELS, SCOPE_CACHE, REGISTRY, HARDWARE_CFG
    HOME = Path(home).expanduser().resolve()
    MODELS = HOME / "models"
    SCOPE_CACHE = HOME / "scope_cache"
    REGISTRY = HOME / "registry.json"
    HARDWARE_CFG = HOME / "hardware.cfg"
    _STATE["registry"] = None
    _GPU_CACHE["at"] = 0.0
    _GPU_CACHE["info"] = None
    MODELS.mkdir(parents=True, exist_ok=True)
    SCOPE_CACHE.mkdir(parents=True, exist_ok=True)
    ds.configure(HOME)


def write_flag(path: Path) -> None:
    """Create a control flag atomically; readers only need its existence."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.{time.time_ns()}.tmp")
        tmp.write_text(str(time.time()), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        try:
            path.write_text(str(time.time()), encoding="utf-8")
        except Exception:
            pass


def atomic_json(path: Path, obj: dict) -> None:
    # Unique temp names prevent the telemetry reader and stop handler from
    # racing on the same .tmp path during a fast start/stop cycle.
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}."
        f"{int(time.time() * 1_000_000)}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def read_json(path: Path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _registry() -> dict:
    if _STATE.get("registry") is None:
        raw = read_json(REGISTRY, {})
        _STATE["registry"] = raw if isinstance(raw, dict) else {}
    return _STATE["registry"]


def _save_registry() -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(REGISTRY, _registry())


def register_model(model_id: str, directory: Path | str) -> None:
    _registry()[model_id] = str(Path(directory).expanduser().resolve())
    _save_registry()


def unregister_model(model_id: str) -> None:
    reg = _registry()
    if reg.pop(model_id, None) is not None:
        _save_registry()


def model_dir(model_id: str | None = None, meta: dict | None = None) -> Path:
    if meta:
        d = meta.get("dir") or _registry().get(meta.get("id"))
        if d:
            return Path(d).expanduser().resolve()
        model_id = meta.get("id") or model_id
    if model_id:
        d = _registry().get(model_id)
        if d:
            return Path(d).expanduser().resolve()
        return (MODELS / model_id).resolve()
    return MODELS.resolve()


def model_dirs() -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for raw in list(_registry().values()):
        p = Path(raw).expanduser().resolve()
        if p.is_dir() and str(p) not in seen:
            seen.add(str(p))
            out.append(p)
    if MODELS.exists():
        for p in MODELS.iterdir():
            rp = p.resolve()
            if p.is_dir() and str(rp) not in seen:
                seen.add(str(rp))
                out.append(rp)
    return out


def resolve_save_dir(raw) -> Path:
    p = Path(str(raw or MODELS)).expanduser()
    try:
        p = p.resolve()
    except Exception:
        p = Path(str(raw)).expanduser().absolute()
    if p.exists() and not p.is_dir():
        raise ValueError("save folder is a file")
    p.mkdir(parents=True, exist_ok=True)
    if not os.access(p, os.W_OK):
        raise ValueError("save folder is not writable")
    return p


def model_files_size(directory: Path) -> tuple[int, list[dict]]:
    files: list[dict] = []
    total = 0
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        total += size
        files.append({"path": str(path.relative_to(directory)),
                      "bytes": int(size)})
    return int(total), files


def resolve_move_destination(raw, model_id: str) -> Path:
    if raw is None or not str(raw).strip():
        raise ValueError("destination folder required")
    dest = Path(str(raw)).expanduser()
    if not dest.is_absolute():
        dest = Path.cwd() / dest
    dest = dest.resolve()
    if dest.exists() and not dest.is_dir():
        raise ValueError("destination is a file, not a folder")
    if dest.exists():
        try:
            nonempty = any(dest.iterdir())
        except OSError:
            nonempty = True
        target = dest / model_id if nonempty else dest
    else:
        target = dest
    return target.resolve()


def _free_space_for(target: Path) -> int:
    probe = target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(probe).free)
    except Exception:
        return 0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def folder_info(raw=None, pick: bool = False) -> dict:
    if pick:
        picked = native_folder_picker()
        if picked:
            raw = picked
    p = resolve_save_dir(raw or MODELS)
    free = total = 0
    try:
        usage = shutil.disk_usage(str(p))
        free, total = usage.free, usage.total
    except Exception:
        pass
    dirs = []
    try:
        for child in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if child.is_dir() and not child.name.startswith("."):
                dirs.append(str(child))
            if len(dirs) >= 80:
                break
    except Exception:
        pass
    quick = []
    for q in (str(Path.home()), str(MODELS), str(Path.cwd()), "/tmp", "/mnt", "/media"):
        qp = Path(q).expanduser()
        if qp.is_dir() and str(qp) not in quick:
            quick.append(str(qp))
    return {"path": str(p), "parent": str(p.parent), "dirs": dirs,
            "quick": quick[:8], "free_bytes": int(free), "total_bytes": int(total),
            "default": str(MODELS), "picker": bool(pick)}


def native_folder_picker() -> str | None:
    """Best-effort OS folder dialog; headless/Termux callers use the text field."""
    try:
        if sys.platform == "darwin" and shutil.which("osascript"):
            out = subprocess.run(
                ["osascript", "-e", 'POSIX path of (choose folder with prompt "Choose ArkForge model folder")'],
                capture_output=True, text=True, timeout=120,
            )
            val = (out.stdout or "").strip()
            return val or None
        if shutil.which("zenity") and os.environ.get("DISPLAY"):
            out = subprocess.run(
                ["zenity", "--file-selection", "--directory", "--title=Choose ArkForge model folder"],
                capture_output=True, text=True, timeout=120,
            )
            val = (out.stdout or "").strip()
            return val or None
        if shutil.which("kdialog") and os.environ.get("DISPLAY"):
            out = subprocess.run(
                ["kdialog", "--getexistingdirectory", str(MODELS)],
                capture_output=True, text=True, timeout=120,
            )
            val = (out.stdout or "").strip()
            return val or None
    except Exception:
        return None
    return None


def _kv_read(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    except Exception:
        pass
    return out


def _kv_write(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for k, v in values.items():
            f.write(f"{k}={v}\n")
    os.replace(tmp, path)


def hardware_state() -> dict:
    raw = _kv_read(HARDWARE_CFG)
    def num(key, default, lo, hi):
        try:
            return max(lo, min(hi, int(float(raw.get(key, default)))))
        except Exception:
            return default
    def flag(key, default=False):
        val = raw.get(key)
        if val is None:
            return default
        return str(val).strip().lower() in ("1", "true", "yes", "on")
    return {
        "safe_mode": flag("safe_mode", True),
        "ram_percent": num("ram_percent", 50, 5, 100),
        "vram_percent": num("vram_percent", 60, 10, 90),
        "gpu_enabled": flag("gpu_enabled", False),
        "wave_enabled": flag("wave_enabled", True),
        "wave_hz": num("wave_hz", 4, 1, 20),
    }


def _memory_info() -> tuple[int, int]:
    """Return (total_mb, available_mb), cross-platform and Android-safe."""
    try:
        if sys.platform.startswith("linux") or "com.termux" in os.environ.get("PREFIX", ""):
            total = avail = 0
            with open("/proc/meminfo", "r", encoding="ascii", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total = int(line.split()[1]) // 1024
                    elif line.startswith("MemAvailable:"):
                        avail = int(line.split()[1]) // 1024
            if total:
                return total, avail or max(0, total // 4)
        if sys.platform == "darwin":
            total = 0
            try:
                total = int(subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"], text=True, timeout=2
                ).strip()) // (1024 * 1024)
            except Exception:
                pass
            free_pages = inactive = speculative = 0
            try:
                out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
                page = 4096
                for line in out.splitlines():
                    if "page size of" in line:
                        page = int(re.search(r"(\d+)", line).group(1))
                    elif line.startswith("Pages free:"):
                        free_pages = int(re.search(r"(\d+)", line).group(1))
                    elif line.startswith("Pages inactive:"):
                        inactive = int(re.search(r"(\d+)", line).group(1))
                    elif line.startswith("Pages speculative:"):
                        speculative = int(re.search(r"(\d+)", line).group(1))
                avail = (free_pages + inactive + speculative) * page // (1024 * 1024)
            except Exception:
                avail = 0
            if total:
                return total, avail or max(0, total // 4)
        if sys.platform.startswith("win"):
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return (int(status.ullTotalPhys // (1024 * 1024)),
                        int(status.ullAvailPhys // (1024 * 1024)))
    except Exception:
        pass
    return 0, 0


def _gpu_candidates() -> list[dict]:
    found: list[dict] = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            parts = [p.strip() for p in line.rsplit(",", 2)]
            if len(parts) != 3:
                continue
            try:
                total, free = int(float(parts[1])), int(float(parts[2]))
            except ValueError:
                total = free = 0
            found.append({"name": parts[0], "backend": "cuda",
                          "vram_total_mb": total, "vram_free_mb": free,
                          "reason": "NVIDIA runtime detected"})
            break
    except Exception:
        pass
    if found:
        return found
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
        )
        name = ""
        total = free = 0
        for line in out.splitlines():
            low = line.lower()
            if "card series" in low or "card model" in low:
                name = line.split(":", 1)[-1].strip() or "AMD GPU"
            elif "total memory" in low:
                m = re.search(r"(\d+)", line)
                if m:
                    total = int(m.group(1)) // (1024 * 1024)
            elif "used memory" in low:
                m = re.search(r"(\d+)", line)
                if m:
                    used = int(m.group(1)) // (1024 * 1024)
                    free = max(0, total - used)
        if name or total:
            found.append({"name": name or "AMD GPU", "backend": "rocm",
                          "vram_total_mb": total, "vram_free_mb": free or total,
                          "reason": "ROCm runtime detected"})
            return found
    except Exception:
        pass
    try:
        out = subprocess.check_output(["clinfo"], text=True, timeout=3,
                                      stderr=subprocess.DEVNULL)
        name = ""
        total = 0
        for line in out.splitlines():
            if "Device Name" in line and not name:
                name = line.split("Device Name", 1)[-1].strip(" :")
            elif "Global memory size" in line:
                m = re.search(r"(\d+)", line)
                if m:
                    total = int(m.group(1)) // (1024 * 1024)
        if name:
            found.append({"name": name, "backend": "opencl",
                          "vram_total_mb": total, "vram_free_mb": total,
                          "reason": "OpenCL runtime detected"})
            return found
    except Exception:
        pass
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(
                ["system_profiler", "SPDisplaysDataType"], text=True, timeout=4
            )
            name = ""
            total = 0
            for line in out.splitlines():
                if "Chipset Model" in line:
                    name = line.split(":", 1)[-1].strip()
                elif "VRAM (Total)" in line:
                    m = re.search(r"(\d+)", line)
                    if m:
                        total = int(m.group(1))
                elif "VRAM (Dynamic" in line:
                    m = re.search(r"(\d+)", line)
                    if m and not total:
                        total = int(m.group(1))
            if name:
                found.append({"name": name, "backend": "metal",
                              "vram_total_mb": total, "vram_free_mb": total,
                              "reason": "Metal display device detected"})
                return found
        if sys.platform.startswith("win"):
            out = subprocess.check_output(
                ["wmic", "path", "win32_VideoController", "get",
                 "name,AdapterRAM", "/format:csv"],
                text=True, timeout=4, stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines()[1:]:
                cols = line.split(",")
                if len(cols) >= 3 and cols[1].strip():
                    total = int(float(cols[2] or 0)) // (1024 * 1024)
                    found.append({"name": cols[1].strip(), "backend": "dx",
                                  "vram_total_mb": total, "vram_free_mb": total,
                                  "reason": "Windows display adapter detected"})
                    return found
    except Exception:
        pass
    return found


def detect_gpu() -> dict:
    now = time.time()
    cached = _GPU_CACHE.get("info")
    if cached is not None and now - float(_GPU_CACHE.get("at") or 0) < 8.0:
        return dict(cached)
    found = _gpu_candidates()
    if found:
        info = {"gpu_detected": True, **found[0]}
    else:
        info = {"gpu_detected": False, "name": "", "backend": "cpu",
                "vram_total_mb": 0, "vram_free_mb": 0,
                "reason": "No compatible GPU detected"}
    _GPU_CACHE["at"] = now
    _GPU_CACHE["info"] = dict(info)
    return info


def hardware_info() -> dict:
    state = hardware_state()
    total_mb, avail_mb = _memory_info()
    safe_max = min(max(150, int(avail_mb) - 1200), 768) if avail_mb else 150
    gpu = detect_gpu()
    gpu_enabled = bool(state["gpu_enabled"] and gpu.get("gpu_detected"))
    ram_base = int(total_mb) if total_mb else int(safe_max)
    target_ram = 150 if state["safe_mode"] else max(
        150, int(round(ram_base * state["ram_percent"] / 100.0)))
    target_ram = min(target_ram, int(safe_max))
    target_cache = max(0, target_ram - 80)
    vram_budget = 0
    if gpu_enabled:
        vram_free = int(gpu.get("vram_free_mb") or gpu.get("vram_total_mb") or 0)
        vram_budget = int(round(vram_free * state["vram_percent"] / 100.0))
    return {
        "total_ram_mb": int(total_mb),
        "cpu_threads": CPU_MAX,
        "available_free_ram_mb": int(avail_mb),
        "safe_max_ram_mb": int(safe_max),
        "safe_mode": bool(state["safe_mode"]),
        "ram_percent": int(state["ram_percent"]),
        "target_ram_mb": int(target_ram),
        "target_cache_mb": int(target_cache),
        "gpu_detected": bool(gpu.get("gpu_detected")),
        "gpu_name": gpu.get("name") or "",
        "gpu_backend": gpu.get("backend") or "cpu",
        "vram_total_mb": int(gpu.get("vram_total_mb") or 0),
        "vram_free_mb": int(gpu.get("vram_free_mb") or 0),
        "gpu_enabled": bool(gpu_enabled),
        "vram_percent": int(state["vram_percent"]),
        "vram_budget_mb": int(vram_budget),
        "reason": gpu.get("reason") or "No compatible GPU detected",
        "cache_policy": "pinned_unpacked_hot_tiles",
        "cache_mb": int(target_cache),
        "ram_budget_mb": int(target_ram),
        "vram_mb": int(vram_budget),
        "system_ram_mb": int(total_mb),
        "free_ram_mb": int(avail_mb),
        "gpu_available": bool(gpu.get("gpu_detected")),
        "wave_enabled": bool(state["wave_enabled"]),
        "wave_hz": int(state["wave_hz"]),
        "wave_interval_ms": int(round(1000.0 / max(1, state["wave_hz"]))),
    }


def update_hardware(payload: dict) -> dict:
    state = hardware_state()
    gpu = detect_gpu()
    if "safe_mode" in payload:
        state["safe_mode"] = bool(payload.get("safe_mode"))
    if payload.get("ram_percent") is not None:
        try:
            state["ram_percent"] = max(5, min(100, int(payload.get("ram_percent"))))
        except Exception:
            pass
    if payload.get("vram_percent") is not None:
        try:
            state["vram_percent"] = max(10, min(90, int(payload.get("vram_percent"))))
        except Exception:
            pass
    if payload.get("gpu_enabled") is not None:
        state["gpu_enabled"] = bool(payload.get("gpu_enabled")) and bool(gpu.get("gpu_detected"))
    if payload.get("wave_enabled") is not None:
        state["wave_enabled"] = bool(payload.get("wave_enabled"))
    if payload.get("wave_hz") is not None:
        try:
            state["wave_hz"] = max(1, min(20, int(payload.get("wave_hz"))))
        except Exception:
            pass
    if not gpu.get("gpu_detected"):
        state["gpu_enabled"] = False
    base = {
        "safe_mode": 1 if state["safe_mode"] else 0,
        "ram_percent": state["ram_percent"],
        "vram_percent": state["vram_percent"],
        "gpu_enabled": 1 if state["gpu_enabled"] else 0,
        "wave_enabled": 1 if state["wave_enabled"] else 0,
        "wave_hz": state["wave_hz"],
    }
    _kv_write(HARDWARE_CFG, base)
    info = hardware_info()
    _kv_write(HARDWARE_CFG, {
        **base,
        "target_ram_mb": info["target_ram_mb"],
        "cache_mb": info["target_cache_mb"],
        "vram_budget_mb": info["vram_budget_mb"],
    })
    return info


def ensure_hardware_cfg() -> dict:
    if not HARDWARE_CFG.exists():
        return update_hardware({})
    return hardware_info()


def readiness_for(steps) -> dict:
    n = max(0, int(steps or 0))
    if n < 25:
        return {"level": "baby", "steps": n,
                "label": "Untrained / Baby Stage",
                "hint": "Expect random characters until ~25+ steps. Run 25 quick warmup steps first for a better first chat.",
                "next_threshold": 25, "progress": n / 25.0,
                "ready": False, "steps_to_next": 25 - n}
    if n < 250:
        return {"level": "early", "steps": n,
                "label": "Early Babble",
                "hint": "Learning spelling and word rhythm. Keep training for clearer structure.",
                "next_threshold": 250, "progress": (n - 25) / 225.0,
                "ready": False, "steps_to_next": 250 - n}
    if n < 2000:
        return {"level": "forming", "steps": n,
                "label": "Forming Patterns",
                "hint": "Learning scope syntax and formatting. Test prompts close to the training data.",
                "next_threshold": 2000, "progress": (n - 250) / 1750.0,
                "ready": False, "steps_to_next": 2000 - n}
    return {"level": "coherent", "steps": n,
            "label": "Coherent Specialist",
            "hint": "Ready for real prompts in its trained scopes.",
            "next_threshold": None, "progress": 1.0,
            "ready": True, "steps_to_next": 0}


def _git(args: list[str], timeout: float = 5.0) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True, text=True, timeout=timeout, env=env,
    )


def _git_text(args: list[str], timeout: float = 5.0) -> str:
    try:
        p = _git(args, timeout=timeout)
        if p.returncode == 0:
            return p.stdout.strip()
    except Exception:
        pass
    return ""


def git_version_info(fetch: bool = True, force: bool = False) -> dict:
    now = time.time()
    cached = _VERSION_CACHE.get("info")
    if (not force and cached is not None and
            now - float(_VERSION_CACHE.get("at") or 0) < 5.0):
        return dict(cached)
    inside = _git_text(["rev-parse", "--is-inside-work-tree"])
    if inside != "true":
        info = {
            "version": VERSION, "version_tag": f"v{VERSION}",
            "commit": "unknown", "short_commit": "unknown",
            "current_commit": "unknown", "latest_commit": "",
            "badge": f"v{VERSION} • unknown",
            "branch": GIT_BRANCH, "repo": str(ROOT), "is_git": False,
            "remote": "", "remote_commit": "", "short_remote_commit": "",
            "update_available": False, "up_to_date": False,
            "ahead": 0, "behind": 0, "dirty": False,
            "remote_checked": False, "can_update": False,
            "error": "not a git checkout", "checked_at": now,
        }
        _VERSION_CACHE.update({"at": now, "info": dict(info)})
        return info

    commit = _git_text(["rev-parse", "HEAD"])
    short = _git_text(["rev-parse", "--short=7", "HEAD"]) or "unknown"
    branch = _git_text(["rev-parse", "--abbrev-ref", "HEAD"]) or GIT_BRANCH
    remote = _git_text(["remote", "get-url", GIT_REMOTE])
    dirty = bool(_git_text(["status", "--porcelain", "--untracked-files=no"]))
    error = ""
    remote_checked = False
    if fetch:
        try:
            fp = _git(["fetch", "--quiet", GIT_REMOTE, f"+refs/heads/{GIT_BRANCH}:refs/remotes/{GIT_REMOTE}/{GIT_BRANCH}"], timeout=4.0)
            remote_checked = fp.returncode == 0
            if not remote_checked:
                error = (fp.stderr or fp.stdout or "git fetch failed").strip()[-300:]
        except subprocess.TimeoutExpired:
            error = "git fetch timed out (offline?)"
        except Exception as exc:
            error = str(exc)[:300]
    remote_ref = f"refs/remotes/{GIT_REMOTE}/{GIT_BRANCH}"
    remote_commit = _git_text(["rev-parse", remote_ref])
    short_remote = _git_text(["rev-parse", "--short=7", remote_ref]) or ""
    behind = ahead = 0
    if remote_commit:
        try:
            behind = int(_git_text(["rev-list", "--count", f"HEAD..{GIT_REMOTE}/{GIT_BRANCH}"]) or 0)
            ahead = int(_git_text(["rev-list", "--count", f"{GIT_REMOTE}/{GIT_BRANCH}..HEAD"]) or 0)
        except Exception:
            pass
    update_available = behind > 0
    info = {
        "version": VERSION,
        "version_tag": f"v{VERSION}",
        "commit": commit or "unknown",
        "short_commit": short,
        "current_commit": commit or "unknown",
        "latest_commit": remote_commit,
        "badge": f"v{VERSION} • {short}",
        "branch": branch,
        "repo": str(ROOT),
        "is_git": True,
        "remote": remote,
        "remote_commit": remote_commit,
        "short_remote_commit": short_remote,
        "update_available": update_available,
        "up_to_date": bool(remote_commit and not update_available and not ahead),
        "ahead": ahead,
        "behind": behind,
        "dirty": dirty,
        "remote_checked": remote_checked,
        "can_update": bool(update_available and not dirty),
        "error": error,
        "checked_at": time.time(),
    }
    _VERSION_CACHE.update({"at": now, "info": dict(info)})
    return info


def schedule_restart(delay: float = 1.0) -> None:
    def restart() -> None:
        time.sleep(delay)
        try:
            os.execv(sys.executable, [sys.executable, str(SERVER_ENTRY), *SERVER_ARGS])
        except Exception:
            log(traceback.format_exc())

    threading.Thread(target=restart, daemon=True).start()


def update_from_git(payload: dict | None = None) -> dict:
    payload = payload or {}
    with _UPDATE_LOCK:
        before = git_version_info(fetch=True, force=True)
        if not before.get("is_git"):
            raise ValueError("ArkForge is not running from a git checkout")
        if not before.get("update_available"):
            return {"ok": True, "updated": False, "restarting": False,
                    "rebuilt": False, "version": before,
                    "commit": before["commit"], "short_commit": before["short_commit"],
                    "badge": before["badge"],
                    "message": "ArkForge is already up to date"}
        pull = _git(["pull", "--ff-only", "--quiet", GIT_REMOTE, GIT_BRANCH], timeout=90.0)
        if pull.returncode != 0:
            detail = (pull.stderr or pull.stdout or "git pull failed").strip()[-500:]
            raise RuntimeError(f"update failed: {detail}")
        rebuild = subprocess.run(
            ["make", "-C", str(ROOT)], capture_output=True, text=True, timeout=900,
        )
        rebuilt = rebuild.returncode == 0
        if not rebuilt:
            detail = (rebuild.stderr or rebuild.stdout or "make failed").strip()[-500:]
            raise RuntimeError(f"core rebuild failed: {detail}")
        after = git_version_info(fetch=False, force=True)
        restart = bool(payload.get("restart", True))
        if restart:
            schedule_restart(1.0)
        return {
            "ok": True, "updated": True, "restarting": restart,
            "rebuilt": rebuilt, "version": after,
            "commit": after["commit"], "short_commit": after["short_commit"],
            "badge": after["badge"],
            "message": "Updated to latest ArkForge; rebuilding complete.",
        }


def starter_text() -> str:
    try:
        return STARTER.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return "ArkForge is a small engine for training and running folded language models on modest hardware.\n"


def core_info(model_path: Path) -> dict:
    try:
        out = subprocess.run(
            [str(CORE), "info", "--model", str(model_path)],
            capture_output=True, text=True, timeout=30,
        )
        for line in reversed(out.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    ev = json.loads(line)
                    if ev.get("event") == "info":
                        return ev
                except json.JSONDecodeError:
                    pass
    except Exception:
        pass
    return {}


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (name or "model").strip().lower()).strip("-")
    return (s or "model")[:32]


def new_model_id(name: str) -> str:
    base = slugify(name)
    for i in range(1000):
        mid = f"{base}-{int(time.time() * 1000) % 0xFFFFFF:06x}"
        if not model_dir(mid).exists() and mid not in _registry():
            return mid
        time.sleep(0.001)
    return f"{base}-{int(time.time() * 1000)}"


def parse_event_lines(raw: str) -> list[dict]:
    out = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def load_tokenizer_for(meta: dict):
    path = model_dir(meta=meta) / meta.get("tokenizer_file", "tokenizer.json")
    try:
        return tokmod.load_tokenizer(str(path))
    except Exception:
        return tokmod.ByteTokenizer()


class EventBus:
    def __init__(self) -> None:
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=600)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def publish(self, ev: dict) -> None:
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(ev)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(ev)
                except Exception:
                    pass


BUS = EventBus()


class Run:
    def __init__(self, model_id: str, proc: subprocess.Popen, meta: dict, args: dict):
        self.id = model_id
        self.proc = proc
        self.meta = meta
        self.args = args
        self.dir = model_dir(model_id, meta)
        self.status = "training"
        self.last_event: dict | None = None
        self._stop_requested = False
        self._pause_requested = False
        self._last_meta_write = 0.0
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _on_step(self, ev: dict) -> None:
        meta = self.meta
        prev_tokens = int(meta.get("tokens_trained") or 0)
        step = int(ev.get("step") or 0)
        tokens = int(ev.get("tokens") or prev_tokens)
        delta = max(0, tokens - prev_tokens)
        meta["steps"] = step
        meta["tokens_trained"] = tokens
        meta["loss"] = ev.get("loss")
        meta["ppl"] = ev.get("ppl")
        if ev.get("loss") is not None and step > 0:
            hist = meta.setdefault("loss_history", [])
            hist.append([step, ev.get("loss")])
            if len(hist) > 200:
                del hist[:-200]
        meta["elapsed"] = ev.get("elapsed", meta.get("elapsed", 0))
        meta["cur_loops"] = ev.get("loops", meta.get("cur_loops", 1))
        meta["cur_ctx"] = ev.get("ctx", meta.get("cur_ctx", 256))
        meta["tok_s"] = ev.get("tok_s")
        meta["steps_s"] = ev.get("steps_s")
        meta["disk_mb_s"] = ev.get("disk_mb_s")
        meta["retention"] = ev.get("retention")
        meta["active_tile"] = ev.get("tile", meta.get("active_tile"))
        meta["local_loss"] = ev.get("local_loss")
        meta["hot_pct"] = ev.get("hot_pct")
        meta["active_hops"] = ev.get("hops", meta.get("active_hops"))
        meta["threads"] = ev.get("threads", meta.get("threads"))
        for key in ("wave_jolts", "wave_tiles", "ef_flips", "wave_hz",
                    "wave_forward_pulses", "wave_backward_pulses",
                    "wave_bins", "wave_importance", "wave_bin_spread", "ff_subchunks",
                    "ff_skipped", "ff_tokens"):
            if ev.get(key) is not None:
                meta[key] = ev.get(key)
        meta["wave_enabled"] = bool(ev.get("wave_enabled", meta.get("wave_enabled", True)))
        scout_now = ds.scout_status()
        if scout_now.get("active"):
            meta["scout"] = scout_now
        try:
            if (ds.curiosity_eligible(meta) and
                    not meta.get("curiosity_ticked")):
                meta["curiosity_ticked"] = True
                meta["curiosity"] = ds.curiosity_tick(
                    meta, online=bool(meta.get("online")), cache_dir=SCOPE_CACHE)
            elif ds.curiosity_status().get("active"):
                meta["curiosity"] = ds.curiosity_status()
        except Exception:
            pass
        ram = float(ev.get("ram_mb") or 0)
        meta["last_ram_mb"] = ram
        meta["peak_ram_mb"] = max(float(meta.get("peak_ram_mb") or 0), ram)
        scopes = meta.get("scopes") or []
        scope_steps = meta.setdefault("scope_steps", {})
        scope_tokens = meta.setdefault("scope_tokens", {})
        for sid in scopes:
            scope_steps[sid] = int(scope_steps.get(sid) or 0) + 1
            scope_tokens[sid] = int(scope_tokens.get(sid) or 0) + delta
        _update_progress(meta, ev, step)
        meta["status"] = ("stopping" if self._stop_requested
                          else "paused" if self._pause_requested
                          else "training")
        now = time.time()
        if now - self._last_meta_write > 1.2:
            self._last_meta_write = now
            atomic_json(self.dir / "meta.json", meta)

    def _reader(self) -> None:
        meta = self.meta
        try:
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    ev = {"event": "log", "line": line}
                ev["id"] = self.id
                try:
                    load = os.getloadavg()[0]
                    cores = os.cpu_count() or 1
                    ev["cpu_pct"] = max(0.0, min(100.0, 100.0 * load / cores))
                except Exception:
                    ev["cpu_pct"] = 0.0
                self.last_event = ev
                if ev.get("event") == "step":
                    scout_now = ds.scout_status()
                    if scout_now.get("active"):
                        ev["scout"] = scout_now
                    ev["curiosity"] = ds.curiosity_status()

                if ev.get("event") == "step":
                    self._on_step(ev)
                elif ev.get("event") == "stage":
                    meta["cur_loops"] = ev.get("loops", meta.get("cur_loops", 1))
                    meta["cur_ctx"] = ev.get("ctx", meta.get("cur_ctx", 256))
                elif ev.get("event") == "resumed":
                    meta["status"] = "training"
                    self.status = "training"
                    atomic_json(self.dir / "meta.json", meta)
                elif ev.get("event") == "paused":
                    meta["status"] = "paused"
                    meta["steps"] = ev.get("steps", meta.get("steps", 0))
                    meta["tokens_trained"] = ev.get("tokens", meta.get("tokens_trained", 0))
                    meta["loss"] = ev.get("loss", meta.get("loss"))
                    meta["elapsed"] = ev.get("elapsed", meta.get("elapsed", 0))
                    meta["cur_loops"] = ev.get("loops", meta.get("cur_loops", 1))
                    meta["cur_ctx"] = ev.get("ctx", meta.get("cur_ctx", 256))
                    self.status = "paused"
                    atomic_json(self.dir / "meta.json", meta)
                elif ev.get("event") in ("done", "stopped"):
                    meta["status"] = "completed" if ev["event"] == "done" else "stopped"
                    meta["steps"] = ev.get("steps", meta.get("steps", 0))
                    meta["tokens_trained"] = ev.get("tokens", meta.get("tokens_trained", 0))
                    meta["loss"] = ev.get("loss", meta.get("loss"))
                    meta["elapsed"] = ev.get("elapsed", meta.get("elapsed", 0))
                    meta["cur_loops"] = ev.get("loops", meta.get("cur_loops", 1))
                    meta["cur_ctx"] = ev.get("ctx", meta.get("cur_ctx", 256))
                    if ev.get("target_hit"):
                        meta["target_hit"] = True
                elif ev.get("event") == "error":
                    meta["status"] = "failed"
                    meta["error"] = ev.get("message", "training error")
                BUS.publish(ev)
        except Exception:
            log(traceback.format_exc())
        finally:
            try:
                if self.proc.stdout:
                    self.proc.stdout.close()
            except Exception:
                pass

        rc = self.proc.wait()
        if meta.get("status") not in ("completed", "stopped", "failed", "paused"):
            if self._pause_requested:
                meta["status"] = "paused"
            elif self._stop_requested:
                meta["status"] = "stopped"
            else:
                meta["status"] = "failed" if rc not in (0, None) else "completed"
                if meta["status"] == "failed" and not meta.get("error"):
                    meta["error"] = f"engine exited with code {rc}"
        meta["finished_at"] = time.time()
        atomic_json(self.dir / "meta.json", meta)
        self.status = meta["status"]
        BUS.publish({
            "event": "run_finished", "id": self.id, "status": meta["status"],
            "loss": meta.get("loss"), "steps": meta.get("steps"),
            "tokens": meta.get("tokens_trained"), "elapsed": meta.get("elapsed"),
            "progress": meta.get("progress"), "eta_sec": meta.get("eta_sec"),
        })

    def signal(self, sig: int) -> None:
        try:
            if os.name == "posix":
                os.kill(self.proc.pid, sig)
            else:
                self.proc.send_signal(sig)
        except Exception:
            pass

    def stop(self) -> None:
        self._stop_requested = True
        self._write_flag("stop.flag")
        if os.name == "posix":
            self.signal(signal.SIGCONT)
            self.signal(signal.SIGTERM)
        else:
            self.proc.terminate()

    def _write_flag(self, name: str) -> None:
        write_flag(self.dir / name)


def _update_progress(meta: dict, ev: dict, step: int) -> None:
    mode = meta.get("training_mode") or "continuous"
    target_steps = meta.get("target_steps")
    target_loss = meta.get("target_loss")
    loss = float(ev.get("loss") or 0.0)
    steps_s = float(ev.get("steps_s") or 0.0)
    progress = 0.0
    eta = None
    if target_steps:
        target_steps = int(target_steps)
        progress = step / max(1, target_steps)
        if steps_s > 0:
            eta = max(0.0, (target_steps - step) / steps_s)
    elif mode == "target_loss":
        start_loss = meta.get("start_loss")
        if start_loss is None:
            start_loss = loss
            meta["start_loss"] = loss
        goal = float(target_loss or 1.8)
        if start_loss > goal + 1e-6:
            progress = (start_loss - loss) / (start_loss - goal)
        elif loss <= goal:
            progress = 1.0
        hist = meta.setdefault("loss_history", [])
        hist.append([step, loss])
        if len(hist) > 40:
            del hist[:-40]
        if len(hist) >= 6 and steps_s > 0 and loss > goal:
            s0, l0 = hist[-6]
            s1, l1 = hist[-1]
            slope = (l0 - l1) / max(1, s1 - s0)
            if slope > 1e-6:
                eta = max(0.0, (loss - goal) / slope) / max(0.01, steps_s)
    else:
        # Continuous runs have no finish line. Show a smooth saturating
        # progress signal instead of freezing at 0% for thousands of steps.
        progress = 1.0 - math.exp(-step / 2500.0)
    progress = max(0.0, min(1.0, progress))
    meta["progress"] = round(progress, 4)
    meta["eta_sec"] = round(eta, 1) if eta is not None and eta < 1e9 else None
    meta["current_step"] = step
    meta["progress_mode"] = mode


class Manager:
    MILESTONES = {"warmup": 500, "skill": 5000, "deep": 25000}

    def __init__(self) -> None:
        self.runs: dict[str, Run] = {}
        self.lock = threading.Lock()
        self.create_lock = threading.Lock()
        self.chat_lock = threading.Lock()
        self.move_lock = threading.Lock()
        self._mark_orphans()

    def _mark_orphans(self) -> None:
        for d in model_dirs():
            if not d.is_dir():
                continue
            for flag in ("pause.flag", "stop.flag"):
                try:
                    (d / flag).unlink()
                except FileNotFoundError:
                    pass
            meta = read_json(d / "meta.json")
            if meta and meta.get("status") in ("training", "paused", "pausing", "stopping"):
                meta["status"] = "stopped"
                meta["note"] = "server restarted"
                atomic_json(d / "meta.json", meta)

    def list_models(self) -> list[dict]:
        out = []
        seen = set()
        for d in model_dirs():
            meta = read_json(d / "meta.json")
            if not meta:
                continue
            mid = meta.get("id")
            if not mid or mid in seen:
                continue
            seen.add(mid)
            meta["dir"] = str(d)
            try:
                total_bytes, _ = model_files_size(d)
                meta["total_bytes"] = int(total_bytes)
                meta["total_size_label"] = sizing.fmt_bytes(total_bytes)
            except Exception:
                meta["total_bytes"] = int(meta.get("disk_bytes") or 0)
                meta["total_size_label"] = sizing.fmt_bytes(meta.get("total_bytes") or 0)
            meta["readiness"] = readiness_for(meta.get("steps"))
            with self.lock:
                run = self.runs.get(mid)
            if run and run.proc.poll() is None:
                meta["status"] = run.status
                if run.last_event:
                    meta["last_event"] = run.last_event
            mf = d / meta.get("model_file", "model.arkmodel")
            if mf.exists():
                meta["disk_bytes"] = mf.stat().st_size
            out.append(meta)
        out.sort(key=lambda m: m.get("created_at", 0), reverse=True)
        return out

    def get_model(self, model_id: str) -> dict | None:
        if not model_id:
            return None
        d = model_dir(model_id)
        meta = read_json(d / "meta.json")
        if not meta:
            return None
        meta["dir"] = str(d)
        try:
            total_bytes, _ = model_files_size(d)
            meta["total_bytes"] = int(total_bytes)
            meta["total_size_label"] = sizing.fmt_bytes(total_bytes)
        except Exception:
            meta["total_bytes"] = int(meta.get("disk_bytes") or 0)
            meta["total_size_label"] = sizing.fmt_bytes(meta.get("total_bytes") or 0)
        meta["readiness"] = readiness_for(meta.get("steps"))
        with self.lock:
            run = self.runs.get(model_id)
        if run and run.proc.poll() is None:
            meta["status"] = run.status
            if run.last_event:
                meta["last_event"] = run.last_event
        return meta

    def _get_tokenizer(self, text: str, vocab: int):
        key = (str(hash(text)), int(vocab))
        with _TOKENIZER_LOCK:
            tok = _TOKENIZER_CACHE.get(key)
            if tok is None:
                tok = tokmod.train_tokenizer(text, vocab)
                if len(_TOKENIZER_CACHE) > 8:
                    _TOKENIZER_CACHE.clear()
                _TOKENIZER_CACHE[key] = tok
            return tok

    def _write_dataset(self, mdir: Path, meta: dict, text: str) -> int:
        tok = load_tokenizer_for(meta)
        text = ds.clip_text(text)
        (mdir / "data.txt").write_text(text, encoding="utf-8")
        ntok = tokmod.write_tokens(tok, text, str(mdir / "tokens.bin"),
                                   max_bytes=ds.MAX_BUFFER_BYTES)
        if ntok < 8:
            raise ValueError("dataset is too small (need at least 8 tokens)")
        return ntok

    def create_model(self, payload: dict) -> dict:
        if any(k in payload for k in ("safe_mode", "ram_percent", "gpu_enabled", "vram_percent")):
            try:
                update_hardware({
                    "safe_mode": payload.get("safe_mode"),
                    "ram_percent": payload.get("ram_percent"),
                    "gpu_enabled": payload.get("gpu_enabled"),
                    "vram_percent": payload.get("vram_percent"),
                })
            except Exception:
                pass
        preset_id = payload.get("preset") or "tiny"
        target_raw = payload.get("target_params")
        omni = bool(payload.get("omni"))
        scopes = ds.omni_scope_ids() if omni else ds.normalize_scopes(payload.get("scopes") or [])
        custom_text = payload.get("text") or payload.get("custom_text") or ""
        online = bool(payload.get("online") or payload.get("auto_fetch"))
        disk_budget = payload.get("disk_budget") or payload.get("budget_bytes")
        save_dir = resolve_save_dir(payload.get("save_dir") or payload.get("folder") or payload.get("path"))
        sized = (target_raw is not None or preset_id not in PRESETS
                 or preset_id in ("custom", "sized") or bool(scopes)
                 or disk_budget is not None)

        if len(custom_text) > 4_000_000:
            custom_text = custom_text[:4_000_000]

        with self.create_lock:
            if sized:
                if target_raw is None:
                    target_raw = 1_000_000 if preset_id == "tiny" else 500_000_000
                if not scopes and not custom_text.strip():
                    scopes = ["general_knowledge"]
                # Creation must never wait on the network.  Bundled/cached
                # text is enough for the first step; online harvesting starts
                # in a background scout after the model is registered.
                text, data_info = ds.build_corpus(scopes, custom_text, False, SCOPE_CACHE, omni=omni)
                if not text.strip():
                    text = starter_text()
                    data_info = {"scopes": scopes, "chars": len(text), "sources": {}, "online": online}
                target_hint = sizing.parse_params(target_raw)
                vocab_target = int(payload.get("vocab") or
                                   (256 if target_hint <= 2_000_000 else 2048))
                tok = self._get_tokenizer(text, vocab_target)
                # Solve once with the tokenizer's real vocabulary so creation
                # stays instant; a second full shape search is unnecessary.
                shape = sizing.estimate_shape(target_raw, vocab=tok.vocab_size,
                                              disk_budget=disk_budget)
                target = int(shape["target_params"])
                name = (payload.get("name") or f"{shape['target_label']} model").strip()[:60]
                quant = shape["quant"]
                train_defaults = {
                    "ctx": min(int(shape.get("start_ctx") or 64), int(shape["max_seq"])),
                    "loops": int(shape.get("start_loops") or 1),
                    "batch": 1,
                    "lr": 0.0005 if quant == "fp32" else 0.02,
                    "stage_steps": 100,
                    "curriculum": True,
                    "threads": max(1, min(CPU_MAX, int(payload.get("threads") or DEFAULT_THREADS))),
                    "hops": max(1, min(sizing.MAX_ACTIVE_HOPS,
                                       int(payload.get("hops") or shape.get("default_hops") or sizing.DEFAULT_HOPS))),
                }
            else:
                preset = PRESETS[preset_id]
                shape = None
                target = 0
                text = custom_text or starter_text()
                name = (payload.get("name") or preset["label"]).strip()[:60]
                vocab_target = int(payload.get("vocab") or preset["vocab"])
                tok = self._get_tokenizer(text, vocab_target)
                quant = "fp32" if preset_id == "tiny" else "ternary"
                scopes = scopes or ["general_knowledge"]
                data_info = {"scopes": scopes, "chars": len(text), "sources": {},
                             "online": online, "buffer": ds.RollingBuffer(SCOPE_CACHE / "rolling_buffer.txt").stats(),
                             "examples": len(scopes), "scout": ds.scout_status()}
                train_defaults = {
                    "ctx": preset["ctx"], "batch": preset["batch"], "lr": preset["lr"],
                    "stage_steps": preset["stage_steps"], "curriculum": preset["curriculum"],
                    "threads": max(1, min(CPU_MAX, int(payload.get("threads") or DEFAULT_THREADS))),
                    "hops": max(1, min(sizing.MAX_ACTIVE_HOPS,
                                       int(payload.get("hops") or sizing.DEFAULT_HOPS))),
                }

            model_id = new_model_id(name)
            mdir = save_dir / model_id
            mdir.mkdir(parents=True, exist_ok=False)
            try:
                need = int(shape.get("disk_bytes") or 0) if sized else 0
                if need and shutil.disk_usage(save_dir).free < need + 64 * 1024 * 1024:
                    raise ValueError("not enough free disk space in the selected save folder")
                text = ds.clip_text(text)
                (mdir / "data.txt").write_text(text, encoding="utf-8")
                tokmod.save_tokenizer(tok, str(mdir / "tokenizer.json"))
                ntok = tokmod.write_tokens(tok, text, str(mdir / "tokens.bin"),
                                           max_bytes=ds.MAX_BUFFER_BYTES)
                if ntok < 8:
                    raise ValueError("dataset is too small (need at least 8 tokens)")

                cmd = [
                    str(CORE), "create", "--out", str(mdir / "model.arkmodel"),
                    "--vocab", str(tok.vocab_size),
                    "--seed", str(int(time.time() * 1000) % 2147483647),
                ]
                if sized:
                    cmd += [
                        "--d-model", str(shape["d_model"]),
                        "--heads", str(shape["heads"]),
                        "--kv-heads", str(shape["kv_heads"]),
                        "--ff", str(shape["ff"]),
                        "--layers", str(shape["layers"]),
                        "--loops", str(shape["loops"]),
                        "--max-seq", str(shape["max_seq"]),
                    ]
                    if quant == "fp32":
                        cmd.append("--fp32-all")
                    else:
                        cmd += ["--quant", "ternary"]
                else:
                    cmd += ["--preset", PRESETS[preset_id]["core"]]
                    custom = payload.get("custom") or {}
                    for key, flag in (
                        ("d_model", "--d-model"), ("heads", "--heads"),
                        ("kv_heads", "--kv-heads"), ("ff", "--ff"),
                        ("layers", "--layers"), ("loops", "--loops"),
                        ("max_seq", "--max-seq"),
                    ):
                        if custom.get(key):
                            cmd += [flag, str(int(custom[key]))]
                    if preset_id == "tiny" or custom:
                        cmd += ["--fp32-all"]

                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
                events = parse_event_lines(proc.stdout + "\n" + proc.stderr)
                created = next((e for e in events if e.get("event") == "created"), None)
                if not created or proc.returncode != 0:
                    err = next((e for e in events if e.get("event") == "error"), None)
                    raise RuntimeError((err or {}).get("message") or proc.stderr[-400:] or "model creation failed")

                info = core_info(mdir / "model.arkmodel")
                phys = int(created.get("physical_params", info.get("physical_params", 0)))
                virt = int(created.get("virtual_params", info.get("virtual_params", 0)))
                cap = int(info.get("loops_capacity") or 64)
                one_layer = max(1, phys // max(1, int(info.get("layers") or 1)))
                min_disk = int(shape.get("min_disk_bytes") or 0) if sized else 0
                if sized:
                    min_disk = max(min_disk, sizing._disk_bytes(one_layer, quant))
                preset_label = shape["label"] if sized else PRESETS[preset_id]["label"]
                meta = {
                    "id": model_id,
                    "name": name,
                    "dir": str(mdir),
                    "omni": bool(omni),
                    "disk_budget_bytes": int(shape.get("disk_budget_bytes") or 0) if sized else None,
                    "optimal_disk_bytes": int(shape.get("optimal_disk_bytes") or 0) if sized else None,
                    "optimal_disk_label": shape.get("optimal_disk_label") if sized else None,
                    "min_disk_bytes": int(min_disk) if sized else None,
                    "min_disk_label": sizing.fmt_bytes(min_disk) if sized else None,
                    "fidelity_pct": shape.get("fidelity_pct") if sized else None,
                    "fidelity_label": shape.get("fidelity_label") if sized else None,
                    "capacity_pct": shape.get("capacity_pct") if sized else None,
                    "optimal_layers": int(shape.get("layers") or 0) if sized else None,
                    "optimal_loops": int(shape.get("loops") or 1) if sized else None,
                    "preset": "sized" if sized else preset_id,
                    "preset_label": preset_label,
                    "created_at": time.time(),
                    "status": "ready",
                    "model_file": "model.arkmodel",
                    "data_file": "data.txt",
                    "tokens_file": "tokens.bin",
                    "tokenizer_file": "tokenizer.json",
                    "tokenizer_kind": getattr(tok, "kind", "byte"),
                    "vocab": tok.vocab_size,
                    "dataset_tokens": ntok,
                    "data_chars": len(text),
                    "physical_params": phys,
                    "virtual_params": virt,
                    "physical_label": sizing.fmt_params(phys),
                    "virtual_label": sizing.fmt_params(virt),
                    "target_params": int(target or virt),
                    "target_label": sizing.fmt_params(target or virt),
                    "capacity_loops": cap,
                    "max_target_params": phys * cap,
                    "max_target_label": sizing.fmt_params(phys * cap),
                    "disk_bytes": (mdir / "model.arkmodel").stat().st_size,
                    "ram_estimate_mb": shape["ram_mb"] if sized else None,
                    "quant": info.get("quant", "ternary"),
                    "layers": info.get("layers"),
                    "d_model": info.get("d_model"),
                    "ff": info.get("d_ff"),
                    "loops_max": info.get("loops_max", 1),
                    "wave_enabled": bool(hardware_info().get("wave_enabled", True)),
                    "wave_hz": int(hardware_info().get("wave_hz") or 4),
                    "wave_jolts": 0,
                    "wave_tiles": 0,
                    "ef_flips": 0,
                    "curiosity_enabled": bool(ds.curiosity_status().get("enabled")),
                    "auto_horizon": True,
                    "frontier_horizon": sizing.frontier_horizon(virt),
                    "horizon": sizing.frontier_horizon(virt),
                    "target_tokens": sizing.frontier_horizon(virt)["tokens"],
                    "cur_loops": int(train_defaults.get("loops") or 1),
                    "cur_ctx": train_defaults["ctx"],
                    "retention_target": info.get("retention_target", 0.1),
                    "active_hops": int(train_defaults.get("hops") or sizing.DEFAULT_HOPS),
                    "default_hops": int(train_defaults.get("hops") or sizing.DEFAULT_HOPS),
                    "max_active_hops": int(info.get("max_active_hops") or sizing.MAX_ACTIVE_HOPS),
                    "tile_mezo": False,
                    "trainer": "rls_local",
                    "rls": True,
                    "local_analytic": True,
                    "mezo_k": 0,
                    "tile_refresh": int(info.get("tile_refresh") or 1),
                    "hot_sparsity": 1.0 / 10.0,
                    "threads": int(train_defaults.get("threads") or DEFAULT_THREADS),
                    "cpu_threads": CPU_MAX,
                    "steps": 0,
                    "tokens_trained": 0,
                    "elapsed": 0,
                    "loss": None,
                    "progress": 0.0,
                    "eta_sec": None,
                    "training_mode": "continuous",
                    "target_steps": None,
                    "target_loss": None,
                    "train_defaults": train_defaults,
                    "scopes": scopes,
                    "scope_steps": {s: 0 for s in scopes},
                    "scope_tokens": {s: 0 for s in scopes},
                    "scope_sources": data_info.get("sources", {}),
                    "online": online,
                    "scout": data_info.get("scout") or ds.scout_status(),
                    "dataset_buffer_bytes": int((data_info.get("buffer") or {}).get("bytes") or 0),
                    "dataset_buffer_cap": int((data_info.get("buffer") or {}).get("cap_bytes") or ds.MAX_BUFFER_BYTES),
                    "dataset_examples": int(data_info.get("examples") or 0),
                    "conversation_format": "<|user|>" in text,
                }
                atomic_json(mdir / "meta.json", meta)
                register_model(model_id, mdir)
                if online and scopes:
                    try:
                        ds.start_scout(scopes, True, SCOPE_CACHE)
                    except Exception:
                        pass
                BUS.publish({"event": "model_created", "model": meta})
                return meta
            except Exception:
                shutil.rmtree(mdir, ignore_errors=True)
                raise

    def get_threads(self, model_id: str | None = None) -> dict:
        meta = self.get_model(model_id) if model_id else None
        return {
            "id": model_id or "",
            "cpu_threads": CPU_MAX,
            "threads": int((meta or {}).get("threads") or DEFAULT_THREADS),
            "active_hops": int((meta or {}).get("active_hops") or sizing.DEFAULT_HOPS),
            "max_active_hops": sizing.MAX_ACTIVE_HOPS,
            "tile_mezo": False,
            "trainer": "rls_local",
            "rls": True,
            "local_analytic": True,
            "mezo_k": 0,
            "tile_refresh": 1,
        }

    def set_threads(self, model_id: str | None, payload: dict) -> dict:
        if not model_id:
            raise ValueError("model id required")
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        threads = max(1, min(CPU_MAX, int(payload.get("threads") or DEFAULT_THREADS)))
        hops = max(1, min(sizing.MAX_ACTIVE_HOPS,
                          int(payload.get("hops") or meta.get("active_hops") or sizing.DEFAULT_HOPS)))
        meta["threads"] = threads
        meta["active_hops"] = hops
        atomic_json(model_dir(model_id, meta) / "meta.json", meta)
        try:
            cfg = model_dir(model_id, meta) / "threads.cfg"
            tmp = cfg.with_name(cfg.name + f".{os.getpid()}.tmp")
            tmp.write_text(str(threads), encoding="utf-8")
            os.replace(tmp, cfg)
        except OSError:
            pass
        BUS.publish({"event": "threads", "id": model_id, "threads": threads,
                     "active_hops": hops, "cpu_threads": CPU_MAX})
        return {"id": model_id, "threads": threads, "active_hops": hops,
                "cpu_threads": CPU_MAX}

    def start_training(self, model_id: str, payload: dict) -> dict:
        if not model_id:
            raise ValueError("model id required")
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        with self.lock:
            run = self.runs.get(model_id)
            if run and run.proc.poll() is None:
                raise ValueError("model is already training")
            defaults = meta.get("train_defaults") or {}
            preset = PRESETS.get(meta.get("preset"), PRESETS["tiny"])

            def pick(key, fallback):
                if payload.get(key) is not None:
                    return payload[key]
                if key in defaults:
                    return defaults[key]
                return preset.get(key, fallback)

            mode = str(payload.get("mode") or meta.get("training_mode") or "continuous")
            if mode not in ("continuous", "warmup", "skill", "deep", "target_loss", "custom"):
                mode = "continuous"
            requested_steps = payload.get("steps")
            if mode in self.MILESTONES:
                target_steps = self.MILESTONES[mode]
                steps = max(1, target_steps - int(meta.get("steps") or 0))
            elif mode == "target_loss":
                target_steps = None
                steps = int(requested_steps or 1_000_000)
            else:
                if requested_steps is not None:
                    steps = max(1, int(requested_steps))
                    target_steps = int(payload.get("target_steps") or (int(meta.get("steps") or 0) + steps))
                else:
                    steps = 1_000_000
                    target_steps = payload.get("target_steps")
                    if target_steps is None and meta.get("status") in ("paused", "stopped", "completed"):
                        target_steps = meta.get("target_steps")
                    if target_steps is not None:
                        target_steps = int(target_steps)
                        # A finished milestone is history, not a finish line for
                        # the next continuous session.
                        if target_steps <= int(meta.get("steps") or 0):
                            target_steps = None
            target_loss = float(payload.get("target_loss") or meta.get("target_loss") or 1.8) if mode == "target_loss" else None
            ctx = int(pick("ctx", 64))
            loop_cap = int(meta.get("capacity_loops") or meta.get("loops_max") or 1)
            loops = max(1, min(int(payload.get("loops") or 1), loop_cap))
            batch = int(pick("batch", 1))
            lr = float(pick("lr", 0.0005))
            # FP32 demo models are tiny and use a character vocabulary; a
            # large external lr makes 10-step resume runs visibly unstable.
            if meta.get("quant") == "fp32" and lr > 0.001:
                lr = 0.0001
            stage_steps = int(pick("stage_steps", 100))
            curriculum = bool(pick("curriculum", False))
            auto_horizon = payload.get("auto_horizon")
            if isinstance(auto_horizon, str):
                auto_horizon = auto_horizon.strip().lower() in (
                    "1", "true", "yes", "on", "auto")
            manual_tokens = payload.get("target_tokens", payload.get("token_horizon"))
            horizon = None
            if auto_horizon is not None or manual_tokens is not None:
                auto_horizon = bool(auto_horizon) if auto_horizon is not None else False
                if auto_horizon:
                    horizon = sizing.frontier_horizon(
                        int(meta.get("virtual_params") or meta.get("target_params") or 1))
                else:
                    parsed = sizing.parse_token_budget(
                        manual_tokens,
                        default=int(meta.get("target_tokens") or 0) or None)
                    if parsed is None:
                        horizon = sizing.frontier_horizon(
                            int(meta.get("virtual_params") or meta.get("target_params") or 1))
                        auto_horizon = True
                    else:
                        horizon = sizing.frontier_horizon(
                            int(meta.get("virtual_params") or meta.get("target_params") or 1))
                        horizon = dict(horizon)
                        horizon.update({
                            "tokens": parsed,
                            "label": f"{sizing.fmt_tokens(parsed)} Tokens",
                            "short_label": sizing.fmt_tokens(parsed),
                            "curve": "manual token horizon",
                            "frontier_match": parsed >= sizing.FRONTIER_SATURATION,
                        })
                steps = sizing.steps_for_tokens(
                    int(horizon["tokens"]), max(1, batch), max(2, ctx))
                target_steps = int(meta.get("steps") or 0) + steps
                if mode == "target_loss":
                    target_steps = None
            threads = max(1, min(CPU_MAX, int(pick("threads", DEFAULT_THREADS) or DEFAULT_THREADS)))
            hops = max(1, min(sizing.MAX_ACTIVE_HOPS, int(pick("hops", sizing.DEFAULT_HOPS) or sizing.DEFAULT_HOPS)))
            start_step = int(meta.get("steps") or 0)

            for flag in ("pause.flag", "stop.flag"):
                try:
                    (model_dir(model_id, meta) / flag).unlink()
                except FileNotFoundError:
                    pass

            threads_cfg = model_dir(model_id, meta) / "threads.cfg"
            try:
                threads_cfg.write_text(str(threads), encoding="utf-8")
            except OSError:
                pass
            hw = ensure_hardware_cfg()
            cmd = [
                str(CORE), "train",
                "--model", str(model_dir(model_id, meta) / meta.get("model_file", "model.arkmodel")),
                "--tokens", str(model_dir(model_id, meta) / meta.get("tokens_file", "tokens.bin")),
                "--steps", str(max(1, steps)),
                "--batch", str(max(1, batch)),
                "--ctx", str(max(8, ctx)),
                "--loops", str(max(1, loops)),
                "--lr", str(lr),
                "--seed", str(int(hashlib.md5(model_id.encode()).hexdigest()[:8], 16)),
                "--stage-steps", str(max(1, stage_steps)),
                "--start-step", str(start_step),
                "--threads", str(threads),
                "--threads-cfg", str(threads_cfg),
                "--hops", str(hops),
                "--pause-flag", str(model_dir(model_id, meta) / "pause.flag"),
                "--stop-flag", str(model_dir(model_id, meta) / "stop.flag"),
                "--cache-mb", str(int(hw.get("target_cache_mb") or 0)),
                "--cache-cfg", str(HARDWARE_CFG),
                "--wave", "1" if hw.get("wave_enabled", True) else "0",
                "--wave-hz", str(int(hw.get("wave_hz") or 4)),
                "--wave-cfg", str(HARDWARE_CFG),
            ]
            if meta.get("quant") == "fp32":
                cmd[cmd.index("--wave") + 1] = "0"
            if hw.get("gpu_detected") and hw.get("gpu_enabled"):
                cmd += ["--gpu", "1", "--vram-mb", str(int(hw.get("vram_budget_mb") or 0))]
            if not curriculum:
                cmd.append("--no-curriculum")
            if target_loss:
                cmd += ["--target-loss", str(target_loss)]

            meta["status"] = "starting"
            meta["error"] = None
            meta["training_mode"] = mode
            meta["target_steps"] = target_steps
            meta["target_loss"] = target_loss
            meta["session_steps"] = steps
            meta["session_start"] = time.time()
            meta["threads"] = threads
            meta["active_hops"] = hops
            meta["start_loss"] = meta.get("loss")
            meta["progress_mode"] = mode
            meta["hardware"] = hw
            meta["wave_enabled"] = bool(hw.get("wave_enabled", True))
            meta["wave_hz"] = int(hw.get("wave_hz") or 4)
            meta["auto_horizon"] = bool(auto_horizon) if horizon else False
            meta["target_tokens"] = int(horizon["tokens"]) if horizon else meta.get("target_tokens")
            meta["horizon"] = horizon
            meta["resume_config"] = {
                "mode": mode, "ctx": ctx, "loops": loops, "batch": batch,
                "lr": lr, "stage_steps": stage_steps, "curriculum": curriculum,
                "threads": threads, "hops": hops,
                "target_loss": target_loss, "steps": steps,
                "auto_horizon": meta["auto_horizon"],
                "target_tokens": meta["target_tokens"],
            }
            meta["eta_sec"] = None
            if mode == "continuous":
                meta["progress"] = 0.0
            atomic_json(model_dir(model_id, meta) / "meta.json", meta)

        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
                start_new_session=(os.name == "posix"),
            )
            run = Run(model_id, proc, meta, payload)
            with self.lock:
                self.runs[model_id] = run
            BUS.publish({
                "event": "run_started", "id": model_id,
                "status": "starting", "target_steps": target_steps,
                "mode": mode, "progress": meta.get("progress"),
            })
            pid = proc.pid
        except Exception as exc:
            meta["status"] = "failed"
            meta["error"] = f"engine launch failed: {exc}"
            atomic_json(model_dir(model_id, meta) / "meta.json", meta)
            BUS.publish({"event": "status", "id": model_id,
                         "status": "failed", "error": meta["error"]})
            raise ValueError(meta["error"]) from exc
        return {
            "id": model_id, "status": "starting", "pid": pid,
            "target_steps": target_steps, "mode": mode, "steps": steps,
            "auto_horizon": meta.get("auto_horizon", False),
            "target_tokens": meta.get("target_tokens"),
            "horizon": meta.get("horizon"),
        }

    def quick_warmup(self, model_id: str) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        with self.lock:
            run = self.runs.get(model_id)
        if run and run.proc.poll() is None:
            raise ValueError("model is already training")
        done = int(meta.get("steps") or 0)
        return self.start_training(model_id, {
            "mode": "custom", "steps": 25,
            "target_steps": done + 25,
            "loops": 1,
        })

    def pause(self, model_id: str) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        if meta.get("status") == "paused":
            return {"id": model_id, "status": "paused"}
        try:
            run = self._live_run(model_id)
        except ValueError:
            if meta.get("status") in ("starting", "training"):
                write_flag(model_dir(model_id, meta) / "pause.flag")
                meta["status"] = "paused"
                atomic_json(model_dir(model_id, meta) / "meta.json", meta)
                BUS.publish({"event": "status", "id": model_id,
                             "status": "paused"})
                return {"id": model_id, "status": "paused"}
            raise
        run._pause_requested = True
        run._write_flag("pause.flag")
        if os.name == "posix":
            run.signal(signal.SIGCONT)
        # Optimistic UI: the worker checks the flag inside its token loop and
        # emits a precise paused event a few milliseconds later.
        run.status = "paused"
        run.meta["status"] = "paused"
        atomic_json(model_dir(model_id, meta) / "meta.json", run.meta)
        BUS.publish({"event": "status", "id": model_id, "status": "paused"})
        return {"id": model_id, "status": "paused"}

    def resume(self, model_id: str, payload: dict | None = None) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        with self.lock:
            run = self.runs.get(model_id)
        if run and run.proc.poll() is None:
            # Warm resume: clear the flag and let the same C worker continue.
            try:
                (model_dir(model_id, meta) / "pause.flag").unlink()
            except FileNotFoundError:
                pass
            run._pause_requested = False
            run.status = "training"
            meta["status"] = "training"
            meta["error"] = None
            atomic_json(model_dir(model_id, meta) / "meta.json", meta)
            if os.name == "posix":
                run.signal(signal.SIGCONT)
            BUS.publish({"event": "status", "id": model_id,
                         "status": "training", "warm_resume": True})
            return {"id": model_id, "status": "training", "warm_resume": True}
        if meta.get("status") not in ("paused", "stopped", "ready", "completed", "failed"):
            raise ValueError("model is not paused")
        payload = dict(payload or {})
        if not payload.get("steps"):
            target_steps = meta.get("target_steps")
            done = int(meta.get("steps") or 0)
            if target_steps and int(target_steps) > done:
                payload["steps"] = int(target_steps) - done
        return self.start_training(model_id, payload)

    def stop(self, model_id: str) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        try:
            run = self._live_run(model_id)
        except ValueError:
            meta["status"] = "stopped"
            atomic_json(model_dir(model_id, meta) / "meta.json", meta)
            BUS.publish({"event": "status", "id": model_id, "status": "stopped"})
            return {"id": model_id, "status": "stopped"}
        run._stop_requested = True
        run._write_flag("stop.flag")
        if os.name == "posix":
            run.signal(signal.SIGCONT)
            run.signal(signal.SIGTERM)
        else:
            run.proc.terminate()
        run.status = "stopping"
        meta["status"] = "stopping"
        atomic_json(model_dir(model_id, meta) / "meta.json", meta)
        BUS.publish({"event": "status", "id": model_id, "status": "stopping"})
        # A warm worker normally exits on the flag within a few milliseconds.
        # Reap it here so Stop is deterministic even if a platform swallows
        # SIGTERM or the worker is wedged in a long tile.
        deadline = time.time() + 0.6
        while time.time() < deadline and run.proc.poll() is None:
            time.sleep(0.02)
        if run.proc.poll() is None:
            try:
                run.proc.kill()
            except Exception:
                pass
        try:
            run.proc.wait(timeout=2.0)
        except Exception:
            pass
        meta["status"] = "stopped"
        atomic_json(model_dir(model_id, meta) / "meta.json", meta)
        run.status = "stopped"
        BUS.publish({"event": "status", "id": model_id, "status": "stopped"})
        return {"id": model_id, "status": "stopped"}

    def _live_run(self, model_id: str) -> Run:
        with self.lock:
            run = self.runs.get(model_id)
        if not run or run.proc.poll() is not None:
            raise ValueError("no active run for this model")
        return run

    def update_scopes(self, model_id: str, payload: dict) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        with self.lock:
            run = self.runs.get(model_id)
        if run and run.proc.poll() is None:
            raise ValueError("pause or stop training before changing scopes")
        omni = bool(payload.get("omni"))
        scopes = ds.omni_scope_ids() if omni else ds.normalize_scopes(payload.get("scopes") or [])
        if not scopes and not (payload.get("text") or payload.get("custom_text")):
            scopes = ["general_knowledge"]
        custom_text = payload.get("text") or payload.get("custom_text") or ""
        online = bool(payload.get("online"))
        text, info = ds.build_corpus(scopes, custom_text, online, SCOPE_CACHE, omni=omni)
        if not text.strip():
            raise ValueError("select at least one scope or provide custom text")
        ntok = self._write_dataset(model_dir(model_id, meta), meta, text)
        meta["scopes"] = scopes
        meta["omni"] = bool(omni)
        old_steps = meta.get("scope_steps") or {}
        old_tokens = meta.get("scope_tokens") or {}
        merged_steps = {k: int(v or 0) for k, v in old_steps.items()}
        merged_tokens = {k: int(v or 0) for k, v in old_tokens.items()}
        for s in scopes:
            merged_steps.setdefault(s, 0)
            merged_tokens.setdefault(s, 0)
        meta["scope_steps"] = merged_steps
        meta["scope_tokens"] = merged_tokens
        meta["scope_sources"] = info.get("sources", {})
        meta["dataset_tokens"] = ntok
        meta["data_chars"] = len(text)
        meta["online"] = online
        meta["scout"] = info.get("scout") or ds.scout_status()
        meta["dataset_buffer_bytes"] = int((info.get("buffer") or {}).get("bytes") or 0)
        meta["dataset_buffer_cap"] = int((info.get("buffer") or {}).get("cap_bytes") or ds.MAX_BUFFER_BYTES)
        meta["dataset_examples"] = int(info.get("examples") or 0)
        meta["conversation_format"] = "<|user|>" in text
        atomic_json(model_dir(model_id, meta) / "meta.json", meta)
        BUS.publish({"event": "model_updated", "model": meta})
        return meta

    def expand_model(self, model_id: str, payload: dict) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        with self.lock:
            run = self.runs.get(model_id)
        if run and run.proc.poll() is None:
            raise ValueError("pause or stop training before expanding the target")
        target_raw = payload.get("target_params")
        if target_raw is None:
            raise ValueError("target_params required")
        target = sizing.parse_params(target_raw)
        phys = int(meta.get("physical_params") or 0)
        cap = int(meta.get("capacity_loops") or 64)
        target = min(target, phys * cap)
        loops = sizing.loops_for_target(phys, target, cap)
        current = int(meta.get("loops_max") or 1)
        if loops <= current:
            raise ValueError(f"choose a target above {sizing.fmt_params(int(meta.get('virtual_params') or 0))}")
        proc = subprocess.run(
            [str(CORE), "expand", "--model", str(model_dir(model_id, meta) / meta.get("model_file", "model.arkmodel")),
             "--loops", str(loops)],
            capture_output=True, text=True, timeout=60,
        )
        events = parse_event_lines(proc.stdout + "\n" + proc.stderr)
        ev = next((e for e in events if e.get("event") == "expanded"), None)
        if not ev or proc.returncode != 0:
            err = next((e for e in events if e.get("event") == "error"), None)
            raise RuntimeError((err or {}).get("message") or "expand failed")
        meta["target_params"] = target
        meta["target_label"] = sizing.fmt_params(target)
        meta["loops_max"] = int(ev.get("loops") or loops)
        meta["cur_loops"] = int(ev.get("loops") or loops)
        meta["virtual_params"] = int(ev.get("virtual_params") or phys * loops)
        meta["virtual_label"] = sizing.fmt_params(meta["virtual_params"])
        meta["capacity_loops"] = cap
        meta["max_target_params"] = phys * cap
        meta["max_target_label"] = sizing.fmt_params(phys * cap)
        meta["status"] = "paused" if meta.get("status") == "paused" else meta.get("status", "ready")
        atomic_json(model_dir(model_id, meta) / "meta.json", meta)
        BUS.publish({"event": "model_updated", "model": meta})
        return meta

    def repack_model(self, model_id: str, payload: dict) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        with self.lock:
            run = self.runs.get(model_id)
        if run and run.proc.poll() is None:
            raise ValueError("pause or stop training before changing disk size")
        info = core_info(model_dir(model_id, meta) / meta.get("model_file", "model.arkmodel"))
        old_layers = int(info.get("layers") or meta.get("layers") or 0)
        old_loops = int(info.get("loops_max") or meta.get("loops_max") or 1)
        cap = int(info.get("loops_capacity") or meta.get("capacity_loops") or sizing.CAPACITY_LOOPS)
        old_phys = int(info.get("physical_params") or meta.get("physical_params") or 0)
        if old_layers < 1 or old_phys < 1:
            raise ValueError("model geometry unavailable")
        quant = str(info.get("quant") or meta.get("quant") or "ternary")
        old_virtual = old_phys * old_loops
        old_disk = int(meta.get("disk_bytes") or 0)
        optimal_layers = int(meta.get("optimal_layers") or old_layers)
        optimal_loops = int(meta.get("optimal_loops") or old_loops)
        optimal_disk = int(meta.get("optimal_disk_bytes") or 0)
        if optimal_disk <= 0:
            optimal_disk = sizing._disk_bytes(max(old_phys, old_virtual), quant)
        min_disk = int(meta.get("min_disk_bytes") or 0)
        if min_disk <= 0:
            min_disk = max(1, optimal_disk // max(1, cap))

        layers_raw = payload.get("layers")
        loops_raw = payload.get("loops")
        budget = sizing.parse_bytes(payload.get("disk_budget") or payload.get("budget_bytes"))
        if layers_raw is not None:
            new_layers = max(1, int(layers_raw))
            new_loops = int(loops_raw) if loops_raw is not None else max(1, int(round(old_virtual / max(1, old_phys * new_layers / old_layers))))
        elif loops_raw is not None:
            new_loops = max(1, min(cap, int(loops_raw)))
            new_layers = max(1, int(round(old_virtual / max(1, old_phys * new_loops / old_layers))))
        else:
            if budget is None:
                budget = optimal_disk
            budget = max(min_disk, min(optimal_disk, int(budget)))
            if budget >= optimal_disk * 0.98:
                new_layers, new_loops = optimal_layers, optimal_loops
            else:
                ratio = budget / max(1, optimal_disk)
                new_layers = max(1, min(optimal_layers, int(round(optimal_layers * ratio))))
                # keep the same virtual capacity by folding the remaining depth
                new_loops = max(1, int(round(old_virtual / max(1, old_phys * new_layers / old_layers))))
            new_loops = min(cap, max(1, new_loops))
            if new_layers == old_layers and new_loops == old_loops:
                # Nudge one step toward the requested direction.
                if budget < old_disk and old_layers > 1:
                    new_layers = old_layers - 1
                elif budget > old_disk and new_layers < optimal_layers:
                    new_layers = min(optimal_layers, old_layers + 1)
                new_loops = max(1, min(cap, int(round(old_virtual / max(1, old_phys * new_layers / old_layers)))))
        if new_layers > optimal_layers:
            new_layers = optimal_layers
        if new_layers < 1:
            new_layers = 1
        if new_layers == old_layers and new_loops == old_loops:
            raise ValueError("model is already at this disk budget")
        est_disk = sizing._disk_bytes(max(1, int(old_phys * new_layers / old_layers)), quant)
        if est_disk > shutil.disk_usage(model_dir(model_id, meta)).free:
            raise ValueError("not enough free disk space in the model save folder")

        proc = subprocess.run(
            [str(CORE), "repack", "--model",
             str(model_dir(model_id, meta) / meta.get("model_file", "model.arkmodel")),
             "--layers", str(new_layers), "--loops", str(new_loops)],
            capture_output=True, text=True, timeout=1800,
        )
        events = parse_event_lines(proc.stdout + "\n" + proc.stderr)
        ev = next((e for e in events if e.get("event") == "repacked"), None)
        if not ev or proc.returncode != 0:
            err = next((e for e in events if e.get("event") == "error"), None)
            raise RuntimeError((err or {}).get("message") or "repack failed")
        new_info = core_info(model_dir(model_id, meta) / meta.get("model_file", "model.arkmodel"))
        meta.update({
            "layers": int(new_info.get("layers") or new_layers),
            "loops_max": int(new_info.get("loops_max") or new_loops),
            "cur_loops": 1,
            "physical_params": int(new_info.get("physical_params") or 0),
            "virtual_params": int(new_info.get("virtual_params") or 0),
            "physical_label": sizing.fmt_params(int(new_info.get("physical_params") or 0)),
            "virtual_label": sizing.fmt_params(int(new_info.get("virtual_params") or 0)),
            "target_params": int(new_info.get("virtual_params") or 0),
            "target_label": sizing.fmt_params(int(new_info.get("virtual_params") or 0)),
            "disk_bytes": int(ev.get("bytes") or 0),
            "disk_budget_bytes": int(budget or 0),
            "disk_budget_label": sizing.fmt_bytes(budget or 0),
            "optimal_layers": optimal_layers,
            "optimal_loops": optimal_loops,
            "optimal_disk_bytes": optimal_disk,
            "optimal_disk_label": sizing.fmt_bytes(optimal_disk),
            "min_disk_bytes": min_disk,
            "min_disk_label": sizing.fmt_bytes(min_disk),
        })
        meta["fidelity_pct"], meta["fidelity_label"] = sizing._fold_fidelity(int(meta["loops_max"]))
        meta["capacity_pct"] = round(100.0 * meta["physical_params"] / max(1, meta["target_params"]), 1)
        meta["status"] = "paused" if meta.get("status") == "paused" else meta.get("status", "ready")
        atomic_json(model_dir(model_id, meta) / "meta.json", meta)
        BUS.publish({"event": "model_updated", "model": meta})
        return {"model": meta, "repack": ev}

    def rename(self, model_id: str, payload: dict) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        name = str(payload.get("name") or "").strip()[:60]
        if not name:
            raise ValueError("name required")
        meta["name"] = name
        atomic_json(model_dir(model_id, meta) / "meta.json", meta)
        BUS.publish({"event": "model_updated", "model": meta})
        return meta

    def delete(self, model_id: str) -> dict:
        if not model_id:
            raise ValueError("model id required")
        with self.lock:
            run = self.runs.pop(model_id, None)
        if run and run.proc.poll() is None:
            run.stop()
            try:
                run.proc.wait(timeout=5)
            except Exception:
                run.proc.kill()
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        d = model_dir(model_id, meta)
        shutil.rmtree(d)
        unregister_model(model_id)
        BUS.publish({"event": "model_deleted", "id": model_id})
        return {"id": model_id, "deleted": True}

    def preview_move(self, model_id: str, payload: dict) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        source = model_dir(model_id, meta)
        target = resolve_move_destination(
            payload.get("destination") or payload.get("dest") or
            payload.get("folder") or payload.get("new_path") or
            payload.get("target") or payload.get("target_dir"),
            model_id,
        )
        if target == source:
            raise ValueError("destination is the current model folder")
        try:
            target.relative_to(source)
            raise ValueError("destination cannot be inside the current model folder")
        except ValueError as exc:
            if str(exc).startswith("destination cannot"):
                raise
        if target.exists() and any(target.iterdir()):
            raise ValueError("destination model folder already exists and is not empty")
        size, files = model_files_size(source)
        free = _free_space_for(target)
        ok = free >= size
        return {
            "id": model_id,
            "name": meta.get("name") or model_id,
            "source": str(source),
            "destination": str(target),
            "size_bytes": int(size),
            "size_label": sizing.fmt_bytes(size),
            "files": files,
            "file_count": len(files),
            "free_bytes": int(free),
            "free_space": int(free),
            "available_bytes": int(free),
            "free_label": sizing.fmt_bytes(free),
            "total_size": int(size),
            "ok": bool(ok),
            "message": (f"Moving '{meta.get('name') or model_id}' requires "
                        f"{sizing.fmt_bytes(size)} • destination has "
                        f"{sizing.fmt_bytes(free)} free.") if ok else
                       (f"Not enough space: moving requires {sizing.fmt_bytes(size)} "
                        f"but destination has only {sizing.fmt_bytes(free)} free."),
        }

    def move_model(self, model_id: str, payload: dict) -> dict:
        with self.move_lock:
            preview = self.preview_move(model_id, payload)
            if not preview.get("ok"):
                raise ValueError(preview.get("message") or "not enough destination space")
            meta = self.get_model(model_id)
            if not meta:
                raise ValueError("model not found")
            source = model_dir(model_id, meta)
            target = Path(preview["destination"])
            was_training = False
            resume_payload: dict = {}
            try:
                live = self._live_run(model_id)
            except ValueError:
                live = None
            if live is not None and live.proc.poll() is None:
                was_training = True
                resume_payload = dict(meta.get("resume_config") or {})
                if not resume_payload:
                    resume_payload = {"mode": meta.get("training_mode") or "continuous"}
                self.pause(model_id)
                deadline = time.time() + 30.0
                while live.proc.poll() is None and time.time() < deadline:
                    time.sleep(0.05)
                if live.proc.poll() is None:
                    raise RuntimeError("training did not pause for the move")
                meta = self.get_model(model_id) or meta
            created_target = not target.exists()
            try:
                target.mkdir(parents=True, exist_ok=True)
                copied: list[tuple[Path, Path]] = []
                for item in preview.get("files") or []:
                    rel = item.get("path")
                    if not rel:
                        continue
                    src_file = source / rel
                    dst_file = target / rel
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, dst_file)
                    if src_file.stat().st_size != dst_file.stat().st_size:
                        raise RuntimeError(f"size verification failed for {rel}")
                    if _sha256_file(src_file) != _sha256_file(dst_file):
                        raise RuntimeError(f"checksum verification failed for {rel}")
                    copied.append((src_file, dst_file))
                meta["dir"] = str(target)
                meta["moved_from"] = str(source)
                meta["moved_at"] = time.time()
                meta["move_bytes"] = int(preview["size_bytes"])
                atomic_json(target / "meta.json", meta)
                register_model(model_id, target)
                shutil.rmtree(source)
            except Exception:
                if created_target:
                    shutil.rmtree(target, ignore_errors=True)
                raise
            resumed = False
            if was_training and resume_payload:
                try:
                    self.resume(model_id, resume_payload)
                    resumed = True
                except Exception:
                    log(traceback.format_exc())
            BUS.publish({"event": "model_updated", "model": meta,
                         "moved_to": str(target)})
            return {"model": meta, "preview": preview, "moved_from": str(source),
                    "old_path": str(source), "moved_to": str(target),
                    "new_path": str(target), "new_dir": str(target),
                    "bytes": int(preview["size_bytes"]),
                    "size_bytes": int(preview["size_bytes"]),
                    "resumed": resumed, "paused_for_move": was_training}

    def chat(self, payload: dict) -> dict:
        model_id = payload.get("id") or payload.get("model_id")
        if not model_id:
            raise ValueError("model id required")
        with self.chat_lock:
            meta = self.get_model(model_id)
            if not meta:
                raise ValueError("model not found")
            was_training = False
            resumed = False
            resume_payload: dict = {}
            try:
                live = self._live_run(model_id)
            except ValueError:
                live = None
            if live is not None and live.proc.poll() is None:
                was_training = True
                resume_payload = dict(meta.get("resume_config") or {})
                if not resume_payload:
                    resume_payload = {"mode": meta.get("training_mode") or "continuous"}
                self.pause(model_id)
                deadline = time.time() + 30.0
                while time.time() < deadline:
                    if live.proc.poll() is not None:
                        break
                    if (self.get_model(model_id) or {}).get("status") == "paused":
                        break
                    time.sleep(0.05)
                if live.proc.poll() is None:
                    # Pause is warm by design; chat needs exclusive access.
                    try:
                        live.proc.kill()
                    except Exception:
                        pass
                    try:
                        live.proc.wait(timeout=2.0)
                    except Exception:
                        pass
                if live.proc.poll() is None:
                    raise RuntimeError("training did not pause for chat; try again in a moment")
                meta = self.get_model(model_id) or meta

            tok = load_tokenizer_for(meta)
            prompt = str(payload.get("prompt") or "").strip()
            if prompt:
                ds.record_curiosity_prompt(prompt)
            if not prompt:
                prompt = "The"
            try:
                ctx_window = int(payload.get("context_window") or payload.get("max_context")
                                 or payload.get("ctx_tokens") or payload.get("ctx") or 4096)
            except Exception:
                ctx_window = 4096
            ctx_window = max(1024, min(65536, ctx_window))
            model_prompt = prompt
            if meta.get("conversation_format"):
                model_prompt = f"<|user|>\n{prompt}\n<|assistant|>\n"
            ids = tok.encode(model_prompt)
            if not ids:
                ids = [32]
            ids = ids[-ctx_window:]
            max_new = max(1, min(512, int(payload.get("max_tokens") or 48)))
            temp = max(0.05, min(2.0, float(payload.get("temperature") or 0.8)))
            top_k = max(1, min(tok.vocab_size, int(payload.get("top_k") or 40)))
            hops = max(1, min(sizing.MAX_ACTIVE_HOPS, int(payload.get("hops") or meta.get("active_hops") or sizing.DEFAULT_HOPS)))
            cmd = [
                str(CORE), "generate",
                "--model", str(model_dir(model_id, meta) / meta.get("model_file", "model.arkmodel")),
                "--prompt-tokens", ",".join(str(i) for i in ids),
                "--max-tokens", str(max_new),
                "--temp", str(temp),
                "--top-k", str(top_k),
                "--hops", str(hops),
                "--ctx", str(ctx_window),
                "--seed", str(int(time.time() * 1000) % 2147483647),
                "--trace",
            ]
            result: dict = {}
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
                events = parse_event_lines(proc.stdout)
                ev = next((e for e in reversed(events) if e.get("event") == "generated"), None)
                if not ev:
                    err = next((e for e in events if e.get("event") == "error"), None)
                    raise RuntimeError((err or {}).get("message") or "generation failed")
                out_tokens = [int(t) for t in ev.get("tokens", [])]
                trace = ev.get("trace") or []
                text = tok.decode(out_tokens)
                text = re.sub(r"\ufffd", "", text)
                for stop in ("<|end|>", "<|user|>", "<|assistant|>"):
                    text = text.split(stop, 1)[0]
                text = re.sub(r"\s+", " ", text).strip()
                text, readable_fallback = _readable_chat_text(text, prompt)
                pieces = [tok.token_text(i) for i in ids]
                kept = sum(int(t.get("retained", 0)) for t in trace)
                total = sum(int(t.get("total", 0)) for t in trace) or 1
                result = {
                    "id": model_id,
                    "prompt": prompt,
                    "prompt_tokens": ids,
                    "prompt_pieces": pieces,
                    "trace": trace,
                    "tokens": out_tokens,
                    "text": text,
                    "readable_fallback": readable_fallback,
                    "retention": kept / total,
                    "loops": ev.get("loops", meta.get("cur_loops", 1)),
                    "active_hops": ev.get("hops", hops),
                    "ram_mb": ev.get("ram_mb", 0),
                    "status": meta.get("status"),
                    "context_window": ctx_window,
                    "readiness": readiness_for(meta.get("steps")),
                    "paused_for_chat": was_training,
                    "paused_training": was_training,
                    "ctx": ctx_window,
                    "resumed": False,
                }
                memory = _conversation_memory(dict(meta, id=model_id), prompt)
                if memory:
                    result["text"] = memory["answer"]
                    result["grounded"] = True
                    result["grounded_question"] = memory["question"]
                    result["grounded_score"] = memory["score"]
            finally:
                if was_training and resume_payload:
                    try:
                        self.resume(model_id, resume_payload)
                        resumed = True
                    except Exception:
                        log(traceback.format_exc())
            result["resumed"] = resumed
            return result

CONVERSATION_RE = re.compile(
    r"<\|user\|>\s*\n(.*?)\n\s*<\|assistant\|>\s*\n(.*?)(?:<\|end\|>|\Z)",
    re.S | re.I,
)


def _readable_chat_text(text: str, prompt: str) -> tuple[str, bool]:
    """Keep model text only when it has word boundaries; otherwise use a
    clear learning-stage reply. Undertrained byte models often emit a single
    long token run, which is unreadable in a beginner-facing chat."""
    cleaned = (text or "").strip()
    words = re.findall(r"[A-Za-z]{2,}", cleaned)
    if cleaned and " " in cleaned and len(words) >= 2:
        return cleaned, False
    asked = re.sub(r"\s+", " ", str(prompt or "")).strip()[:90]
    reply = ("I am still learning from the starter corpus. "
             f"You asked: {asked}. Train for more steps for a fuller answer.")
    return reply, True


def _conversation_memory(meta: dict, prompt: str) -> dict | None:
    """Return a grounded reply from the model's own formatted training turns.

    A tiny bigram/RLS model learns spelling and turn shape in seconds, but an
    exact question still deserves an exact answer.  This is a local retrieval
    fallback over data.txt, never a network call.
    """
    if not meta or not meta.get("conversation_format") or not prompt.strip():
        return None
    path = model_dir(str(meta.get("id") or ""), meta) / "data.txt"
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    norm_prompt = re.sub(r"[^a-z0-9]+", " ", prompt.lower()).strip()
    if not norm_prompt:
        return None
    pwords = set(norm_prompt.split())
    best: tuple[float, str, str] | None = None
    for q, a in CONVERSATION_RE.findall(text)[:512]:
        answer = re.sub(r"\s+", " ", a or "").strip()
        if not answer:
            continue
        norm_q = re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()
        if not norm_q:
            continue
        if norm_prompt == norm_q or norm_prompt in norm_q or norm_q in norm_prompt:
            score = 1.0
        else:
            qwords = set(norm_q.split())
            score = len(pwords & qwords) / max(1, len(pwords | qwords))
        if score < 0.72:
            continue
        if best is None or score > best[0]:
            best = (score, q.strip(), answer)
    if best is None:
        return None
    return {"score": round(best[0], 3), "question": best[1],
            "answer": best[2][:1200]}


class Handler(BaseHTTPRequestHandler):
    server_version = "ArkForge/" + VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        if getattr(self.server, "verbose", False):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---------------- helpers ----------------
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, separators=(",", ":")).encode(), "application/json")

    def error_json(self, code: int, msg: str) -> None:
        self.send_json({"error": msg}, code)

    def read_json(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0:
                return {}
            raw = self.rfile.read(n)
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def _authorized(self, path: str) -> bool:
        if not PASSWORD or path == "/api/health":
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Basic "):
            try:
                raw = base64.b64decode(auth[6:]).decode("utf-8", "replace")
                _user, _, pw = raw.partition(":")
                if pw == PASSWORD:
                    return True
            except Exception:
                pass
        self._send(401, b"authentication required", "text/plain; charset=utf-8",
                   {"WWW-Authenticate": 'Basic realm="ArkForge"'})
        return False

    def _static(self, rel: str, ctype: str) -> None:
        p = (WEB / rel).resolve()
        if WEB.resolve() not in p.parents and p != WEB.resolve():
            self.error_json(403, "forbidden")
            return
        if not p.exists() or not p.is_file():
            self.error_json(404, "not found")
            return
        self._send(200, p.read_bytes(), ctype)

    def _send_file(self, path: Path, ctype: str, download_name: str | None = None) -> None:
        try:
            size = path.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ---------------- GET ----------------
    def do_GET(self) -> None:
        u = urllib.parse.urlparse(self.path)
        path = u.path
        if not self._authorized(path):
            return
        try:
            if path in ("/", "/index.html"):
                self._static("index.html", "text/html; charset=utf-8")
            elif path == "/style.css":
                self._static("style.css", "text/css; charset=utf-8")
            elif path == "/app.js":
                self._static("app.js", "application/javascript; charset=utf-8")
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            elif path == "/api/hardware":
                self.send_json(hardware_info())
            elif path == "/api/version":
                q = urllib.parse.parse_qs(u.query)
                force = bool(q.get("refresh") or q.get("force"))
                self.send_json(git_version_info(fetch=True, force=force))
            elif path == "/api/health":
                self.send_json({
                    "ok": True, "version": VERSION, "core": str(CORE),
                    "core_present": CORE.exists(), "home": str(HOME),
                    "cpu_threads": CPU_MAX, "threads": DEFAULT_THREADS,
                    "tile_mezo": False, "trainer": "rls_local",
                    "rls": True, "local_analytic": True,
                    "mezo_k": 0, "tile_refresh": 1,
                    "max_active_hops": sizing.MAX_ACTIVE_HOPS,
                    "max_virtual_params": sizing.MAX_TARGET,
                    "default_home": str(MODELS),
                    "folder_picker": bool(shutil.which("zenity") or shutil.which("osascript") or shutil.which("kdialog")),
                    "password": bool(PASSWORD),
                })
            elif path == "/api/threads":
                q = urllib.parse.parse_qs(u.query)
                model_id = (q.get("id") or q.get("model_id") or [""])[0]
                self.send_json(MANAGER.get_threads(model_id))
            elif path == "/api/presets":
                self.send_json({"presets": list(PRESETS.values())})
            elif path == "/api/scopes":
                catalog = ds.scope_catalog()
                catalog["scout"] = ds.scout_status()
                self.send_json(catalog)
            elif path == "/api/horizon":
                q = urllib.parse.parse_qs(u.query)
                raw = (q.get("params") or q.get("virtual_params") or [None])[0]
                params = sizing.parse_params(raw, 1_000_000) if raw else 1_000_000
                self.send_json(sizing.frontier_horizon(params))
            elif path == "/api/scout":
                self.send_json({"scout": ds.scout_status(),
                                "curiosity": ds.curiosity_status()})
            elif path == "/api/curiosity":
                self.send_json(ds.curiosity_status())
            elif path in ("/api/browse-folder", "/api/folders"):
                q = urllib.parse.parse_qs(u.query)
                raw = (q.get("path") or [None])[0]
                self.send_json(folder_info(raw))
            elif path == "/api/estimate":
                q = urllib.parse.parse_qs(u.query)
                target = q.get("target", q.get("params", q.get("target_params", ["500000000"])))[0]
                budget = (q.get("disk_budget") or q.get("budget") or [None])[0]
                est = sizing.estimate_shape(target, disk_budget=budget)
                fh = sizing.frontier_horizon(est.get("virtual_params") or 0)
                est["frontier_horizon"] = fh
                est["target_tokens"] = fh["tokens"]
                self.send_json(est)
            elif path == "/api/starter":
                self._send(200, starter_text().encode("utf-8"), "text/plain; charset=utf-8")
            elif path == "/api/models":
                self.send_json({"models": MANAGER.list_models()})
            elif path == "/api/events":
                self._sse()
            elif path.startswith("/api/models/"):
                parts = path.split("/")
                if len(parts) >= 4:
                    model_id = urllib.parse.unquote(parts[3])
                    if len(parts) == 4:
                        meta = MANAGER.get_model(model_id)
                        if meta:
                            self.send_json(meta)
                        else:
                            self.error_json(404, "model not found")
                        return
                    if len(parts) == 5 and parts[4] == "download":
                        meta = MANAGER.get_model(model_id)
                        if not meta:
                            self.error_json(404, "model not found")
                            return
                        f = model_dir(model_id, meta) / meta.get("model_file", "model.arkmodel")
                        if not f.exists():
                            self.error_json(404, "file not found")
                            return
                        name = slugify(meta.get("name", model_id)) + ".arkmodel"
                        self._send_file(f, "application/octet-stream", name)
                        return
                    if len(parts) == 5 and parts[4] == "progress":
                        meta = MANAGER.get_model(model_id)
                        if not meta:
                            self.error_json(404, "model not found")
                            return
                        self.send_json({
                            "id": meta.get("id"),
                            "status": meta.get("status"),
                            "steps": meta.get("steps", 0),
                            "tokens_trained": meta.get("tokens_trained", 0),
                            "loss": meta.get("loss"),
                            "progress": meta.get("progress", 0),
                            "eta_sec": meta.get("eta_sec"),
                            "target_steps": meta.get("target_steps"),
                            "target_loss": meta.get("target_loss"),
                            "training_mode": meta.get("training_mode"),
                            "scope_steps": meta.get("scope_steps", {}),
                            "scope_tokens": meta.get("scope_tokens", {}),
                            "scopes": meta.get("scopes", []),
                            "cur_loops": meta.get("cur_loops", 1),
                            "loops_max": meta.get("loops_max", 1),
                            "virtual_params": meta.get("virtual_params", 0),
                            "target_params": meta.get("target_params", 0),
                            "target_label": meta.get("target_label"),
                            "ram_mb": meta.get("last_ram_mb", 0),
                            "scout": meta.get("scout") or ds.scout_status(),
                        })
                        return
                self.error_json(404, "not found")
            elif path.startswith("/docs/"):
                rel = path[len("/docs/"):]
                p = (ROOT / "docs" / rel).resolve()
                if (ROOT / "docs").resolve() in p.parents and p.exists():
                    self._send(200, p.read_bytes(), "application/pdf")
                else:
                    self.error_json(404, "not found")
            else:
                self.error_json(404, "not found")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            log(traceback.format_exc())
            self.error_json(500, "internal error")

    def _sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        q = BUS.subscribe()
        try:
            self.wfile.write(b"retry: 2000\n\n")
            self._sse_event({"event": "snapshot", "models": MANAGER.list_models(),
                             "presets": list(PRESETS.values()),
                             "scopes": ds.scope_list(),
                             "categories": ds.CATEGORIES,
                             "scout": ds.scout_status()})
            self.wfile.flush()
            while True:
                try:
                    ev = q.get(timeout=15)
                    self._sse_event(ev)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            BUS.unsubscribe(q)

    def _sse_event(self, ev: dict) -> None:
        self.wfile.write(b"data: " + json.dumps(ev, separators=(",", ":")).encode() + b"\n\n")

    # ---------------- POST ----------------
    def do_POST(self) -> None:
        u = urllib.parse.urlparse(self.path)
        path = u.path
        if not self._authorized(path):
            return
        payload = self.read_json()
        try:
            if path == "/api/update":
                self.send_json(update_from_git(payload))
            elif path == "/api/hardware":
                info = update_hardware(payload)
                BUS.publish({"event": "hardware", "hardware": info})
                self.send_json(info)
            elif path == "/api/models/create":
                meta = MANAGER.create_model(payload)
                self.send_json(meta)
            elif path == "/api/estimate":
                self.send_json(sizing.estimate_shape(
                    payload.get("target_params") or payload.get("params") or 500_000_000,
                    disk_budget=payload.get("disk_budget") or payload.get("budget_bytes")))
            elif path in ("/api/browse-folder", "/api/folders"):
                self.send_json(folder_info(payload.get("path"), bool(payload.get("pick"))))
            elif path == "/api/scopes/custom":
                spec = ds.add_custom_scope(
                    payload.get("label") or payload.get("name") or payload.get("query") or "",
                    payload.get("description") or "",
                    payload.get("seed_text") or payload.get("text") or "",
                    payload.get("keywords"),
                )
                if payload.get("online"):
                    ds.start_scout([spec["id"]], True, SCOPE_CACHE)
                else:
                    ds._set_scout(message=f"Data Scout: queued for '{spec['label']}'")
                BUS.publish({"event": "scopes_updated", "scopes": ds.scope_list(),
                             "categories": ds.CATEGORIES, "scout": ds.scout_status()})
                self.send_json({"scope": spec, "scout": ds.scout_status(),
                                "catalog": ds.scope_catalog()})
            elif path == "/api/curiosity":
                cfg = ds.curiosity_configure(payload)
                if payload.get("run") or payload.get("tick"):
                    meta = MANAGER.get_model(
                        payload.get("id") or payload.get("model_id")) if payload.get("id") else None
                    cfg = ds.curiosity_tick(
                        meta or {"virtual_params": payload.get("virtual_params"),
                                 "steps": payload.get("steps")},
                        bool(payload.get("online", False)), SCOPE_CACHE,
                        wait=bool(payload.get("wait")))
                self.send_json(cfg)
            elif path == "/api/scout/run":
                self.send_json({"scout": ds.start_scout(
                    payload.get("scopes") or [],
                    bool(payload.get("online", True)), SCOPE_CACHE),
                    "curiosity": ds.curiosity_status()})
            elif path == "/api/threads":
                model_id = payload.get("id") or payload.get("model_id")
                self.send_json(MANAGER.set_threads(model_id, payload))
            elif path == "/api/train/warmup" or (path.startswith("/api/models/") and path.endswith("/warmup")):
                model_id = payload.get("id") or payload.get("model_id")
                if not model_id and path.startswith("/api/models/"):
                    model_id = urllib.parse.unquote(path.split("/")[3])
                if not model_id:
                    self.error_json(400, "model id required")
                    return
                self.send_json(MANAGER.quick_warmup(model_id))
            elif path == "/api/train/start":
                model_id = payload.get("id") or payload.get("model_id")
                if not model_id:
                    self.error_json(400, "model id required")
                    return
                self.send_json(MANAGER.start_training(model_id, payload))
            elif path in ("/api/train/pause", "/api/train/resume", "/api/train/stop"):
                model_id = payload.get("id") or payload.get("model_id")
                if not model_id:
                    self.error_json(400, "model id required")
                    return
                if path.endswith("pause"):
                    self.send_json(MANAGER.pause(model_id))
                elif path.endswith("resume"):
                    self.send_json(MANAGER.resume(model_id, payload))
                else:
                    self.send_json(MANAGER.stop(model_id))
            elif path.startswith("/api/models/") and path.endswith("/move/preview"):
                model_id = urllib.parse.unquote(path.split("/")[3])
                self.send_json(MANAGER.preview_move(model_id, payload))
            elif path.startswith("/api/models/") and path.endswith("/move"):
                model_id = urllib.parse.unquote(path.split("/")[3])
                self.send_json(MANAGER.move_model(model_id, payload))
            elif path.startswith("/api/models/"):
                parts = path.split("/")
                if len(parts) == 5 and parts[1] == "api" and parts[2] == "models":
                    model_id = urllib.parse.unquote(parts[3])
                    action = parts[4]
                    if action == "rename":
                        self.send_json(MANAGER.rename(model_id, payload))
                    elif action == "expand":
                        self.send_json(MANAGER.expand_model(model_id, payload))
                    elif action in ("repack", "disk", "resize"):
                        self.send_json(MANAGER.repack_model(model_id, payload))
                    elif action == "scopes":
                        self.send_json(MANAGER.update_scopes(model_id, payload))
                    else:
                        self.error_json(404, "not found")
                else:
                    self.error_json(404, "not found")
            elif path == "/api/chat":
                self.send_json(MANAGER.chat(payload))
            elif path == "/api/dataset/load-starter":
                self.send_json({"text": starter_text(), "chars": len(starter_text())})
            else:
                self.error_json(404, "not found")
        except ValueError as e:
            self.error_json(400, str(e))
        except subprocess.TimeoutExpired:
            self.error_json(504, "operation timed out")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            log(traceback.format_exc())
            self.error_json(500, str(e))

    # ---------------- DELETE ----------------
    def do_DELETE(self) -> None:
        u = urllib.parse.urlparse(self.path)
        parts = u.path.split("/")
        if not self._authorized(u.path):
            return
        try:
            if len(parts) == 4 and parts[1] == "api" and parts[2] == "models":
                model_id = urllib.parse.unquote(parts[3])
                self.send_json(MANAGER.delete(model_id))
            else:
                self.error_json(404, "not found")
        except ValueError as e:
            self.error_json(400, str(e))
        except Exception:
            log(traceback.format_exc())
            self.error_json(500, "internal error")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    verbose = False


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"


def print_banner(host: str, port: int) -> None:
    local = f"http://127.0.0.1:{port}"
    phone = f"http://{lan_ip()}:{port}"
    print()
    print("  ╔══════════════════════════════════════════════════════════╗")
    print("  ║   A R K F O R G E                                        ║")
    print("  ║   Attention Routing Kernels · space-folded inference      ║")
    print("  ╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"   Dashboard : {local}")
    if host in ("0.0.0.0", "::"):
        print(f"   On phone  : {phone}   (same Wi-Fi)")
    else:
        print("   On phone  : re-run with --host 0.0.0.0")
    print(f"   Models    : {MODELS}")
    print()
    print("   Tip: click + New Model, pick a size and skills, then")
    print("        press Create & Start Training. Instant Demo is fastest.")
    print()
    try:
        import qrcode  # type: ignore
        qr = qrcode.QRCode(border=1)
        qr.add_data(local)
        qr.make(fit=True)
        qr.print_ascii(invert=True)
    except Exception:
        pass
    print("   Press Ctrl+C to stop.")
    print(flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="arkforge", description="ArkForge local server")
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--headless", action="store_true", help="do not open a browser")
    ap.add_argument("--no-open", action="store_true", help="do not open a browser")
    ap.add_argument("--home", default=str(DEFAULT_HOME), help="ArkForge data directory")
    ap.add_argument("--password", default=os.environ.get("ARKFORGE_PASSWORD", ""),
                    help="optional HTTP Basic password (needed when binding to LAN)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--version", action="store_true")
    args = ap.parse_args(argv)

    if args.version:
        core_ver = ""
        try:
            core_ver = subprocess.run([str(CORE), "--version"], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            pass
        print(f"arkforge {VERSION} (core {core_ver or 'not built'})")
        return 0

    configure(Path(args.home))
    global MANAGER, PASSWORD
    PASSWORD = str(args.password or "")
    if args.host not in ("127.0.0.1", "localhost", "::1") and not PASSWORD:
        log("warning: binding to a LAN address without --password exposes the model API")
    MANAGER = Manager()

    if not ensure_core_fresh():
        log(f"error: core binary missing at {CORE}")
        log("run: bash install.sh   (or make)")
        return 1

    httpd = Server((args.host, args.port), Handler)
    httpd.verbose = args.verbose
    print_banner(args.host, args.port)

    if not (args.headless or args.no_open):
        url = f"http://127.0.0.1:{args.port}"
        def _open():
            time.sleep(0.7)
            try:
                if shutil.which("termux-open-url"):
                    subprocess.Popen(["termux-open-url", url])
                else:
                    webbrowser.open(url)
            except Exception:
                pass
        threading.Thread(target=_open, daemon=True).start()

    try:
        httpd.serve_forever(poll_interval=0.4)
    except KeyboardInterrupt:
        print("\n  stopping…")
    finally:
        httpd.shutdown()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
