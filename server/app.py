#!/usr/bin/env python3
"""ArkForge localhost server.

Standard library only: http.server + Server-Sent Events. It creates and
manages .arkmodel files, streams training telemetry, and serves the dashboard.
"""

from __future__ import annotations

import argparse
import base64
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

VERSION = "1.4.0"
CORE = ROOT / "bin" / "arkforge-core"
WEB = ROOT / "web"
DEFAULT_HOME = Path(os.environ.get("ARKFORGE_HOME", str(Path.home() / ".arkforge")))
HOME = DEFAULT_HOME
MODELS = HOME / "models"
SCOPE_CACHE = HOME / "scope_cache"
STARTER = ROOT / "data" / "starter_corpus.txt"
CPU_MAX = max(1, os.cpu_count() or 1)
DEFAULT_THREADS = max(1, min(4, CPU_MAX // 2 or 1))
PASSWORD = ""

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
    global HOME, MODELS, SCOPE_CACHE
    HOME = Path(home).expanduser().resolve()
    MODELS = HOME / "models"
    SCOPE_CACHE = HOME / "scope_cache"
    MODELS.mkdir(parents=True, exist_ok=True)
    SCOPE_CACHE.mkdir(parents=True, exist_ok=True)
    ds.configure(HOME)


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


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
    return f"{slugify(name)}-{int(time.time() * 1000) % 0xFFFFFF:06x}"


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
    path = MODELS / meta["id"] / meta.get("tokenizer_file", "tokenizer.json")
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
        self.dir = MODELS / model_id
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
        scout_now = ds.scout_status()
        if scout_now.get("active"):
            meta["scout"] = scout_now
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
        meta["status"] = "training" if not self._stop_requested else "stopping"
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

                if ev.get("event") == "step":
                    self._on_step(ev)
                elif ev.get("event") == "stage":
                    meta["cur_loops"] = ev.get("loops", meta.get("cur_loops", 1))
                    meta["cur_ctx"] = ev.get("ctx", meta.get("cur_ctx", 256))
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
        try:
            (self.dir / name).write_text(str(time.time()), encoding="utf-8")
        except Exception:
            pass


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
        self._mark_orphans()

    def _mark_orphans(self) -> None:
        for d in MODELS.iterdir():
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
        if not MODELS.exists():
            return out
        for d in MODELS.iterdir():
            if not d.is_dir():
                continue
            meta = read_json(d / "meta.json")
            if not meta:
                continue
            with self.lock:
                run = self.runs.get(meta.get("id"))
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
        d = MODELS / model_id
        meta = read_json(d / "meta.json")
        if not meta:
            return None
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
        preset_id = payload.get("preset") or "tiny"
        target_raw = payload.get("target_params")
        scopes = ds.normalize_scopes(payload.get("scopes") or [])
        custom_text = payload.get("text") or payload.get("custom_text") or ""
        online = bool(payload.get("online"))
        sized = target_raw is not None or preset_id not in PRESETS or preset_id in ("custom", "sized") or bool(scopes)

        if len(custom_text) > 4_000_000:
            custom_text = custom_text[:4_000_000]

        with self.create_lock:
            if sized:
                if target_raw is None:
                    target_raw = 1_000_000 if preset_id == "tiny" else 500_000_000
                shape = sizing.estimate_shape(target_raw)
                target = int(shape["target_params"])
                if not scopes and not custom_text.strip():
                    scopes = ["general_knowledge"]
                text, data_info = ds.build_corpus(scopes, custom_text, online, SCOPE_CACHE)
                if not text.strip():
                    text = starter_text()
                    data_info = {"scopes": scopes, "chars": len(text), "sources": {}, "online": online}
                name = (payload.get("name") or f"{shape['target_label']} model").strip()[:60]
                vocab_target = int(payload.get("vocab") or shape["vocab"])
                tok = self._get_tokenizer(text, vocab_target)
                quant = shape["quant"]
                train_defaults = {
                    "ctx": min(int(shape.get("start_ctx") or 64), int(shape["max_seq"])),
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
            mdir = MODELS / model_id
            mdir.mkdir(parents=True, exist_ok=False)
            try:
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
                preset_label = shape["label"] if sized else PRESETS[preset_id]["label"]
                meta = {
                    "id": model_id,
                    "name": name,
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
                    "cur_loops": 1,
                    "cur_ctx": train_defaults["ctx"],
                    "retention_target": info.get("retention_target", 0.1),
                    "active_hops": int(train_defaults.get("hops") or sizing.DEFAULT_HOPS),
                    "default_hops": int(train_defaults.get("hops") or sizing.DEFAULT_HOPS),
                    "max_active_hops": int(info.get("max_active_hops") or sizing.MAX_ACTIVE_HOPS),
                    "tile_mezo": True,
                    "mezo_k": int(info.get("mezo_k") or 4),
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
                }
                atomic_json(mdir / "meta.json", meta)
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
            "tile_mezo": True,
            "mezo_k": 4,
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
        atomic_json(MODELS / model_id / "meta.json", meta)
        try:
            (MODELS / model_id / "threads.cfg").write_text(str(threads), encoding="utf-8")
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
            loops = min(int(payload.get("loops") or 1), int(meta.get("loops_max") or 1))
            batch = int(pick("batch", 1))
            lr = float(pick("lr", 0.0005))
            stage_steps = int(pick("stage_steps", 100))
            curriculum = bool(pick("curriculum", False))
            threads = max(1, min(CPU_MAX, int(pick("threads", DEFAULT_THREADS) or DEFAULT_THREADS)))
            hops = max(1, min(sizing.MAX_ACTIVE_HOPS, int(pick("hops", sizing.DEFAULT_HOPS) or sizing.DEFAULT_HOPS)))
            start_step = int(meta.get("steps") or 0)

            for flag in ("pause.flag", "stop.flag"):
                try:
                    (MODELS / model_id / flag).unlink()
                except FileNotFoundError:
                    pass

            threads_cfg = MODELS / model_id / "threads.cfg"
            try:
                threads_cfg.write_text(str(threads), encoding="utf-8")
            except OSError:
                pass
            cmd = [
                str(CORE), "train",
                "--model", str(MODELS / model_id / meta.get("model_file", "model.arkmodel")),
                "--tokens", str(MODELS / model_id / meta.get("tokens_file", "tokens.bin")),
                "--steps", str(max(1, steps)),
                "--batch", str(max(1, batch)),
                "--ctx", str(max(8, ctx)),
                "--loops", str(max(1, loops)),
                "--lr", str(lr),
                "--seed", str(int(time.time() * 1000) % 2147483647),
                "--stage-steps", str(max(1, stage_steps)),
                "--start-step", str(start_step),
                "--threads", str(threads),
                "--threads-cfg", str(threads_cfg),
                "--hops", str(hops),
                "--pause-flag", str(MODELS / model_id / "pause.flag"),
                "--stop-flag", str(MODELS / model_id / "stop.flag"),
            ]
            if not curriculum:
                cmd.append("--no-curriculum")
            if target_loss:
                cmd += ["--target-loss", str(target_loss)]

            meta["status"] = "training"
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
            meta["eta_sec"] = None
            if mode == "continuous":
                meta["progress"] = 0.0
            atomic_json(MODELS / model_id / "meta.json", meta)
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
                start_new_session=(os.name == "posix"),
            )
            run = Run(model_id, proc, meta, payload)
            self.runs[model_id] = run
        BUS.publish({
            "event": "run_started", "id": model_id, "status": "training",
            "target_steps": target_steps, "mode": mode, "progress": meta.get("progress"),
        })
        return {
            "id": model_id, "status": "training", "pid": proc.pid,
            "target_steps": target_steps, "mode": mode, "steps": steps,
        }

    def pause(self, model_id: str) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        if meta.get("status") == "paused":
            return {"id": model_id, "status": "paused"}
        run = self._live_run(model_id)
        run._pause_requested = True
        run._write_flag("pause.flag")
        if os.name == "posix":
            run.signal(signal.SIGCONT)
        run.status = "pausing"
        run.meta["status"] = "pausing"
        atomic_json(MODELS / model_id / "meta.json", run.meta)
        BUS.publish({"event": "status", "id": model_id, "status": "pausing"})
        return {"id": model_id, "status": "pausing"}

    def resume(self, model_id: str, payload: dict | None = None) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        with self.lock:
            run = self.runs.get(model_id)
        if run and run.proc.poll() is None:
            raise ValueError("model is already training")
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
            atomic_json(MODELS / model_id / "meta.json", meta)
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
        atomic_json(MODELS / model_id / "meta.json", meta)
        BUS.publish({"event": "status", "id": model_id, "status": "stopping"})
        return {"id": model_id, "status": "stopping"}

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
        scopes = ds.normalize_scopes(payload.get("scopes") or [])
        if not scopes and not (payload.get("text") or payload.get("custom_text")):
            scopes = ["general_knowledge"]
        custom_text = payload.get("text") or payload.get("custom_text") or ""
        online = bool(payload.get("online"))
        text, info = ds.build_corpus(scopes, custom_text, online, SCOPE_CACHE)
        if not text.strip():
            raise ValueError("select at least one scope or provide custom text")
        ntok = self._write_dataset(MODELS / model_id, meta, text)
        meta["scopes"] = scopes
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
        atomic_json(MODELS / model_id / "meta.json", meta)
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
            [str(CORE), "expand", "--model", str(MODELS / model_id / meta.get("model_file", "model.arkmodel")),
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
        atomic_json(MODELS / model_id / "meta.json", meta)
        BUS.publish({"event": "model_updated", "model": meta})
        return meta

    def rename(self, model_id: str, payload: dict) -> dict:
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        name = str(payload.get("name") or "").strip()[:60]
        if not name:
            raise ValueError("name required")
        meta["name"] = name
        atomic_json(MODELS / model_id / "meta.json", meta)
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
        d = MODELS / model_id
        if not d.exists():
            raise ValueError("model not found")
        shutil.rmtree(d)
        BUS.publish({"event": "model_deleted", "id": model_id})
        return {"id": model_id, "deleted": True}

    def chat(self, payload: dict) -> dict:
        model_id = payload.get("id") or payload.get("model_id")
        if not model_id:
            raise ValueError("model id required")
        meta = self.get_model(model_id)
        if not meta:
            raise ValueError("model not found")
        tok = load_tokenizer_for(meta)
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            prompt = "The"
        ids = tok.encode(prompt)
        if not ids:
            ids = [32]
        ids = ids[-512:]
        max_new = max(1, min(512, int(payload.get("max_tokens") or 48)))
        temp = max(0.05, min(2.0, float(payload.get("temperature") or 0.8)))
        top_k = max(1, min(tok.vocab_size, int(payload.get("top_k") or 40)))
        hops = max(1, min(sizing.MAX_ACTIVE_HOPS, int(payload.get("hops") or meta.get("active_hops") or sizing.DEFAULT_HOPS)))
        cmd = [
            str(CORE), "generate",
            "--model", str(MODELS / model_id / meta.get("model_file", "model.arkmodel")),
            "--prompt-tokens", ",".join(str(i) for i in ids),
            "--max-tokens", str(max_new),
            "--temp", str(temp),
            "--top-k", str(top_k),
            "--hops", str(hops),
            "--seed", str(int(time.time() * 1000) % 2147483647),
            "--trace",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        events = parse_event_lines(proc.stdout)
        ev = next((e for e in reversed(events) if e.get("event") == "generated"), None)
        if not ev:
            err = next((e for e in events if e.get("event") == "error"), None)
            raise RuntimeError((err or {}).get("message") or "generation failed")
        out_tokens = [int(t) for t in ev.get("tokens", [])]
        trace = ev.get("trace") or []
        text = tok.decode(out_tokens)
        pieces = [tok.token_text(i) for i in ids]
        kept = sum(int(t.get("retained", 0)) for t in trace)
        total = sum(int(t.get("total", 0)) for t in trace) or 1
        return {
            "id": model_id,
            "prompt": prompt,
            "prompt_tokens": ids,
            "prompt_pieces": pieces,
            "trace": trace,
            "tokens": out_tokens,
            "text": text,
            "retention": kept / total,
            "loops": ev.get("loops", meta.get("cur_loops", 1)),
            "active_hops": ev.get("hops", hops),
            "ram_mb": ev.get("ram_mb", 0),
            "status": meta.get("status"),
        }


MANAGER: Manager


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
            elif path == "/api/health":
                self.send_json({
                    "ok": True, "version": VERSION, "core": str(CORE),
                    "core_present": CORE.exists(), "home": str(HOME),
                    "cpu_threads": CPU_MAX, "threads": DEFAULT_THREADS,
                    "tile_mezo": True, "mezo_k": 4, "tile_refresh": 1,
                    "max_active_hops": sizing.MAX_ACTIVE_HOPS,
                    "max_virtual_params": sizing.MAX_TARGET,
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
            elif path == "/api/scout":
                self.send_json({"scout": ds.scout_status()})
            elif path == "/api/estimate":
                q = urllib.parse.parse_qs(u.query)
                target = q.get("target", q.get("params", q.get("target_params", ["500000000"])))[0]
                self.send_json(sizing.estimate_shape(target))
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
                        f = MODELS / model_id / meta.get("model_file", "model.arkmodel")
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
            if path == "/api/models/create":
                meta = MANAGER.create_model(payload)
                self.send_json(meta)
            elif path == "/api/estimate":
                self.send_json(sizing.estimate_shape(payload.get("target_params") or payload.get("params") or 500_000_000))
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
            elif path == "/api/scout/run":
                self.send_json({"scout": ds.start_scout(
                    payload.get("scopes") or [],
                    bool(payload.get("online", True)), SCOPE_CACHE)})
            elif path == "/api/threads":
                model_id = payload.get("id") or payload.get("model_id")
                self.send_json(MANAGER.set_threads(model_id, payload))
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
            elif path.startswith("/api/models/"):
                parts = path.split("/")
                if len(parts) == 5 and parts[1] == "api" and parts[2] == "models":
                    model_id = urllib.parse.unquote(parts[3])
                    action = parts[4]
                    if action == "rename":
                        self.send_json(MANAGER.rename(model_id, payload))
                    elif action == "expand":
                        self.send_json(MANAGER.expand_model(model_id, payload))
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

    if not CORE.exists():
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
