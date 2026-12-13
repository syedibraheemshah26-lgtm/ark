#!/usr/bin/env python3
"""ArkForge localhost server.

Standard library only: http.server + Server-Sent Events. It creates and
manages .arkmodel files, streams training telemetry, and serves the dashboard.
"""

from __future__ import annotations

import argparse
import json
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
import tokenizer as tokmod  # noqa: E402

VERSION = "1.0.0"
CORE = ROOT / "bin" / "arkforge-core"
WEB = ROOT / "web"
DEFAULT_HOME = Path(os.environ.get("ARKFORGE_HOME", str(Path.home() / ".arkforge")))
HOME = DEFAULT_HOME
MODELS = HOME / "models"
STARTER = ROOT / "data" / "starter_corpus.txt"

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
        "id": "deep", "label": "Deep Folded", "core": "deep",
        "virtual": "~10B", "disk": "~320 MB", "ram": "<220 MB",
        "blurb": "20 physical layers folded 8x. Maximum virtual depth, still streamed.",
        "vocab": 1024, "steps": 400, "ctx": 256, "loops": 1, "batch": 1,
        "lr": 0.02, "curriculum": True, "stage_steps": 100,
    },
}

_TOKENIZER_CACHE: dict[tuple[str, int], object] = {}
_TOKENIZER_LOCK = threading.Lock()


def log(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def configure(home: Path) -> None:
    global HOME, MODELS
    HOME = Path(home).expanduser().resolve()
    MODELS = HOME / "models"
    MODELS.mkdir(parents=True, exist_ok=True)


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
        self.status = "training"
        self.last_event: dict | None = None
        self._stop_requested = False
        self._last_meta_write = 0.0
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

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
                    meta["steps"] = ev.get("step", meta.get("steps", 0))
                    meta["tokens_trained"] = ev.get("tokens", meta.get("tokens_trained", 0))
                    meta["loss"] = ev.get("loss")
                    meta["ppl"] = ev.get("ppl")
                    meta["elapsed"] = ev.get("elapsed", meta.get("elapsed", 0))
                    meta["cur_loops"] = ev.get("loops", meta.get("cur_loops", 1))
                    meta["cur_ctx"] = ev.get("ctx", meta.get("cur_ctx", 256))
                    ram = float(ev.get("ram_mb") or 0)
                    meta["last_ram_mb"] = ram
                    meta["peak_ram_mb"] = max(float(meta.get("peak_ram_mb") or 0), ram)
                    meta["status"] = "training" if not self._stop_requested else "stopped"
                    now = time.time()
                    if now - self._last_meta_write > 1.5:
                        self._last_meta_write = now
                        atomic_json(MODELS / self.id / "meta.json", meta)
                elif ev.get("event") == "stage":
                    meta["cur_loops"] = ev.get("loops", meta.get("cur_loops", 1))
                    meta["cur_ctx"] = ev.get("ctx", meta.get("cur_ctx", 256))
                elif ev.get("event") in ("done", "stopped"):
                    meta["status"] = "completed" if ev["event"] == "done" else "stopped"
                    meta["steps"] = ev.get("steps", meta.get("steps", 0))
                    meta["tokens_trained"] = ev.get("tokens", meta.get("tokens_trained", 0))
                    meta["loss"] = ev.get("loss", meta.get("loss"))
                    meta["elapsed"] = ev.get("elapsed", meta.get("elapsed", 0))
                    meta["cur_loops"] = ev.get("loops", meta.get("cur_loops", 1))
                    meta["cur_ctx"] = ev.get("ctx", meta.get("cur_ctx", 256))
                elif ev.get("event") == "error":
                    meta["status"] = "failed"
                    meta["error"] = ev.get("message", "training error")
                BUS.publish(ev)
        except Exception:
            log(traceback.format_exc())

        rc = self.proc.wait()
        if meta.get("status") not in ("completed", "stopped", "failed"):
            meta["status"] = "failed" if rc not in (0, None) else "completed"
        if meta.get("status") == "training":
            meta["status"] = "completed"
        meta["finished_at"] = time.time()
        atomic_json(MODELS / self.id / "meta.json", meta)
        self.status = meta["status"]
        BUS.publish({
            "event": "run_finished", "id": self.id, "status": meta["status"],
            "loss": meta.get("loss"), "steps": meta.get("steps"),
            "tokens": meta.get("tokens_trained"), "elapsed": meta.get("elapsed"),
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
        if os.name == "posix":
            self.signal(signal.SIGCONT)
            self.signal(signal.SIGTERM)
        else:
            self.proc.terminate()


class Manager:
    def __init__(self) -> None:
        self.runs: dict[str, Run] = {}
        self.lock = threading.Lock()
        self.create_lock = threading.Lock()
        self._mark_orphans()

    def _mark_orphans(self) -> None:
        for d in MODELS.iterdir():
            if not d.is_dir():
                continue
            meta = read_json(d / "meta.json")
            if meta and meta.get("status") in ("training", "paused"):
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

    def create_model(self, payload: dict) -> dict:
        preset_id = payload.get("preset") or "tiny"
        if preset_id not in PRESETS:
            raise ValueError("unknown preset")
        preset = PRESETS[preset_id]
        custom = payload.get("custom") or {}
        name = (payload.get("name") or preset["label"]).strip()[:60]
        text = payload.get("text") or ""
        if not text.strip():
            text = starter_text()
        if len(text) > 4_000_000:
            text = text[:4_000_000]
        with self.create_lock:
            model_id = new_model_id(name)
            mdir = MODELS / model_id
            mdir.mkdir(parents=True, exist_ok=False)
            try:
                (mdir / "data.txt").write_text(text, encoding="utf-8")
                vocab_target = int(custom.get("vocab") or preset["vocab"])
                tok = self._get_tokenizer(text, vocab_target)
                tokmod.save_tokenizer(tok, str(mdir / "tokenizer.json"))
                ntok = tokmod.write_tokens(tok, text, str(mdir / "tokens.bin"))
                if ntok < 8:
                    raise ValueError("dataset is too small (need at least 8 tokens)")

                cmd = [
                    str(CORE), "create", "--out", str(mdir / "model.arkmodel"),
                    "--preset", preset["core"], "--vocab", str(tok.vocab_size),
                    "--seed", str(int(time.time() * 1000) % 2147483647),
                ]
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
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
                events = parse_event_lines(proc.stdout + "\n" + proc.stderr)
                created = next((e for e in events if e.get("event") == "created"), None)
                if not created or proc.returncode != 0:
                    err = next((e for e in events if e.get("event") == "error"), None)
                    raise RuntimeError((err or {}).get("message") or proc.stderr[-400:] or "model creation failed")

                info = core_info(mdir / "model.arkmodel")
                meta = {
                    "id": model_id,
                    "name": name,
                    "preset": preset_id,
                    "preset_label": preset["label"],
                    "created_at": time.time(),
                    "status": "ready",
                    "model_file": "model.arkmodel",
                    "data_file": "data.txt",
                    "tokens_file": "tokens.bin",
                    "tokenizer_file": "tokenizer.json",
                    "tokenizer_kind": getattr(tok, "kind", "byte"),
                    "vocab": tok.vocab_size,
                    "dataset_tokens": ntok,
                    "physical_params": created.get("physical_params", info.get("physical_params", 0)),
                    "virtual_params": created.get("virtual_params", info.get("virtual_params", 0)),
                    "disk_bytes": (mdir / "model.arkmodel").stat().st_size,
                    "quant": info.get("quant", "ternary"),
                    "layers": info.get("layers"),
                    "loops_max": info.get("loops_max", preset["loops"]),
                    "cur_loops": 1,
                    "cur_ctx": preset["ctx"],
                    "retention_target": info.get("retention_target", 0.1),
                    "steps": 0,
                    "tokens_trained": 0,
                    "elapsed": 0,
                    "loss": None,
                }
                atomic_json(mdir / "meta.json", meta)
                BUS.publish({"event": "model_created", "model": meta})
                return meta
            except Exception:
                shutil.rmtree(mdir, ignore_errors=True)
                raise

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
            preset = PRESETS.get(meta.get("preset"), PRESETS["tiny"])
            steps = int(payload.get("steps") or preset["steps"])
            ctx = int(payload.get("ctx") or preset["ctx"])
            loops = int(payload.get("loops") or preset["loops"])
            batch = int(payload.get("batch") or preset["batch"])
            lr = float(payload.get("lr") or preset["lr"])
            stage_steps = int(payload.get("stage_steps") or preset["stage_steps"])
            curriculum = payload.get("curriculum", preset["curriculum"])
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
            ]
            if not curriculum:
                cmd.append("--no-curriculum")
            meta["status"] = "training"
            meta["error"] = None
            atomic_json(MODELS / model_id / "meta.json", meta)
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
                start_new_session=(os.name == "posix"),
            )
            run = Run(model_id, proc, meta, payload)
            self.runs[model_id] = run
        BUS.publish({"event": "run_started", "id": model_id, "status": "training"})
        return {"id": model_id, "status": "training", "pid": proc.pid}

    def pause(self, model_id: str) -> dict:
        if os.name != "posix":
            raise ValueError("pause is only supported on POSIX systems")
        run = self._live_run(model_id)
        run.signal(signal.SIGSTOP)
        run.status = "paused"
        run.meta["status"] = "paused"
        atomic_json(MODELS / model_id / "meta.json", run.meta)
        BUS.publish({"event": "status", "id": model_id, "status": "paused"})
        return {"id": model_id, "status": "paused"}

    def resume(self, model_id: str) -> dict:
        run = self._live_run(model_id)
        run.signal(signal.SIGCONT)
        run.status = "training"
        run.meta["status"] = "training"
        atomic_json(MODELS / model_id / "meta.json", run.meta)
        BUS.publish({"event": "status", "id": model_id, "status": "training"})
        return {"id": model_id, "status": "training"}

    def stop(self, model_id: str) -> dict:
        run = self._live_run(model_id)
        run.stop()
        run.status = "stopped"
        return {"id": model_id, "status": "stopping"}

    def _live_run(self, model_id: str) -> Run:
        with self.lock:
            run = self.runs.get(model_id)
        if not run or run.proc.poll() is not None:
            raise ValueError("no active run for this model")
        return run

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
        cmd = [
            str(CORE), "generate",
            "--model", str(MODELS / model_id / meta.get("model_file", "model.arkmodel")),
            "--prompt-tokens", ",".join(str(i) for i in ids),
            "--max-tokens", str(max_new),
            "--temp", str(temp),
            "--top-k", str(top_k),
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
        kept = sum(1 for t in trace if t.get("total") and t.get("retained", 0) / t["total"] >= 0.5)
        total = len(trace) or 1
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
                })
            elif path == "/api/presets":
                self.send_json({"presets": list(PRESETS.values())})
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
                             "presets": list(PRESETS.values())})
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
        payload = self.read_json()
        try:
            if path == "/api/models/create":
                meta = MANAGER.create_model(payload)
                self.send_json(meta)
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
                    self.send_json(MANAGER.resume(model_id))
                else:
                    self.send_json(MANAGER.stop(model_id))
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
    print("   Tip: open the dashboard, pick Instant Demo, and press")
    print("        Create & Start Training. It finishes in seconds.")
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
    global MANAGER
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
