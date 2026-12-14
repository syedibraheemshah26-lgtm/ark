#!/usr/bin/env python3
"""Directive benchmark: 50M virtual model, 10 steps, 64 tokens, CPU only."""
from __future__ import annotations

import json
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
import tokenizer as tokmod  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def jreq(url: str, method: str = "GET", body=None, timeout: float = 300.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_status(base: str, mid: str, wanted: set[str], timeout: float = 300.0) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        last = jreq(base + "/api/models/" + mid)
        if last.get("status") in wanted:
            return last
        time.sleep(0.1)
    raise AssertionError(f"timeout waiting for {wanted}: {last}")


def main() -> int:
    home = Path(tempfile.mkdtemp(prefix="arkbench-"))
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log = (home / "server.log").open("w")
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "server" / "app.py"), "--headless",
         "--port", str(port), "--home", str(home)],
        cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                if jreq(base + "/api/health", timeout=2).get("ok"):
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise AssertionError("server did not become healthy")

        model = jreq(base + "/api/models/create", "POST", {
            "name": "50M Speed Probe",
            "target_params": "50M",
            "scopes": ["general_knowledge"],
            "vocab": 2048,
            "threads": 4,
            "hops": 16,
        })
        assert model["virtual_params"] >= 45_000_000, model
        assert model["disk_bytes"] > 0, model
        loops = max(1, int(model.get("loops_max") or 1))

        started = time.time()
        jreq(base + "/api/train/start", "POST", {
            "id": model["id"], "mode": "continuous", "steps": 10,
            "ctx": 64, "loops": loops, "batch": 1, "lr": 0.02,
            "stage_steps": 100, "threads": 4, "hops": 16,
        })
        done = wait_status(base, model["id"], {"completed", "failed"}, 300)
        wall = time.time() - started
        assert done.get("status") == "completed", done
        assert int(done.get("steps") or 0) == 10, done
        elapsed = float(done.get("elapsed") or wall)
        per_step = elapsed / 10.0
        assert per_step < 0.8, f"step too slow: {per_step:.3f}s"
        assert float(done.get("peak_ram_mb") or 0) < 150, done
        assert int(done.get("wave_jolts") or 0) > 0, done
        assert int(done.get("wave_tiles") or 0) >= 2, done
        assert int(done.get("ef_flips") or 0) > 0, done
        assert int(done.get("wave_forward_pulses") or 0) > 0, done
        assert int(done.get("wave_backward_pulses") or 0) > 0, done
        assert int(done.get("wave_bins") or 0) == 8, done
        assert float(done.get("wave_bin_spread") or 0) > 0.0, done
        assert int(done.get("ff_subchunks") or 0) > 0, done

        hist = [float(v) for _, v in (done.get("loss_history") or [])]
        assert len(hist) >= 10, hist
        assert hist[-1] <= hist[0] - 0.05, hist

        model_path = Path(done["dir"]) / done.get("model_file", "model.arkmodel")
        assert model_path.exists() and model_path.stat().st_size > 1024

        for prompt in ("Hello", "The lantern keeper"):
            chat = jreq(base + "/api/chat", "POST", {
                "id": model["id"], "prompt": prompt, "max_tokens": 16,
            })
            text = str(chat.get("text") or "")
            assert text and " " in text and "\ufffd" not in text, (prompt, text)

        sample = "Hello world.\nSecond line keeps  spaces and punctuation!"
        for tok in (tokmod.train_tokenizer(sample * 80, 2048),
                    tokmod.train_tokenizer(sample * 80, 256)):
            assert tok.decode(tok.encode(sample)) == sample, (tok.kind, sample)

        print(f"PASS 50M: {done.get('virtual_label')} virtual · "
              f"{model['disk_bytes']/1024/1024:.2f} MB disk · "
              f"{per_step:.3f}s/step ({done.get('tok_s')} tok/s) · "
              f"{done.get('peak_ram_mb')} MB peak RAM · "
              f"loss {hist[0]:.3f} -> {hist[-1]:.3f} · "
              f"{done.get('wave_jolts')} jolts / "
              f"{done.get('ef_flips')} EF flips · "
              f"f/b {done.get('wave_forward_pulses')}/{done.get('wave_backward_pulses')} · "
              f"ff {done.get('ff_skipped')}/{done.get('ff_subchunks')}")
        return 0
    except Exception as exc:
        print(f"FAIL 50M benchmark: {exc}", file=sys.stderr)
        log.flush()
        print("--- server log tail ---", file=sys.stderr)
        print((home / "server.log").read_text(errors="replace")[-3000:], file=sys.stderr)
        return 1
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
