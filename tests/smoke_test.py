#!/usr/bin/env python3
"""End-to-end smoke test for ArkForge.

Creates a tiny model through the HTTP API, trains it for 20 MeZO steps on the
starter corpus, verifies the .arkmodel file and RAM bound, then generates text
and checks the Ark X-Ray trace.
"""

from __future__ import annotations

import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "arkforge-core"
SERVER = ROOT / "server" / "app.py"


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def req(url: str, method: str = "GET", body: dict | None = None, timeout: float = 120.0):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, raw
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def jreq(url: str, method: str = "GET", body: dict | None = None, timeout: float = 120.0):
    status, raw = req(url, method, body, timeout)
    try:
        obj = json.loads(raw.decode())
    except Exception:
        obj = {"raw": raw.decode(errors="replace")}
    if status >= 400:
        raise RuntimeError(f"{method} {url} -> {status}: {obj}")
    return obj


def wait_health(base: str, proc: subprocess.Popen, timeout: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("server exited during startup")
        try:
            jreq(base + "/api/health", timeout=2)
            return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError("server did not become healthy")


def main() -> int:
    if not CORE.exists():
        print("core binary missing; running make…")
        subprocess.run(["make"], cwd=ROOT, check=True)

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    home = tempfile.mkdtemp(prefix="arkforge-smoke-")
    env = dict(os.environ)
    env["ARKFORGE_HOME"] = home
    log_path = Path(home) / "server.log"
    log = open(log_path, "w")
    proc = subprocess.Popen(
        [sys.executable, str(SERVER), "--port", str(port), "--headless", "--home", home],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, text=True,
    )

    try:
        wait_health(base, proc)
        print("✓ server healthy")

        # SSE endpoint should immediately emit a snapshot.
        got = ""
        with urllib.request.urlopen(base + "/api/events", timeout=5) as sse:
            for _ in range(12):
                line = sse.readline().decode(errors="replace")
                if line.startswith("data:"):
                    got = line
                    break
        assert got, "SSE did not emit a snapshot"
        print("✓ SSE stream emits snapshot")

        meta = jreq(base + "/api/models/create", "POST", {
            "name": "Smoke Test", "preset": "tiny",
        })
        mid = meta["id"]
        assert meta["virtual_params"] >= meta["physical_params"] > 0
        assert meta["disk_bytes"] > 1024
        assert meta["dataset_tokens"] > 100
        model_path = Path(home) / "models" / mid / "model.arkmodel"
        assert model_path.exists() and model_path.stat().st_size == meta["disk_bytes"]
        print(f"✓ created {mid}: {meta['physical_params']:,} physical / "
              f"{meta['virtual_params']:,} virtual, {meta['disk_bytes']/1024:.0f} KB")

        jreq(base + "/api/train/start", "POST", {
            "id": mid, "steps": 20, "ctx": 64, "loops": 1, "batch": 1,
            "lr": 0.001, "curriculum": False, "stage_steps": 40,
        })
        print("✓ training started (20 steps)")

        t0 = time.time()
        final = None
        while time.time() - t0 < 180:
            m = jreq(base + f"/api/models/{mid}")
            if m.get("status") in ("completed", "stopped", "failed"):
                final = m
                break
            time.sleep(0.15)
        if final is None:
            raise RuntimeError("training did not finish within 180s")
        assert final["status"] == "completed", f"training status: {final.get('status')} {final.get('error')}"
        assert int(final.get("steps") or 0) >= 20, "did not record 20 steps"
        assert int(final.get("tokens_trained") or 0) > 0
        loss = final.get("loss")
        assert loss is not None and math.isfinite(float(loss)), "loss is not finite"
        peak = float(final.get("peak_ram_mb") or final.get("last_ram_mb") or 0)
        assert peak < 300, f"engine RAM bound exceeded: {peak} MB"
        print(f"✓ trained 20 steps · loss {float(loss):.4f} · "
              f"peak engine RAM {peak:.1f} MB")

        chat = jreq(base + "/api/chat", "POST", {
            "id": mid, "prompt": "The lantern keeper",
            "max_tokens": 16, "temperature": 0.8, "top_k": 40,
        })
        assert isinstance(chat.get("text"), str)
        assert isinstance(chat.get("tokens"), list)
        assert len(chat.get("prompt_pieces", [])) == len(chat.get("prompt_tokens", []))
        assert len(chat.get("trace", [])) == len(chat.get("prompt_tokens", []))
        assert chat.get("loops", 0) >= 1
        print(f"✓ generated {len(chat['tokens'])} tokens · "
              f"X-Ray trace {len(chat['trace'])} prompt positions · "
              f"retention {100*float(chat.get('retention', 0)):.1f}%")

        info = jreq(base + "/api/models")
        assert any(m["id"] == mid for m in info["models"])
        print("✓ model appears in zoo")

        print("\nSMOKE TEST PASS")
        return 0
    except Exception as e:
        print(f"\nSMOKE TEST FAIL: {e}", file=sys.stderr)
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            pass
        try:
            tail = log_path.read_text(errors="replace")[-4000:]
            print("\n--- server log tail ---\n" + tail, file=sys.stderr)
        except Exception:
            pass
        return 1
    finally:
        try:
            if proc.poll() is None:
                if os.name == "posix":
                    proc.send_signal(signal.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        log.close()


if __name__ == "__main__":
    sys.exit(main())
