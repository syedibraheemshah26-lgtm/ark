"""v1.8.1 regressions: instant pause, live threads, safe cap, projected RLS."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import app  # noqa: E402

CORE = ROOT / "bin" / "arkforge-core"


class V181Tests(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="ark-v181-"))
        app.configure(self.home)
        self.mgr = app.Manager()
        app.MANAGER = self.mgr

    def tearDown(self):
        for mid in list(self.mgr.runs):
            try:
                self.mgr.stop(mid)
            except Exception:
                pass

    def test_threads_default_and_safe_cap(self):
        self.assertEqual(app.DEFAULT_THREADS,
                         max(1, min(2, app.CPU_MAX // 2 or 1)))
        old_mem = app._memory_info
        old_gpu = app.detect_gpu
        app._memory_info = lambda: (8192, 4096)
        app.detect_gpu = lambda: {"gpu_detected": False, "name": "",
                                  "backend": "cpu", "vram_total_mb": 0,
                                  "vram_free_mb": 0, "reason": "test"}
        try:
            info = app.hardware_info()
            self.assertTrue(info["safe_mode"])
            self.assertEqual(info["safe_max_ram_mb"], 768)
            self.assertLessEqual(info["target_ram_mb"], 768)
        finally:
            app._memory_info = old_mem
            app.detect_gpu = old_gpu

    def test_pause_is_under_100ms(self):
        meta = self.mgr.create_model({
            "name": "pause-latency", "target_params": "2B",
            "scopes": ["general_knowledge"], "online": False,
            "safe_mode": True, "ram_percent": 50,
            "gpu_enabled": False, "vram_percent": 60,
        })
        self.mgr.start_training(meta["id"], {
            "mode": "custom", "steps": 200, "ctx": 128, "loops": 4,
            "batch": 1, "lr": 0.02, "threads": 2, "hops": 16,
        })
        deadline = time.time() + 20
        while time.time() < deadline:
            if int(self.mgr.get_model(meta["id"]).get("steps") or 0) >= 1:
                break
            time.sleep(0.01)
        run = self.mgr._live_run(meta["id"])
        t0 = time.perf_counter()
        self.mgr.pause(meta["id"])
        while time.perf_counter() - t0 < 1.0:
            ev = run.last_event or {}
            if ev.get("event") == "paused":
                break
            time.sleep(0.005)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.1, f"pause took {elapsed * 1000:.1f} ms")
        steps = self.mgr.get_model(meta["id"]).get("steps")
        time.sleep(0.15)
        self.assertEqual(steps, self.mgr.get_model(meta["id"]).get("steps"))
        self.mgr.resume(meta["id"])
        time.sleep(0.1)
        self.mgr.stop(meta["id"])

    def test_2b_step_under_600ms(self):
        meta = self.mgr.create_model({
            "name": "speed-latency", "target_params": "2B",
            "scopes": ["general_knowledge"], "online": False,
            "safe_mode": True, "ram_percent": 50,
            "gpu_enabled": False, "vram_percent": 60,
        })
        self.mgr.start_training(meta["id"], {
            "mode": "custom", "steps": 5, "ctx": 128, "loops": 4,
            "batch": 1, "lr": 0.02, "threads": 2, "hops": 16,
        })
        deadline = time.time() + 30
        while time.time() < deadline:
            cur = self.mgr.get_model(meta["id"])
            if cur.get("status") in ("completed", "stopped", "failed"):
                break
            time.sleep(0.02)
        self.assertEqual(cur.get("status"), "completed", cur)
        elapsed = float(cur.get("elapsed") or 0)
        self.assertLess(elapsed / 5.0, 0.6, cur)

    def test_projected_rls_512_dim(self):
        if not CORE.exists():
            self.skipTest("core binary missing")
        model = self.home / "d512.arkmodel"
        tokens = self.home / "tokens.bin"
        raw = (ROOT / "data" / "starter_corpus.txt").read_bytes()[:4096]
        tokens.write_bytes(b"".join(struct.pack("<i", b % 256) for b in raw))
        subprocess.run([
            str(CORE), "create", "--out", str(model), "--d-model", "512",
            "--heads", "8", "--kv-heads", "2", "--ff", "1024",
            "--layers", "1", "--loops", "2", "--vocab", "256",
            "--max-seq", "64", "--quant", "int4", "--fp32-all",
        ], check=True, capture_output=True, text=True)
        out = subprocess.run([
            str(CORE), "train", "--model", str(model), "--tokens", str(tokens),
            "--steps", "5", "--ctx", "32", "--loops", "2", "--lr", "0.01",
            "--threads", "2", "--no-curriculum", "--wave", "0",
        ], check=True, capture_output=True, text=True).stdout
        events = [json.loads(line) for line in out.splitlines()
                  if line.strip().startswith("{")]
        steps = [e for e in events if e.get("event") == "step"]
        self.assertGreaterEqual(len(steps), 5)
        self.assertLess(steps[-1]["loss"], steps[0]["loss"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
