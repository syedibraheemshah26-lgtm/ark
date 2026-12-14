#!/usr/bin/env python3
"""Focused regression tests for the v1.8 performance/UX pass."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

import sizing  # noqa: E402

CORE = ROOT / "bin" / "arkforge-core"


class SizingTests(unittest.TestCase):
    def test_2b_frontier_is_3_3t(self):
        h = sizing.frontier_horizon(2_000_000_000)
        self.assertGreaterEqual(h["tokens"], 3_250_000_000_000)
        self.assertLessEqual(h["tokens"], 3_350_000_000_000)
        self.assertTrue(h["label"].startswith("3.3"))

    def test_2b_auto_train_defaults(self):
        shape = sizing.estimate_shape("2B")
        self.assertEqual(shape["start_loops"], 4)
        self.assertEqual(shape["start_ctx"], 128)


class FastCreateTests(unittest.TestCase):
    def test_2b_create_is_instant(self):
        shape = sizing.estimate_shape("2B")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "probe.arkmodel"
            cmd = [
                str(CORE), "create", "--out", str(out), "--vocab", str(shape["vocab"]),
                "--seed", "7", "--d-model", str(shape["d_model"]),
                "--heads", str(shape["heads"]), "--kv-heads", str(shape["kv_heads"]),
                "--ff", str(shape["ff"]), "--layers", str(shape["layers"]),
                "--loops", str(shape["loops"]), "--max-seq", str(shape["max_seq"]),
                "--quant", "ternary",
            ]
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            elapsed = time.time() - t0
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertLess(elapsed, 2.0, f"2B create took {elapsed:.2f}s")
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 500_000)
            info = subprocess.run([str(CORE), "info", "--model", str(out)],
                                  capture_output=True, text=True, timeout=15)
            self.assertEqual(info.returncode, 0, info.stderr)
            self.assertIn("virtual_params", info.stdout)


class UiRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        cls.css = (ROOT / "web" / "style.css").read_text(encoding="utf-8")
        cls.js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")

    def test_canvas_charts(self):
        self.assertIn('<canvas id="lossChart"', self.html)
        self.assertIn('getContext("2d")', self.js)
        self.assertIn("requestAnimationFrame", self.js)

    def test_no_expensive_blur_or_contrast_bug(self):
        self.assertNotIn("backdrop-filter", self.css)
        self.assertIn("background: #141923", self.css)
        self.assertIn("color: #f1f5f9", self.css)

    def test_advanced_controls_are_collapsed(self):
        self.assertIn("Advanced / Expert Tuning", self.html)
        self.assertIn('id="newSafeMode"', self.html)
        self.assertIn('id="newRamPercent"', self.html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
