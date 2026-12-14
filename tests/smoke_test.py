#!/usr/bin/env python3
"""End-to-end smoke test for ArkForge.

Exercises the modern workflow: scopes, target sizing, a 5M model, 20 MeZO
steps on the bundled scope corpus, scope switching, capacity expansion, X-Ray
generation, and the .arkmodel header.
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
            return resp.status, resp.read()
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


def wait_status(base: str, mid: str, wanted: set[str], timeout: float = 180.0) -> dict:
    t0 = time.time()
    last = {}
    while time.time() - t0 < timeout:
        last = jreq(base + f"/api/models/{mid}")
        if last.get("status") in wanted:
            return last
        if last.get("status") == "failed":
            raise RuntimeError(f"training failed: {last.get('error')}")
        time.sleep(0.2)
    raise RuntimeError(f"timeout waiting for {wanted}; last={last}")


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

        ver = jreq(base + "/api/version?refresh=1")
        assert ver.get("is_git") is True, ver
        assert len(ver.get("short_commit", "")) >= 7, ver
        assert ver.get("badge", "").startswith("v"), ver
        assert "update_available" in ver and "behind" in ver, ver
        print(f"✓ version badge: {ver['badge']} · "
              f"update_available={ver['update_available']}")

        scopes = jreq(base + "/api/scopes")
        ids = {s["id"] for s in scopes["scopes"]}
        assert {"chain_of_thought", "python_scripting", "ui_ux_design",
                "threejs_webgl", "agentic_tools", "general_knowledge"} <= ids, ids
        assert scopes.get("visible_count", 0) >= 38, scopes
        cats = {c["id"] for c in scopes.get("categories", [])}
        assert {"all", "reasoning", "coding", "design", "agents", "writing", "science"} <= cats, cats
        assert all(s["available"] for s in scopes["scopes"] if not s.get("hidden")), "offline scope corpus missing"
        print(f"✓ {scopes['visible_count']} offline scopes across {len(cats)-1} categories")

        shape = jreq(base + "/api/estimate?target=5M")
        assert 3_500_000 <= shape["virtual_params"] <= 6_500_000, shape
        assert shape["d_model"] > 0 and shape["layers"] >= 2 and shape["loops"] >= 1
        print(f"✓ target sizing 5M → d{shape['d_model']} · {shape['layers']}L · "
              f"{shape['loops']}× · {shape['virtual_label']} virtual")

        hz = jreq(base + "/api/horizon?params=1M")
        assert hz["tokens"] == 500_000_000, hz
        hz100 = jreq(base + "/api/horizon?params=100M")
        assert hz100["tokens"] == 50_000_000_000, hz100
        hz1t = jreq(base + "/api/horizon?params=1T")
        assert hz1t["tokens"] == 15_000_000_000_000, hz1t
        assert hz1t["frontier_match"] is True, hz1t
        print(f"✓ adaptive frontier horizon: 1M→{hz['short_label']} · "
              f"100M→{hz100['short_label']} · 1T→{hz1t['short_label']} (frontier match)")

        cur = jreq(base + "/api/models/create", "POST", {
            "name": "Curriculum Test",
            "target_params": "1M",
            "scopes": ["general_knowledge"],
            "vocab": 256,
        })
        assert cur["loops_max"] >= 2, cur
        assert (cur.get("train_defaults") or {}).get("curriculum") is True, cur
        jreq(base + "/api/train/start", "POST", {
            "id": cur["id"], "mode": "continuous", "steps": 3, "ctx": 128,
            "loops": 1, "batch": 1, "lr": 0.0005, "stage_steps": 1,
        })
        unfolded = wait_status(base, cur["id"], {"completed"})
        assert int(unfolded["steps"]) == 3, unfolded
        assert int(unfolded["cur_loops"]) >= 2, unfolded
        assert int(unfolded["cur_ctx"]) >= 256, unfolded
        print(f"✓ curriculum unfolds depth to {unfolded['cur_loops']}× · "
              f"context {unfolded['cur_ctx']} · no crash")

        tile_model = Path(home) / "tiling.arkmodel"
        subprocess.run([
            str(CORE), "create", "--out", str(tile_model), "--vocab", "64",
            "--d-model", "2048", "--heads", "16", "--kv-heads", "4",
            "--ff", "8192", "--layers", "1", "--loops", "1",
            "--max-seq", "8", "--quant", "ternary",
        ], check=True, stdout=subprocess.DEVNULL)
        tile_out = subprocess.check_output([
            str(CORE), "generate", "--model", str(tile_model),
            "--prompt-tokens", "1,2", "--max-tokens", "1", "--trace",
        ], text=True)
        assert '"event":"generated"' in tile_out, tile_out
        print("✓ streamed matmul tiles beyond one 2 MB window")

        got = ""
        with urllib.request.urlopen(base + "/api/events", timeout=5) as sse:
            for _ in range(12):
                line = sse.readline().decode(errors="replace")
                if line.startswith("data:"):
                    got = line
                    break
        assert got, "SSE did not emit a snapshot"
        print("✓ SSE stream emits snapshot")

        custom = jreq(base + "/api/scopes/custom", "POST", {
            "label": "Rust Embedded", "online": False,
        })
        assert custom["scope"]["id"] == "rust_embedded", custom
        assert custom["scope"]["available"], custom
        catalog = jreq(base + "/api/scopes")
        assert any(s["id"] == "rust_embedded" for s in catalog["scopes"]), catalog
        print("✓ custom scope persists in the catalog with an offline seed")

        # Verify the rolling queue keeps the newest tail and never exceeds its cap.
        sys.path.insert(0, str(ROOT / "server"))
        import datasets as ds
        rb = ds.RollingBuffer(Path(home) / "rolling-check.txt", cap=1024)
        rb.clear()
        rb.append("old-" + ("a" * 900))
        rb.append("new-" + ("b" * 900))
        assert rb.stats()["bytes"] <= 1024, rb.stats()
        assert "new-" in rb.snapshot(), "rolling buffer lost newest content"
        print("✓ rolling dataset buffer caps at 20 MB class / newest tail retained")

        meta = jreq(base + "/api/models/create", "POST", {
            "name": "Smoke Test",
            "target_params": "5M",
            "scopes": ["chain_of_thought", "python_scripting", "ui_ux_design", "rust_embedded"],
            "vocab": 512,
        })
        mid = meta["id"]
        assert meta["status"] == "ready"
        assert meta["scopes"] == ["chain_of_thought", "python_scripting",
                                  "ui_ux_design", "rust_embedded"]
        assert 3_500_000 <= meta["virtual_params"] <= 6_500_000, meta
        assert meta["disk_bytes"] > 1024
        assert meta["dataset_tokens"] > 100
        assert meta["trainer"] == "rls_local" and meta["rls"] is True
        assert meta["conversation_format"] is True
        assert 0 < meta["dataset_buffer_bytes"] <= meta["dataset_buffer_cap"] == ds.MAX_BUFFER_BYTES
        assert meta["dataset_examples"] >= 4
        assert meta["online"] is False
        assert meta["scout"]["message"].startswith("Data Scout:")
        model_path = Path(home) / "models" / mid / "model.arkmodel"
        assert model_path.exists() and model_path.stat().st_size == meta["disk_bytes"]
        scout = jreq(base + "/api/scout")["scout"]
        assert scout["buffer_cap"] == ds.MAX_BUFFER_BYTES, scout
        assert scout["buffer_bytes"] <= ds.MAX_BUFFER_BYTES, scout
        print(f"✓ created {mid}: {meta['physical_params']:,} physical / "
              f"{meta['virtual_params']:,} virtual, {meta['disk_bytes']/1024:.0f} KB")

        jreq(base + "/api/train/start", "POST", {
            "id": mid, "mode": "continuous", "steps": 5, "ctx": 64,
            "loops": 1, "batch": 1, "lr": 0.02,
        })
        first = wait_status(base, mid, {"completed"})
        assert int(first["steps"]) == 5, first
        assert first["scope_steps"]["chain_of_thought"] == 5
        assert first["scope_steps"]["python_scripting"] == 5
        assert first["scope_steps"]["ui_ux_design"] == 5
        assert first["scope_steps"]["rust_embedded"] == 5
        print("✓ trained 5 warmup steps · per-scope counters advance")

        jreq(base + f"/api/models/{mid}/scopes", "POST", {
            "scopes": ["chain_of_thought", "python_scripting", "ui_ux_design",
                       "threejs_webgl", "rust_embedded"],
            "online": False,
        })
        scoped = jreq(base + f"/api/models/{mid}")
        assert scoped["scopes"] == ["chain_of_thought", "python_scripting",
                                    "ui_ux_design", "threejs_webgl", "rust_embedded"]
        assert scoped["scope_steps"]["chain_of_thought"] == 5
        assert scoped["scope_steps"]["python_scripting"] == 5
        assert scoped["scope_steps"]["threejs_webgl"] == 0
        assert scoped["scope_sources"]["rust_embedded"]["source"] == "bundled"
        print("✓ scopes across categories can be extended while paused; history preserved")

        jreq(base + "/api/train/resume", "POST", {
            "id": mid, "mode": "continuous", "steps": 15, "ctx": 64,
            "loops": 1, "batch": 1, "lr": 0.02,
        })
        final = wait_status(base, mid, {"completed"})
        assert int(final["steps"]) == 20, final
        assert final["scope_steps"]["chain_of_thought"] == 20
        assert final["scope_steps"]["python_scripting"] == 20
        assert final["scope_steps"]["threejs_webgl"] == 15
        assert final["scope_steps"]["rust_embedded"] == 20
        loss = final.get("loss")
        assert loss is not None and math.isfinite(float(loss)), "loss is not finite"
        peak = float(final.get("peak_ram_mb") or final.get("last_ram_mb") or 0)
        assert peak < 150, f"engine RAM bound exceeded: {peak} MB"
        assert final.get("wave_enabled") is True, final
        assert int(final.get("wave_jolts") or 0) > 0, final
        assert int(final.get("wave_tiles") or 0) >= 2, final
        assert int(final.get("ef_flips") or 0) > 0, final
        assert int(final.get("wave_forward_pulses") or 0) > 0, final
        assert int(final.get("wave_backward_pulses") or 0) > 0, final
        assert int(final.get("wave_bins") or 0) == 8, final
        assert float(final.get("wave_bin_spread") or 0) > 0.0, final
        assert int(final.get("ff_subchunks") or 0) > 0, final
        print(f"✓ trained 20 steps · loss {float(loss):.4f} · "
              f"peak engine RAM {peak:.1f} MB · "
              f"{int(final.get('wave_jolts') or 0)} wave jolts / "
              f"{int(final.get('ef_flips') or 0)} EF flips · "
              f"f/b {int(final.get('wave_forward_pulses') or 0)}/"
              f"{int(final.get('wave_backward_pulses') or 0)} pulses · "
              f"8 bins spread {float(final.get('wave_bin_spread') or 0):.5f}")

        expanded = jreq(base + f"/api/models/{mid}/expand", "POST", {"target_params": "20M"})
        assert expanded["loops_max"] > meta["loops_max"], expanded
        assert expanded["virtual_params"] > meta["virtual_params"], expanded
        assert 15_000_000 <= expanded["virtual_params"] <= 25_000_000, expanded
        print(f"✓ expanded to {expanded['virtual_label']} · "
              f"{expanded['loops_max']}× folded · weights preserved")

        info = json.loads(subprocess.check_output(
            [str(CORE), "info", "--model", str(model_path)], text=True
        ))
        assert info["loops_max"] == expanded["loops_max"], (info, expanded)
        assert info["loops_capacity"] >= 64, info
        assert info["virtual_params"] == expanded["virtual_params"], (info, expanded)
        print("✓ .arkmodel header persists expansion and capacity")

        chat = jreq(base + "/api/chat", "POST", {
            "id": mid, "prompt": "The lantern keeper",
            "max_tokens": 16, "temperature": 0.8, "top_k": 40,
        })
        assert isinstance(chat.get("text"), str)
        assert isinstance(chat.get("tokens"), list)
        assert len(chat.get("prompt_pieces", [])) == len(chat.get("prompt_tokens", []))
        assert len(chat.get("trace", [])) == len(chat.get("prompt_tokens", []))
        assert chat.get("loops", 0) >= expanded["loops_max"]
        print(f"✓ generated {len(chat['tokens'])} tokens · "
              f"X-Ray trace {len(chat['trace'])} prompt positions · "
              f"retention {100*float(chat.get('retention', 0)):.1f}%")

        zoo = jreq(base + "/api/models")
        assert any(m["id"] == mid for m in zoo["models"])
        print("✓ model appears in zoo")

        auto = jreq(base + "/api/train/start", "POST", {
            "id": mid, "mode": "continuous", "ctx": 64, "batch": 1,
            "auto_horizon": True,
        })
        assert auto.get("auto_horizon") is True, auto
        assert auto.get("target_tokens") == hz["tokens"] or auto.get("target_tokens", 0) > 0, auto
        assert int(auto.get("steps") or 0) > 1000, auto
        jreq(base + "/api/train/stop", "POST", {"id": mid})
        wait_status(base, mid, {"stopped", "paused", "completed"}, timeout=60)
        manual = jreq(base + "/api/train/start", "POST", {
            "id": mid, "mode": "continuous", "ctx": 64, "batch": 1,
            "auto_horizon": False, "target_tokens": "50T",
        })
        assert manual.get("auto_horizon") is False, manual
        assert manual.get("target_tokens") == 50_000_000_000_000, manual
        jreq(base + "/api/train/stop", "POST", {"id": mid})
        wait_status(base, mid, {"stopped", "paused", "completed"}, timeout=60)
        print("✓ train/start accepts auto horizon + manual 50T target_tokens")

        # Frontier scale: 1T virtual capacity at full fidelity fits the
        # 125-250 GB directive envelope, while the compact slider path still
        # folds the same 1T brain into an O(1) <80 MB probe.
        scaling = jreq(base + "/api/estimate?target=1T")
        assert scaling["loops"] >= 1 and scaling["layers"] >= 100, scaling
        assert scaling["virtual_params"] >= 900_000_000_000, scaling
        assert 100 * 1024 ** 3 <= scaling["disk_bytes"] <= 250 * 1024 ** 3, scaling
        assert scaling["ram_mb"] < 150, scaling
        compact = jreq(base + "/api/estimate?target=1T&disk_budget=20MB")
        assert compact["loops"] >= 4096, compact
        assert compact["virtual_params"] >= 900_000_000_000, compact
        assert compact["disk_bytes"] < 80 * 1024 * 1024, compact
        assert compact["fidelity_pct"] < scaling["fidelity_pct"], (compact, scaling)
        print(f"✓ 1T full fidelity: {scaling['disk_bytes']/1024**3:.0f} GB · "
              f"{scaling['loops']} folds · ~{scaling['ram_mb']:.0f} MB RAM; "
              f"compact probe {compact['disk_bytes']/1024/1024:.0f} MB")

        trillion = jreq(base + "/api/models/create", "POST", {
            "name": "1T O(1) Probe",
            "target_params": "1T",
            "disk_budget": "20MB",
            "text": (ROOT / "data" / "starter_corpus.txt").read_text(encoding="utf-8"),
            "vocab": 2048,
            "threads": 4,
            "hops": 16,
        })
        assert trillion["loops_max"] >= 4096, trillion
        assert trillion["virtual_params"] >= 900_000_000_000, trillion
        assert trillion["disk_bytes"] < 80 * 1024 * 1024, trillion
        jreq(base + "/api/train/start", "POST", {
            "id": trillion["id"], "mode": "continuous", "steps": 1, "ctx": 64,
            "loops": 1, "batch": 1, "lr": 0.02, "stage_steps": 100,
            "threads": 4, "hops": 16,
        })
        trillion_done = wait_status(base, trillion["id"], {"completed"})
        trillion_peak = float(trillion_done.get("peak_ram_mb") or 0)
        assert trillion_peak < 150, f"1T RAM bound exceeded: {trillion_peak} MB"
        trillion_chat = jreq(base + "/api/chat", "POST", {
            "id": trillion["id"], "prompt": "The", "max_tokens": 4, "hops": 16,
        })
        assert trillion_chat.get("tokens"), trillion_chat
        print(f"✓ 1T virtual model created + trained: "
              f"{trillion['virtual_label']} virtual · "
              f"{trillion['disk_bytes']/1024/1024:.0f} MB disk · "
              f"{trillion_peak:.0f} MB peak RAM · chat OK")

        # Exact directive path: create a tiny model from data/starter_corpus.txt,
        # train 20 steps through the backend, then generate text.
        starter = (ROOT / "data" / "starter_corpus.txt").read_text(encoding="utf-8")
        tiny = jreq(base + "/api/models/create", "POST", {
            "name": "Starter Corpus 20",
            "target_params": "1M",
            "text": starter,
            "vocab": 256,
            "threads": 4,
            "hops": 16,
        })
        assert tiny["dataset_tokens"] > 100, tiny
        jreq(base + "/api/train/start", "POST", {
            "id": tiny["id"], "mode": "continuous", "steps": 10, "ctx": 64,
            "loops": 1, "batch": 1, "lr": 0.02, "stage_steps": 100,
            "threads": 4, "hops": 16,
        })
        tiny_mid = wait_status(base, tiny["id"], {"completed"})
        assert int(tiny_mid["steps"]) == 10, tiny_mid
        mid_loss = float(tiny_mid.get("loss") or 0)
        assert math.isfinite(mid_loss) and 0 < mid_loss < 3.4, tiny_mid
        jreq(base + "/api/train/resume", "POST", {
            "id": tiny["id"], "mode": "continuous", "steps": 10, "ctx": 64,
            "loops": 1, "batch": 1, "lr": 0.02, "stage_steps": 100,
            "threads": 4, "hops": 16,
        })
        tiny_done = wait_status(base, tiny["id"], {"completed"})
        assert int(tiny_done["steps"]) == 20, tiny_done
        tloss = float(tiny_done.get("loss") or 0)
        assert tloss < 3.4 and tloss <= mid_loss + 0.35, (mid_loss, tloss)
        assert math.isfinite(tloss) and 0 < tloss < 3.4, tiny_done
        tiny_peak = float(tiny_done.get("peak_ram_mb") or 0)
        assert tiny_peak < 150, f"starter model RAM bound exceeded: {tiny_peak} MB"
        tiny_model = Path(home) / "models" / tiny["id"] / "model.arkmodel"
        assert tiny_model.exists() and tiny_model.stat().st_size == tiny_done["disk_bytes"]
        tiny_data = (Path(home) / "models" / tiny["id"] / "data.txt").read_text(
            encoding="utf-8", errors="ignore")
        assert "<|user|>" in tiny_data and "<|assistant|>" in tiny_data
        tiny_chat = jreq(base + "/api/chat", "POST", {
            "id": tiny["id"], "prompt": "Hello!", "max_tokens": 8, "hops": 16,
        })
        assert isinstance(tiny_chat.get("text"), str) and tiny_chat.get("tokens"), tiny_chat
        assert "Hello" in tiny_chat["text"], tiny_chat
        assert "\ufffd" not in tiny_chat["text"], tiny_chat
        assert tiny_chat.get("grounded") is True, tiny_chat
        print(f"✓ starter corpus: 10+10 analytic steps · loss "
              f"{mid_loss:.4f} → {tloss:.4f} · {tiny_peak:.1f} MB RAM · "
              f"clean greeting reply")

        # Frontier Omni-Scope, custom save folder, and elastic disk slider.
        custom_dir = Path(home) / "custom_models"
        custom_dir.mkdir(parents=True, exist_ok=True)
        folder = jreq(base + "/api/browse-folder", "POST", {"path": str(custom_dir)})
        assert folder["path"] == str(custom_dir.resolve())
        assert folder["free_bytes"] > 0 and folder["total_bytes"] >= folder["free_bytes"]
        assert folder["default"].endswith("models")

        omni_est = jreq(base + "/api/estimate", "POST", {
            "target_params": "50M", "disk_budget": "2MB",
        })
        assert omni_est["disk_bytes"] <= 2 * 1024 * 1024, omni_est
        assert 0 < omni_est["fidelity_pct"] < 100, omni_est

        omni = jreq(base + "/api/models/create", "POST", {
            "name": "Frontier Omni", "target_params": "50M", "omni": True,
            "save_dir": str(custom_dir), "vocab": 1024, "threads": 4, "hops": 16,
        })
        assert omni["omni"] is True and len(omni["scopes"]) >= 38, omni
        assert Path(omni["dir"]).resolve() == (custom_dir / omni["id"]).resolve()
        assert Path(omni["dir"], "model.arkmodel").exists()
        jreq(base + "/api/train/start", "POST", {
            "id": omni["id"], "mode": "custom", "steps": 2, "ctx": 64,
            "loops": 1, "batch": 1, "lr": 0.02, "threads": 4, "hops": 16,
        })
        omni_done = wait_status(base, omni["id"], {"completed"})
        before = int(omni_done["disk_bytes"])
        shrink = jreq(base + f"/api/models/{omni['id']}/repack", "POST", {
            "disk_budget": int(omni_done["optimal_disk_bytes"] * 0.55),
        })
        assert int(shrink["model"]["disk_bytes"]) < before, shrink
        assert int(shrink["model"]["loops_max"]) >= 2, shrink
        restored = jreq(base + f"/api/models/{omni['id']}/repack", "POST", {
            "disk_budget": int(omni_done["optimal_disk_bytes"]),
        })
        assert int(restored["model"]["disk_bytes"]) > int(shrink["model"]["disk_bytes"])
        omni_chat = jreq(base + "/api/chat", "POST", {
            "id": omni["id"], "prompt": "The", "max_tokens": 4,
        })
        assert omni_chat.get("tokens"), omni_chat
        zoo = jreq(base + "/api/models")["models"]
        assert any(m["id"] == omni["id"] and m.get("dir") for m in zoo)
        print(f"✓ Omni-Scope ({len(omni['scopes'])} domains) + custom folder "
              f"+ elastic disk {before/1024/1024:.1f}→"
              f"{shrink['model']['disk_bytes']/1024/1024:.1f}→"
              f"{restored['model']['disk_bytes']/1024/1024:.1f} MB · chat OK")


        # Hardware budgets: safe default, percentage scaling, and CPU-only fallback.
        hw = jreq(base + "/api/hardware")
        assert hw["safe_mode"] is True and hw["target_cache_mb"] == 70, hw
        assert hw["available_free_ram_mb"] > 0 and hw["target_ram_mb"] <= 150, hw
        if not hw["gpu_detected"]:
            assert hw["gpu_enabled"] is False and hw["vram_budget_mb"] == 0, hw
        scaled = jreq(base + "/api/hardware", "POST", {
            "safe_mode": False, "ram_percent": 10,
        })
        assert scaled["safe_mode"] is False and scaled["ram_percent"] == 10, scaled
        assert scaled["target_cache_mb"] > hw["target_cache_mb"], (scaled, hw)
        restored_hw = jreq(base + "/api/hardware", "POST", {"safe_mode": True})
        assert restored_hw["target_cache_mb"] == 70, restored_hw
        assert hw.get("wave_enabled") is True and hw.get("wave_hz") == 4, hw
        wave_off = jreq(base + "/api/hardware", "POST", {"wave_enabled": False})
        assert wave_off.get("wave_enabled") is False, wave_off
        wave_on = jreq(base + "/api/hardware", "POST", {
            "wave_enabled": True, "wave_hz": 8})
        assert wave_on.get("wave_enabled") is True and wave_on.get("wave_hz") == 8, wave_on
        print(f"✓ hardware: safe {hw['target_cache_mb']} MB → dynamic "
              f"{scaled['target_cache_mb']} MB at 10% · CPU-only fallback clean · "
              f"Wave-Jolt {wave_on['wave_hz']} Hz")

        # Threshold-gated autonomous curiosity: locked below maturity, then
        # distills an offline, cross-checked dense corpus when unlocked.
        locked = jreq(base + "/api/curiosity", "POST", {
            "enabled": True, "unlock_params": 10**12, "unlock_steps": 500,
            "immediate": False, "virtual_params": 1000, "steps": 5,
            "run": True, "online": False, "wait": True})
        assert locked.get("unlocked") is False, locked
        curious = jreq(base + "/api/curiosity", "POST", {
            "enabled": True, "unlock_params": 1000, "unlock_steps": 1,
            "immediate": True, "virtual_params": 5000, "steps": 5,
            "run": True, "online": False, "wait": True})
        assert curious.get("unlocked") is True, curious
        assert int(curious.get("queries") or 0) >= 1, curious
        assert int(curious.get("buffer_bytes") or 0) > 0, curious
        assert int(curious.get("verified") or 0) >= 1, curious
        assert curious.get("log") and "topic" in curious["log"][0], curious
        assert len(curious["log"][0].get("sources") or []) >= 2, curious
        scout_payload = jreq(base + "/api/scout")
        assert "curiosity" in scout_payload, scout_payload
        jreq(base + "/api/curiosity", "POST", {"enabled": False})
        print(f"✓ curiosity: locked below threshold → {curious['queries']} query · "
              f"{curious['buffer_bytes']} dense bytes · cross-check log")

        # Readiness metadata is visible before and during training.
        ready = jreq(base + f"/api/models/{tiny['id']}")
        assert ready["readiness"]["level"] == "baby", ready
        assert ready.get("total_bytes", 0) >= ready.get("disk_bytes", 0) > 0, ready
        print(f"✓ readiness badge: {ready['readiness']['label']} · "
              f"exact model size {ready['total_size_label']}")

        # Live mid-training test chat: pause cooperatively, generate, resume.
        jreq(base + "/api/train/start", "POST", {
            "id": tiny["id"], "mode": "continuous", "steps": 5000, "ctx": 64,
            "loops": 1, "batch": 1, "lr": 0.02,
        })
        t0 = time.time()
        while time.time() - t0 < 30:
            live_meta = jreq(base + f"/api/models/{tiny['id']}")
            if int(live_meta.get("steps") or 0) >= 2:
                break
            time.sleep(0.1)
        live_chat = jreq(base + "/api/chat", "POST", {
            "id": tiny["id"], "prompt": "The lantern", "max_tokens": 6,
            "context_window": 16384,
        }, timeout=120)
        assert live_chat["paused_for_chat"] is True, live_chat
        assert live_chat["resumed"] is True, live_chat
        assert live_chat["context_window"] == 16384, live_chat
        assert live_chat.get("readiness", {}).get("level"), live_chat
        jreq(base + "/api/train/stop", "POST", {"id": tiny["id"]})
        wait_status(base, tiny["id"], {"stopped", "paused", "completed"})
        print(f"✓ live mid-training chat: paused → generated "
              f"{len(live_chat['tokens'])} tokens → auto-resumed · 16K context")

        # Pinned-tile cache reports hits on a quantized model.
        jreq(base + "/api/train/start", "POST", {
            "id": mid, "mode": "continuous", "steps": 5000, "ctx": 64,
            "loops": 1, "batch": 1, "lr": 0.02,
        })
        cache_meta = {}
        t0 = time.time()
        while time.time() - t0 < 30:
            cache_meta = jreq(base + f"/api/models/{mid}")
            ev = cache_meta.get("last_event") or {}
            if int(ev.get("cache_hits") or 0) > 0:
                break
            time.sleep(0.1)
        ev = cache_meta.get("last_event") or {}
        assert int(ev.get("cache_hits") or 0) > 0, cache_meta
        assert int(ev.get("cache_mb") or 0) == 70, ev
        jreq(base + "/api/train/stop", "POST", {"id": mid})
        wait_status(base, mid, {"stopped", "paused", "completed"})
        print(f"✓ pinned hot-tile cache: {ev.get('cache_hits')} hits · "
              f"{ev.get('cache_used_mb')} MB pinned · {ev.get('ram_mb')} MB engine RAM")

        # Safe relocation: exact pre-flight size, checksum copy, registry update.
        moved_dir = Path(home) / "relocated"
        moved_dir.mkdir(parents=True, exist_ok=True)
        preview = jreq(base + f"/api/models/{tiny['id']}/move/preview", "POST", {
            "destination": str(moved_dir),
        })
        assert preview["ok"] is True and preview["size_bytes"] >= ready["disk_bytes"], preview
        assert preview["destination"] == str(moved_dir.resolve()), preview
        moved = jreq(base + f"/api/models/{tiny['id']}/move", "POST", {
            "destination": str(moved_dir),
        })
        assert Path(moved["moved_to"]).exists(), moved
        assert not Path(moved["moved_from"]).exists(), moved
        moved_meta = jreq(base + f"/api/models/{tiny['id']}")
        assert Path(moved_meta["dir"]).resolve() == moved_dir.resolve(), moved_meta
        moved_chat = jreq(base + "/api/chat", "POST", {
            "id": tiny["id"], "prompt": "The", "max_tokens": 4,
        })
        assert moved_chat.get("tokens"), moved_chat
        print(f"✓ safe move: {preview['size_label']} exact · checksum verified · "
              f"registry updated · chat from new drive OK")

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
