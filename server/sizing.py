"""Target-parameter sizing for ArkForge.

Physical weights stay compact while virtual capacity comes from O(1) mixture-
of-loops.  The solver chooses a ternary brain in the 150M-250M range for large
targets, then folds it up to 4096 times.  Forward cost depends on the active
hop budget (<=32), not on the virtual loop count.
"""

from __future__ import annotations

import math
import re

CAPACITY_LOOPS = 4096
MAX_TARGET = 1_000_000_000_000
MAX_ACTIVE_HOPS = 32
DEFAULT_HOPS = 16
ARK_STATE_HOPS = 32
MAX_LAYERS = 4096

D_CANDIDATES = (96, 128, 192, 256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048,
                3072, 4096, 6144, 8192)


def parse_params(value, default: int = 500_000_000) -> int:
    if value is None or value == "":
        return int(default)
    if isinstance(value, (int, float)):
        return max(1, int(value))
    s = str(value).strip().lower().replace(",", "").replace("_", "")
    m = re.match(r"^([0-9]*\.?[0-9]+)\s*([kmbt]?)$", s)
    if not m:
        return int(default)
    n = float(m.group(1))
    mult = {"": 1, "k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}[m.group(2)]
    return max(1, int(n * mult))


def fmt_params(n: int) -> str:
    n = int(n or 0)
    if n >= 1e12:
        return f"{n / 1e12:.2f}T"
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def parse_bytes(value, default: int | None = None) -> int | None:
    """Parse a disk budget such as 125GB, 2.5 GiB, 900 MB or raw bytes."""
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        return max(1, int(value))
    s = str(value).strip().lower().replace(",", "").replace("_", "")
    m = re.match(r"^([0-9]*\.?[0-9]+)\s*([kmgt]?)(i?b)?$", s)
    if not m:
        return default
    n = float(m.group(1))
    unit = m.group(2)
    mult = {"": 1, "k": 1024, "m": 1024 ** 2, "g": 1024 ** 3,
            "t": 1024 ** 4}[unit]
    return max(1, int(n * mult))


def fmt_bytes(n: int | float) -> str:
    n = float(n or 0)
    for unit, div in (("TB", 1024 ** 4), ("GB", 1024 ** 3),
                      ("MB", 1024 ** 2), ("KB", 1024)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return f"{int(n)} B"


def _fold_fidelity(loops: int) -> tuple[float, str]:
    loops = max(1, int(loops or 1))
    frac = math.log2(loops) / math.log2(CAPACITY_LOOPS) if loops > 1 else 0.0
    pct = max(35.0, min(100.0, 100.0 - 65.0 * frac))
    if pct >= 96:
        label = "Full Fidelity · 0% capacity degradation"
    elif pct >= 78:
        label = "Balanced · light folding"
    elif pct >= 55:
        label = "Moderate Compression · some folding trade-off"
    else:
        label = "Ultra-Compact · high compression trade-off"
    return round(pct, 1), label


def optimal_disk_bytes(target: int, quant: str) -> int:
    return _disk_bytes(int(target), quant)


def _physical(d: int, ff: int, layers: int, vocab: int, heads: int,
              kv_heads: int, lora: int = 4, capacity: int = CAPACITY_LOOPS) -> int:
    dh = d // heads
    kvw = kv_heads * dh
    step_cap = min(capacity, 64)
    adapter_cap = step_cap
    base = (
        2 * vocab * d
        + d
        + 2 * step_cap * d
        + d
        + 2 * adapter_cap * lora * d
    )
    per = (
        2 * d * d
        + 2 * kvw * d
        + 3 * ff * d
        + 4 * d
        + 2 * kv_heads * d + 2 * kv_heads
        + d + 1
        + 4 * dh
        + 3 * lora * d + kvw * lora
    )
    return base + per * layers


def _ram_mb(d: int, layers: int, quant: str, vocab: int,
            heads: int = 16, kv_heads: int = 4) -> float:
    # Live state is shared across folded physical layers (O(1) in layer count).
    dh = max(1, d // max(1, heads))
    state_mb = min(96.0, ARK_STATE_HOPS * max(1, kv_heads) * dh * dh * 4.0 / (1024 ** 2))
    base = 24.0 + d * 0.012 + min(layers, 12) * 0.35 + vocab * 0.0006 + state_mb
    if quant == "fp32":
        base += 4.0
    return round(base, 1)


def _disk_bytes(phys: int, quant: str) -> int:
    if quant == "fp32":
        return int(phys * 4.02)
    if quant == "int4":
        return int(phys * 0.505)
    return int(phys * 0.205)


def _optimal_loops(target: int, quant: str, budget: int | None) -> int:
    optimal = max(1, optimal_disk_bytes(target, quant))
    if not budget or budget >= optimal:
        return 1
    loops = int(math.ceil(optimal / max(1, budget)))
    return max(1, min(CAPACITY_LOOPS, loops))


def _solve_physical(physical_target: int, vocab: int, quant: str,
                    loops: int, max_d: int | None = None,
                    min_d: int | None = None
                    ) -> tuple[int, int, int, int, int, int, float] | None:
    target = max(500_000, int(physical_target))
    best = None
    for d in D_CANDIDATES:
        if max_d is not None and d > max_d:
            continue
        if min_d is not None and d < min_d:
            continue
        heads = 8 if d <= 384 else (16 if d <= 4096 else 32)
        kv_heads = 2 if d <= 1024 or d >= 4096 else 4
        if d % heads != 0:
            continue
        for ff_mult in (2, 3, 4):
            ff = d * ff_mult
            if target >= 100_000_000:
                base_phys = _physical(d, ff, 0, vocab, heads, kv_heads)
                per_layer = max(1, _physical(d, ff, 1, vocab, heads, kv_heads) - base_phys)
                ideal = int(round((target - base_phys) / per_layer))
                lo = max(2, ideal - 4)
                hi = min(MAX_LAYERS, ideal + 4)
                layer_range = range(lo, hi + 1) if hi >= lo else ()
            else:
                layer_range = range(2, MAX_LAYERS + 1)
            for layers in layer_range:
                phys = _physical(d, ff, layers, vocab, heads, kv_heads)
                err = abs(phys - target) / target
                if err > 0.18:
                    continue
                ram = _ram_mb(d, layers, quant, vocab, heads, kv_heads)
                if ram > 138.0:
                    continue
                score = err * 100.0 + layers * 0.015 + max(0, d - 4096) / 256.0
                if best is None or score < best[0]:
                    best = (score, d, ff, layers, heads, kv_heads, phys, ram)
                if phys > target * 1.6:
                    break
    if best is None:
        return None
    _, d, ff, layers, heads, kv_heads, phys, ram = best
    return d, ff, layers, heads, kv_heads, phys, ram


def estimate_shape(target_params, quant: str | None = None,
                   vocab: int | None = None, disk_budget=None) -> dict:
    target = min(MAX_TARGET, max(500_000, parse_params(target_params)))
    budget = parse_bytes(disk_budget)
    tiny = target <= 2_000_000
    # Medium brains stay physically compact and are folded 8-16x so the hot
    # working set fits in laptop L2/L3 instead of streaming 50M+ raw weights.
    if target <= 10_000_000:
        min_loops = 2
    elif target <= 30_000_000:
        min_loops = 8
    elif target <= 100_000_000:
        min_loops = 8
    elif target <= 500_000_000:
        min_loops = 64
    elif target <= 2_000_000_000:
        # Keep the 2B default brain small enough to answer a training step in
        # well under a second on a potato laptop; depth comes from loops.
        min_loops = 512
    elif target <= 10_000_000_000:
        # The Deep Folded 10B preset stays near its ~320 MB disk promise.
        min_loops = 8
    else:
        # Above 10B the explicit disk budget decides folding; without one the
        # full-fidelity model remains available for the frontier estimator.
        min_loops = 1
    if tiny:
        quant = "fp32"
        vocab = 256
        loops = min_loops
        physical_target = max(500_000, int(round(target / loops)))
    else:
        vocab = int(vocab or 2048)
        quant = quant if quant in ("ternary", "int4") else "ternary"
        loops = max(min_loops, _optimal_loops(target, quant, budget))
        physical_target = max(500_000, int(round(target / loops)))

    compact_medium = 10_000_000 < target <= 500_000_000
    solved = _solve_physical(physical_target, vocab, quant, loops,
                             max_d=384 if compact_medium else None,
                             min_d=256 if compact_medium else None)
    if solved is None:
        # Conservative compact fallback, still O(1) in RAM.
        d, ff, layers, loops = 1792, 7168, 5, max(loops, 1)
        heads, kv_heads = 16, 4
        phys = _physical(d, ff, layers, vocab, heads, kv_heads)
    else:
        d, ff, layers, heads, kv_heads, phys, _ram = solved
    actual_loops = max(1, min(CAPACITY_LOOPS, int(round(target / max(1, phys)))))
    if actual_loops == 0:
        actual_loops = 1
    virtual = phys * actual_loops
    if abs(virtual - target) / target > 0.20 and loops > 1:
        actual_loops = max(1, min(CAPACITY_LOOPS, int(math.ceil(target / max(1, phys)))))
        virtual = phys * actual_loops
    # At the top of the fold range, round up to the full 4096-loop capacity so
    # a 1T probe keeps the promised O(1) envelope after a tokenizer resize.
    if actual_loops >= CAPACITY_LOOPS - 16:
        actual_loops = CAPACITY_LOOPS
        virtual = phys * actual_loops
    ram = _ram_mb(d, layers, quant, vocab, heads, kv_heads)
    disk = _disk_bytes(phys, quant)
    optimal = disk
    min_disk = _disk_bytes(max(1, int(target / CAPACITY_LOOPS)), quant)
    fidelity, fidelity_label = _fold_fidelity(actual_loops)
    if tiny and virtual >= int(target * 0.95):
        fidelity, fidelity_label = 100.0, "Full Fidelity · 0% capacity degradation"
    max_target = phys * CAPACITY_LOOPS
    if target >= 10_000_000_000:
        start_loops, start_ctx = 8, 256
    elif target >= 500_000_000:
        start_loops, start_ctx = 4, 128
    elif target >= 30_000_000:
        start_loops, start_ctx = 2, 128
    else:
        start_loops, start_ctx = 1, 64
    return {
        "target_params": int(target),
        "target_label": fmt_params(target),
        "label": fmt_params(virtual),
        "virtual_params": int(virtual),
        "virtual_label": fmt_params(virtual),
        "physical_params": int(phys),
        "physical_label": fmt_params(phys),
        "disk_bytes": int(disk),
        "disk_label": fmt_bytes(disk),
        "optimal_disk_bytes": int(optimal),
        "optimal_disk_label": fmt_bytes(optimal),
        "min_disk_bytes": int(min_disk),
        "min_disk_label": fmt_bytes(min_disk),
        "disk_budget_bytes": int(budget if budget is not None else optimal),
        "disk_budget_label": fmt_bytes(budget if budget is not None else optimal),
        "fidelity_pct": float(fidelity),
        "fidelity_label": fidelity_label,
        "fold_pressure": int(actual_loops),
        "capacity_pct": round(100.0 * phys / max(1, target), 1),
        "ram_mb": float(ram),
        "d_model": int(d),
        "ff": int(ff),
        "layers": int(layers),
        "loops": int(actual_loops),
        "heads": int(heads),
        "kv_heads": int(kv_heads),
        "vocab": int(vocab),
        "quant": quant,
        "capacity_loops": CAPACITY_LOOPS,
        "max_target_params": int(max_target),
        "max_target_label": fmt_params(max_target),
        "max_seq": 8192 if target >= 8_000_000_000 else (4096 if target >= 2_000_000_000 else 2048),
        "start_ctx": start_ctx,
        "start_loops": start_loops,
        "tile_mezo": False,
        "trainer": "rls_local",
        "rls": True,
        "local_analytic": True,
        "mezo_k": 0,
        "tile_refresh": 1,
        "hot_sparsity": 0.10,
        "default_hops": DEFAULT_HOPS,
        "max_active_hops": MAX_ACTIVE_HOPS,
        "hyper_folded": bool(actual_loops >= 2),
    }


def loops_for_target(physical_params: int, target_params, capacity: int) -> int:
    target = parse_params(target_params)
    phys = max(1, int(physical_params))
    loops = max(1, min(int(capacity), round(target / phys)))
    return loops


# ---------------------------------------------------------------------------
# Adaptive Frontier Overtraining Horizon
# ---------------------------------------------------------------------------

FRONTIER_MAX_TOKENS = 50_000_000_000_000   # 50T manual ceiling
FRONTIER_MIN_TOKENS = 1_000_000            # 1M manual floor
FRONTIER_SATURATION = 15_000_000_000_000   # 15T frontier match


def fmt_tokens(n: int | float) -> str:
    n = float(n or 0)
    if n >= 1e12:
        return f"{n / 1e12:.2f}T"
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    return f"{int(n)}"


def _log_lerp(lo: int, hi: int, frac: float) -> int:
    frac = max(0.0, min(1.0, frac))
    return int(round(math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * frac)))


def frontier_horizon(params: int | float) -> dict:
    """Frontier-matching token budget for a virtual parameter count.

    1M-100M  -> 500M .. 50B
    100M-500M-> 50B .. 250B
    500M-10B -> 250B .. 15T
    10B-1T+  -> 15T (frontier 1T run match)
    """
    p = max(1, int(float(params or 0)))
    if p <= 100_000_000:
        frac = (math.log(max(p, 1_000_000)) - math.log(1_000_000)) / (
            math.log(100_000_000) - math.log(1_000_000))
        tokens = _log_lerp(500_000_000, 50_000_000_000, frac)
        curve = "1M-100M frontier ramp"
    elif p <= 500_000_000:
        frac = (math.log(p) - math.log(100_000_000)) / (
            math.log(500_000_000) - math.log(100_000_000))
        tokens = _log_lerp(50_000_000_000, 250_000_000_000, frac)
        curve = "100M-500M frontier ramp"
    elif p <= 2_000_000_000:
        # A 2B brain is the first serious frontier point.  Log interpolation
        # with an explicit 3.3T anchor avoids the too-linear 1.67T result.
        frac = (math.log(p) - math.log(500_000_000)) / (
            math.log(2_000_000_000) - math.log(500_000_000))
        tokens = _log_lerp(250_000_000_000, 3_300_000_000_000, frac)
        curve = "500M-2B frontier ramp"
    elif p <= 10_000_000_000:
        frac = (math.log(p) - math.log(2_000_000_000)) / (
            math.log(10_000_000_000) - math.log(2_000_000_000))
        tokens = _log_lerp(3_300_000_000_000, FRONTIER_SATURATION, frac)
        curve = "2B-10B overtraining ramp"
    else:
        tokens = FRONTIER_SATURATION
        curve = "10B-1T+ frontier saturation"
    tokens = int(max(FRONTIER_MIN_TOKENS, min(FRONTIER_MAX_TOKENS, tokens)))
    return {
        "tokens": tokens,
        "label": f"{fmt_tokens(tokens)} Tokens",
        "short_label": fmt_tokens(tokens),
        "curve": curve,
        "frontier_match": bool(tokens >= FRONTIER_SATURATION),
        "params": p,
        "params_label": fmt_params(p),
        "max_tokens": FRONTIER_MAX_TOKENS,
        "min_tokens": FRONTIER_MIN_TOKENS,
    }


def parse_token_budget(value, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        n = int(value)
    else:
        s = str(value).strip().lower().replace(",", "").replace("_", "")
        m = re.match(r"^([0-9]*\.?[0-9]+)\s*([kmbt]?)$", s)
        if not m:
            return default
        n = int(float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e6,
                                     "b": 1e9, "t": 1e12}[m.group(2)])
    return max(FRONTIER_MIN_TOKENS, min(FRONTIER_MAX_TOKENS, int(n)))


def steps_for_tokens(tokens: int, batch: int, ctx: int) -> int:
    per_step = max(1, int(batch or 1) * max(1, int(ctx or 1) - 1))
    return max(1, int(math.ceil(float(tokens) / float(per_step))))
