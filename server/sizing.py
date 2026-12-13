"""Target-parameter sizing for ArkForge.

Physical weights stay compact while virtual capacity comes from O(1) mixture-
of-loops.  The solver chooses a ternary brain in the 150M-250M range for large
targets, then folds it up to 4096 times.  Forward cost depends on the active
hop budget (<=32), not on the virtual loop count.
"""

from __future__ import annotations

import re

CAPACITY_LOOPS = 4096
MAX_TARGET = 1_000_000_000_000
MAX_ACTIVE_HOPS = 32
DEFAULT_HOPS = 16

D_CANDIDATES = (96, 128, 192, 256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048)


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


def _ram_mb(d: int, layers: int, quant: str, vocab: int) -> float:
    base = 24.0 + d * 0.018 + min(layers, 32) * 0.7 + vocab * 0.0006
    if quant == "fp32":
        base += 4.0
    return round(base, 1)


def _disk_bytes(phys: int, quant: str) -> int:
    if quant == "fp32":
        return int(phys * 4.02)
    if quant == "int4":
        return int(phys * 0.505)
    return int(phys * 0.205)


def _desired_loops(target: int) -> int:
    if target < 20_000_000:
        return 1
    if target < 100_000_000:
        return 2
    if target < 1_000_000_000:
        return 3
    if target < 2_000_000_000:
        return 4
    if target < 10_000_000_000:
        return 32
    if target < 50_000_000_000:
        return 64
    if target < 200_000_000_000:
        return 400
    if target < 1_000_000_000_000:
        return 1024
    return 4096


def estimate_shape(target_params, quant: str | None = None,
                   vocab: int | None = None) -> dict:
    target = min(MAX_TARGET, max(500_000, parse_params(target_params)))
    tiny = target <= 2_000_000
    if tiny:
        d, ff, layers = 96, 256, 2
        heads, kv_heads = 6, 2
        vocab = 256
        quant = "fp32"
        phys = _physical(d, ff, layers, vocab, heads, kv_heads, 4, CAPACITY_LOOPS)
        loops = max(1, min(16, round(target / max(1, phys))))
        return _result(target, d, ff, layers, loops, heads, kv_heads, vocab,
                       quant, phys, "Instant Demo")

    vocab = int(vocab or 2048)
    quant = quant if quant in ("ternary", "int4") else "ternary"
    desired = _desired_loops(target)
    hyper = target >= 10_000_000_000
    best = None
    for d in D_CANDIDATES:
        heads = 8 if d <= 384 else 16
        kv_heads = 2 if d <= 1024 else 4
        if d % heads != 0:
            continue
        for ff_mult in (3, 4):
            ff = d * ff_mult
            for layers in range(2, 49):
                phys = _physical(d, ff, layers, vocab, heads, kv_heads)
                loops = max(1, min(CAPACITY_LOOPS, round(target / max(1, phys))))
                virtual = phys * loops
                err = abs(virtual - target) / target
                if err > (0.28 if hyper else 0.22):
                    continue
                ram = _ram_mb(d, layers, quant, vocab)
                if ram > 130.0:
                    continue
                score = (
                    err * 100.0
                    + abs(loops - desired) * 4.0
                    + layers * 0.2
                    + max(0, d - 2048) / 128.0
                )
                if hyper:
                    if phys < 120_000_000:
                        score += 80.0 + (120_000_000 - phys) / 2_000_000.0
                    elif phys > 250_000_000:
                        score += 80.0 + (phys - 250_000_000) / 2_000_000.0
                    if loops < 32:
                        score += 40.0
                if best is None or score < best[0]:
                    best = (score, d, ff, layers, loops, heads, kv_heads, phys, ram)
    if best is None:
        # Conservative 10B-class hyper-folded fallback.
        d, ff, layers, loops = 768, 2304, 24, 64
        heads, kv_heads = 16, 2
        phys = _physical(d, ff, layers, vocab, heads, kv_heads)
        return _result(target, d, ff, layers, loops, heads, kv_heads, vocab,
                       quant, phys, "Hyper-Folded")
    _, d, ff, layers, loops, heads, kv_heads, phys, ram = best
    label = fmt_params(phys * loops)
    return _result(target, d, ff, layers, loops, heads, kv_heads, vocab, quant,
                   phys, label)


def _result(target, d, ff, layers, loops, heads, kv_heads, vocab, quant,
            phys, label) -> dict:
    virtual = phys * loops
    ram = _ram_mb(d, layers, quant, vocab)
    disk = _disk_bytes(phys, quant)
    max_target = phys * CAPACITY_LOOPS
    return {
        "target_params": int(target),
        "target_label": fmt_params(target),
        "label": label,
        "virtual_params": int(virtual),
        "virtual_label": fmt_params(virtual),
        "physical_params": int(phys),
        "physical_label": fmt_params(phys),
        "disk_bytes": int(disk),
        "ram_mb": float(ram),
        "d_model": int(d),
        "ff": int(ff),
        "layers": int(layers),
        "loops": int(loops),
        "heads": int(heads),
        "kv_heads": int(kv_heads),
        "vocab": int(vocab),
        "quant": quant,
        "capacity_loops": CAPACITY_LOOPS,
        "max_target_params": int(max_target),
        "max_target_label": fmt_params(max_target),
        "max_seq": 8192 if target >= 8_000_000_000 else (4096 if target >= 2_000_000_000 else 2048),
        "start_ctx": 64,
        "tile_mezo": True,
        "mezo_k": 4,
        "tile_refresh": 25,
        "hot_sparsity": 0.10,
        "default_hops": DEFAULT_HOPS,
        "max_active_hops": MAX_ACTIVE_HOPS,
        "hyper_folded": bool(target >= 2_000_000_000),
    }


def loops_for_target(physical_params: int, target_params, capacity: int) -> int:
    target = parse_params(target_params)
    phys = max(1, int(physical_params))
    loops = max(1, min(int(capacity), round(target / phys)))
    return loops
