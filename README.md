# ArkForge

**Ultra-low-RAM, space-folded AI training and inference for potatoes, laptops, and Android phones.**

ArkForge is a self-contained C11 engine plus a zero-dependency localhost dashboard. It implements the **Attention Routing Kernels (Ark)** architecture from *"Not Every Token Deserves Softmax"* (`docs/Ark.pdf`), adds vertical **space folding**, streams quantized weights from disk with a **ping-pong mmap** buffer, and trains with **forward-only MeZO** — no PyTorch, no CUDA, no Triton, no optimizer state files.

```text
physical weights on disk  ──mmap──▶  2 MB tile  ──▶  ping-pong buffer  ──▶  Ark block
                                      ▲                                     │
                                      └──────── prefetch next tile ──────────┘
```

---

## Quickstart (2 steps)

```bash
bash install.sh
arkforge
```

The installer detects Linux, macOS, WSL/MSYS2, or Android Termux, installs missing build tools, compiles `bin/arkforge-core`, and installs a global `arkforge` shortcut. `arkforge` starts the dashboard at **http://127.0.0.1:8420**, prints a URL banner, and opens your browser.

In the dashboard:

1. Pick **Instant Demo** (or Pocket Phone / Potato Laptop / Deep Folded).
2. Press **Create & Start Training**.
3. Watch loss, perplexity, throughput, RAM, disk streaming, KV retention, and folded depth update live.
4. Open **Playground** to chat and flip on **Live Ark X-Ray** to see which prompt tokens were kept in the exact KV cache versus folded into the recurrent state.

### Android / Termux

```bash
pkg update -y && pkg install -y git
git clone https://github.com/syedibraheemshah26-lgtm/ark.git
cd ark
bash install.sh
arkforge
```

Then open the printed LAN URL on the same Wi-Fi. `termux-open-url` is used automatically when available. To keep it running after closing the Termux session:

```bash
nohup arkforge --headless --host 0.0.0.0 --port 8420 > arkforge.log 2>&1 &
termux-open-url http://127.0.0.1:8420
```

### Windows (PowerShell + WSL)

`install.sh` is a Bash script, so use WSL (recommended) or Git Bash/MSYS2. From PowerShell:

```powershell
wsl --install -d Ubuntu
wsl
```

Inside the Ubuntu shell:

```bash
git clone https://github.com/syedibraheemshah26-lgtm/ark.git
cd ark
bash install.sh
arkforge --headless
```

Open `http://127.0.0.1:8420` in the Windows browser. Use `--headless` if WSL cannot launch a Windows browser automatically. To expose the dashboard to a phone on the same Wi-Fi, run `arkforge --headless --host 0.0.0.0 --port 8420` and open `http://<windows-lan-ip>:8420`.

### Useful flags

```bash
arkforge --port 8420          # change port
arkforge --headless           # server only, no browser
arkforge --host 0.0.0.0       # expose to your phone on the LAN
arkforge --home ~/ark-data    # where models live (default ~/.arkforge)
arkforge --version
arkforge --help
```

---

## Presets

| Preset | Virtual params | Disk | Target engine RAM | What it is |
|---|---:|---:|---:|---|
| **Instant Demo** | ~1 M | ~1 MB | < 20 MB | Tiny FP32 model, character tokenizer, loss visibly drops in seconds |
| **Pocket Phone** | ~500 M | ~36 MB | < 80 MB | 11 physical layers, 3× folded, 1.58-bit ternary |
| **Potato Laptop** | ~2 B | ~107 MB | < 150 MB | 15 physical layers, 4× folded |
| **Deep Folded** | ~10 B | ~251 MB | < 220 MB | 20 physical layers, 8× folded |

“Virtual” params = physical params × loop count. Only physical weights live on disk. The dashboard shows the exact numbers for every model you create.

> **Honest note:** MeZO is sample-inefficient. Instant Demo is the fast way to see the loop work: it uses a character tokenizer and 300 steps, so the loss drops visibly, but 300 steps on a 9 KB corpus only teaches spelling and local rhythm, not reasoning. The large presets are real, streamable models, but training them on a CPU is slow: expect seconds to minutes per step at 256-token context. Quantized presets use coarse sign updates on packed codes; the FP32 Instant Demo uses smooth MeZO updates.

---

## What is implemented

### 1. Attention Routing Kernels (Ark)

For each token, KV group, and layer, a learned router computes

```text
p_t = σ(W_R x_t),     r_t = 1[p_t > τ]
```

- `r_t = 1` → the entry is retained in a packed KV cache and read with the exponential kernel `exp(qᵀk / √d)`.
- `r_t = 0` → the entry is folded into a fixed-size recurrent state `S_t, z_t` through the non-negative feature map `φ(x) = 1 + ELU(x)`.
- Both memories share a data-dependent scalar forget gate `f_t ∈ (0,1)`.
- The two branches are merged under **one shared normalizer** using log-mass softmax, exactly as in Eq. 12 of the paper.
- The linear branch has its own **QK LoRA adapters** and per-branch **QK-RMSNorm**.
- No RoPE: decay carries position for both branches and keeps linear features non-negative.

The router is trained with the paper’s **sampled-query KL distillation loss**: `|Q| = 10` query positions per sequence, teacher = full decayed softmax, student = the routed mixture, plus a one-sided compression-budget penalty with an adaptive `λ`.

### 2. Vertical space folding

Only `L_phys` physical blocks are stored. Hidden states loop through them `K` times, with tiny per-loop step embeddings and gates. A per-layer depth router lets easy tokens exit early. A model with 20 physical blocks and 8 loops behaves like a 160-layer virtual stack while storing 20 layers of weights.

The training curriculum unfolds automatically: `1 loop / 256 ctx → 2 / 512 → 4 / 2048 → 8 / 8192`, as loss allows.

### 3. “Chocolate Drip” out-of-core streaming

- Flat `.arkmodel` file: header + tensor table + packed weights + per-row scales.
- **1.58-bit ternary** packing (5 weights/byte, codes `{-1,0,+1}`) or **4-bit** (2/byte, codes `-8..7`).
- `mmap` + 2 MB tile streamer with a **ping-pong double buffer** and next-tile prefetch.
- `madvise(MADV_DONTNEED)` drops pages after use so RSS stays bounded instead of tracking the file size.
- During training, only the active tile is unpacked into a scratch buffer; the rest stays on disk.

### 4. Forward-only MeZO training

No backward graph and no AdamW state. For each step:

```text
θ ← θ + εz          # deterministic z ∈ {±1}
L+ = forward()
θ ← θ − 2εz
L− = forward()
θ ← θ + εz − lr · (L+ − L−)/(2ε) · z
```

The same RNG seed regenerates `z` for every tile, so the engine never stores a full perturbation vector. The router KL loss and budget penalty are part of the scalar objective, so MeZO trains the router too. The whole step is applied directly to the mmap’d file.

---

## Repository layout

```text
ark/
├── install.sh              # cross-platform / Termux installer + `arkforge` shortcut
├── Makefile                # make, make run, make test
├── README.md
├── core/
│   ├── ark_core.h          # format, ping-pong buffer, Ark state structs
│   ├── ark_math.c          # packed ternary/int4 matmul, kernels, RNG, sampling
│   ├── ark_stream.c        # mmap model I/O, tile streamer, MeZO tile updates
│   ├── ark_train.c         # Ark forward, router KL, MeZO, generation
│   └── main.c              # CLI + JSONL IPC bridge
├── server/
│   ├── app.py              # stdlib HTTP + SSE server and process manager
│   └── tokenizer.py        # byte/BPE tokenizer trainer + dataset chunker
├── web/
│   ├── index.html          # dashboard
│   ├── style.css           # responsive dark UI
│   └── app.js              # SSE charts, controls, X-Ray visualizer
├── data/
│   └── starter_corpus.txt  # bundled zero-setup dataset
├── tests/
│   └── smoke_test.py       # end-to-end create → train → verify → generate
└── docs/
    └── Ark.pdf             # the Attention Routing Kernels paper
```

---

## CLI

The C engine speaks JSONL so the Python server (or any other tool) can drive it.

```bash
# create
./bin/arkforge-core create --out model.arkmodel --preset tiny --vocab 512

# inspect
./bin/arkforge-core info --model model.arkmodel

# train (emits one JSON object per line on stdout)
./bin/arkforge-core train --model model.arkmodel --tokens tokens.bin \
  --steps 200 --batch 1 --ctx 256 --loops 1 --lr 0.02

# generate (prompt is a comma-separated token-id list)
./bin/arkforge-core generate --model model.arkmodel \
  --prompt-tokens "84,267,108" --max-tokens 48 --temp 0.8 --top-k 40 --trace
```

`tokens.bin` is little-endian int32. The Python tokenizer writes it for you.

### HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | server + core status |
| GET | `/api/presets` | preset metadata |
| GET | `/api/models` | model zoo |
| POST | `/api/models/create` | create from `{name, preset, text, custom}` |
| POST | `/api/train/start` | `{id, steps, ctx, loops, batch, lr, curriculum}` |
| POST | `/api/train/pause` / `resume` / `stop` | process control |
| POST | `/api/chat` | `{id, prompt, max_tokens, temperature, top_k}` |
| GET | `/api/events` | Server-Sent Events telemetry |
| GET | `/api/models/<id>/download` | export `.arkmodel` |
| DELETE | `/api/models/<id>` | delete model |

---

## Build and test

```bash
make            # build bin/arkforge-core
make run        # start dashboard on :8420
make test       # end-to-end smoke test
```

The smoke test creates a tiny model through the HTTP API, trains it for 20 steps on `starter_corpus.txt`, verifies the `.arkmodel` file and RAM bound, then generates text and checks the X-Ray trace.

### Manual checks

```bash
# warning-free build
cc -O3 -std=c11 -Wall -Wextra -Wpedantic \
   -o bin/arkforge-core core/*.c -lm

# memory safety (optional)
cc -g -O1 -std=c11 -fsanitize=address \
   -o /tmp/ark_asan core/*.c -lm
```

---

## Model format

```text
ark_header_t          magic "ARKMDL01", dims, quant, loops, training counters
ark_tensor_entry_t[]  name, dims, quant, packed offset, scale offset
packed weight data    ternary 5/byte, int4 2/byte, or fp32
per-row fp32 scales   dequantized value = code × scale
```

All integers are little-endian. The header is updated in place and `msync`’d after each MeZO step, so a trained model is always a valid file.

---

## Why this is hard on a potato

A conventional training stack needs the weights, gradients, and AdamW moments in RAM at once. For a 1B-parameter model that is roughly 16 GB before activations. ArkForge instead:

- keeps physical weights packed on disk,
- streams one 2 MB tile at a time,
- uses two forward passes instead of a backward graph,
- carries a fixed-size recurrent state plus a ~10% KV cache,
- and folds depth by looping the same physical blocks.

That is the trade: far less memory and no CUDA, in exchange for more I/O and slower steps.

---

## Limitations

- This is a research/education playground, not a production LLM.
- MeZO needs many steps; the Instant Demo shows the mechanics quickly, not GPT-quality text.
- The big presets are real on-disk models, but CPU training is I/O-bound and slow.
- Quantized training updates packed codes with sign-SGD; FP32 models use smooth MeZO.
- Pause uses `SIGSTOP` and is POSIX-only. Stop flushes the model and exits cleanly.

---

## Paper

> **Attention Routing Kernels: Not Every Token Deserves Softmax**
> Aviv Bick, Arshia Afzal, Roger Waleffe, Aakash Lahoti, Mostofa Patwary,
> Mohammad Shoeybi, Bryan Catanzaro, Eric P. Xing, Albert Gu.
> `docs/Ark.pdf` · arXiv:2612.06276

ArkForge is an independent implementation of the paper’s core ideas plus the
space-folding, disk-streaming, and MeZO systems described above. It is not the
authors’ official code.

## License

MIT. See `LICENSE`.
