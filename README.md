# ArkForge

**Ultra-low-RAM, space-folded AI training and inference for potatoes, laptops, and Android phones.**

ArkForge is a self-contained C11 engine plus a zero-dependency localhost dashboard. It implements the **Attention Routing Kernels (Ark)** architecture from *"Not Every Token Deserves Softmax"* (`docs/Ark.pdf`), adds vertical **space folding**, streams quantized weights from disk with a **ping-pong mmap** buffer, and trains with **closed-form RLS plus forward-local analytic updates** — no PyTorch, no CUDA, no Triton, no backward graph, and no optimizer state files.

```text
physical weights on disk  ──mmap──▶  2 MB tile  ──▶  ping-pong buffer  ──▶  Ark block
                                      ▲                                     │
                                      └──────── prefetch next tile ──────────┘
```

### New in 1.7: Wave-Jolt, error-feedback ternary, and autonomous curiosity

- **Bidirectional Two-Way Electric Monks.** Each pulse now runs a forward nudged wave (`Tile_1 -> Tile_last`) and a backward adjoint wave (`Tile_last -> Tile_1`), combining the adjoint with the local contrastive state (`h_nudged - h_free`). Live telemetry exposes `wave_forward_pulses` and `wave_backward_pulses` alongside EF flips.
- **8-bin sequence-order summaries.** Every active tile keeps eight positional `d_model` summaries instead of one flat average. Beginning, middle, and end word order survive folded layers and multi-GB token streams while the summary budget stays under **4 MB**.
- **Adaptive Frontier Horizon.** The Session card defaults to an auto-scaled token horizon: 1M–100M parameters ramp from 500M to 50B tokens, 500M–10B ramp from 250B to 15T, and 10B–1T+ saturates at **15T tokens**. Uncheck the box for a manual 1M–50T slider and exact input.
- **Ark-guided fast-forward.** Low-surprise sub-chunks scored by the router pass through the recurrent state without a local tile write, while high-surprise chunks receive the full bidirectional update. Telemetry reports skipped sub-chunks and fast-forwarded tokens.
- **Task C — Electric Monks global Wave-Jolt.** A tiny 1D resonant chain (under 2 MB) carries a learned error pulse across the active tile chain at a configurable cadence (default **4 Hz / 250 ms**). Loose layers that are not in the current local tile still receive a coherent global update, so depth stays synchronized without a full backward graph. The hardware card has a checkbox and a 1–20 Hz unlockable slider; the C engine reloads `hardware.cfg` between steps, so changes apply live.
- **Error-feedback ternary weights.** Packed `{-1, 0, +1}` tiles keep a signed residual nibble per weight. Small gradients accumulate in the residual and only flip a ternary weight when the residual crosses the decision boundary, giving near-FP16 update precision with a 1.58-bit file. Live telemetry reports the cumulative **EF flips**.
- **Threshold-gated autonomous curiosity.** Enable **Autonomous Live Internet Learning** in the data card. Below the configured virtual-parameter and warmup-step threshold it stays locked; after crossing it, it turns unanswered/high-loss prompts and active scopes into targeted queries, cross-checks public sources, distills dense axioms plus a verified code/reasoning pattern, and streams the result into the rolling 20 MB training buffer. If the network is unavailable it uses the bundled offline seed and still records a cross-check log.

---

## Quickstart (2 steps)

```bash
bash install.sh
arkforge
```

The installer detects Linux, macOS, WSL/MSYS2, or Android Termux, installs missing build tools, compiles `bin/arkforge-core`, and installs a global `arkforge` shortcut. `arkforge` starts the dashboard at **http://127.0.0.1:8420**, prints a URL banner, and opens your browser.

In the dashboard:

1. Click **+ New Model**. Pick a target size with the chips or slider (1 M → 1 T virtual, or type any size), choose a save folder/drive, and optionally drag the **Disk space budget** slider.
2. Select **training scopes**: Reasoning & Logic, Coding & Algorithms, UI/UX & Web Design, 3D Web & Shaders, Agentic Tool-Use, and General Knowledge. Each scope has a bundled offline corpus; optional **Auto-fetch fresh examples** pulls public Hugging Face rows when the network is available.
3. Choose a **pace** — Continuous until you pause, Quick Warmup (500 steps), Skill Pass (5,000), Deep Run (25,000), or Target loss — then press **Create & Start Training**. Use **Frontier Omni-Scope** to train every bundled domain at once.
4. Watch the shared progress bar, ETA, per-scope step counts, loss/perplexity, throughput, RAM, disk streaming, KV retention, and unfolded depth update live in **Advanced Telemetry**.
5. Open **Chat & X-Ray** for a message-bubble chat feed. Settings collapse into one row; each model reply has its own **Ark X-Ray** button that colors prompt tokens kept in the exact KV cache (`r_t = 1`) versus folded into the recurrent state (`r_t = 0`).
6. Tune **Hardware** (Safe Mode, RAM cache percentage, GPU VRAM) and use **Move to Another Folder / Drive** for checksum-verified relocation without losing training progress.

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
arkforge --no-update        # skip the startup git fetch/rebuild
arkforge --offline          # same as --no-update; useful on planes/phones
```

On every launch, `arkforge` performs a short-timeout `git fetch origin main`. If
`origin/main` has new commits, it prints **Updating ArkForge to latest version...**,
fast-forwards the checkout, rebuilds `bin/arkforge-core` when core/build files
changed, re-syncs the launcher, and starts the fresh dashboard. Offline starts
skip silently. The dashboard sidebar also shows the current commit badge and a
**Check / Pull Latest Update** button backed by `GET /api/version` and
`POST /api/update`.

The C core also exposes the elastic repack command directly:

```bash
bin/arkforge-core repack --model ~/.arkforge/models/<id>/model.arkmodel --layers 4 --loops 2
bin/arkforge-core repack --model ~/.arkforge/models/<id>/model.arkmodel --shrink --factor 0.55
```

---

## Target sizing

You choose the **virtual parameter target**; ArkForge solves for the physical shape, fold depth, quantization, tokenizer, disk budget, and RAM envelope. The **Disk space budget** slider then lets you trade depth for disk space without recreating the model.

| Target | Default shape | Virtual params | Physical disk | Engine RAM |
|---|---|---:|---:|---:|
| **Instant Demo · 1 M** | d96 · 5 layers · 2× folded · FP32 · char tokenizer | ~1.03 M | ~2 MB | ~31 MB |
| **Pocket Phone · 500 M** | d1792 · 18 layers · 1× · ternary | ~501 M | ~98 MB | ~57 MB |
| **Potato Laptop · 2 B** | d1792 · 54 layers · 1× · ternary | ~2.01 B | ~392 MB | ~57 MB |
| **Hyper-Folded · 10 B** | d4096 · 53 layers · 1× · ternary | ~10.03 B | ~1.9 GB | ~95 MB |
| **Century · 100 B** | d4096 · 418 layers · 1× · ternary | ~100 B | ~19 GB | ~95 MB |
| **Trillion · 1 T** | d6144 · 1875 layers · 1× · ternary | ~1.00 T | ~191 GB | ~112 MB |
| **1 T compact probe** | d1280 · 10 layers · 4096× folded · ternary | ~1.0 T | ~48 MB | ~47 MB |

“Virtual” params = physical params × loop count. The dashboard shows the exact disk size, RAM estimate, shape, fidelity label, and maximum expansion capacity. Drag the disk slider left to fold adjacent physical blocks; ArkForge repacks the `.arkmodel` on disk and keeps RAM flat.

### Disk budget, custom folders, and elastic repack

- **Disk space budget** in the New Model dialog previews the exact repacked size and fidelity. A lower budget folds more physical layers into loop passes; a higher budget restores full fidelity.
- **Save folder / drive location** lets you place models on an external drive, an SD card, or a Termux shared-storage path. Use **Browse** or a quick-folder chip. The chosen path is recorded in the local registry, so models remain discoverable after restart.
- **Apply disk size** on an existing model calls the C repack command while training is paused. It preserves every physical weight, rewrites the header and tensor table, and can shrink or expand the file without loading the full model into RAM.
- **Frontier Omni-Scope** selects every built-in domain at once (38 scopes), builds a balanced training corpus across reasoning, coding, design, agents, writing, science, and more, and still works offline.

### Hardware budgets, live test chat, and safe model moves

- **Dynamic RAM cache slider.** Safe Mode keeps the engine near 150 MB. Uncheck it and drag the percentage slider (5–100%) to let ArkForge pin unpacked hot weight tiles in spare RAM. The server writes `hardware.cfg`; the running C engine reads `cache_mb` between steps, so the budget changes without restarting training.
- **Wave-Jolt controls.** The hardware card exposes a default **Wave-Jolt frequency** checkbox and a 1–20 Hz slider. The same `hardware.cfg` is reloaded by the C engine each step, so a change takes effect mid-run without restarting. Telemetry shows jolt count, tiles touched, and error-feedback flips.
- **GPU/VRAM detection.** ArkForge probes `nvidia-smi`, ROCm, OpenCL, macOS Metal, and Windows display adapters. When a runtime is found, the checkbox and VRAM percentage slider unlock; when no compatible GPU exists, the controls stay safely disabled and training remains CPU-only. The C engine uses optional `dlopen`/`LoadLibrary` runtime hooks and never hard-links CUDA or OpenCL.
- **Live mid-training test chat.** Chat with a model while it trains. ArkForge cooperatively pauses at the next step boundary, generates from the current weights, then automatically resumes the same training session. The readiness badge explains whether the model is in Baby Stage (<25 steps), Early Babble (<250), Forming Patterns (<2,000), or a Coherent Specialist. A **25 Quick Warmup Steps** button gets a new model out of random-character territory. The chat context selector offers 4K, 16K, and 64K token windows.
- **Safe model relocation.** **Move to Another Folder / Drive** computes the exact total size of every file in the model folder, checks destination free space before touching anything, pauses training, streams files with SHA-256 verification, updates the local registry, removes the old copy, and resumes training from the new drive. A move is blocked when the destination does not have enough space.

### Breakthrough: O(1) virtual scaling

The engine stores one compact physical brain and reuses it with a **mixture of loops**:

- **Loop capacity** comes from a small set of per-step embeddings/gates and QK adapters. Adding virtual layers adds a few kilobytes, not another full transformer.
- **Active hop budget** is bounded at 32 (default 16). A forward pass visits at most 32 loop slots, not all `K` virtual layers, so compute and RAM stay flat as `K` grows from 1 to 4096.
- **Recurrent state** is sized by the hop budget (`K_max = 32`), never by the virtual loop count.
- **Closed-form RLS readout** accumulates compact `d_model × d_model` and `d_model × vocab` correlations, then solves the vocabulary projection directly with Cholesky on a warmup schedule (steps 1/3/7, then every 15). **Forward-local analytic updates** adjust one 2 MB tile from a short activation capture and release it immediately. No backward graph, no optimizer file, no full-model activation cache.
- **Hot/cold ternary kernels.** Cold streamed tiles use bit-slice POPCNT (`+1`/`-1` masks × eight activation bit-planes); hot pinned cache tiles use the AVX2/NEON int8 dot. The tile cache also stores the twin masks, so a cold tile never needs a second unpack. On the 50M probe this cuts a 64-token step from 20–30 s to about **0.38 s** while the engine stays at ~14 MB RAM.
- **Live controls:** set compute threads and active loop hops in the New Model dialog; thread changes are picked up between steps via `threads.cfg`.

The result: a ~48 MB compact file can expose ~1 T virtual parameters while the engine stays under ~50 MB of RAM. At full fidelity, the same 1 T brain is a ~191 GB `.arkmodel` file streamed through the same 2 MB tile buffer.

### Training scopes

The dashboard ships **38 bundled offline scopes** in `data/scopes/`, grouped into six collapsible category pills:

| Category | Built-in scopes |
|---|---|
| **Reasoning** | Chain-of-Thought, Mathematics & Proofs, Symbolic Logic, Critical Thinking, Scientific Reasoning, Planning & Strategy |
| **Coding** | Python, C/C++ Systems, JavaScript/TypeScript, Algorithms, Debugging & Code Review, SQL, APIs & Backend, Terminal/Bash |
| **Design & 3D** | UI/UX Systems, HTML/CSS, Web Animations, Three.js/WebGL, GLSL Shaders, Game Mechanics, SVG & Generative Art |
| **Agents** | Agentic Tool-Use, JSON & Structured Outputs, Workflow Planning, RAG & Context Synthesis, Prompt & Instruction Following |
| **Writing** | General Knowledge, Clear Explanations, Storytelling, Technical Docs, Summarization & Editing, Multilingual Translation |
| **Science & More** | Physics & Engineering, Biology & Chemistry, Finance & Economics, Cybersecurity & Networking, Product & Startup, Study & Exam Prep |

Use the live search box to filter the library. If you type a domain that is not listed, ArkForge offers **+ Add Custom Scope: '<query>'**; custom scopes persist in your ArkForge home and get an offline seed pack immediately.

### Autonomous Data Scout

When **Auto-fetch fresh examples** is enabled, the Data Scout searches public sources with the Python standard library only:

- Hugging Face Hub dataset search and datasets-server rows
- GitHub public repositories, READMEs, and code search when a token is available
- StackExchange Q&A, Wikipedia extracts, and arXiv abstracts
- A lightweight general-web tutorial extractor

Results are cleaned, deduplicated with SHA-256, and appended to the bundled seed text. The scout always has an offline fallback, so Termux and rate-limited machines keep training. The **Data Scout feed** in the training panel shows the current source and queued examples.

Datasets are assembled in a rolling UTF-8 buffer capped at **20 MB**. When the cap is reached, the oldest chunks are dropped and the newest tail is kept; `tokens.bin` is capped at 20 MB (5,000,000 int32 tokens) by the same policy. Scopes can be changed after creation while training is paused. The tokenizer and token stream are rebuilt automatically, and per-scope step/token counts are preserved.

> **Honest note:** RLS and local analytic updates replace random MeZO guesses, so tiny FP32 models lock onto spelling, turn structure, and common answers in 20–30 steps. Large quantized models still stream real `.arkmodel` weights through the 2 MB tile buffer, and CPU training cost grows with context length. The bundled conversation memory is local retrieval over the model's own `data.txt`, never a cloud call.

---

### CPU step-speed benchmark

The repo ships a repeatable CPU-only benchmark:

```bash
python3 tests/benchmark_50m.py
```

It creates a 50M virtual folded model, trains 10 steps at 64 tokens, checks the
`.arkmodel`, RAM bound, decreasing loss, and spaced chat text. A reference run
on the 4-vCPU container reports about **0.38 s/step**, **13–14 MB peak engine
RAM**, and a loss move from **6.65 → 6.03**. The hot path uses `-march=native`
when available, OpenMP when available, and a portable scalar fallback otherwise.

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

The training curriculum unfolds automatically: `1 loop / 256 ctx → 2 / 512 → 4 / 1024 → 8 / 8192`, as loss allows. A 4096-loop model still visits only the active hop budget (≤32) per token.

### 3. “Chocolate Drip” out-of-core streaming

- Flat `.arkmodel` file: header + tensor table + packed weights + per-row scales.
- **1.58-bit ternary** packing (5 weights/byte, codes `{-1,0,+1}`) or **4-bit** (2/byte, codes `-8..7`).
- `mmap` + 2 MB tile streamer with a **ping-pong double buffer** and next-tile prefetch.
- `madvise(MADV_DONTNEED)` drops pages after use so RSS stays bounded instead of tracking the file size.
- During training, only the active tile is unpacked into a scratch buffer; the rest stays on disk.

### 4. Closed-form RLS + forward-local analytic training

No backward graph and no AdamW state.

```text
A += Σ h hᵀ                    # d_model × d_model
B[:, y] += Σ h                 # d_model × vocab
W_head = (A + λI)⁻¹ B           # Cholesky solve, amortized
tile ← tile − lr · ∇ local-predictive-loss(tile)
```

The running correlations stay compact (a few MB for tiny/medium models). Each step also captures one 2 MB tile's input and a tiny target projection, applies the exact local gradient in place, then frees those activations before touching the next tile. The router KL loss and retention budget remain part of the objective, and the head/tile writes go directly to the mmap'd file.

---

## Repository layout

```text
ark/
├── install.sh              # cross-platform / Termux installer + `arkforge` shortcut
├── launcher.sh             # auto-update launcher template (git fetch + rebuild)
├── Makefile                # make, make run, make test
├── README.md
├── core/
│   ├── ark_core.h          # format, ping-pong buffer, Ark state structs
│   ├── ark_math.c          # packed ternary/int4 matmul, kernels, RNG, sampling
│   ├── ark_stream.c        # mmap model I/O, tile streamer, pinned-tile cache
│   ├── ark_train.c         # Ark forward, router KL, RLS + local analytic training
│   ├── ark_gpu.c           # optional dlopen/LoadLibrary GPU runtime probe
│   └── main.c              # CLI + JSONL IPC bridge
├── server/
│   ├── app.py              # stdlib HTTP + SSE server and process manager
│   ├── datasets.py         # scope registry, conversation turns, dataset builder
│   ├── sizing.py           # target params → d_model / layers / loops / quant
│   └── tokenizer.py        # byte/BPE tokenizer trainer + dataset chunker
├── web/
│   ├── index.html          # bubble chat, train controls, telemetry
│   ├── style.css           # responsive dark UI
│   └── app.js              # SSE charts, scopes, custom sizing, X-Ray
├── data/
│   ├── starter_corpus.txt  # bundled zero-setup dataset
│   └── scopes/             # bundled offline corpora for six training scopes
├── tests/
│   └── smoke_test.py       # end-to-end create → train → verify → generate
└── docs/
    └── Ark.pdf             # the Attention Routing Kernels paper
```

---

## CLI

The C engine speaks JSONL so the Python server (or any other tool) can drive it.

```bash
# create a custom shape (the dashboard does this for you)
./bin/arkforge-core create --out model.arkmodel --vocab 2048 \
  --d-model 1536 --heads 16 --kv-heads 4 --ff 4608 --layers 6 --loops 3

# inspect (prints physical/virtual params, fold capacity, quant, counters)
./bin/arkforge-core info --model model.arkmodel

# expand virtual capacity without touching weights
./bin/arkforge-core expand --model model.arkmodel --loops 8

# train (emits one JSON object per line on stdout)
./bin/arkforge-core train --model model.arkmodel --tokens tokens.bin \
  --steps 200 --batch 1 --ctx 256 --loops 1 --lr 0.02 \
  --max-loops 8 --stage-steps 100 --start-step 0 \
  --pause-flag pause.flag --stop-flag stop.flag

# generate (prompt is a comma-separated token-id list)
./bin/arkforge-core generate --model model.arkmodel \
  --prompt-tokens "84,267,108" --max-tokens 48 --temp 0.8 --top-k 40 --trace
```

`tokens.bin` is little-endian int32. The Python tokenizer writes it for you.

### HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | server + core status |
| GET | `/api/scopes` | six scope definitions + offline corpus paths |
| GET/POST | `/api/estimate` | solve a target param count into a shape |
| GET | `/api/models` | model zoo |
| GET | `/api/models/<id>` | model metadata |
| GET | `/api/models/<id>/progress` | compact training progress + per-scope counters |
| POST | `/api/models/create` | `{name, target_params, scopes, text, online, vocab}` or legacy `{preset}` |
| POST | `/api/models/<id>/scopes` | rebuild `tokens.bin` for new scopes |
| POST | `/api/models/<id>/expand` | `{target_params}` → more fold loops |
| POST | `/api/models/<id>/rename` | `{name}` |
| POST | `/api/train/start` | `{id, mode, loops, ctx, target_loss}`; modes: `continuous`, `warmup`, `skill`, `deep`, `target_loss` |
| POST | `/api/train/pause` / `resume` / `stop` | pause/resume/stop without losing weights |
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

All integers are little-endian. The header is updated in place and `msync`’d after each analytic step, so a trained model is always a valid file.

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
- RLS converges quickly on tiny FP32 models; this is a compact local assistant, not GPT-quality text.
- The big targets are real on-disk models, but CPU training is I/O-bound and slow.
- Quantized models use the streamed tile path; FP32 Instant Demo gets the full closed-form head solve.
- Pause is cooperative: the engine checks a pause flag after each step, so the current step finishes and the file stays valid. Stop flushes the model and exits cleanly. Both work on POSIX and Windows.
- Online dataset fetching is best-effort. If the network or Hugging Face is unavailable, ArkForge silently falls back to the bundled offline corpus.
- The 1 M Instant Demo is deliberately tiny and character-level. It is a mechanics demo, not a chatbot.

---

## Paper

> **Attention Routing Kernels: Not Every Token Deserves Softmax**
> Aviv Bick, Arshia Afzal, Roger Waleffe, Aakash Lahoti, Mostofa Patwary,
> Mohammad Shoeybi, Bryan Catanzaro, Eric P. Xing, Albert Gu.
> `docs/Ark.pdf` · arXiv:2612.06276

ArkForge is an independent implementation of the paper’s core ideas plus the
space-folding, disk-streaming, and RLS/local analytic systems described above. It is not the
authors’ official code.

## License

MIT. See `LICENSE`.
