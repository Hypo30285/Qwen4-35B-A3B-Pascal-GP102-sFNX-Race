# Multi-GPU GP102 Deployment & Multi-Client Browser / GUI Guide

This guide covers how to run **Qwen4-35B-A3B Pascal `GP102` `sFNX` Race Edition** across **2, 4, or 8 Pascal `GP102` GPUs** (Quadro P6000, Tesla P40, GTX 1080 Ti, Titan Xp) on **Intel Ivy Bridge (Xeon E5 v2) and newer CPUs**, and how to serve simultaneous **browser users, desktop Linux GUI users, and OpenAI/Anthropic API clients**.

---

## 1. Pascal `GP102` Die Optimization (`sm_61`, Zero Tensor Cores)

This engine is specifically compiled and tuned for the **NVIDIA Pascal `GP102` die (`sm_61`)**:

| Pascal `GP102` GPU | Silicon (`sm_61`) | SMs / CUDA Cores | Base / Boost Clock | VRAM | Memory Type & Bus | Memory Data Rate | Per-Card Bandwidth | Dual-GPU (`2×`) BW | TDP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce GTX 1080 Ti** | `GP102-350-K1-A1` | `28` / `3,584` | `1,480 / 1,582 MHz` | `11 GB` (`11,264 MiB`) | `GDDR5X`, `352-bit` | **`11.0 Gbps`** | **`484 GB/s`** | **`968 GB/s`** | `250 W` |
| **Quadro P6000** | `GP102-875-A1` | `30` / `3,840` | `1,417 / 1,530 MHz` | `24 GB` (`24,576 MiB`) | `GDDR5X`, `384-bit` | `9.0 Gbps` | `432 GB/s` | `864 GB/s` | `250 W` |
| **Tesla P40** | `GP102-895-A1` | `30` / `3,840` | `1,303 / 1,531 MHz` | `24 GB` (`24,576 MiB`) | `GDDR5`, `384-bit` | `7.2 Gbps` | `346 GB/s` | `692 GB/s` | `250 W` |
| **Titan Xp** | `GP102-450-A1` | `30` / `3,840` | `1,405 / 1,582 MHz` | `12 GB` (`12,288 MiB`) | `GDDR5X`, `384-bit` | `11.4 Gbps` | `548 GB/s` | `1,096 GB/s` | `250 W` |

- **Memory Bandwidth Note:** GTX 1080 Ti (`484 GB/s`) delivers **`+12.0%` higher GDDR5X bandwidth per card** than Quadro P6000 (`432 GB/s`) despite having `28` vs `30` SMs, so VRAM-resident decode steps run faster per byte fetched on native `1080 Ti` silicon. On `2× GTX 1080 Ti` (`FNX_ARENA=1` dynamic `ExpertCache`), cold expert swaps depend on `PCIe 3.0 x16` and host RAM bandwidth (`128 GB` DDR3-1866 ECC on the verification host).

Unlike Volta (`sm_70`) or Ampere (`sm_86`), `GP102` has **no FP16/BF16 Tensor Cores (`HMMA`)** and has `48 KB` static shared memory per block. This build strips Volta/Tensor-Core paths and runs pure Pascal `sm_61` kernels:
- **Split-`Q8S` Routed MoE (`src/moe_q8s.cuh`):** In-place `[int8 q | uint16 d]` weight repacking for coalesced 128-bit `LDG.128` + native Pascal `__dp4a` INT8 dot products (`0 B` stack, `0 B` register spills, zero extra VRAM).
- **Shared-Expert Fusion (`sh_in`) + `48 KB` Gated DeltaNet (`k_gdn_ch_rec61`)** + **Pascal `sm_61` warp emulation (`src/sm61_compat.cuh`)**.
- **CUDA Requirement:** Compile with **CUDA 12.x** (`CUDA < 13.0`; NVIDIA dropped `sm_61` codegen in CUDA 13).

### Supported Multi-GPU Card Counts (`FNX_NCARD`)
Every transformer layer (attention heads, Gated DeltaNet recurrent heads, MoE/FFN projections, and KV cache) is split across all cards using true **Tensor Parallelism (`TP`)** with peer-to-peer PCIe BAR1 store allreduce (`k_ring3`), verified at compile time by `src/card_split.hpp`:

| Model (`FNX_MODEL`) | Supported GPU Counts (`FNX_NCARD`) | Hardware-Verified | Why These Counts? |
| :--- | :---: | :---: | :--- |
| **`qwen4_35b`** *(Default Race)* | **`2`, `4`, or `8` GPUs** | `2` GPUs (Dual P6000) | Attention & recurrent value heads divide cleanly by powers of 2 (`3` & `6` rejected at compile time) |
| **`27b`** *(Qwen3.8-27B Dense)* | **`2`, `3`, or `4` GPUs** | `2` GPUs | Head placement validated for `2`, `3`, or `4` cards |
| **`fnx`** *(Flash-Next 180B MoE)* | **`2`, `3`, `4`, `6`, or `8` GPUs** | `2` & `3` GPUs | Full upstream `sFNX` multi-card set (max `8` due to CUDA PCIe peer limit) |

### GP102 Card & VRAM Sizing Matrix (`Qwen4-35B-A3B`)

| GP102 Rig | Total VRAM | Build Flag | Recommended Quant & Config | Expected Use Case |
| :--- | :---: | :---: | :--- | :--- |
| **2× Quadro P6000 (`24 GB`)** | `48 GB` | `FNX_NCARD=2` | Pure **`Q8_0`** (`57 GB` on disk: `36.7 GB` GPU weights + `22.3 GB` `per_layer_token_embd` in host RAM) + `DFlash2-Q8_0` (`~160 MiB/card`) + `131K` KV (`~42.4 GiB` VRAM used) | **Hardware-verified:** `160.0 tok/s` code, `209.2 tok/s` edit, `90%` LiveCodeBench / AIME |
| **2× Tesla P40 (`24 GB`)** | `48 GB` | `FNX_NCARD=2` | Pure **`Q8_0`** (`36.7 GB` GPU + `22.3 GB` RAM) + `DFlash2-Q8_0` + `131K` KV (`serve/sfnx-qwen4-35b-race-2gpu.json`) | Identical VRAM fit to Dual P6000 (~`0.80×` decode speed due to `346` vs `432 GB/s` GDDR5) |
| **4× Quadro P6000 / 4× Tesla P40** | `96 GB` | `FNX_NCARD=4` | Pure **`Q8_0`** (`~9.2 GB/card` GPU weights) + `262K` ctx (`serve/sfnx-qwen4-35b-race-4gpu.json`) or `--batch 8` | High-concurrency multi-user server + long context |
| **4× GTX 1080 Ti (`11 GB`) / 4× Titan Xp (`12 GB`)** | `44–48 GB` | `FNX_NCARD=4` | Pure **`Q8_0`** (`~9.2 GB/card` GPU weights + `~160 MiB/card` `DFlash2` + KV cache) | High aggregate GDDR5X bandwidth (`1.94–2.19 TB/s`) |
| **8× GTX 1080 Ti (`11 GB`)** | `88 GB` | `FNX_NCARD=8` | Pure **`Q8_0`** (`~4.6 GB/card` GPU weights) + `262K` ctx + `--batch 8` | Maximum GP102 multi-user throughput |
| **2× GTX 1080 Ti (`11 GB`)** | `22 GB` | `FNX_NCARD=2` | **`Q4_K` routed experts** + `FNX_ARENA=1` dynamic `ExpertCache` + `data/expert-routes-qwen4-35b.bin` + `DFlash2-Q8_0` (`serve/sfnx-qwen4-35b-q4k-dflash2-2x1080ti.json`) | **VRAM-balloon verified (`11,049 MiB/card` cap):** `9,224 / 9,222 MiB` used, `32K` ctx, `148.3–156.1 tok/s` `fnx_run` (`114.1 tok/s` live HTTP) |

> **System RAM Note (`Qwen4-35B-A3B`):** The full pure `Q8_0` GGUF is `~57 GB` on disk because `token_embd.weight` (`515 MiB`) + `per_layer_token_embd.weight` (`20.75 GiB`, `22.3 GB` total) are kept in **host RAM (`FNX_NGRAM=ram`)** with zero VRAM cost, while `36.7 GB` of transformer/MoE weights are split across your GPUs. Recommend **`>= 32 GB` system RAM** (`>= 64 GB` ideal), or set `FNX_NGRAM=disk` if running on a fast NVMe with less RAM.

### Multi-GPU Operational Tips
1. **Equalize GPU Power Limits:** Tensor-parallel BAR1 spin-waits run at the speed of the slowest card. Match power caps across all cards:
   ```bash
   sudo nvidia-smi -pm 1
   sudo nvidia-smi -i 0,1 -pl 200   # or -i 0,1,2,3 for 4 cards
   ```
2. **Display-Card Headroom:** If one GPU also drives desktop monitors, set `"FNX_GPU1_RESERVE_MIB": "2048"` in your serve config `env` so `bin/sfnx` preserves at least `2 GiB` VRAM for X11/Wayland compositing.
3. **PCIe BAR1 P2P Check:** Some workstation/consumer motherboards report smaller BAR1 windows in sysfs even when P2P works (`FNX_SKIP_BAR1_CHECK=1` is pre-set in the Race configs). Always verify your multi-GPU link once with `./bin/card_check_test`.
4. **Select Specific GPUs:** Set `"gpu": [0, 1]` (or `[0, 1, 2, 3]`) in your serve JSON config; `front.server` maps `CUDA_VISIBLE_DEVICES` automatically and monitors every listed GPU in `/monitor`.

### Verified `2× GTX 1080 Ti (11 GB)` Testing Method & Reproduction Steps

To verify `2× GTX 1080 Ti (11,264 MiB/card)` operation without guessing or mock flags, we ran physical `cudaMalloc` VRAM-cap tests on Dual Quadro P6000s (`200 W / 200 W`, Dual Xeon E5-2697 v2, `128 GB` DDR3-1866 ECC) and recorded all results in [`results/qwen4_35b_q4k_2x1080ti_vram_sim.json`](../results/qwen4_35b_q4k_2x1080ti_vram_sim.json):

1. **Pin Physical Free VRAM to `11,050 MiB/card`:**
   ```bash
   nvcc -O2 -arch=sm_61 tools/vram_balloon.cu -o bin/vram_balloon
   ./bin/vram_balloon 11050 11050 &
   nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv,noheader
   # GPU 0: 13388 MiB used, 11049 MiB free (13380 MiB balloon)
   # GPU 1: 13386 MiB used, 11049 MiB free (12648 MiB balloon + display)
   ```
2. **Collect `40×256` Expert Routing Profile (`data/expert-routes-qwen4-35b.bin`):**
   - Upstream `data/expert-routes.bin` (`196,608` bytes) targets a `48×512` `180B` model and fails validation (`not 81920 tallies`) on `Qwen4-35B` (`40` layers × `256` experts).
   - Also note `bin/fnx_run dflash2` does not write `FNX_ROUTE_FILE`; only `bin/sfnx` (`tools/sfnx.cpp:save_routes()`) and `fnx_run mtp` write it. Running `bin/sfnx` with `FNX_ROUTE_COUNT=1` and `FNX_ROUTE_FILE=data/expert-routes-qwen4-35b.bin` across coding, editing, and prose prompts produced the bundled `81,920`-byte (`2 × 40 × 256` `uint32`) tally file.
3. **Evaluated Paths Inside `11,049 MiB/card` (`FNX_PF_ROWS=256`, `DFlash2 K=7`, `PCUM=0.50`):**
   - **Path A / A+ (`FNX_EXPERT_RAM_GIB=off FNX_ARENA=0`, `100%` VRAM):** Exited `1` (`cudaMalloc of 8 MiB on card 0: out of memory` in `gen`; `cudaMalloc of 450 MiB on card 0: out of memory` with `DFlash2`).
   - **Path B1 (`FNX_CPU_EXPERTS=1 FNX_EXPERT_RAM_GIB=3`):** Exited `1` (`blk.0.ffn_down_exps.weight: sliced by columns, which needs 32-value blocks, not 256`) because `Q4_K` uses `256`-element super-blocks.
   - **Path B2 (`FNX_ARENA=1 FNX_CPU_EXPERTS=0 FNX_EXPERT_RAM_GIB=3`, `ENGINE_RESERVE=1600`, `MTP_RESERVE=256`):** **PASSED** — pinned `6,803` hottest experts (`11.21 GiB`) in VRAM, kept `3,437` cold experts (`5.66 GiB`) in host RAM `ExpertCache`, left `2,366 / 2,408 MiB` free after arena, and delivered **`148.3 tok/s`** (`code1`, `3.24 tok/rd`) / **`156.1 tok/s`** (`edit1`, `6.54 tok/rd`).
   - **Live `:8099` `32K`-Context Server (`serve/sfnx-qwen4-35b-q4k-dflash2-2x1080ti.json`):** **PASSED** — `bin/sfnx` used **`9,224 MiB` (GPU 0) / `9,222 MiB` (GPU 1)** (`1,791 / 1,857 MiB` still free inside the `11,049 MiB` ceiling / `~2.0 GiB` free out of `11,264 MiB` physical VRAM, `58,944` own KV positions / `791,616` lending), completing a 512-token C++17 LRU cache prompt in `4.49 s` (**`114.1 tok/s` end-to-end HTTP**; engine log: **`110.8 tok/s`** think / **`140.8 tok/s`** answer) with **`EDAC CE = 0, UE = 0`**.
4. **VRAM Headroom Tuning Knob (`1080 Ti` OS & Tool Reserve):**
   - `serve/sfnx-qwen4-35b-q4k-dflash2-2x1080ti.json` defaults to **`"FNX_GPU1_RESERVE_MIB": "1024"`** (raising the minimum `512 MiB` headroom to `>= 1 GiB` for OS/display/tools).
   - Need `2.5–3.0 GiB+` free per card without moving down from `Q4_K`? Increase `"FNX_EXPERT_RAM_GIB"` from `"3"` to `"4"` or `"5"` — each extra `+1 GiB` moved to host RAM `ExpertCache` frees **`~512 MiB` per GPU**.
5. **Multimodal Vision on `2× GTX 1080 Ti` (CPU vs. GPU Trade-Off):**
   - **CPU Vision (`serve/sfnx-qwen4-35b-q4k-vision-cpu-2x1080ti.json`, default):** `0 MiB` VRAM, keeps full `~6,154` hot experts (`60.1%`) in VRAM with `~2.3 GiB/card` headroom, encoding `512×512` images in `3.65–4.27 s` (`22.3 s` at `1344×756`).
   - **GPU Vision (`serve/sfnx-qwen4-35b-q4k-vision-gpu-2x1080ti.json`):** Allocates `1,238 MiB` on GPU 0 before `bin/sfnx` sizes its symmetric `ExpertCache`, cutting encode time **`9.7×–16.8×`** (`217–431 ms` at `512×512`, `2,292 ms` at `1344×756`, `cos = 0.99999827`, auto CPU fallback) in exchange for **`~726 MiB/card` (`~880` fewer hot routed experts)** when GPU 1 already holds `1,024 MiB` display reserve (`~1.8 GiB` free GPU 0 / `~3.0 GiB` free GPU 1). See [`docs/AGENT_HARNESS_AND_VISION_GUIDE.md`](AGENT_HARNESS_AND_VISION_GUIDE.md) for full details.

---

## 2. Host CPU Compatibility: Intel Ivy Bridge (Xeon E5 v2) & Newer

All native binaries (`bin/sfnx`, `bin/fnx_run`, `bin/sfnx-gui`) compile by default with:
```text
-march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma
-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=ON -DGGML_AVX512=OFF -DGGML_BMI2=OFF
```
- **Guaranteed Compatible:** **Intel Xeon E5-26xx v2 / Core 3rd-Gen (Ivy Bridge, 2013)** and **every newer x86-64 CPU** (Haswell/Xeon v3, Broadwell/Xeon v4, Skylake/Cascade/Ice/Sapphire Rapids, and AMD Zen 1–5).
- **Zero Newer ISA Requirements:** Binaries contain **zero `AVX2`, `FMA3`, `BMI2`, or `AVX-512` instructions** (verified via `objdump -d` with `0` hits), so they will never crash with `SIGILL` on Xeon E5 v2 workstations like the HP Z420/Z620/Z820 or Dell T3610/T5610/T7610.

---

## 3. Browser Interface & Multi-Client Readiness

Running `python -m front.server --engine sfnx --config serve/<config>.json` launches a full multi-threaded HTTP server (`ThreadingHTTPServer`) that serves **browser users, optional native Linux GUI users, and API clients concurrently** on one port (`:8099` by default):

### Built-In Browser & API Endpoints
| Endpoint | Purpose | Multi-Client Ready? |
| :--- | :--- | :---: |
| **`http://<host>:8099/`** | Built-in `sFNX` Web Chat UI (`front/web/index.html`) with live streaming, collapsible `<think>`, effort controls, and conversation history | **Yes** — multiple browser tabs & LAN devices simultaneously |
| **`http://<host>:8099/monitor`** | Live Multi-GPU & Slot Telemetry Monitor (`front/web/monitor.html`) — shows active decode slots, queue depth, KV pool fill, and per-card GPU stats | **Yes** — live SSE monitor stream |
| **`POST /v1/chat/completions`** | OpenAI-compatible streaming & non-streaming chat API (used by `sfnx-gui`, IDEs, harnesses, Open WebUI) | **Yes** |
| **`POST /v1/messages`** | Anthropic Messages API (Claude Code compatible) + `/v1/messages/count_tokens` | **Yes** |
| **`POST /v1/responses`** | OpenAI Responses API | **Yes** |
| **`GET /health`, `/v1/models`, `/v1/status`** | Readiness probes, auto model discovery, and last-request speed timings | **Yes** |

### LAN / Team Multi-Client Serving
To make the browser UI and API reachable from other machines on your local network, bind `--host 0.0.0.0` and set an API key:
```bash
python -m front.server --engine sfnx \
  --config serve/sfnx-qwen4-35b-race-2gpu-batch4.json \
  --host 0.0.0.0 --port 8099 --api-key "your-team-secret"
```
`front.server` automatically prints the exact LAN URLs (`http://<LAN-IP>:8099/`) for browser clients and `/v1` API clients.

### Choosing Your Concurrency Mode: Peak Solo Speed vs. True Parallel Multi-User Batching

`bin/sfnx` supports **two distinct execution modes** (enforced in `tools/sfnx.cpp` and `tools/sfnx_input.hpp`, `MAX_SLOTS = 8`):

1. **Mode A — Peak Single-User Speed (`--dflash2 --batch 1`):**
   - Configs: `serve/sfnx-qwen4-35b-race-2gpu.json` (`2` GPUs) / `serve/sfnx-qwen4-35b-race-4gpu.json` (`4` GPUs).
   - Delivers **`160.0 tok/s`** code / **`209.2 tok/s`** edit via single-lane `DFlash2` (`K=7`) speculative drafting.
   - **Multi-client behavior:** Multiple browser tabs, `sfnx-gui` windows, and API clients can stay connected concurrently; `front.server` accepts all requests and serves them cleanly in FIFO order with `--conversation-cache-mib` KV prefix reuse so rapid alternating users avoid full prompt re-prefill.
2. **Mode B — True Simultaneous Multi-User Batching (`--batch 2..8`, omit `--dflash2`):**
   - Config: `serve/sfnx-qwen4-35b-race-2gpu-batch4.json` (set `"--batch", "4"` up to `"8"`).
   - Enables upstream `sFNX`'s continuous-batching scheduler (`BGEN` / `BADM`): up to **8 concurrent users decode simultaneously** in shared GPU windows, with prompt chunks interleaved between decode steps and automatic idle KV lane parking.
   - **Measured Dual Quadro P6000 Split-`Q8S` Batched Throughput (`bench_step`):**
     - `1` user (`T=1`): `11.98 ms/step` → **`83.5 tok/s`**
     - `4` simultaneous users (`T=4`): `18.73 ms/step` → **`213.6 aggregate tok/s`** (`53.4 tok/s` each)
     - `6` simultaneous users (`T=6`): `24.07 ms/step` → **`249.3 aggregate tok/s`** (`41.5 tok/s` each)
     - `8` simultaneous users (`T=8`): `29.64 ms/step` → **`269.9 aggregate tok/s`** (`33.7 tok/s` each)

---

## 4. Optional Native Linux Desktop GUI (`sfnx-gui`)

For Linux desktop users who prefer a lightweight floating window over a browser tab, an **optional** zero-bloat native C++17 / GTK3 GUI (`gui/sfnx_gui.cpp`, `~190 KB`) is included:
- **Completely Optional:** Root `make` and `./build_race.sh` do **not** require GTK3. Opt in with `./build_race.sh --with-gui` or `make -C gui race-gui`.
- **Zero `libgtk-3-dev` Headers / Zero Electron:** Links directly against system `libgtk-3.so.0` and obeys the exact same Xeon E5 v2 (Ivy Bridge) zero-AVX2 ISA flags.
- **Live Mode & Vision Pull-Down Switcher (`Mode:` + `⚡ Apply`):** Switch seamlessly between `2× 24 GB` (GPU Vision / CPU Vision / Text Only), `2× 1080 Ti` (CPU Vision / GPU Vision / Text Only), and `⏹ Stop Server (Free All VRAM)` via `--ctl <script>` (auto-detected `./serve/race_ctl.sh` on localhost), while the footer displays live `👁 Vision` vs `Text` status parsed from `/health`.
- **Multi-Client Friendly:** You can run `bin/sfnx-gui --host 127.0.0.1 --port 8099` (or point it at a remote LAN server with `--host <IP> --api-key <KEY>`) right alongside browser tabs on `http://<host>:8099/`.
