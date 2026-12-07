# Multi-GPU GP102 Deployment & Multi-Client Browser / GUI Guide

This guide covers how to run **Qwen4-35B-A3B Pascal `GP102` `sFNX` Race Edition** across **2, 4, or 8 Pascal `GP102` GPUs** (Quadro P6000, Tesla P40, GTX 1080 Ti, Titan Xp) on **Intel Ivy Bridge (Xeon E5 v2) and newer CPUs**, and how to serve simultaneous **browser users, desktop Linux GUI users, and OpenAI/Anthropic API clients**.

---

## 1. Pascal `GP102` Die Optimization (`sm_61`, Zero Tensor Cores)

This engine is specifically compiled and tuned for the **NVIDIA Pascal `GP102` die (`sm_61`)**, which ships on:
- **NVIDIA Quadro P6000** (`24 GB` GDDR5X, `3,840` cores, `432 GB/s`, `250 W` TDP)
- **NVIDIA Tesla P40** (`24 GB` GDDR5, `3,840` cores, `346 GB/s`, `250 W` TDP)
- **NVIDIA GeForce GTX 1080 Ti** (`11 GB` GDDR5X, `3,584` cores, `484 GB/s`, `250 W` TDP)
- **NVIDIA Titan Xp** (`12 GB` GDDR5X, `3,840` cores, `548 GB/s`, `250 W` TDP)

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
| **2× GTX 1080 Ti (`11 GB`)** | `22 GB` | `FNX_NCARD=2` | **`Q4_K` routed experts** (`~20 GiB` GPU) *(pure `Q8_0` `36.7 GB` GPU weights require 4×/8× 1080 Ti)* | Compact 2-card 1080 Ti build (note: shared experts/attention remain `Q8_0`) |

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
- **Multi-Client Friendly:** You can run `bin/sfnx-gui --host 127.0.0.1 --port 8099` (or point it at a remote LAN server with `--host <IP> --api-key <KEY>`) right alongside browser tabs on `http://<host>:8099/`.
