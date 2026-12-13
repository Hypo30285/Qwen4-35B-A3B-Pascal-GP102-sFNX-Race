# Qwen4-35B-A3B Pascal `GP102` Multi-GPU `sFNX` + `DFlash2` Race Engine

![Pascal GP102 sFNX Race Engine](docs/brand/gp102_race_banner.png)

**Pascal `GP102` Die-Optimized (`sm_61`, Zero Tensor Cores) Multi-GPU Tensor-Parallel (`2 / 4 / 8` GPUs) Inference Engine for NVIDIA Quadro P6000, Tesla P40, GTX 1080 Ti & Titan Xp — with Built-In Multi-Client Browser UI, OpenAI/Anthropic APIs, and Optional Native Linux GTK3 GUI.**

- **Pascal `GP102` Audited Pure `Q8_0` + `DFlash2` Weights (Hugging Face):** [Beer-Gut-Boomer/Qwen4-35B-A3B-Uncensored-Q8_0-Pascal-GP102-GGUF](https://huggingface.co/Beer-Gut-Boomer/Qwen4-35B-A3B-Uncensored-Q8_0-Pascal-GP102-GGUF) (`100%` `Q8_0` + `F32`, zero `BF16`/`FP16`/`IQ*`, includes matching `DFlash2-Q8_0` drafter & `SHA256SUMS`)
- **Full Multi-GPU & Multi-Client Guide:** [docs/MULTI_GPU_AND_MULTI_CLIENT_GUIDE.md](docs/MULTI_GPU_AND_MULTI_CLIENT_GUIDE.md)
- **Complete Benchmark & Engineering Dossier:** [docs/QWEN4_35B_SFNX_DFLASH2_Z420_DOSSIER.md](docs/QWEN4_35B_SFNX_DFLASH2_Z420_DOSSIER.md)
- **Upstream Credit:** Derived from **[johnfink8/sfnx](https://github.com/johnfink8/sfnx)** (base commit `9808733`). Full credit for the core `sFNX` tensor-parallel engine, PCIe BAR1 P2P store ring (`k_ring3`), CUDA-graphed Gated DeltaNet + GQA hybrid trunk, continuous multi-slot batching scheduler, and `front/` OpenAI/Anthropic + Browser UI server belongs to **John Fink (`@johnfink8`)**. All Pascal `GP102` (`sm_61`) Split-`Q8S` and native `Q4_K` `__dp4a` MoE kernels (`gu_q4k_launch` + `dn_q4k_launch`), `__dp4a` prefill GEMMs, `DFlash2` `TP=2` speculative engine, Intel Ivy Bridge (Xeon v2+) host adaptations, and optional native GTK3 desktop GUI were built and verified on Dual Quadro P6000 hardware.

---

## Hardware & Instruction-Set Compatibility

### 1. NVIDIA Pascal `GP102` Die-Optimized Multi-GPU (`sm_61`, Zero Tensor Cores)
Specifically engineered for the **Pascal `GP102`** silicon (`sm_61`, native INT8 `__dp4a`, `48 KB` shared memory, CUDA `12.x`):
- **Quadro P6000 (`24 GB` GDDR5X)** — Hardware-verified `2× P6000` (`48 GB`) at **`160.0–209.2 tok/s`** (`100%` pure `Q8_0` + `DFlash2` + `131K` context).
- **Tesla P40 (`24 GB` GDDR5)** — Same `24 GB` VRAM capacity (`2×` = `48 GB`, `4×` = `96 GB`); runs pure `Q8_0` + `DFlash2` + `131K–262K` context identically.
- **GTX 1080 Ti (`11 GB` GDDR5X) / Titan Xp (`12 GB` GDDR5X)** — Run pure `Q8_0` across **`4×` (`44–48 GB`, `FNX_NCARD=4`)** or **`8×` (`88–96 GB`, `FNX_NCARD=8`)** cards, or run **Pascal `Q4_K` routed experts (`dn_q4k_launch` + `gu_q4k_launch`)** on **`2×` `11–12 GB` cards** (~`10.8–11.5 GB/card` with reduced KV context).
- **Multi-GPU Tensor Parallelism (`FNX_NCARD`):**
  - `FNX_MODEL=qwen4_35b`: **`2`, `4`, or `8` GPUs** (compile-time verified in `src/card_split.hpp`; `2` hardware-verified on Dual P6000).
  - `FNX_MODEL=27b`: **`2`, `3`, or `4` GPUs**.
  - `FNX_MODEL=fnx` (180B): **`2`, `3`, `4`, `6`, or `8` GPUs**.
  - Other CUDA architectures (`ARCH=70` V100, `80` A100, `86` RTX 3090, `89`, `90`, `100`, `120`) remain selectable at build time.

### 2. Intel Ivy Bridge (Xeon E5 v2) & Newer CPUs — NO `AVX2`, `FMA3`, `BMI2`, or `AVX-512`
- Compiled strictly with `-march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma` (and `-DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_AVX512=OFF -DGGML_BMI2=OFF`).
- Runs cleanly on **Intel Xeon E5-26xx v2 (Ivy Bridge-EP, 2013)** and **every newer x86-64 CPU** (Haswell/Broadwell/Skylake/Xeon Scalable/AMD Zen) with **`0` `AVX2`, `FMA3`, `BMI2`, or `AVX-512` instructions** verified by `objdump -d`.
- **System RAM:** `Qwen4-35B-A3B` pure `Q8_0` (`~57 GB` GGUF on disk) keeps `22.3 GB` of embedding/PLE tables in host RAM (`FNX_NGRAM=ram`, zero VRAM) and places `36.7 GB` of active weights + `~160 MiB/card` `DFlash2` across GPUs — recommend `>= 32 GB` RAM (`>= 64 GB` ideal, or `FNX_NGRAM=disk` on NVMe).

---

## Verified Headline Performance (`2× Quadro P6000 24 GB`, `200 W / 200 W`, Pure `Q8_0`)

| Benchmark / Workload | Verified Result | Notes |
| :--- | :---: | :--- |
| **Pure Code Decode (`ref/code1.bin`, `N=512`)** | **`160.0 tok/s`** | Split-`Q8S` MoE + `DFlash2` (`K=7`, `FASTHEAD=64`, `PCUM=0.45`, `+70.4%` vs legacy) |
| **Code Edit Decode (`ref/edit1.bin`)** | **`209.2 tok/s`** | `881 tok/s` prefill (`k_pf_moe_dp4a<Q8_0>`) |
| **Prose Decode (`ref/prose1.bin`)** | **`109.9 tok/s`** | Single-user speculative decode |
| **Batched Multi-User Decode (`bench_step`, Split-`Q8S`)** | **`213.6` (`T=4`) / `269.9 agg tok/s` (`T=8`)** | Continuous batching (`--batch 2..8`, `2.09×` faster batched MoE step) |
| **LiveCodeBench v5_v6 (`N=30` stratified)** | **`27/30 (90.0%)` @ `145.4 tok/s`** | `10/10` Easy, `10/10` Med, `7/10` Hard (`131K` ctx, `32K` think, `T=0.6`, `EDAC CE=0`) |
| **AIME 2024 (`N=10`)** | **`9/10 (90.0%)` @ `155.9 tok/s`** | Peak `187.8 tok/s` (`2.65×` vs 27B Dense) |
| **`coding_eval_v1` (`N=20`)** | **`15/20 (75.0%)` @ `121.9 tok/s`** | Peak `160.6 tok/s`, `1,013.7 tok/s` prefill (`think_temperature=0.6`) |
| **Numerical & Hardware Integrity** | **`cos = 1.00000000`** | `0 B` kernel stack/spills, `sm_61` ONLY (`mma=0`, `f16x2=0`), `0` AVX2/FMA/BMI2, `EDAC CE=0` |

---

## Pascal `GP102` `Q4_K` Mode (Frees `15.0 GiB` VRAM for Concurrent Worker Bees)

For workloads needing lower VRAM footprint (concurrent Worker Bee models on Dual P6000, or fitting `2×` GTX 1080 Ti / Titan Xp `11–12 GB`), `sFNX` now includes a native Pascal `sm_61 __dp4a` **`Q4_K` routed `moe_down` kernel (`dn_q4k_launch` in `src/moe_q4k.cuh`: `47` regs, `0` spills, `cos = 0.999968`)** and `256`-column `expert_cols` slicing alongside `gu_q4k_launch`. Routed experts (`ffn_{gate,up,down}_exps`) use linear 4-bit `Q4_K` (`6.17 BPW` overall, `41.5 GiB` on disk), while attention, Gated DeltaNet trunk, shared experts, `6+2` LM head, and `20.75 GiB` host-RAM PLE table stay `Q8_0` (`0` banned `IQ*`/`Q5_K`/`BF16` tensors).

### Head-to-Head: `Q8_0` vs. `Q4_K` (`2× Quadro P6000`, `200 W / 200 W`, `DFlash2 K=7`, `PCUM=0.50`)

| Metric | Pure `Q8_0` | Pascal `Q4_K` Routed | Delta |
| :--- | :---: | :---: | :---: |
| **NVMe Load & GPU Placement** | `23.1 s` | **`12.7 s`** (`3.48 GB/s`) | **`1.82×` faster** |
| **VRAM Free @ `131K` ctx + `DFlash2`** (`GPU 0 / GPU 1`) | `3,598 / 2,729 MiB` | **`11,251 / 10,640 MiB`** | **`+15.00 GiB` freed** |
| **Plain `T=1` Decode (no draft)** | `87.4 tok/s` | **`93.2 tok/s`** | **`+6.6%` faster** |
| **Pure Code Decode (`ref/code1.bin`)** | `160.0 tok/s` | **`165.4 tok/s`** (`19.59 ms/rnd`) | **`+3.4%`** |
| **Code Edit Decode (`ref/edit1.bin`)** | `209.2 tok/s` | **`234.2 tok/s`** (`239.5 tok/s` peak) | **`+11.9%`** |
| **Prose Decode (`ref/prose1.bin`)** | `109.9 tok/s` | **`127.0 tok/s`** | **`+15.6%`** |
| **AIME 2024 (`N=10`, `32K` think)** | `9/10 (90.0%)` @ `155.9 tok/s` | **`9/10 (90.0%)` @ `161.7 tok/s`** (`184.5` pk) | **Exact accuracy match** |

### Live 4-Model Concurrent Co-Residency Verified (`Q4_K` + 3 Worker Bees in 100% VRAM)

| Port | Model | Placement | VRAM Used | Concurrent Decode |
| :--- | :--- | :--- | :---: | :---: |
| `:8099` | `Qwen4-35B-A3B-Uncensored-Q4_K` (`131K` ctx + `DFlash2`) | GPU 0 + GPU 1 (`TP=2`) | `13,326 MiB` / card | `45.1 tok/s` |
| `:8081` | `Ornith-1.5-9B-Q6_K` (`8K` ctx) | GPU 0 | `6,950 MiB` | `30.2 tok/s` |
| `:8082` | `DR-Tulu2-4B-Q8_0` (`8K` ctx) | GPU 1 | `4,990 MiB` | `34.3 tok/s` |
| `:8083` | `Qwen3.5-2B-Q6_K` (`8K` ctx) | GPU 1 | `1,892 MiB` | `41.0 tok/s` |

With all 4 models active simultaneously (`8.68s` total 4-way completion, `EDAC CE = 0`, `60°C / 57°C`), **`4,151 MiB` remained free on GPU 0** and **`3,642 MiB` remained free on GPU 1**.

### Hardware-Measured Per-Phase GPU Profile (`FNX_PHASE_TRACE=1`, Dual P6000, `Q4_K`)

| Engine Phase | `T=1` Step (`11.01 ms` eager) | `DFlash2` Verify (`avg_T=4.58`, `17.79 ms` eager) |
| :--- | :---: | :---: |
| **`hc_pre_norm`** (`HC` + RMSNorm + quant, `40×`) | `2.55 ms` (`23.2%`) | `3.94 ms` (`22.2%`) |
| **`gdn_ssm`** (Gated DeltaNet trunk, `30×`) | `2.52 ms` (`22.8%`) | `4.24 ms` (`23.9%`) |
| **`attn_gqa`** (`QSA` sparse GQA attention, `10×`) | `1.52 ms` (`13.8%`) | `1.94 ms` (`10.9%`) |
| **`moe_gu`** (`Q4_K` routed gate\|up + fused shared expert, `40×`) | `1.39 ms` (`12.6%`) | `2.73 ms` (`15.3%`) |
| **`router`** (`k_router_route` + shared expert up, `40×`) | `0.96 ms` (`8.7%`) | `1.28 ms` (`7.2%`) |
| **`moe_dn`** (`dn_q4k_launch` `sm_61` `__dp4a`, `40×`) | `0.68 ms` (`6.2%`) | `1.39 ms` (`7.8%`) |
| **`ring_attn` + `ring_moe`** (`80×` PCIe BAR1 P2P syncs) | `0.79 ms` (`7.2%`) | `1.18 ms` (`6.6%`) |
| **`lm_head`** (`6+2` split-plane vocab projection, `1×`) | `0.60 ms` (`5.5%`) | `1.08 ms` (`6.0%`) |

---

## Quick Start

### 1. Build the Multi-GPU Race Engine (Headless — Zero GTK3 Required)
```bash
# Default: 2-GPU Pascal GP102 (sm_61) + Intel Ivy Bridge (Xeon E5 v2+)
./build_race.sh

# 4-GPU GP102 (e.g. 4x P6000, 4x P40, 4x GTX 1080 Ti, 4x Titan Xp)
FNX_NCARD=4 ./build_race.sh

# 8-GPU GP102
FNX_NCARD=8 ./build_race.sh

# Optional: also compile the standalone native Linux GTK3 desktop GUI (bin/sfnx-gui)
./build_race.sh --with-gui
```

### 2. Download the Pascal `GP102` Pure `Q8_0` + `DFlash2` Weights & Run the Race Server
Download the pre-audited Pascal `sm_61`-clean pure `Q8_0` + `F32` weights (`57 GB` main shards + `412 MB` `DFlash2-Q8_0` drafter; zero `BF16`/`FP16`/`IQ*`) directly from Hugging Face:
```bash
hf download Beer-Gut-Boomer/Qwen4-35B-A3B-Uncensored-Q8_0-Pascal-GP102-GGUF \
  --local-dir models/Qwen4-35B-A3B-Uncensored-Q8_0-Z420
(cd models/Qwen4-35B-A3B-Uncensored-Q8_0-Z420 && sha256sum -c SHA256SUMS)
```

Then start the multi-GPU Race server (with built-in Browser UI + OpenAI/Anthropic APIs):
```bash
# Mode A: Peak Solo-User Speed (DFlash2 K=7, 160-209 tok/s, queued multi-client KV reuse)
python -m front.server --engine sfnx \
  --config serve/sfnx-qwen4-35b-race-2gpu.json \
  --host 127.0.0.1 --port 8099

# Mode B: True Concurrent Multi-User Batching (up to 8 parallel users; omit --dflash2)
python -m front.server --engine sfnx \
  --config serve/sfnx-qwen4-35b-race-2gpu-batch4.json \
  --host 0.0.0.0 --port 8099 --api-key "change-me"

# Mode C: Low-VRAM Q4_K Mode (+15 GiB VRAM freed for concurrent Worker Bees / 2x 1080 Ti)
python -m front.server --engine sfnx \
  --config serve/sfnx-qwen4-35b-q4k-race-2gpu.json \
  --host 127.0.0.1 --port 8099
```

### 3. Connect Clients (Browser, LAN Devices, APIs, or Optional Linux GUI)
- **Built-In Browser Chat UI:** Open `http://127.0.0.1:8099/` (or `http://<LAN-IP>:8099/` from other devices).
- **Live Multi-GPU & Slot Monitor:** Open `http://127.0.0.1:8099/monitor`.
- **OpenAI & Anthropic APIs:** `http://127.0.0.1:8099/v1/chat/completions`, `/v1/messages`, `/v1/responses`.
- **Optional Standalone Linux GTK3 GUI:**
  ```bash
  make -C gui race-gui
  ./bin/sfnx-gui --host 127.0.0.1 --port 8099
  ```
  - Zero Electron, zero Node.js, zero `libgtk-3-dev` headers required; links directly to system `libgtk-3.so.0`.
  - Streams `<think>` reasoning + tokens live, shows real-time `tok/s` and multi-GPU `nvidia-smi` telemetry, and works concurrently alongside browser tabs.

---

## Repository Map

| Path | Description |
| :--- | :--- |
| `src/moe_q8s.cuh`, `src/moe_q4k.cuh`, `src/moe_mma.cuh`, `src/engine.cu` | Pascal `sm_61` Split-`Q8S` & `Q4_K` (`gu_q4k_launch`/`dn_q4k_launch`) `__dp4a` MoE kernels & `FNX_PHASE_TRACE` |
| `src/card_split.hpp`, `src/card_check.hpp` | Multi-GPU TP sharding (`2 / 4 / 8` GPUs for `qwen4_35b`) & BAR1/arch verification |
| `src/dflash2.hpp`, `src/dflash2_kernels.cuh`, `src/s27_dflash2.cu` | Native multi-GPU `DFlash2` (`K=7`) speculative drafter |
| `front/server.py`, `front/web/` (`gp102-race.svg`, `favicon.svg`) | Multi-threaded OpenAI/Anthropic server + built-in Browser Chat UI & Live Monitor |
| `gui/sfnx_gui.cpp`, `gui/Makefile` | **Optional** portable native C++17/GTK3 Linux desktop GUI (`bin/sfnx-gui`) |
| `build_race.sh` | Portable Linux multi-GPU Race build script (`ARCH=61`, `FNX_NCARD=2|4|8`, optional `--with-gui`) |
| `serve/sfnx-qwen4-35b-*race-*.json` | Portable 2-GPU `Q8_0`, 2-GPU `Q4_K`, `--batch 4` concurrent multi-user, and 4-GPU configs |
| `docs/brand/gp102_race_banner.png` | Custom Pascal `GP102` Dual-Die Race Engine hero banner |
| `docs/MULTI_GPU_AND_MULTI_CLIENT_GUIDE.md` | GP102 (P6000/P40/1080 Ti) sizing, multi-GPU setup & browser multi-client guide |
| `docs/QWEN4_35B_SFNX_DFLASH2_Z420_DOSSIER.md` | Full engineering dossier, kernel telemetry & benchmark methodology |
| `results/` | Raw reproducible benchmark JSONs (`coding_eval_v1`, `AIME 2024 Q8_0/Q4_K`, `LiveCodeBench v5_v6`) |
