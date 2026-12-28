<!-- PF_ECOSYSTEM_BAR_START -->
<p align="center">
  <a href="https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide"><img src="https://img.shields.io/badge/Pascal_Factory-Flagship_Suite-00E5A0?style=flat-square&logo=github&logoColor=000" alt="Pascal Factory"></a>
  <a href="https://github.com/Hypo30285"><img src="https://img.shields.io/badge/GitHub-Hypo30285_Hub-181717?style=flat-square&logo=github&logoColor=white" alt="Hypo30285 Hub"></a>
  <a href="https://huggingface.co/Beer-Gut-Boomer"><img src="https://img.shields.io/badge/Hugging_Face-Beer--Gut--Boomer-FFD21E?style=flat-square&logo=huggingface&logoColor=000" alt="Hugging Face"></a>
  <a href="https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide"><img src="https://img.shields.io/badge/HF_Space-sm__61_Guide-C084FC?style=flat-square&logo=huggingface&logoColor=000" alt="HF Space"></a>
  <a href="https://hypo30285.github.io/pascal-factory-monitor/"><img src="https://img.shields.io/badge/Live_Monitor-Read--Only-38BDF8?style=flat-square&logo=githubpages&logoColor=000" alt="Live Monitor"></a>
  <a href="https://github.com/Hypo30285/Pascal-Model-Quantization-Guide"><img src="https://img.shields.io/badge/Quant_Guide-sm__61_Linear-F59E0B?style=flat-square" alt="Quant Guide"></a>
</p>
<!-- PF_ECOSYSTEM_BAR_END -->

# Qwen4-35B-A3B Pascal `GP102` Multi-GPU `sFNX` + `DFlash2` Race Engine

![Pascal GP102 sFNX Race Engine](docs/brand/gp102_race_banner.png)

**Pascal `GP102` Die-Optimized (`sm_61`, Zero Tensor Cores) Multi-GPU Tensor-Parallel (`2 / 4 / 8` GPUs) Inference Engine for NVIDIA Quadro P6000, Tesla P40, GTX 1080 Ti & Titan Xp — with Built-In Multi-Client Browser UI, OpenAI/Anthropic APIs, and Optional Native Linux GTK3 GUI.**

- **Pascal `GP102` Audited Pure `Q8_0` + `DFlash2` Weights (Hugging Face):** [Beer-Gut-Boomer/Qwen4-35B-A3B-Uncensored-Q8_0-Pascal-GP102-GGUF](https://huggingface.co/Beer-Gut-Boomer/Qwen4-35B-A3B-Uncensored-Q8_0-Pascal-GP102-GGUF) (`100%` `Q8_0` + `F32`, zero `BF16`/`FP16`/`IQ*`, includes `DFlash2-Q8_0`, `mmproj`, & `SHA256SUMS`)
- **Pascal `GP102` Audited `Q4_K` + `DFlash2` Weights (Hugging Face, `2× 1080 Ti` & `+15 GiB` Free VRAM):** [Beer-Gut-Boomer/Qwen4-35B-A3B-Uncensored-Q4_K-Pascal-GP102-GGUF](https://huggingface.co/Beer-Gut-Boomer/Qwen4-35B-A3B-Uncensored-Q4_K-Pascal-GP102-GGUF) (`912/912` tensors audited: `123 Q4_K` routed MoE + `431 Q8_0` + `358 F32`, includes `DFlash2-Q8_0`, `mmproj`, & `SHA256SUMS`)
- **Full Multi-GPU & Multi-Client Guide:** [docs/MULTI_GPU_AND_MULTI_CLIENT_GUIDE.md](docs/MULTI_GPU_AND_MULTI_CLIENT_GUIDE.md)
- **Vision & Agentic Tool Harnesses (`OpenCode` / `Claude Code` / MCP):** [docs/AGENT_HARNESS_AND_VISION_GUIDE.md](docs/AGENT_HARNESS_AND_VISION_GUIDE.md)
- **Cold-Engram (`Q4_1` / `FNX_NGRAM=disk`) & REAP Guide:** [docs/QWEN4_ENGRAM_AND_REAP_GUIDE.md](docs/QWEN4_ENGRAM_AND_REAP_GUIDE.md)
- **Complete Benchmark & Engineering Dossier:** [docs/QWEN4_35B_SFNX_DFLASH2_Z420_DOSSIER.md](docs/QWEN4_35B_SFNX_DFLASH2_Z420_DOSSIER.md)
- **Upstream Credit:** Derived from **[johnfink8/sfnx](https://github.com/johnfink8/sfnx)** (base commit `9808733`). Full credit for the core `sFNX` tensor-parallel engine, PCIe BAR1 P2P store ring (`k_ring3`), CUDA-graphed Gated DeltaNet + GQA hybrid trunk, continuous multi-slot batching scheduler, and `front/` OpenAI/Anthropic + Browser UI server belongs to **John Fink (`@johnfink8`)**. All Pascal `GP102` (`sm_61`) Split-`Q8S` and native `Q4_K` `__dp4a` MoE kernels (`gu_q4k_launch` + `dn_q4k_launch`), `__dp4a` prefill GEMMs, `DFlash2` `TP=2` speculative engine, Intel Ivy Bridge (Xeon v2+) host adaptations, and optional native GTK3 desktop GUI were built and verified on Dual Quadro P6000 hardware.

---

## Hardware & Instruction-Set Compatibility

### 1. NVIDIA Pascal `GP102` Die-Optimized Multi-GPU (`sm_61`, Zero Tensor Cores)
Specifically engineered for the **Pascal `GP102`** silicon (`sm_61`, native INT8 `__dp4a`, `48 KB` shared memory, CUDA `12.x`):
- **Quadro P6000 (`24 GB` GDDR5X)** — Hardware-verified `2× P6000` (`48 GB`) at **`160.0–209.2 tok/s`** (`100%` pure `Q8_0` + `DFlash2` + `131K` context).
- **Tesla P40 (`24 GB` GDDR5)** — Same `24 GB` VRAM capacity (`2×` = `48 GB`, `4×` = `96 GB`); runs pure `Q8_0` + `DFlash2` + `131K–262K` context identically.
- **GTX 1080 Ti (`11 GB` GDDR5X, `484 GB/s`) / Titan Xp (`12 GB` GDDR5X, `548 GB/s`)** — Run pure `Q8_0` across **`4×` (`44–48 GB`, `FNX_NCARD=4`)** or **`8×` (`88–96 GB`, `FNX_NCARD=8`)** cards, or run **Pascal `Q4_K` routed experts (`dn_q4k_launch` + `gu_q4k_launch`) + `FNX_ARENA=1` dynamic `ExpertCache` + `DFlash2 K=7`** on **`2×` GTX 1080 Ti (`11 GB`)** — **physically VRAM-balloon verified at `9,224 / 9,222 MiB/card` (`32K` ctx, `1,791 / 1,857 MiB` headroom) at `148.3–156.1 tok/s` (`fnx_run`) and `114.1 tok/s` live HTTP (`serve/sfnx-qwen4-35b-q4k-dflash2-2x1080ti.json`)**.
- **Multi-GPU Tensor Parallelism (`FNX_NCARD`):**
  - `FNX_MODEL=qwen4_35b`: **`2`, `4`, or `8` GPUs** (compile-time verified in `src/card_split.hpp`; `2` hardware-verified on Dual P6000).
  - `FNX_MODEL=27b`: **`2`, `3`, or `4` GPUs**.
  - `FNX_MODEL=fnx` (180B): **`2`, `3`, `4`, `6`, or `8` GPUs**.
  - Other CUDA architectures (`ARCH=70` V100, `80` A100, `86` RTX 3090, `89`, `90`, `100`, `120`) remain selectable at build time.

### 2. Intel Ivy Bridge (Xeon E5 v2) & Newer CPUs — NO `AVX2`, `FMA3`, `BMI2`, or `AVX-512`
- Compiled strictly with `-march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma` (and `-DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_AVX512=OFF -DGGML_BMI2=OFF`).
- Runs cleanly on **Intel Xeon E5-26xx v2 (Ivy Bridge-EP, 2013)** and **every newer x86-64 CPU** (Haswell/Broadwell/Skylake/Xeon Scalable/AMD Zen) with **`0` `AVX2`, `FMA3`, `BMI2`, or `AVX-512` instructions** verified by `objdump -d`.
- **System RAM & Linear `Q4_1` Engram Streaming:** `Qwen4-35B-A3B` pure `Q8_0` (`~57 GB` GGUF on disk) keeps `22.3 GB` of embedding/PLE tables in host RAM (`FNX_NGRAM=ram`, zero VRAM) and places `36.7 GB` of active weights + `~160 MiB/card` `DFlash2` across GPUs — recommend `>= 32 GB` RAM (`>= 64 GB` ideal). `sFNX` natively supports **linear 4-bit `T_Q4_1` `per_layer_token_embd.weight` (`80 B/row`, `20.27 -> 11.92 GiB`, `-41.2%`, zero LUT)** alongside `Q8_0` and `IQ4_NL`, plus **`FNX_NGRAM=disk` + `FNX_ENGRAM_GGUF`** NVMe `O_DIRECT` streaming (`~1 GiB` host RAM, `0%` accuracy loss; see [docs/QWEN4_ENGRAM_AND_REAP_GUIDE.md](docs/QWEN4_ENGRAM_AND_REAP_GUIDE.md)).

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
| **`coding_eval_v1` (`N=20`, 1-shot)** | `15/20 (75.0%)` @ `121.9 tok/s` | **`16/20 (80.0%)` @ `129.9 tok/s`** (`T_think=0.6 / T_ans=0.0`) | **`+5.0 pts` (`+6.6%` faster)** |
| **`coding_eval_v1` (`N=20`, Verified Repair `<=2`)** | — | **`20/20 (100.0%)` @ `122.1 tok/s`** (`pass@1=12, <=1=18, <=2=20`) | **Matches 27B Dense (`20/20`)** |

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

### Verified `2× GTX 1080 Ti (11 GB)` Operation (`Q4_K` + Dynamic `ExpertCache`, Physical VRAM-Balloon Tested)

#### Pascal `GP102` Hardware & Memory Speed Comparison

| Pascal `GP102` Card | Silicon (`sm_61`) | SMs / CUDA Cores | Base / Boost Clock | VRAM | Memory Type & Bus | Memory Data Rate | Bandwidth / Card | Dual-Card (`2×`) BW | TDP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeForce GTX 1080 Ti** *(Target)* | `GP102-350-K1-A1` | `28` / `3,584` | `1,480 / 1,582 MHz` | `11 GB` (`11,264 MiB`) | `GDDR5X`, `352-bit` | **`11.0 Gbps`** | **`484 GB/s`** (`+12.0%` vs P6000) | **`968 GB/s`** | `250 W` |
| **Quadro P6000** *(Test Host)* | `GP102-875-A1` | `30` / `3,840` | `1,417 / 1,530 MHz` | `24 GB` (`24,576 MiB`) | `GDDR5X`, `384-bit` | `9.0 Gbps` | `432 GB/s` | `864 GB/s` | `250 W` |
| **Tesla P40** | `GP102-895-A1` | `30` / `3,840` | `1,303 / 1,531 MHz` | `24 GB` (`24,576 MiB`) | `GDDR5`, `384-bit` | `7.2 Gbps` | `346 GB/s` | `692 GB/s` | `250 W` |
| **Titan Xp** | `GP102-450-A1` | `30` / `3,840` | `1,405 / 1,582 MHz` | `12 GB` (`12,288 MiB`) | `GDDR5X`, `384-bit` | `11.4 Gbps` | `548 GB/s` | `1,096 GB/s` | `250 W` |

> **Why GTX 1080 Ti Is Faster per VRAM Fetch:** Even though the GTX 1080 Ti disables 2 SMs (`28` vs `30` on P6000) and narrows the bus to `352-bit`, NVIDIA clocked its `GDDR5X` at **`11.0 Gbps`** (`484 GB/s` vs Quadro P6000's `9.0 Gbps` / `432 GB/s`). On physical GTX 1080 Ti silicon, VRAM-resident decode rounds run **`+12.0%` faster** per byte fetched, while cold-expert `ExpertCache` misses depend on host `PCIe 3.0 x16` and system RAM bandwidth.

#### Testing Methodology (`2× Quadro P6000` Locked to `11,049 MiB/card`)
1. **Physical CUDA VRAM Balloon (`tools/vram_balloon.cu`):** Compiled `tools/vram_balloon.cu` with `nvcc -O2 -arch=sm_61` and ran `./bin/vram_balloon 11050 11050`, allocating **`13,380 MiB`** on GPU 0 and **`12,648 MiB`** on GPU 1 via real `cudaMalloc()` buffers so `nvidia-smi` exposed only **`11,049 MiB` free per card** (strictly under the `11,264 MiB` GTX 1080 Ti capacity).
2. **Layer-Exact `40×256` Routing Profile (`data/expert-routes-qwen4-35b.bin`):** Generated using `bin/sfnx` with `FNX_ROUTE_COUNT=1` and `FNX_ROUTE_FILE` across coding, editing, and prose prompts (`81,920` bytes = `2 × 40 × 256` `uint32` tallies; note `fnx_run dflash2` does not write `FNX_ROUTE_FILE` and `data/expert-routes.bin` is `192 KiB` `48×512`).
3. **5-Stage Residency Matrix + Live `:8099` `32K` Server:** Tested `100%` VRAM, `FNX_CPU_EXPERTS=1`, and `FNX_ARENA=1` dynamic `ExpertCache` (`FNX_PF_ROWS=256`, `DFlash2 K=7`, `FNX_DF2_PCUM=0.50`) on Dual Xeon E5-2697 v2 + `128 GB` DDR3-1866 ECC (`EDAC CE=0, UE=0`). Raw log JSON: [`results/qwen4_35b_q4k_2x1080ti_vram_sim.json`](results/qwen4_35b_q4k_2x1080ti_vram_sim.json).

#### Simulation Results Under Physical `11,049 MiB/card` VRAM Cap

| Test / Path | Config (`FNX_PF_ROWS=256`, `FNX_GPU1_RESERVE_MIB=512`) | Result | `code1` Decode | `edit1` Decode | Measured VRAM / Failure Root Cause |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Uncapped Baseline** (`2× P6000 24 GB`) | `100%` VRAM + `DFlash2 K=7` (`FNX_EXPERT_RAM_GIB=off`, `FNX_ARENA=0`) | PASS | `161.5 tok/s` (`3.24 tok/rd`) | `225.6 tok/s` (`6.54 tok/rd`) | Uncapped (`prose1`: `128.3 tok/s`) |
| **Test 1 — Path A** (`100%` VRAM `gen`) | `FNX_EXPERT_RAM_GIB=off FNX_ARENA=0`, no draft | **FAIL (`1`)** | — | — | `prefill: cudaMalloc of 8 MiB on card 0: out of memory (4 MiB free)` |
| **Test 2 — Path A+** (`100%` VRAM + `DFlash2`) | `FNX_EXPERT_RAM_GIB=off FNX_ARENA=0`, `dflash2` | **FAIL (`1`)** | — | — | `cudaMalloc of 450 MiB on card 0: out of memory (414 MiB free)` |
| **Test 3 — Path B1** (Hybrid CPU Experts) | `FNX_CPU_EXPERTS=1 FNX_ARENA=0 FNX_EXPERT_RAM_GIB=3` | **FAIL (`1`)** | — | — | `blk.0.ffn_down_exps.weight: sliced by columns, which needs 32-value blocks, not 256` (`Q4_K` `256`-value super-blocks incompatible with CPU column slicing) |
| **Test 4 — Path B2** (Dynamic `ExpertCache`) | `FNX_ARENA=1 FNX_CPU_EXPERTS=0 FNX_EXPERT_RAM_GIB=3` (`ENGINE=1600`, `MTP=256`) | **PASS** | **`148.3 tok/s`** (`3.24 tok/rd`, `177/272`) | **`156.1 tok/s`** (`6.54 tok/rd`, `216/250`) | `6,803` VRAM (`11.21 GiB`) / `3,437` RAM (`5.66 GiB`) experts; `2,366 / 2,408 MiB` free after arena |
| **Test 5 — Live `32K` Server (`:8099`)** | Path B2 + `--max-context 32768 --spec 7 --batch 1` (`sfnx-qwen4-35b-q4k-dflash2-2x1080ti.json`) | **PASS** | **`114.1 tok/s`** end-to-end (`512` tok in `4.49 s`) | `110.8` think / `140.8 tok/s` answer | **`9,224 / 9,222 MiB` `sfnx` VRAM** (`1,791 / 1,857 MiB` free inside `11,049 MiB` cap); `58,944` own KV pos (`791,616` lending); `EDAC CE/UE = 0` |

> **VRAM Headroom Tuning Knob (`2× GTX 1080 Ti`, `~2.0 GiB` Free / Card):**
> - In Test 5 (`9,224 / 9,222 MiB` used out of `11,264 MiB`), each GTX 1080 Ti retains **`~2,040 MiB` (`~2.0 GiB`)** total unallocated VRAM (**`1,791 / 1,857 MiB`** free even inside the stricter `11,049 MiB` balloon cap).
> - `serve/sfnx-qwen4-35b-q4k-dflash2-2x1080ti.json` ships with **`"FNX_GPU1_RESERVE_MIB": "1024"`** (`>= 1 GiB` guaranteed reserve for OS/display/desktop tools; `512 MiB` minimum).
> - To free even more VRAM per card (`~2.5–3.0 GiB+`) for concurrent desktop apps or background tools without re-quantizing or sacrificing `Q4_K` quality, raise `"FNX_EXPERT_RAM_GIB"` from `"3"` to `"4"` or `"5"` — each extra `+1 GiB` shifted to host-RAM `ExpertCache` frees **`~512 MiB` per GPU**.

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

### 2. Download Pascal `GP102` Weights (`Q8_0` or `Q4_K`) + `DFlash2` & Run the Race Server
Download either the full-precision **`Q8_0`** (`57 GB`) or low-VRAM **`Q4_K`** (`41 GB`, required for `2× GTX 1080 Ti` & concurrent Worker Bees) Pascal `sm_61`-audited weights + `DFlash2-Q8_0` drafter + `mmproj` directly from Hugging Face:
```bash
# Option A: Full Pure Q8_0 + F32 (2x P6000 / 2x P40 / 4x 1080 Ti)
hf download Beer-Gut-Boomer/Qwen4-35B-A3B-Uncensored-Q8_0-Pascal-GP102-GGUF \
  --local-dir models/Qwen4-35B-A3B-Uncensored-Q8_0-Z420
(cd models/Qwen4-35B-A3B-Uncensored-Q8_0-Z420 && sha256sum -c SHA256SUMS)

# Option B: Audited Q4_K Routed MoE + Q8_0/F32 (2x GTX 1080 Ti / +15 GiB Free on P6000)
hf download Beer-Gut-Boomer/Qwen4-35B-A3B-Uncensored-Q4_K-Pascal-GP102-GGUF \
  --local-dir models/Qwen4-35B-A3B-Uncensored-Q4_K-Z420
(cd models/Qwen4-35B-A3B-Uncensored-Q4_K-Z420 && sha256sum -c SHA256SUMS)
```

Then install the Python runtime dependencies (`regex`, `jinja2`, `psutil`) and start the multi-GPU Race server (with built-in Browser UI + OpenAI/Anthropic APIs):
```bash
python3 -m venv .venv && .venv/bin/pip install regex jinja2 psutil
# or install all front/ + dev dependencies from pyproject.toml: .venv/bin/pip install -e .

# Mode A: Peak Solo-User Speed (DFlash2 K=7, 160-209 tok/s, queued multi-client KV reuse)
.venv/bin/python -m front.server --engine sfnx \
  --config serve/sfnx-qwen4-35b-race-2gpu.json \
  --host 127.0.0.1 --port 8099

# Mode B: True Concurrent Multi-User Batching (up to 8 parallel users; omit --dflash2)
.venv/bin/python -m front.server --engine sfnx \
  --config serve/sfnx-qwen4-35b-race-2gpu-batch4.json \
  --host 0.0.0.0 --port 8099 --api-key "change-me"

# Mode C: Low-VRAM Q4_K Mode (+15 GiB VRAM freed for concurrent Worker Bees on 24 GB cards)
.venv/bin/python -m front.server --engine sfnx \
  --config serve/sfnx-qwen4-35b-q4k-race-2gpu.json \
  --host 127.0.0.1 --port 8099

# Mode D: Verified 2x GTX 1080 Ti (11 GB) Dynamic ExpertCache Mode (8.5-9.0 GiB/card, 32K ctx + DFlash2)
.venv/bin/python -m front.server --engine sfnx \
  --config serve/sfnx-qwen4-35b-q4k-dflash2-2x1080ti.json \
  --host 127.0.0.1 --port 8099

# Mode E (2x 24GB P6000/P40): GPU Vision (10x-17x fast, auto CPU fallback) + Tool-Calling
.venv/bin/python -m front.server --engine sfnx \
  --config serve/sfnx-qwen4-35b-q4k-vision-race-2gpu.json \
  --host 127.0.0.1 --port 8099

# Mode F (2x GTX 1080 Ti 11GB): Zero-VRAM CPU Vision (recommended 1080 Ti default) vs GPU Vision
.venv/bin/python -m front.server --engine sfnx \
  --config serve/sfnx-qwen4-35b-q4k-vision-cpu-2x1080ti.json \
  --host 127.0.0.1 --port 8099
# Or swap CPU Vision -> GPU Vision (10x-17x faster image encode, trades ~726 MiB/card expert cache):
# --config serve/sfnx-qwen4-35b-q4k-vision-gpu-2x1080ti.json
```

> **`2× GTX 1080 Ti` CPU vs. GPU Vision Trade-Off:** Running `bin/sfnx-vision --gpu` accelerates encoding **`9.7×–16.8×`** (`217–431 ms` vs `3,650–4,268 ms` at `512×512`; `2,292 ms` vs `22,262 ms` at `1344×756`; `cos = 0.99999827`) via FP32 `cuBLAS` `SGEMM`, consuming **`1,238 MiB` on GPU 0**. On `2× GTX 1080 Ti` (with `1,024 MiB` reserve on GPU 1), symmetric `ExpertCache` sizing reduces hot VRAM experts by **`~726 MiB/card` (`~880` experts, leaving `~1.8 / ~3.0 GiB` free)** — see [`docs/AGENT_HARNESS_AND_VISION_GUIDE.md`](docs/AGENT_HARNESS_AND_VISION_GUIDE.md).

### 3. Connect Harnesses (Tools), Browser UI, or Optional Linux GUI
- **Agentic Coding & Tool Execution (`OpenCode` / `Claude Code` / `Open WebUI`):** `front.server` handles native `<tool_call>` function calling, structured JSON, and image inputs, while a connected harness executes **Bash, file edits, grep/glob, web fetch, and MCP tools** — see [docs/AGENT_HARNESS_AND_VISION_GUIDE.md](docs/AGENT_HARNESS_AND_VISION_GUIDE.md) (live-verified with `OpenCode` `read` tool reuse and `mmproj-Qwen4-35B-A3B-F16.gguf` Vision).
- **Built-In Browser Chat UI:** Open `http://127.0.0.1:8099/` (or `http://<LAN-IP>:8099/` from other devices).
- **Live Multi-GPU & Slot Monitor:** Open `http://127.0.0.1:8099/monitor`.
- **OpenAI & Anthropic APIs:** `http://127.0.0.1:8099/v1/chat/completions`, `/v1/messages`, `/v1/responses`.
- **Optional Standalone Linux GTK3 GUI:**
  ```bash
  make -C gui race-gui
  ./bin/sfnx-gui --host 127.0.0.1 --port 8099
  ```
  - Zero Electron, zero Node.js, zero `libgtk-3-dev` headers required; links directly to system `libgtk-3.so.0`.
  - **Built-In Mode Pull-Down Menu (`Mode:` + `⚡ Apply`):** Switch live between `2× 24 GB` (GPU Vision / CPU Vision / Text), `2× 1080 Ti` (CPU Vision / GPU Vision / Text), and `⏹ Stop Server` via `serve/race_ctl.sh`, with real-time `tok/s`, `👁 Vision`/`Text` status badge, and multi-GPU `nvidia-smi` telemetry.

---

## Testing Methods

All accuracy and hardware-simulation benchmarks in this repository use execution-verified local harnesses against OpenAI-compatible `/v1/chat/completions` endpoints with Linux `EDAC CE` and `nvidia-smi` telemetry tracking.

### Evaluation Harnesses & Verification Tools

| Method / Script | Scope & Verification Mechanism |
| :--- | :--- |
| **[`bench/coding_eval_v1.py`](bench/coding_eval_v1.py)** | **20-problem execution-verified coding suite**: `10` Python Algorithms (`A_algo_py`), `5` Python Systems/Concurrency (`B_sys_py`), and `5` C++17 compiled with `g++ -O2 -std=c++17` (`C_cpp17`). Includes `--self-test` reference verification, OpenAI `/v1/chat/completions` testing, and `nvidia-smi` + `lm-sensors` + Linux `EDAC CE` logging. |
| **[`bench/coding_eval_v1_repair.py`](bench/coding_eval_v1_repair.py)** + [`bench/accuracy_harness.py`](bench/accuracy_harness.py) | **Execution-verified self-repair wrapper (`<=2` retries)**: grades each solution via local execution and feeds the real traceback, `g++` compiler diagnostic, or assertion failure back to the model without hints, reporting `pass@1`, `repair<=1`, and `repair<=2`. |
| **[`bench/livecodebench_eval.py`](bench/livecodebench_eval.py)** | Stratified `N=30` LiveCodeBench `v5_v6` execution harness (`10` Easy / `10` Medium / `10` Hard). |
| **[`bench/aime2024_eval.py`](bench/aime2024_eval.py)** | `N=10` AIME 2024 exact integer answer verification harness. |
| **[`tools/vram_balloon.cu`](tools/vram_balloon.cu)** | Physical CUDA `cudaMalloc()` VRAM-cap simulator used to hardware-verify `2× GTX 1080 Ti (11 GB)` operation on Dual P6000 (see [Testing Methodology](#testing-methodology-2-quadro-p6000-locked-to-11049-mibcard) above). |

### Reproducing `coding_eval_v1`

```bash
# 1. Verify all 20 reference solutions & local Python/C++17 toolchain
python3 bench/coding_eval_v1.py --self-test

# 2. Run strict 1-shot coding_eval_v1 (N=20) against local sFNX :8099
#    (split phase-aware sampling: server think_temperature=0.6, answer temperature=0.0)
python3 bench/coding_eval_v1.py \
  --base-url http://127.0.0.1:8099/v1 \
  --model-label qwen4-35b-a3b-q4_k-dflash2-gp102 \
  --engine sfnx --engine-bin bin/sfnx \
  --temperature 0.0 --top-p 0.95 --presence-penalty 1.0 \
  --thinking-budget 32768 --max-tokens 40960 \
  --out-json results/qwen4_35b_q4k_coding_eval_v1_tuned.json

# 3. Run execution-verified self-repair loop (max_retries=2)
python3 bench/coding_eval_v1_repair.py \
  --base-url http://127.0.0.1:8099/v1 \
  --model-label qwen4-35b-a3b-q4_k-dflash2-gp102 \
  --temperature 0.0 --think-temperature 0.9 --reasoning-effort auto \
  --max-retries 2 \
  --out-json results/qwen4_35b_q4k_coding_eval_v1_verified_repair.json
```

### Verified `coding_eval_v1` Results (`DRY=0.0`, `EDAC CE=0`)

| Configuration | Pass Rate | Tracks (`A_algo_py`, `B_sys_py`, `C_cpp17`) | Median Decode | Wall Time | Raw Result JSON |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Q8_0` (`T=0.6`, 1-shot)** | `15/20 (75.0%)` | `7/10`, `4/5`, `4/5` | `121.9 tok/s` | `1,275.8 s` | [`results/qwen4_35b_coding_eval_v1_t06.json`](results/qwen4_35b_coding_eval_v1_t06.json) |
| **`Q4_K` Baseline (`think_T=0.6`, `ans_T=0.6`, 1-shot)** | `15/20 (75.0%)` | `7/10`, `4/5`, `4/5` | `127.4 tok/s` | `1,433.1 s` | [`results/qwen4_35b_q4k_coding_eval_v1_baseline.json`](results/qwen4_35b_q4k_coding_eval_v1_baseline.json) |
| **`Q4_K` Split Greedy (`think_T=0.6`, `ans_T=0.0`, 1-shot)** | **`16/20 (80.0%)`** | `7/10`, **`5/5`**, `4/5` | **`129.9 tok/s`** | `1,324.7 s` | [`results/qwen4_35b_q4k_coding_eval_v1_tuned.json`](results/qwen4_35b_q4k_coding_eval_v1_tuned.json) |
| **`Q4_K` Execution-Verified Self-Repair (`<=2`, `think_T=0.9`, `ans_T=0.0`)** | **`20/20 (100.0%)`** (`pass@1=12`, `<=1=18`, `<=2=20`) | **`10/10`**, **`5/5`**, **`5/5`** | `122.1 tok/s` *(1st att)* | `2,514.5 s` | [`results/qwen4_35b_q4k_coding_eval_v1_verified_repair.json`](results/qwen4_35b_q4k_coding_eval_v1_verified_repair.json) |

> **Sampling & Reasoning Effort Notes:** Maintain `DRY = 0.0` (verified `0` ECC corrected errors across all runs). Keep `"reasoning_effort": "auto"` rather than hardcoded `"medium"` (which maps to Qwen4 native `"high"` and degrades accuracy via over-thinking).

---

## Repository Map

| Path | Description |
| :--- | :--- |
| `src/moe_q8s.cuh`, `src/moe_q4k.cuh`, `src/moe_mma.cuh`, `src/engine.cu` | Pascal `sm_61` Split-`Q8S` & `Q4_K` (`gu_q4k_launch`/`dn_q4k_launch`) `__dp4a` MoE kernels & `FNX_PHASE_TRACE` |
| `src/card_split.hpp`, `src/card_check.hpp` | Multi-GPU TP sharding (`2 / 4 / 8` GPUs for `qwen4_35b`) & BAR1/arch verification |
| `src/dflash2.hpp`, `src/dflash2_kernels.cuh`, `src/s27_dflash2.cu` | Native multi-GPU `DFlash2` (`K=7`) speculative drafter |
| `front/server.py`, `front/web/` (`gp102-race.svg`, `favicon.svg`) | Multi-threaded OpenAI/Anthropic server + built-in Browser Chat UI & Live Monitor |
| `gui/sfnx_gui.cpp`, `gui/Makefile` | **Optional** portable native C++17/GTK3 Linux desktop GUI (`bin/sfnx-gui`) with Mode/Vision pull-down switcher |
| `build_race.sh` | Portable Linux multi-GPU Race build script (`ARCH=61`, `FNX_NCARD=2|4|8`, optional `--with-gui`) |
| `serve/sfnx-qwen4-35b-*race-*.json`, `serve/*-2x1080ti.json`, `serve/race_ctl.sh` | Portable `2× 24GB` (`Q8_0`/`Q4_K`/CPU & GPU Vision), `--batch 4`, `2× GTX 1080 Ti` (`Text`/CPU & GPU Vision) configs & profile switcher |
| `data/expert-routes-qwen4-35b.bin`, `tools/vram_balloon.cu` | Bundled `40×256` `Qwen4-35B` expert route tallies (`81,920` B) & CUDA VRAM-balloon simulator |
| `docs/brand/gp102_race_banner.png`, `docs/brand/gp102_race_icon.png` | Custom Pascal `GP102` Dual-Die Race Engine hero banner & `512×512` desktop app icon |
| `docs/MULTI_GPU_AND_MULTI_CLIENT_GUIDE.md`, `docs/AGENT_HARNESS_AND_VISION_GUIDE.md`, `docs/QWEN4_ENGRAM_AND_REAP_GUIDE.md` | GP102 sizing, multi-client setup, zero-VRAM Vision, `Q4_1`/NVMe Cold-Engram & REAP guide |
| `docs/QWEN4_35B_SFNX_DFLASH2_Z420_DOSSIER.md` | Full engineering dossier, kernel telemetry & benchmark methodology |
| `bench/coding_eval_v1.py`, `bench/coding_eval_v1_repair.py`, `bench/accuracy_harness.py`, `bench/livecodebench_eval.py`, `bench/aime2024_eval.py` | Execution-verified coding (`N=20` Python/C++17 + `<=2` self-repair), LiveCodeBench `v5_v6`, and AIME 2024 benchmark harnesses |
| `results/` | Raw reproducible benchmark JSONs (`coding_eval_v1`, `AIME 2024 Q8_0/Q4_K`, `LiveCodeBench v5_v6`, `2× 1080 Ti VRAM sim`) |
