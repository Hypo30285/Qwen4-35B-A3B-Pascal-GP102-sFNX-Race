# Qwen4-35B-A3B Cold-Engram & REAP Pascal `GP102` (`sm_61`) Guide

Official factory `Qwen/Qwen4-35B-A3B` (`56.36B` total params) splits its weights between two completely different memory tiers:

- **`per_layer_token_embd.weight` (PLE N-gram / Engram hash table):** `20.48B` params (`[128, 160,003,584]`, 16 prime hash tables across bigrams & trigrams) — **lives in host RAM or NVMe (`0 MiB` VRAM).**
- **MoE routed experts (`40` layers × `256` experts + MTP `blk.40`):** `33.02B` params — **lives in GPU VRAM.**
- **Trunk / Attn / GDN / Hyper-Connections / Indexer / PLE projections + Embed / LM Head:** `2.86B` params — **lives in GPU VRAM (`Q8_0` + `F32`).**

Because `per_layer_token_embd.weight` is an **open-universe collision hash** (`41.8–49.4%` of rows hit by a new prompt are unseen long-tail buckets), zeroing or pruning "cold" Engram rows degrades recall and breaks hash alignment. Instead, Pascal Factory implements **4 properly labeled, accuracy-first strategies** tailored to Pascal `GP102` (`sm_61`).

---

## Exact Pascal `sm_61` Accuracy-Optimal Tensor Quantization Map

| Tensor Family | Width / Alignment | Quant Format(s) | Why It Is Optimal for Pascal `GP102` (`sm_61`) |
| :--- | :---: | :---: | :--- |
| **Engram Table (`per_layer_token_embd.weight`)** | `128` (`mod 32`, **not** `mod 256`) | **`Q4_1`** (`11.92 GiB`, `80 B/row`) & **`Q8_0`** (`20.27 GiB`, `136 B/row`) | `128 % 256 != 0`, so `Q4_K` cannot apply. Linear **`Q4_1`** (per-32 scale + min, zero `IQ4_NL` LUT, zero `Q4_0`) shrinks Engrams by **`-41.2%`** while preserving all `160M` rows. |
| **MoE Routed Experts (`ffn_{gate,up,down}_exps`)** | `512` & `2048` (`mod 256`) | **`Q4_K`** (`128 B` cache-line aligned) & **`Q8_0`** | On `mod 256` widths, **`Q4_K`** beats `Q4_1` in both accuracy (`imatrix` super-blocks) and size (`4.50 bpw` vs `5.00 bpw`), and uses native `sFNX` `moe_q4k.cuh` `__dp4a` kernels. |
| **Trunk / Attn `K`/`V`/`QKV` / Shared Experts / Embed / LM Head / `mmproj`** | `mod 32` / `mod 256` | **`Q8_0`** | Exact `INT8 __dp4a` precision with zero `F16` exponent clipping. |
| **Norms / Routers / GDN-SSM / Hyper-Connections / PLE conv+norms** | 1D / small | **`F32`** | Zero `BF16`, zero `F16`, zero `IQ*`, zero `Q3_K`/`Q5_K`, zero `Q4_0`, zero on-disk `F64`. |

---

## The 4 Properly Labeled Strategies

### 1. NVMe `O_DIRECT` Cold-Engram Streaming + 1 GiB CLOCK RAM Cache (`0%` Quality Loss)
- **Label / Config:** [`serve/sfnx-qwen4-35b-q4k-engram-disk-nvme.json`](../serve/sfnx-qwen4-35b-q4k-engram-disk-nvme.json)
- **Mechanism:** `src/ple_io.cpp` keeps hot N-gram rows in an 8-way set-associative CLOCK RAM cache (`FNX_NGRAM_CACHE_MIB=1024`) while cold misses stream directly from NVMe via `O_DIRECT` (`FNX_NGRAM=disk`, `FNX_NGRAM_THREADS=16`) with async prefetch during Layer 0.
- **Shared Engram Pack (`FNX_ENGRAM_GGUF`):** Store one shared `qwen4-35b-a3b-engram-Q8_0.gguf` (`20.27 GiB`) or `qwen4-35b-a3b-engram-Q4_1.gguf` (`11.92 GiB`) on NVMe (`src/gguf.cpp`) and swap smaller DoRA/REAP backbones without duplicating the table.
- **Host RAM:** Drops from **`20.3 GiB` -> `~1 GiB`** with **bit-exact `0.00%` accuracy loss** (note: `O_DIRECT` refuses rotational HDDs — NVMe/SSD required).

### 2. Linear 4-Bit `Q4_1` Engram Quantization (`20.27 GiB -> 11.92 GiB`, `-41.2%`)
- **Label / Config:** [`serve/sfnx-qwen4-35b-q4k-engram-q4_1-2x1080ti.json`](../serve/sfnx-qwen4-35b-q4k-engram-q4_1-2x1080ti.json)
- **Engine Patch:** `src/model.cpp` (`T_Q4_1` accepted alongside `T_Q8_0` and `T_IQ4_NL`) and `src/engine.cu` (`Engine::ple_dequant` exact GGML `block_q4_1`: `20 B / 32` floats, `80 B / 128`-float row, `d * nibble + m`).
- **Verification (CPU-only, `0 MiB` VRAM):** `CUDA_VISIBLE_DEVICES="" ./bin/ple_q4_1_test` verifies `FNX_ENGRAM_GGUF` override, `row_bytes() == 80`, `RAM == DISK` byte-for-byte identity, and exact `0.0`-ULP dequantization across all `256` synthetic rows.

### 3. Tuned-Teacher REAP (`192 / 160 / 128`) MoE Experts + `Q4_1` / `Q8_0` Engrams
Built from the `rev=3` `FP64` Master DoRA teacher (`use_4bit=False`, `NVIDIA_TF32_OVERRIDE=0`, `FP64 -> F32` merge, fresh CPU-mmap `FP64` `imatrix`, zero double-quantization binary Engram splicing):

| Tier | Experts Kept | `Q4_K` MoE + `Q8_0` Engram | `Q4_K` MoE + `Q4_1` Engram | GPU VRAM (MoE+Trunk+Head) | Host RAM (`ram` / `disk`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Full 256` (`Tier-3`)** | `256 / 256` | `~40.5 GiB` | `~32.2 GiB` | `~20.2 GiB` | `20.3 / 11.9 / ~1 GiB` |
| **`REAP-192` (`Tier-4`)** | `192 / 256` | `~36.2 GiB` | `~27.8 GiB` | `~15.9 GiB` | `20.3 / 11.9 / ~1 GiB` |
| **`REAP-160` (`Tier-4`)** | `160 / 256` | `~34.0 GiB` | `~25.6 GiB` | `~13.7 GiB` | `20.3 / 11.9 / ~1 GiB` |
| **`REAP-128` (`Tier-4`)** | `128 / 256` | `~31.8 GiB` | **`~23.5 GiB`** | **`~11.6 GiB`** | `20.3 / 11.9 / ~1 GiB` |

*(Also includes flagship `qwen4-35b-a3b-PF-Q8_0.gguf` at `~55.9 GiB` and `Q8_0` `mmproj-qwen4-35b-a3b-PF-Q8_0.gguf` — zero `F16`.)*

### 4. `EXPERIMENTAL · TEST-ONLY` Engram-Drop Ablation (`ple_layer_ids = []`)
- **Explicit Warning:** Not a flagship release. Drops `per_layer_token_embd.weight` and `layers.1.ple.*` completely (`-20.27 GiB` -> `~20.2 GiB` full MoE / `~11.6 GiB` `REAP-128`), followed by heavy `FP64` KL-DoRA recovery (`240` steps full / `200` steps `REAP-128`) against the full Engram-enabled teacher logits.
- **Labeling:** Stored separately in Drive folder `qwen4-35b-a3b-experimental-no-engram` with `EXPERIMENTAL-no-engram` filenames and `"experimental_ablation": true, "engram_dropped": true, "not_flagship_release": true` in `worker_manifest.json` so it is never confused with the flagship releases.

---

## Building & Running the CPU-Only `Q4_1` Engram Test

```bash
CUDA=/mnt/samsung_storage/toolchains/cuda129 ARCH=61 FNX_NCARD=2 FNX_MODEL=qwen4_35b \
  make -j12 build bin/ple_test bin/ple_q4_1_test
CUDA_VISIBLE_DEVICES="" ./bin/ple_q4_1_test
```
