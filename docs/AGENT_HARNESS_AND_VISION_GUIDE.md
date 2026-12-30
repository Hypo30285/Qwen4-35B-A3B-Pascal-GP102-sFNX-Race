# Agentic Tool Harnesses & Multimodal Vision Guide

**Qwen4-35B-A3B Pascal `GP102` `sFNX` Race Edition** separates **inference serving** from **tool execution**:

- **The Engine (`bin/sfnx` + `front.server`):** Runs on your GPUs (`:8099`), handles fast speculative decoding (`DFlash2`), renders Qwen4's tool-calling Jinja chat template, parses `<tool_call>` blocks, validates structured JSON, and encodes images via `bin/sfnx-vision`. It does **not** run shell commands or modify your files directly.
- **The Harness (`OpenCode`, `Claude Code`, `Open WebUI`, `Cline` / `Aider`):** Connects to `http://127.0.0.1:8099`, passes available tools (`bash`, `read`, `edit`, `write`, `grep`, `glob`, `webfetch`, MCP servers) in each request, executes the `<tool_call>` the model requests inside your project workspace, and feeds tool results back to the model with KV-cache prefix reuse.

---

## 1. Agentic Coding Harness Setup (`OpenCode` — Verified Live)

Any OpenAI- or Anthropic-compatible harness works out of the box with `front.server`. Below is the portable `OpenCode` configuration verified live against `:8099`.

### Configure `~/.config/opencode/opencode.json`
```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "gp102-race/qwen4-35b-a3b-q4_k-dflash2-gp102",
  "provider": {
    "gp102-race": {
      "name": "Qwen4-35B GP102 Race (Local)",
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:8099/v1",
        "apiKey": "local-gp102-race"
      },
      "models": {
        "qwen4-35b-a3b-q4_k-dflash2-gp102": {
          "name": "Qwen4-35B-A3B Q4_K + DFlash2 (131K, Vision + Tools)",
          "limit": { "context": 131072, "output": 32768 },
          "modalities": { "input": ["text", "image"], "output": ["text"] }
        },
        "qwen4-35b-a3b-q4_k-dflash2-2x1080ti": {
          "name": "Qwen4-35B-A3B Q4_K + DFlash2 (2x 1080 Ti, 32K)",
          "limit": { "context": 32768, "output": 16384 }
        }
      }
    }
  }
}
```

### Run & Verify
```bash
# Interactive TUI in any repository (gives Qwen4 file read/edit/write, bash, grep/glob, web fetch & MCP)
opencode --model gp102-race/qwen4-35b-a3b-q4_k-dflash2-gp102

# Or launch OpenCode's browser UI
opencode web --port 4096
```

- **Live Verified Tool Call (`opencode run --format json` against `:8099`):**
  - Prompt (`15,255` tokens including tool schemas) -> Qwen4 emitted `read` on `serve/sfnx-qwen4-35b-q4k-dflash2-2x1080ti.json`, `OpenCode` executed the read and returned the file contents with **`15,385` KV-cached prompt tokens reused**, and Qwen4 returned `FNX_GPU1_RESERVE_MIB = 1024`, `FNX_EXPERT_RAM_GIB = 3` cleanly with exit code `0`.

### Other Harnesses (Drop-In Support)
- **Claude Code (`POST /v1/messages` Anthropic Dialect):**
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8099 ANTHROPIC_AUTH_TOKEN=local \
    claude --model qwen4-35b-a3b-q4_k-dflash2-gp102
  ```
- **Open WebUI (Browser Chat + Web Search + RAG + Python):** Add `http://127.0.0.1:8099/v1` as an OpenAI API connection.
- **IDE Agents (`Cline`, `Roo Code`, `Continue`, `Aider`, `Goose`):** Select **OpenAI Compatible**, base URL `http://127.0.0.1:8099/v1`, model `qwen4-35b-a3b-q4_k-dflash2-gp102`.

---

## 2. Multimodal Vision (`bin/sfnx-vision` — CPU vs. Pascal `GP102` GPU Mode & `2× GTX 1080 Ti` Trade-Offs)

`front.server` supports OpenAI `image_url`, Anthropic `image` blocks, and direct drag/drop or clipboard paste in the built-in Browser UI (`http://127.0.0.1:8099/`). `bin/sfnx-vision` supports **both CPU (`"gpu": false`) and Pascal `GP102` CUDA (`"gpu": true`, `cuda_device: 0`)** execution, with automatic CPU fallback (`"cpu_exe": "bin/sfnx-vision"`) if GPU 0 lacks memory or runs in `Exclusive_Process` mode.

> **Why Pascal GPU Vision Is `10×–17×` Faster (Despite `1:64` FP16):** Even though `GP102` has no Tensor Cores and `1:64` native FP16 throughput, `libggml-cuda.so` (`sm_61`) promotes `mmproj-Qwen4-35B-A3B-F16.gguf` (`858 MB`, `qwen3vl_merger`, `projection_dim=2048`) on the fly and executes matrix multiplications in FP32 via `cuBLAS` `SGEMM` (`12 TFLOPS` FP32 on P6000 / `11.3 TFLOPS` on GTX 1080 Ti).

### Live Measured Benchmark: CPU (`12` Threads) vs. Pascal `GP102` GPU (`--gpu`)

Measured on Dual Xeon E5-2697 v2 (`AVX1+F16C`) + Dual Quadro P6000 (`sm_61`) running `bin/sfnx-vision`:

| Image Resolution | Visual Tokens (`Patches`) | CPU `12T` (`0 MiB` VRAM) | Pascal GPU `--gpu` (`1,238 MiB` GPU 0) | GPU Speedup | Numerical Parity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`512×512`** (`gp102_race_icon.png`) | `256` (`16×16`) | `3,650–4,268 ms` | **`217–431 ms`** | **`9.9×–16.8×` faster** | `cos = 0.99999827` |
| **`1344×756`** (`gp102_race_banner.png`) | `1,008` (`42×24`) | `22,262 ms` (`22.3 s`) | **`2,292 ms`** (`2.29 s`) | **`9.7×` faster** | `max_abs_diff = 0.002340` |

### `2× GTX 1080 Ti (11 GB)`: CPU Vision vs. GPU Vision Trade-Offs

Because `front.server` launches `bin/sfnx-vision` **before** `bin/sfnx` initializes, GPU Vision allocates **`1,238 MiB` on GPU 0** before `Model::choose_residency()` (`src/model.cpp`) probes `cudaMemGetInfo` across both cards and balances routed MoE capacity symmetrically using `min_avail = min(avail_gpu0, avail_gpu1)`:

- With `"FNX_GPU1_RESERVE_MIB": "1024"` (and `512 MiB` default reserve on GPU 0), placing `1,238 MiB` on GPU 0 lowers `min_avail` by `1,238 - (1,024 - 512) = ~726 MiB/card` (**`~1.45 GiB` total = `~880` fewer hot routed experts in VRAM**, shifting `ExpertCache` GPU residency from `~6,154` / `60.1%` down to `~5,270` / `51.5%`, leaving `~1.8 GiB` free on GPU 0 and `~3.0 GiB` free on GPU 1).

| Setting (`2× GTX 1080 Ti 11 GB`, `Q4_K`, `32K` ctx) | Config File | Vision VRAM (GPU 0) | Hot VRAM Experts (`10,240` Total) | Unallocated Headroom (`G0 / G1`) | Image Encode Latency | Best Use Case |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **CPU Vision *(Recommended Default)*** | `serve/sfnx-qwen4-35b-q4k-vision-cpu-2x1080ti.json` | **`0 MiB`** (`~1.15 GiB` RAM) | **`~6,154` (`60.1%`)** | **`~2.3 / ~2.3 GiB`** | `3.65–4.27 s` (`512²`) / `22.3 s` (`756p`) | Peak token decode speed, occasional screenshots, GUI/OS VRAM headroom |
| **GPU Vision (`10×` Fast)** | `serve/sfnx-qwen4-35b-q4k-vision-gpu-2x1080ti.json` | **`1,238 MiB`** (auto CPU fallback) | `~5,270` (`51.5%`, `-880` experts) | `~1.8 / ~3.0 GiB` | **`0.22–0.43 s`** (`512²`) / **`2.29 s`** (`756p`) | Multi-image / screenshot-heavy UI loops (`~8–15%` more cold-expert misses on varied prompts) |

### Portable Vision Configs & GTK3 Pull-Down Options Menu

| Hardware Target | Vision Configs |
| :--- | :--- |
| **`2× Quadro P6000 / Tesla P40 (24 GB)`** | `serve/sfnx-qwen4-35b-q4k-vision-race-2gpu.json` (**GPU Vision**, `131K` ctx, auto CPU fallback) · `serve/sfnx-qwen4-35b-q4k-vision-cpu-race-2gpu.json` (**CPU Vision**, `0 MiB` VRAM, `131K` ctx) |
| **`2× GTX 1080 Ti (11 GB)`** | `serve/sfnx-qwen4-35b-q4k-vision-cpu-2x1080ti.json` (**CPU Vision**, `0 MiB` VRAM, `32K` ctx) · `serve/sfnx-qwen4-35b-q4k-vision-gpu-2x1080ti.json` (**GPU Vision**, `1,238 MiB` GPU 0, `32K` ctx) |

1. Build `bin/sfnx-vision` alongside `bin/sfnx`:
   ```bash
   ./build_race.sh bin/sfnx bin/sfnx-vision
   ```
   > **Qwen4 Metadata Compatibility:** `vision/gguf_meta.h` automatically falls back from `"tokenizer.ggml.pre = qwen4"` to `"qwen35"` in its temporary header-only metadata copy when linking older `llama.cpp` vocab loaders, leaving GGUF files on disk untouched.
2. Ensure `mmproj-Qwen4-35B-A3B-F16.gguf` (`858 MB`, `qwen3vl_merger`, `projection_dim=2048`) sits inside `models/Qwen4-35B-A3B-Uncensored-Q4_K-Z420/`.
3. Launch either via CLI or switch live from the **`Mode:` Pull-Down Menu + `⚡ Apply`** inside `bin/sfnx-gui` (backed by `serve/race_ctl.sh --switch <profile>`):
   ```bash
   # Switch profile from CLI (or select directly in the GTK3 GUI Mode pull-down)
   ./serve/race_ctl.sh --switch 1080ti-vision-cpu
   ./serve/race_ctl.sh --switch 1080ti-vision-gpu
   ./serve/race_ctl.sh --switch p6000-vision-gpu
   ```

### Live End-to-End Verification (`2× Quadro P6000` + Dual Xeon E5-2697 v2)
- **`GET /health`:** `"loaded": true, "images": true, "max_context": 131072`
- **Live `POST /v1/chat/completions` (`docs/brand/gp102_race_icon.png`, CPU mode):**
  - Prompt: `"Describe the colors and main objects shown in this icon in one concise sentence."`
  - Latency: **`5.46 s` total** (`296` prompt tokens -> `52` output tokens in `653 ms`, `79.6 tok/s`, `EDAC CE=0`)
  - Output: *"This icon features two glowing microprocessor chips—one emitting green light on the left and the other blue on the right—connected by a luminous infinity symbol, all set against a dark circuit-board background within a rounded square frame that transitions from green to cyan."*

---

## 3. Live Agent Bus Sidecar & Pop-Out Viewer (`sfnx-gui`)

Because `bin/sfnx-gui` keeps its own client-local chat buffer, external agent/harness exchanges (such as MCP worker calls, OpenCode/Hermes sessions, or 2-way agent bus traffic logged to `$XDG_DATA_HOME/z420_agent_bus/bus.jsonl`) do not clutter your interactive chat box by default. To watch and participate in them directly from the desktop GUI:

1. **Inline Sidecar Pane (`📡 Sidecar`):** Click **`📡 Sidecar`** in the top bar to expand the right-hand split pane (`GtkPaned`) and stream JSONL envelopes with color-coded agent badges. Click **`📡 Hide Sidecar`** to collapse back to compact size.
2. **Pop-Out Viewer Window (`🪟 Pop Out`):** Click **`🪟 Pop Out`** in the header strip (or inside the sidecar) to open a separate resizable window — ideal for a second monitor. Closing the pop-out window hides it cleanly without stopping chat; **`⬅ Dock`** switches back to the inline sidecar.
3. **Filters, `O(1)` Polling & Bus Composer:** Filter by **`All Messages`**, **`2-Way (q4r/antigravity)`**, or **`Latest 15`**. The viewer checks `stat()` mtime/size every `1000 ms` only while visible (`0` idle disk reads when hidden), and the bottom **`📨 Post`** bar writes `flock`-guarded JSONL envelopes directly onto the shared bus.
4. **Custom Path:** Override the default bus path with `--bus-file <path>` or `SFNX_AGENT_BUS_PATH`.
