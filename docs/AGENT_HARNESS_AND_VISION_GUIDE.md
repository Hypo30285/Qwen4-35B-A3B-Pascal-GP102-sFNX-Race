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

## 2. Multimodal Vision (`bin/sfnx-vision` — Zero-VRAM CPU `mtmd` Mode)

`front.server` supports OpenAI `image_url`, Anthropic `image` blocks, and direct drag/drop or clipboard paste in the built-in Browser UI (`http://127.0.0.1:8099/`). Running `bin/sfnx-vision` on the host CPU avoids Pascal's `1:64` FP16 throughput penalty on `mmproj-*-F16.gguf` and consumes **`0 MiB` GPU VRAM**.

### Build & Enable
1. Build the CPU vision encoder alongside `sfnx`:
   ```bash
   ./build_race.sh bin/sfnx bin/sfnx-vision
   ```
   > **Qwen4 Metadata Compatibility:** `vision/gguf_meta.h` automatically falls back from `"tokenizer.ggml.pre = qwen4"` to `"qwen35"` in its temporary header-only metadata copy when linking older `llama.cpp` vocab loaders, leaving GGUF files on disk untouched.
2. Ensure `mmproj-Qwen4-35B-A3B-F16.gguf` (`858 MB`, `qwen3vl_merger`, `projection_dim=2048`) sits inside `models/Qwen4-35B-A3B-Uncensored-Q4_K-Z420/`.
3. Start the Vision-enabled server config:
   ```bash
   .venv/bin/python -m front.server --engine sfnx \
     --config serve/sfnx-qwen4-35b-q4k-vision-race-2gpu.json \
     --host 127.0.0.1 --port 8099
   ```

### Live Verification (`2× Quadro P6000` + Dual Xeon E5-2697 v2)
- **`GET /health`:** `"loaded": true, "images": true, "max_context": 131072`
- **`sfnx-vision` Footprint:** Loaded `mmproj-Qwen4-35B-A3B-F16.gguf` in **`1.9 s`** (`12` CPU threads, `0 MiB` GPU VRAM).
- **Live `POST /v1/chat/completions` (`docs/brand/gp102_race_icon.png`):**
  - Prompt: `"Describe the colors and main objects shown in this icon in one concise sentence."`
  - Latency: **`5.46 s` total** (`296` prompt tokens -> `52` output tokens in `653 ms`, `79.6 tok/s`, `EDAC CE=0`)
  - Output: *"This icon features two glowing microprocessor chips—one emitting green light on the left and the other blue on the right—connected by a luminous infinity symbol, all set against a dark circuit-board background within a rounded square frame that transitions from green to cyan."*
