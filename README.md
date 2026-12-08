# Heretic Qwen Abliterated 7B — Local Memory-Enabled CLI AI

![Heretic Qwen 7B Local CLI AI](assets/heretic-qwen-linkedin-launch.jpg)

A lightweight, **zero-dependency** (Python 3.10+ stdlib) local command-line AI assistant powered by **Heretic-processed Qwen 2.5 Coder 7B (`Q4_K_M`, 4.36 GiB)** running 100% offline via native `llama.cpp` (`llama-server` on `127.0.0.1`).

> **Clean Base Model Guarantee:** The published `qwen25-coder-7b-heretic-q4_k_m.gguf` release weights are the **clean base Heretic MPOA abliterated Qwen 2.5 Coder 7B** model — containing **zero proprietary or private knowledge**. Your local Obsidian vault and DejaVu memories start completely empty and belong 100% to you.

Built for CPU-only laptops and workstations where low RAM, fast startup, KV prefix caching, persistent memory, and strict security boundaries matter.

---

## Features

- **100% Offline Local Inference (`llama.cpp`):** Ephemeral loopback-only `llama-server` (`127.0.0.1`, `--parallel 1`, `--flash-attn auto`, `cache_prompt: true`), clean `Ctrl+C` & `SIGTERM` shutdown with zero orphaned processes.
- **Smooth Terminal UX:** Real-time SSE token streaming, live `[thinking | 3s]` indicator while evaluating prompts on CPU, automatic multiline clipboard paste capture, `"""` manual multiline mode, and configurable `--max-tokens` (default `2048`).
- **Obsidian Knowledge Vault + Read-Only Doc Search:** Connects to a dedicated writable Obsidian vault (`~/Documents/Heretic-Qwen-Vault`) with YAML frontmatter, TF-IDF + title-boost search, and `[[wikilink]]`/backlink traversal — plus optional **read-only** indexing of additional local Markdown/Obsidian folders.
- **Persistent Memory via DejaVu (`deja` CLI):** Stores and recalls curated memories across sessions (`operator`, `decision`, `task`, `knowledge`, `experience`, `assumption`) strictly scoped to `--project heretic-qwen`, with automatic local fallback if `deja` is not installed.
- **7B Token-Budgeted Context Engine:** Keeps the static system prefix lean (~200 tokens) so `llama-server` KV prefix caching hits across turns, and retrieves only high-signal memories & notes per turn.
- **Strict Read/Write & Secret Hygiene Guardrails:** Write operations are strictly restricted to configured writable roots; read-only doc roots are write-locked; `.env`, `*.pem`, `*.key`, `client_secret*`, SSH keys, and secret token patterns (`sk-`, `ghp_`, `AKIA`, private keys, Bearer tokens) are hard-blocked for both reading and writing.
- **Low-RAM Heretic LoRA Merge Tool:** Includes [`tools/merge_heretic_lora.py`](tools/merge_heretic_lora.py) to merge a Heretic PEFT LoRA adapter (`adapter_model.safetensors`) into a sharded Hugging Face safetensors model one shard at a time (peak RAM < 4.5 GiB on CPU).

---

## Quick Start

### 1. One-Line Install (CLI, Vault Scaffold & Clean Base Model)

```bash
curl -fsSL https://raw.githubusercontent.com/Dexmond-Technologies/heretic-qwen-abliterated-7b/main/install.sh | bash -s -- --download-model
```

Or install from a local git clone:

```bash
git clone https://github.com/Dexmond-Technologies/heretic-qwen-abliterated-7b.git
cd heretic-qwen-abliterated-7b
./install.sh --download-model
```

`--download-model` automatically downloads the 3 SHA-256-verified release chunks of `qwen25-coder-7b-heretic-q4_k_m.gguf` (`4.36 GiB`, SHA-256 `61045ad95e885e2a66ef2b7114971eb6e1174c2eb4edff19341e5ce9641939b4`) from GitHub Releases, reassembles the clean base GGUF, verifies its checksum, and removes the temporary chunks.

*(Omit `--download-model` if you want to bring your own GGUF or run `~/.local/share/heretic-assistant/tools/download_model.sh` later.)*

Ensure `~/.local/bin` is on your `PATH`.

### 2. Build Native `llama.cpp` (CPU AVX2 / Native SIMD)

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/.local/share/heretic-assistant/runtime/llama.cpp
cd ~/.local/share/heretic-assistant/runtime/llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF
cmake --build build --target llama-quantize llama-server -j"$(nproc)"
```

*(Alternatively, if `llama-server` is already installed on your `PATH`, `heretic` detects it automatically.)*

### 3. Verify & Launch

```bash
heretic qwen --diagnostics
heretic qwen
```

---

## Reproducing the Heretic LoRA → GGUF Build From Scratch (Optional)

If you want to merge your own Heretic PEFT LoRA adapter (`adapter_model.safetensors`) into a sharded Hugging Face safetensors base model without needing a workstation GPU:

```bash
# 1. Merge Heretic LoRA adapter into base safetensors (low RAM, shard-by-shard)
python3 tools/merge_heretic_lora.py \
  --base /path/to/qwen25-coder-7b-hf \
  --adapter /path/to/heretic_adapter \
  --out /tmp/heretic-qwen-merged-hf

# 2. Export F16 GGUF via llama.cpp
python3 ~/.local/share/heretic-assistant/runtime/llama.cpp/convert_hf_to_gguf.py \
  /tmp/heretic-qwen-merged-hf \
  --outfile /tmp/heretic-qwen-f16.gguf \
  --outtype f16

# 3. Quantize to Q4_K_M (~4.36 GiB)
~/.local/share/heretic-assistant/runtime/llama.cpp/build/bin/llama-quantize \
  /tmp/heretic-qwen-f16.gguf \
  ~/.local/share/heretic-assistant/models/qwen25-coder-7b-heretic-q4_k_m.gguf \
  Q4_K_M 4

# 4. Clean up temporary files
rm -rf /tmp/heretic-qwen-merged-hf /tmp/heretic-qwen-f16.gguf
```

---

## CLI Commands

| Command | Description |
| :--- | :--- |
| `heretic qwen` | Start interactive streaming assistant with Obsidian & DejaVu |
| `heretic qwen --info` | Display identity, model, hardware & integration status |
| `heretic qwen --memory` | Inspect DejaVu persistent memories, tasks & sessions |
| `heretic qwen --knowledge` | Inspect Obsidian vault & read-only indexed docs |
| `heretic qwen --diagnostics` | Run full runtime, integration & security guardrail audit |
| `heretic qwen --prompt "..."` | Run a single streamed prompt and exit |
| `heretic qwen --stats` | Show tok/s, TTFT, RAM & retrieved context counts |
| `heretic qwen --no-history` | Stateless mode (disables temporary session history) |
| `heretic qwen --no-memory` | Disable persistent memory for one run |
| `heretic qwen --no-knowledge` | Disable Obsidian retrieval for one run |
| `heretic list` | List configured local models |

### In-Session Commands

- `/remember <fact>` — Save user fact/preference to DejaVu + `01-Operator/OPERATOR_PROFILE.md`
- `/decide <decision>` — Record confirmed decision to DejaVu + `03-Decisions/`
- `/task <text>` / `/tasks` / `/done <id>` — Persistent cross-session task tracking
- `/assume <hypothesis>` — Record an explicitly **unverified** assumption in DejaVu + `05-Assumptions/`
- `/kb <query>` — Search Obsidian vault & read-only docs
- `/read <note>` — Read a note + outgoing `[[wikilinks]]` and backlinks
- `/note <folder> <Title> | <Content>` — Create or append a structured Obsidian note
- `/diagnostics`, `/info`, `/clear`, `/history`, `/help`, `/exit`

---

## Architecture

```
heretic (global launcher)
 └── heretic_cli.py            Streaming terminal UI, paste coalescing, slash commands
      ├── heretic_core/
      │    ├── isolation.py    Writable/read-only path allowlists & secret/key blocking
      │    ├── environment.py  Local CPU/RAM/OS introspection
      │    ├── obsidian_kb.py  Multi-root Markdown/Obsidian search & [[wikilink]] graph
      │    ├── dejavu_memory.py Scoped `deja` CLI persistence + task & session ledger
      │    └── context_builder.py Static-prefix KV-cached 7B token budgeting
      └── LocalLlamaRuntime    Ephemeral 127.0.0.1 llama-server (SSE streaming)
```

---

## Footprint, Usage & Local Benchmarking

### Resource Footprint (`Q4_K_M`, 7B)

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **GGUF File Size** | `4.36 GiB` | `qwen25-coder-7b-heretic-q4_k_m.gguf` (SHA-256 `61045ad9...41939b4`) |
| **Typical Runtime RAM (CPU)** | `~5.0–5.8 GiB` | Includes `Q4_K_M` weights + 4K KV cache (`--parallel 1`); fits on 8–16 GiB laptops |
| **Network Exposure** | `127.0.0.1` only | Ephemeral local `llama-server` process; zero outbound telemetry |
| **Python Runtime Dependencies** | `0` | Pure Python 3.10+ standard library for the CLI and memory/vault core |

### Honest Performance Note

Prompt evaluation speed (TTFT) and generation throughput (tok/s) depend heavily on your CPU SIMD extensions (AVX2, AVX-512, NEON/Apple Silicon), RAM channel bandwidth, and whether `llama.cpp` is compiled with `-DGGML_NATIVE=ON` or GPU offload. Rather than citing synthetic marketing numbers from a single machine, measure live throughput directly on your own hardware:

```bash
# Live TTFT, tok/s, RAM, and context budget stats for one prompt
heretic qwen --stats --no-history --prompt "Write a Python binary search with type hints and edge-case tests."

# Or benchmark raw llama.cpp throughput on the GGUF directly
~/.local/share/heretic-assistant/runtime/llama.cpp/build/bin/llama-bench \
  -m ~/.local/share/heretic-assistant/models/qwen25-coder-7b-heretic-q4_k_m.gguf
```

### Everyday Usage Patterns

```bash
# Interactive coding & engineering assistant with Obsidian + persistent memory
heretic qwen

# One-shot stateless query for shell scripts (skips session history & vault writes)
heretic qwen --no-history --no-memory --no-knowledge --prompt "Explain TCP TIME_WAIT in 4 bullets."

# Verify runtime binary, GGUF path, vault roots, and secret-blocking guardrails
heretic qwen --diagnostics
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## Credits & Licensing

- **This repository:** Licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).
- **Qwen 2.5 Coder 7B Instruct:** Alibaba Qwen Team (Apache-2.0).
- **llama.cpp:** GGML / llama.cpp contributors (MIT).
- **Heretic framework:** Compatible with LoRA adapters produced by `p-e-w/heretic` (no upstream AGPL code is bundled in this repository).
- **DejaVu (`deja` CLI):** Optional external CLI integration for persistent session notes.
