# build-with-local-llm-ollama

A [Claude Code](https://claude.ai/claude-code) skill for building applications with local LLMs via [Ollama](https://ollama.com). Combines installation guidance, connection validation, VRAM estimation, and Python/Node.js implementation patterns into a single reusable skill.

## What This Skill Does

When triggered, this skill helps you:
- **Install and configure** Ollama on Linux, Windows (native/WSL2), macOS, or Docker
- **Validate connectivity** to local or remote Ollama servers
- **Estimate VRAM** needed for any model + context window combination
- **Discover installed models** and track their purpose (coding, chat, reasoning, embeddings, vision, tool_use, etc.)
- **Generate streaming** Python and Node.js code using Ollama's API
- **Troubleshoot** GPU detection, memory issues, and performance problems — with backend-specific guidance (CUDA / ROCm / Metal / CPU)

## Installation

1. Copy `SKILL.md` to your Claude Code skills directory:
   ```
   ~/.claude/skills/build-with-local-llm-ollama/SKILL.md
   ```
2. Copy `config.example.json` to `config.json` in the same directory and fill in your values:
   ```bash
   cp config.example.json config.json
   ```
3. The skill will auto-populate your config on first use by querying your live Ollama server.

## Config Fields

| Field | Description |
|-------|-------------|
| `ollama_url` | Full URL to your Ollama server (may not be localhost) |
| `gpu_vram_gb` | Total GPU VRAM in GB (used for VRAM estimates) |
| `gpu_description` | Human-readable GPU description (e.g., "RTX 3090 24 GB") |
| `gpu_vendor` | `nvidia`, `amd`, `apple`, or `cpu` |
| `gpu_backend` | `cuda`, `rocm`, `metal`, or `cpu` |
| `server_os` | `linux`, `windows`, `wsl2`, or `macos` |
| `preferred_context_tokens` | Default context window size |
| `keep_alive` | How long models stay loaded (`5m`, `30m`, `1h`, `-1`, `0`) |
| `models` | Array of installed models with `name`, `purpose`, `size_gb`, `favorite`, `notes` |

### Model Purposes

- `coding` — code generation, review, debugging
- `chat` — general conversation, Q&A
- `reasoning` — complex logic, analysis, chain-of-thought
- `writing` — prose, summaries, documentation
- `embeddings` — semantic search, RAG pipelines
- `vision` — image understanding (multimodal models)
- `tool_use` — function/tool calling, agentic workflows
- `fast` — speed-priority tasks, short responses
- `cloud_proxy` — routes to cloud API via Ollama gateway (no local VRAM)
- `default` — general fallback

## VRAM Estimator

The skill includes a `estimate_vram()` function that calculates:
- **Model weights** memory by quantization level (fp32 → q2)
- **KV cache** memory based on context window size
- **Fit check** against your configured VRAM

Example output:
```
=== VRAM Estimate ===
  Model:        32B @ q4
  Context:      65,536 tokens
  Weights:      16.00 GB
  KV Cache:     1.05 GB
  Overhead:     1.00 GB
  ─────────────────────
  Total:        18.05 GB
  Your VRAM:    32 GB
  Fits:         ✓ YES
```

## Trigger Keywords

The skill activates when you mention:
- Ollama, local LLM, run locally, local model
- Privacy concerns with cloud models
- Cost savings, offline AI
- RAG with local models, local embeddings

## Sources

- [Ollama GitHub](https://github.com/ollama/ollama)
- [Ollama API Docs](https://github.com/ollama/ollama/blob/main/docs/api.md)
- [Model Library](https://ollama.com/library)
- Inspired by [balloob/llm-skills](https://github.com/balloob/llm-skills)
