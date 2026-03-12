---
name: build-with-local-llm-ollama
description: Use this skill when the user wants to connect to Ollama, leverage Ollama in their project, run local LLMs, or discusses privacy/cost concerns with cloud APIs. Covers installation, connection setup, model management, and API usage for Python and Node.js. Helps with text generation, chat interfaces, embeddings, streaming responses, and building AI-powered applications using local LLMs.
---

# Ollama Skill

## When to Use

TRIGGER when the user asks to use a local LLM, mentions "ollama", or discusses:
- Running models locally instead of cloud APIs
- Using open-source models like Llama, Mistral, Gemma, etc.
- Reducing API costs by using local models
- Privacy/sensitivity concerns with cloud LLMs
- Running models offline
- Building AI apps without cloud dependencies
- Streaming LLM responses locally
- RAG (Retrieval-Augmented Generation) with local models

DO NOT TRIGGER for general programming tasks or cloud LLM usage (e.g., OpenAI, Anthropic APIs directly).

## Key Phrases That Suggest Local LLM Use

- "Can I run this locally?"
- "Use a local model instead of the cloud"
- "I want to use Ollama for this"
- "Run this in a local LLM"
- "No API calls, use a local model"
- "Privacy concerns with cloud models"
- "Cost savings using local models"
- "Offline-capable model"
- "I'd prefer to use a local LLM"
- "Can I download a model to run locally?"

---

## User Configuration (Persistent)

**IMPORTANT**: On first use, collect and save the user's installation details to `config.json` in the skill directory. Load this config at the start of every session so preferences are always available without re-asking.

### Config File Location
```
<skill_directory>/config.json
```

### On Skill Load — Check for Config

```python
import json, os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            return json.load(f)
    return None

def save_config(config: dict):
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to {CONFIG_PATH}")

config = load_config()
if config:
    print("Loaded Ollama config:")
    print(json.dumps(config, indent=2))
else:
    print("No config found — starting first-time setup.")
```

### First-Time Setup — Order of Operations

**Step 1 — Connection basics** (ask the user):
1. **Ollama URL** — "What is your Ollama server URL?" *(default: `http://localhost:11434`)*
2. **GPU hardware** — "What GPU(s) does your Ollama server have, and how much VRAM?" *(e.g., RTX 4090 24 GB, 2× A100 80 GB, Apple M3 Max 96 GB unified, CPU-only)*
3. **GPU vendor/backend** — Infer from hardware: NVIDIA→CUDA, AMD→ROCm, Apple→Metal, other→CPU
4. **Server OS** — "What OS is the Ollama server running?" *(Linux, Windows native, WSL2, macOS)* — affects install commands and troubleshooting paths
5. **Preferred context window** — "What context window size do you prefer?" *(e.g., 4096, 8192, 16384, 32768, 65536)*
6. **Keep alive** — "How long should models stay loaded after a request?" *(`5m`, `30m`, `1h`, `-1` always-on, `0` unload immediately)*

**Step 2 — Discover installed models** (run against live server):
```bash
curl <ollama_url>/api/tags
```
Or via the validation script. Parse the model list from the response.

**Step 3 — Ask purpose for each installed model**:
For every model returned by `ollama list`, ask the user:
> "What do you primarily use **{model_name}** for?"

Suggest common purposes as options:
- `coding` — code generation, review, debugging
- `chat` — general conversation, Q&A
- `reasoning` — complex logic, analysis, math
- `writing` — prose, summaries, documentation
- `embeddings` — semantic search, RAG pipelines
- `vision` — image understanding (multimodal models)
- `tool_use` — function/tool calling, agents, automation workflows
- `fast` — speed-priority tasks, short responses
- `cloud_proxy` — routes to a cloud API via Ollama gateway (no local VRAM)
- `default` — general fallback

Save each model with its name and stated purpose.

**Step 4 — Save config** with all collected information.

### Example Config

See `config.example.json` for a complete template.

### How to Use the Config in Practice

- **Selecting a model for a task**: Match `purpose` to the task type. Prefer `favorite: true` entries first within a purpose category.
- **VRAM estimates**: Use `gpu_vram_gb` as the cap in `print_vram_report()`. Skip `cloud_proxy` models (0 local VRAM).
- **Install/troubleshoot commands**: Use `server_os` and `gpu_backend` to give the correct instructions (e.g., ROCm vs CUDA driver commands, WSL2 vs native Windows paths).
- **Backend-specific notes**:
  - `cuda` → check `nvidia-smi`, verify CUDA toolkit version matches Ollama requirements
  - `rocm` → check `rocm-smi`, ensure ROCm version ≥ 5.7
  - `metal` → Apple Silicon only, no special driver needed; unified memory counts as both RAM and VRAM
  - `cpu` → expect slow generation; recommend small/quantized models (q4, q2)

### Updating Config

If config exists, display a summary at session start:
```
Ollama @ http://localhost:11434 | NVIDIA CUDA | Linux | 24 GB VRAM | 16384 ctx | 4 models
```
Offer: *"Would you like to update your Ollama config or add/remove model purposes?"*

To add a newly pulled model, run `curl <url>/api/tags` again, diff against saved models, and ask the user for the purpose of any new entries.

---

## Model Size & Context Window Calculator

Use this snippet to estimate VRAM requirements for a model + context combination. Share this with users when they ask about running a model or choosing context size.

```python
def estimate_vram(
    model_params_b: float,
    context_tokens: int,
    quantization: str = "q4",
    overhead_gb: float = 1.0
) -> dict:
    """
    Estimate GPU VRAM needed to run an Ollama model.

    Args:
        model_params_b:  Model size in billions of parameters (e.g., 7 for 7B)
        context_tokens:  Context window size in tokens (e.g., 8192)
        quantization:    Weight precision: 'fp32','fp16','q8','q6','q5','q4','q3','q2'
        overhead_gb:     System/runtime overhead (default 1 GB)

    Returns:
        dict with weights_gb, kv_cache_gb, overhead_gb, total_gb
    """
    # Bytes per parameter by quantization level
    bpp = {
        "fp32": 4.0, "fp16": 2.0, "bf16": 2.0,
        "q8":   1.0, "q6":   0.75,
        "q5":   0.625, "q4":  0.5,
        "q3":   0.375, "q2":  0.25,
    }
    bytes_per_param = bpp.get(quantization.lower(), 0.5)

    # Model weights memory
    weights_gb = (model_params_b * 1e9 * bytes_per_param) / 1e9

    # KV cache estimate
    # Rule of thumb: ~0.5 MB per 1K tokens per billion parameters (Q4 baseline)
    # Scales linearly with context and model size
    kv_cache_gb = (model_params_b * 0.0005 * context_tokens / 1000)

    total_gb = weights_gb + kv_cache_gb + overhead_gb

    return {
        "model_params_b":   model_params_b,
        "quantization":     quantization,
        "context_tokens":   context_tokens,
        "weights_gb":       round(weights_gb, 2),
        "kv_cache_gb":      round(kv_cache_gb, 2),
        "overhead_gb":      overhead_gb,
        "total_gb":         round(total_gb, 2),
    }


def print_vram_report(user_vram_gb: float, **kwargs):
    r = estimate_vram(**kwargs)
    fits = r["total_gb"] <= user_vram_gb
    print(f"\n=== VRAM Estimate ===")
    print(f"  Model:        {r['model_params_b']}B @ {r['quantization']}")
    print(f"  Context:      {r['context_tokens']:,} tokens")
    print(f"  Weights:      {r['weights_gb']:.2f} GB")
    print(f"  KV Cache:     {r['kv_cache_gb']:.2f} GB")
    print(f"  Overhead:     {r['overhead_gb']:.2f} GB")
    print(f"  ─────────────────────")
    print(f"  Total:        {r['total_gb']:.2f} GB")
    print(f"  Your VRAM:    {user_vram_gb} GB")
    print(f"  Fits:         {'✓ YES' if fits else '✗ NO — reduce context or use smaller quant'}")
    return r


# Example usage with user config values:
# config = load_config()
# print_vram_report(
#     user_vram_gb=config["gpu_vram_gb"],
#     model_params_b=14,           # e.g., qwen2.5-coder:14b
#     context_tokens=config["preferred_context_tokens"],
#     quantization="q4"
# )
```

**Quick reference — common models at Q4:**

| Model        | Params | Weights | +4K ctx | +16K ctx | +32K ctx |
|-------------|--------|---------|---------|---------|----------|
| phi3        | 3.8B   | ~2 GB   | +0.002  | +0.008  | +0.016   |
| llama3.2:3b | 3B     | ~1.5 GB | +0.002  | +0.006  | +0.012   |
| mistral:7b  | 7B     | ~3.5 GB | +0.004  | +0.014  | +0.028   |
| llama3.1:8b | 8B     | ~4 GB   | +0.004  | +0.016  | +0.032   |
| qwen2.5:14b | 14B    | ~7 GB   | +0.007  | +0.028  | +0.056   |
| qwen3:32b   | 32B    | ~16 GB  | +0.016  | +0.064  | +0.128   |
| llama3.1:70b| 70B    | ~35 GB  | +0.035  | +0.140  | +0.280   |

*(All +ctx values in GB; add ~1 GB system overhead)*

---

## Installation and Setup

### Step 1: Collect Ollama URL

**IMPORTANT**: Always ask users for their Ollama URL. Do not assume localhost.

Common scenarios:
- **Local**: `http://localhost:11434` (default)
- **Remote server**: `http://192.168.1.100:11434`
- **Custom port**: `http://localhost:8080`
- **Docker**: `http://localhost:11434` (if port-mapped)

### Step 2: Check if Ollama is Installed

```bash
curl <OLLAMA_URL>/api/version
```

If not installed, guide the user using the correct commands for their OS and GPU backend (from config):

**Linux (NVIDIA CUDA / AMD ROCm / CPU):**
```bash
curl -fsSL https://ollama.com/install.sh | sh
# For AMD ROCm, Ollama auto-detects; ensure ROCm ≥ 5.7 is installed
```

**Windows (native):** Download from https://ollama.com/download
```powershell
# After install, Ollama runs as a background service
# Check: Get-Process ollama
# Logs: %LOCALAPPDATA%\Ollama\
```

**macOS (Apple Silicon — Metal backend):**
```bash
# Download from https://ollama.com/download/mac
# Unified memory is shared RAM+VRAM — no driver needed
```

**Docker (NVIDIA GPU):**
```bash
docker run -d --gpus=all -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
```

**Docker (AMD GPU):**
```bash
docker run -d --device /dev/kfd --device /dev/dri \
  -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama:rocm
```

**Docker (CPU only):**
```bash
docker run -d -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
```

### Step 3: Start Ollama Service

```bash
# macOS/Linux
ollama serve

# Check version
ollama --version
```

### Step 4: Validate Connection

Run this validation script to check connectivity and list models:

```python
#!/usr/bin/env python3
"""Validate Ollama connection and list available models."""
import urllib.request
import urllib.error
import json
import sys

def validate_ollama(url: str) -> bool:
    # Normalize URL — strip trailing slashes and paths
    from urllib.parse import urlparse
    parsed = urlparse(url)
    base_url = f"{parsed.scheme}://{parsed.netloc}"

    print(f"\nValidating Ollama at: {base_url}")

    # Test version endpoint
    try:
        with urllib.request.urlopen(f"{base_url}/api/version", timeout=5) as resp:
            data = json.loads(resp.read())
            print(f"✓ Connection successful!")
            print(f"  Version: {data.get('version', 'unknown')}")
    except urllib.error.URLError as e:
        print(f"✗ Connection failed: {e.reason}")
        print("\nTroubleshooting:")
        print("  1. Is Ollama installed?  →  ollama --version")
        print("  2. Is Ollama running?    →  ollama serve")
        print(f"  3. Correct URL?          →  curl {base_url}/api/version")
        print("  4. Firewall blocking port 11434?")
        return False

    # List models
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read())
            models = data.get("models", [])
            if models:
                print(f"\nInstalled models ({len(models)}):")
                for m in models:
                    size_gb = m.get("size", 0) / 1e9
                    print(f"  - {m['name']} ({size_gb:.1f} GB)")
            else:
                print("\nNo models installed yet.")
                print("  Pull a model with:  ollama pull llama3.2")
    except Exception as e:
        print(f"  Could not list models: {e}")

    return True


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:11434"
    validate_ollama(url)
```

---

## Model Management

### Pulling Models

```bash
ollama pull llama3.2        # Meta Llama 3.2 (3B default)
ollama pull llama3.2:1b     # Smaller variant
ollama pull mistral         # Mistral 7B
ollama pull qwen2.5-coder   # Code-focused
ollama pull phi3            # Microsoft Phi-3 (small/efficient)
ollama pull gemma2          # Google Gemma 2
```

### List & Remove

```bash
ollama list              # Show installed models
ollama rm llama3.2       # Remove a model
ollama show llama3.2     # Show model details (context window, params, etc.)
```

### Model Selection Guide (by VRAM)

| VRAM    | Recommended Models                               |
|---------|--------------------------------------------------|
| ≤ 4 GB  | phi3, llama3.2:1b, tinyllama, gemma:2b           |
| 8 GB    | llama3.2:3b, mistral:7b, phi3:medium             |
| 16 GB   | llama3.1:8b, qwen2.5-coder:14b, gemma2:9b        |
| 24 GB   | qwen2.5-coder:14b, llama3.1:8b (large ctx)      |
| 32 GB   | qwen3:32b, qwen3-coder:30b, qwq                  |
| 48 GB+  | llama3.1:70b, qwen2.5:32b, mixtral              |
| CPU     | phi3, llama3.2:1b (slow but works)               |

### Model Size Categories

- **Small (1–3B)**: Fast, lower quality, minimal VRAM
- **Medium (7–13B)**: Balanced quality/speed
- **Large (14–32B)**: High quality, needs 16–24 GB VRAM
- **Extra Large (70B+)**: Best quality, needs 48+ GB or multi-GPU

---

## Task Suitability

### Tasks Suitable for Local LLMs
- Code generation, review, and refactoring
- Documentation writing and README creation
- Explaining code or error messages
- Writing shell scripts and config files
- Generating test cases
- Converting code between languages
- Writing commit messages
- Tool use / agentic workflows (with capable models)
- Small to medium autonomous tasks

### Tasks Better for Cloud Models
- Large complex reasoning tasks
- Multi-file refactoring requiring deep context
- Generating entire large projects
- Complex architectural decisions
- Tasks requiring the latest model capabilities
- When local model capability falls short

---

## Implementation Guidance

### Python — Streaming (Recommended)

```python
# /// script
# requires-python = ">=3.8"
# ///
import urllib.request
import urllib.error
import json

OLLAMA_URL = "http://localhost:11434"  # Use config["ollama_url"]
MODEL = "llama3.2"                     # Use model matching task purpose from config
KEEP_ALIVE = "30m"                     # Use config["keep_alive"]


def chat_stream(messages: list, model: str = MODEL, keep_alive: str = KEEP_ALIVE):
    """Stream chat response tokens from Ollama."""
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": keep_alive,
    }).encode()

    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            chunk = json.loads(line.decode())
            if token := chunk.get("message", {}).get("content", ""):
                yield token
            if chunk.get("done"):
                break


def generate_stream(prompt: str, model: str = MODEL, context_tokens: int = 4096):
    """Stream text generation from Ollama."""
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": KEEP_ALIVE,
        "options": {"num_ctx": context_tokens},
    }).encode()

    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            chunk = json.loads(line.decode())
            if token := chunk.get("response", ""):
                yield token
            if chunk.get("done"):
                break


# Example usage
if __name__ == "__main__":
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Write a Python function to reverse a string."},
    ]
    print("Response: ", end="", flush=True)
    for token in chat_stream(messages):
        print(token, end="", flush=True)
    print()
```

### Node.js — Streaming (Recommended)

```javascript
import { Ollama } from 'ollama';  // npm install ollama

const ollama = new Ollama({ host: 'http://localhost:11434' });  // use config.ollama_url
const MODEL = 'llama3.2';   // use model matching task purpose from config

// Streaming chat
async function chatStream(messages) {
  const stream = await ollama.chat({
    model: MODEL,
    messages,
    stream: true,
    keep_alive: '30m',  // use config.keep_alive
  });
  for await (const chunk of stream) {
    process.stdout.write(chunk.message.content);
  }
}

// Streaming generate
async function generateStream(prompt, contextTokens = 4096) {
  const stream = await ollama.generate({
    model: MODEL,
    prompt,
    stream: true,
    options: { num_ctx: contextTokens },
  });
  for await (const chunk of stream) {
    process.stdout.write(chunk.response);
  }
}

// Example
await chatStream([
  { role: 'system', content: 'You are a helpful assistant.' },
  { role: 'user', content: 'Explain async/await in JavaScript.' },
]);
```

### Setting Keep Alive via API

Control how long a model stays loaded in VRAM:

```bash
# Always keep loaded
curl http://localhost:11434/api/generate -d '{"model":"llama3.2","keep_alive":-1}'

# Unload immediately after response
curl http://localhost:11434/api/generate -d '{"model":"llama3.2","keep_alive":0}'

# Keep loaded for 1 hour
curl http://localhost:11434/api/generate -d '{"model":"llama3.2","keep_alive":"1h"}'
```

---

## Common Integration Patterns

### RAG (Retrieval-Augmented Generation)

```python
def rag_query(question: str, context_docs: list[str], model: str = MODEL) -> str:
    context = "\n\n".join(context_docs)
    messages = [
        {"role": "system", "content": "Answer using only the provided context."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    response = ""
    for token in chat_stream(messages, model=model):
        response += token
    return response
```

### Embeddings (Semantic Search)

```python
def get_embedding(text: str, model: str = "nomic-embed-text") -> list[float]:
    payload = json.dumps({"model": model, "prompt": text}).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())["embedding"]
```

---

## Workflow

### First-Time Setup Checklist

1. Ask user for Ollama URL, GPU hardware, OS, context preference, keep_alive
2. Hit `/api/tags` to discover installed models
3. Ask purpose for each installed model
4. Save to `config.json`
5. Run connection validation script
6. Run VRAM estimator for preferred model + context combo

### Standard Session Start

1. Load `config.json`
2. Display config summary line
3. Check for new models (diff `/api/tags` vs saved list)
4. Suggest VRAM estimate if changing model/context

### Project Integration

Use local models for:
- Code modifications and documentation
- Regular coding assistance and review
- Tool-use / agentic tasks (with capable models)
- Small to medium tasks

Use cloud models for:
- Major architectural decisions
- Complex multi-file refactors
- Tasks requiring advanced reasoning beyond local model capability

Ask: *"How much of your project would you like to process locally vs cloud? I can use local for coding tasks and cloud for complex architectural decisions."*

---

## Best Practices

1. **Always load config first** — preferences persist across sessions
2. **Discover models from live server** — query `/api/tags`, don't guess
3. **Default to streaming** — always use streaming for text/chat generation
4. **Estimate VRAM** before recommending model + context combos
5. **Respect keep_alive** — use user's preferred value to manage VRAM
6. **Ask before downloading** — confirm model pulls with user
7. **Validate connection** before implementing integrations
8. **Manage context wisely** — trim chat history to avoid token limits
9. **Cache embeddings** for documents that don't change
10. **Skip cloud_proxy models** in VRAM estimates — they use no local memory

---

## Troubleshooting

Use `config.gpu_backend` and `config.server_os` to give the correct commands for the user's setup.

### Connection Issues

```bash
# 1. Verify installation
ollama --version

# 2. Check if running (use config.ollama_url)
curl http://<ollama_url>/api/version

# 3. Start the service
ollama serve                  # Linux/macOS
# Windows: check system tray, or run ollama.exe serve in terminal

# 4. Remote connections — ensure port 11434 is open in firewall
# Windows: netsh advfirewall firewall add rule name="Ollama" dir=in action=allow protocol=TCP localport=11434
# Linux:   ufw allow 11434/tcp

# 5. WSL2 specifics
# Ollama in WSL2 binds to 127.0.0.1 by default — not reachable from Windows host
# Fix: OLLAMA_HOST=0.0.0.0 ollama serve
# Then access via: http://localhost:11434 from Windows, or WSL IP from other machines
```

### Verify GPU is Being Used

**NVIDIA (CUDA):**
```bash
nvidia-smi   # Should show ollama process using VRAM while a model is loaded
# If not using GPU: ensure CUDA toolkit is installed, check Ollama logs
# Windows logs: %LOCALAPPDATA%\Ollama\ollama.log
# Linux logs:   journalctl -u ollama
```

**AMD (ROCm):**
```bash
rocm-smi     # Should show GPU memory usage
# ROCm must be >= 5.7. Check: rocminfo | grep -i version
# If not detected: set HSA_OVERRIDE_GFX_VERSION for unsupported GPUs
```

**Apple Silicon (Metal):**
```bash
# Metal is automatic — no driver check needed
# Watch Activity Monitor → GPU History tab
# Unified memory: gpu_vram_gb = total system RAM available to model
```

### Model Not Found
```bash
ollama list                    # See what's installed (names are case-sensitive)
ollama pull <model-name>       # Pull missing model
# Update config.json models array after pulling new models
```

### Out of Memory
1. Run the VRAM estimator to find a fitting model+context combo
2. Reduce `num_ctx` (context window) — biggest VRAM lever
3. Use a smaller quantization (`q4` → `q3` or `q2`)
4. Set `keep_alive: 0` to free VRAM between requests
5. Close other GPU-using applications

**NVIDIA-specific:**
```bash
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
```

### Slow Performance
1. Confirm GPU is being used (see above) — CPU fallback is 10–50× slower
2. Set `keep_alive: -1` so the model stays warm between requests
3. Reduce `num_predict` (max tokens to generate per request)
4. Use a smaller/faster model (check config `"purpose": "fast"` entry)
5. Reduce context window — large contexts slow prefill significantly

### Model Loads but Responses Are Poor
1. Try a larger quantization (`q4` → `q8` or `fp16`)
2. Switch to a model with the matching `purpose` in config
3. Increase context window if history is being truncated
4. Add a system prompt to constrain behavior

### Windows-Specific Issues
```powershell
# Check Ollama service status
Get-Process ollama

# View logs
Get-Content "$env:LOCALAPPDATA\Ollama\ollama.log" -Tail 50

# If GPU not detected on Windows, ensure:
# - NVIDIA driver >= 527.41 for CUDA 12
# - Ollama version is current (ollama --version)
# - Windows GPU scheduling is enabled (Device Manager → Display adapters → Properties)
```

---

## Sources

- [Ollama GitHub](https://github.com/ollama/ollama)
- [Ollama API Documentation](https://github.com/ollama/ollama/blob/main/docs/api.md)
- [Model Library](https://ollama.com/library)
- [Ollama FAQ](https://github.com/ollama/ollama/blob/main/docs/faq.md)
