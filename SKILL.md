---
name: ollama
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
C:\Users\Precision\.claude\skills\ollama\config.json
```

### On Skill Load — Check for Config

```python
import json, os

CONFIG_PATH = r"C:\Users\Precision\.claude\skills\ollama\config.json"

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
- `fast` — speed-priority tasks, short responses
- `default` — general fallback

Save each model with its name and stated purpose.

**Step 4 — Save config** with all collected information.

### Example Config

```json
{
  "ollama_url": "http://192.168.0.150:11434",
  "gpu_vram_gb": 32,
  "gpu_description": "2× RTX 3090 24 GB",
  "gpu_vendor": "nvidia",
  "gpu_backend": "cuda",
  "server_os": "windows",
  "preferred_context_tokens": 65536,
  "keep_alive": "30m",
  "models": [
    { "name": "qwen2.5-coder:14b", "purpose": "coding" },
    { "name": "llama3.1:8b",       "purpose": "chat" },
    { "name": "mistral:7b",        "purpose": "fast" },
    { "name": "nomic-embed-text",  "purpose": "embeddings" }
  ]
}
```

### How to Use the Config in Practice

- **Selecting a model for a task**: Match `purpose` to the task type. If the user asks for code help, prefer the model with `"purpose": "coding"`. For quick answers, prefer `"fast"`.
- **VRAM estimates**: Use `gpu_vram_gb` as the cap in `print_vram_report()`.
- **Install/troubleshoot commands**: Use `server_os` and `gpu_backend` to give the correct instructions (e.g., ROCm vs CUDA driver commands, WSL2 vs native Windows paths).
- **Backend-specific notes**:
  - `cuda` → check `nvidia-smi`, verify CUDA toolkit version matches Ollama requirements
  - `rocm` → check `rocm-smi`, ensure ROCm version ≥ 5.7
  - `metal` → Apple Silicon only, no special driver needed; unified memory counts as both RAM and VRAM
  - `cpu` → expect slow generation; recommend small/quantized models (q4, q2)

### Updating Config

If config exists, display a summary at session start:
```
Ollama @ http://192.168.0.150:11434 | NVIDIA CUDA | Windows | 32 GB VRAM | 65536 ctx | 4 models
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
        dict with weights_gb, kv_cache_gb, overhead_gb, total_gb, fits_in_vram
    """
    # Bytes per parameter by quantization level
    bpp = {
        "fp32": 4.0, "fp16": 2.0, "bf16": 2.0,
        "q8":   1.0, "q6":   0.75,
        "q5":   0.625,"q4":  0.5,
        "q3":   0.375,"q2":  0.25,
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
|-------------|--------|---------|---------|---------|---------|
| phi3        | 3.8B   | ~2 GB   | +0.002  | +0.008  | +0.016  |
| llama3.2:3b | 3B     | ~1.5 GB | +0.002  | +0.006  | +0.012  |
| mistral:7b  | 7B     | ~3.5 GB | +0.004  | +0.014  | +0.028  |
| llama3.1:8b | 8B     | ~4 GB   | +0.004  | +0.016  | +0.032  |
| qwen2.5:14b | 14B    | ~7 GB   | +0.007  | +0.028  | +0.056  |
| llama3.1:70b| 70B    | ~35 GB  | +0.035  | +0.14   | +0.28   |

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
        print("  3. Correct URL?          →  curl {base_url}/api/version")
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

### Step 5: CORS — Enabling Browser Access

By default Ollama only allows requests from `localhost`. For browser apps hosted on a different origin (or loaded from `file://`), set `OLLAMA_ORIGINS`:

```bash
# Allow all origins (development)
OLLAMA_ORIGINS="*" ollama serve

# Allow specific origins (production)
OLLAMA_ORIGINS="http://192.168.0.10:5173,http://localhost:3000" ollama serve

# Windows — set permanently via System Environment Variables, or in PowerShell:
$env:OLLAMA_ORIGINS="*"; ollama serve
```

**Symptoms of a CORS block:**
- `fetch` throws `TypeError: Failed to fetch` with no HTTP status
- Browser console shows: `Access-Control-Allow-Origin` error
- `curl` to the same endpoint works fine (CORS is browser-only)

**Verify CORS is working:**
```bash
curl -H "Origin: http://localhost:5173" \
     -H "Access-Control-Request-Method: POST" \
     -X OPTIONS \
     http://<ollama_url>/api/chat -v
# Look for: Access-Control-Allow-Origin in the response headers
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

| VRAM    | Recommended Models                              |
|---------|-------------------------------------------------|
| ≤ 4 GB  | phi3, llama3.2:1b, tinyllama, gemma:2b          |
| 8 GB    | llama3.2:3b, mistral:7b, phi3:medium            |
| 16 GB   | llama3.1:8b, qwen2.5-coder:14b, gemma2:9b       |
| 24 GB   | qwen2.5-coder:14b, llama3.1:8b (large ctx)     |
| 48 GB+  | llama3.1:70b, qwen2.5:32b, mixtral             |
| CPU     | phi3, llama3.2:1b (slow but works)              |

### Model Size Categories

- **Small (1–3B)**: Fast, lower quality, minimal VRAM
- **Medium (7–13B)**: Balanced quality/speed
- **Large (14–32B)**: High quality, needs 16–24 GB VRAM
- **Extra Large (70B+)**: Best quality, needs 48+ GB or multi-GPU

### Reasoning Models — `<think>` Tag Handling

Models with built-in chain-of-thought (qwen3, qwq, DeepSeek-R1) wrap their internal reasoning in `<think>…</think>` tags before emitting the final response. You must strip or handle these — browsers silently hide the content as an unknown HTML element.

**Two-pass regex approach for streaming UIs:**

```javascript
function stripThinkTags(text) {
  // 1. Complete block — arrived with closing tag
  text = text.replace(
    /<think>([\s\S]*?)<\/think>/gi,
    (_, inner) => `[thought: ${inner.trim().slice(0, 120)}…]`
    // Or: return '' to hide entirely
  );

  // 2. Partial block — closing tag not yet streamed
  //    Must run AFTER the complete-block pass
  text = text.replace(/<think>[\s\S]*$/gi, '[thinking…]');

  return text;
}
```

**Models known to emit `<think>` tags:**
- `qwen3:*` (all sizes)
- `qwq:latest`
- `deepseek-r1:*`

**To disable thinking in qwen3** (faster, no think block):
```json
{ "options": { "think": false } }
```

### Filtering Models for Chat UIs

When populating a model selector from `/api/tags`, exclude non-chat models:

```javascript
const EXCLUDE_PURPOSES = ['embeddings', 'cloud_proxy'];
const EXCLUDE_PATTERNS = [/embed/i, /cloud/i];

function isChatModel(modelName) {
  return !EXCLUDE_PATTERNS.some(re => re.test(modelName));
}

// From config: filter by saved purpose
const chatModels = config.models.filter(m =>
  !EXCLUDE_PURPOSES.includes(m.purpose)
);
```

**Model naming conventions to watch for:**
- `nomic-embed-text` — embeddings, not chat
- `mxbai-embed-*`   — embeddings
- `*-cloud`         — proxy models, no local VRAM
- `*:embed`         — tagged embedding variants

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
MODEL = "llama3.2"                     # Use config["favorite_models"][0]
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

### Browser / Vanilla JS — Streaming (Recommended)

```javascript
// Browser — Streaming chat via fetch (no dependencies)
// Works in any modern browser; CORS must be enabled on the Ollama server (see CORS section below)

const OLLAMA_URL = 'http://localhost:11434'; // use config.ollama_url
const MODEL      = 'qwen3:32b';             // use config.models[...].name
const KEEP_ALIVE = '30m';                   // use config.keep_alive
const CTX_TOKENS = 65536;                   // use config.preferred_context_tokens

async function* chatStreamBrowser(messages, model = MODEL, signal) {
  const res = await fetch(`${OLLAMA_URL}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model,
      messages,
      stream:     true,
      keep_alive: KEEP_ALIVE,
      options:    { num_ctx: CTX_TOKENS },
    }),
    signal: signal ?? AbortSignal.timeout(120_000), // 2min default timeout
  });

  if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText}`);

  const reader  = res.body.getReader();
  const decoder = new TextDecoder();

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    for (const line of decoder.decode(value, { stream: true }).split('\n')) {
      if (!line.trim()) continue;
      try {
        const chunk = JSON.parse(line);
        const token = chunk?.message?.content ?? '';
        if (token) yield token;
        if (chunk?.done) return;
      } catch { /* partial JSON line — skip */ }
    }
  }
}

// Usage — update DOM token by token
let response = '';
for await (const token of chatStreamBrowser(messages)) {
  response += token;
  el.textContent = response;
}

// Usage — with abort support (stop button)
const controller = new AbortController();
stopBtn.onclick = () => controller.abort();
for await (const token of chatStreamBrowser(messages, MODEL, controller.signal)) {
  response += token;
}
```

### Node.js — Streaming (Recommended)

```javascript
import { Ollama } from 'ollama';  // npm install ollama

const ollama = new Ollama({ host: 'http://localhost:11434' });  // use config.ollama_url
const MODEL = 'llama3.2';   // use config.favorite_models[0]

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

### Connection Check & Abort Patterns (JavaScript)

```javascript
// Connection check with timeout — works in browser and Node.js 18+
async function checkOllama(url, timeoutMs = 5000) {
  try {
    const res = await fetch(`${url}/api/version`, {
      signal: AbortSignal.timeout(timeoutMs),
    });
    return res.ok;
  } catch (err) {
    if (err.name === 'TimeoutError') console.error('Ollama timed out');
    else console.error('Ollama unreachable:', err.message);
    return false;
  }
}

// Streaming with abort support (e.g., stop button in UI)
const controller = new AbortController();
stopBtn.onclick = () => controller.abort();

const res = await fetch(`${OLLAMA_URL}/api/chat`, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ model, messages, stream: true }),
  signal: controller.signal,  // user can cancel mid-stream
});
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

1. Ask user for Ollama URL, VRAM, favorite models, context preference, keep_alive
2. Save to `config.json`
3. Run connection validation script
4. Run VRAM estimator for their preferred model + context
5. Pull any missing preferred models

### Standard Session Start

1. Load `config.json`
2. Display current config summary
3. Run `ollama list` to verify models are available
4. Suggest VRAM estimate if changing model/context

### Project Integration

Use local models for:
- Code modifications and documentation
- Regular coding assistance and review
- Small to medium tasks

Use cloud models for:
- Major architectural decisions
- Complex multi-file refactors
- Tasks requiring advanced reasoning

Ask: *"How much of your project would you like to process locally vs cloud? I can use local for coding tasks and cloud for complex architectural decisions."*

---

## Best Practices

1. **Always load config first** — preferences persist across sessions
2. **Check installed models** before suggesting downloads (`ollama list`)
3. **Default to streaming** — always use streaming for text/chat generation
4. **Estimate VRAM** before recommending model + context combos
5. **Respect keep_alive** — use user's preferred value to manage VRAM
6. **Ask before downloading** — confirm model pulls with user
7. **Validate connection** before implementing integrations
8. **Manage context wisely** — trim chat history to avoid token limits
9. **Cache embeddings** for documents that don't change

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
# ROCm must be ≥ 5.7. Check: rocminfo | grep -i version
# If not detected: set HSA_OVERRIDE_GFX_VERSION for unsupported GPUs
```

**Apple Silicon (Metal):**
```bash
# Metal is automatic — no driver check needed
# Watch Activity Monitor → GPU History tab
# Unified memory: `gpu_vram_gb` = total system RAM available to model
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
5. Close other GPU-using applications (`nvidia-smi`/`rocm-smi` to check)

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
# - NVIDIA driver ≥ 527.41 for CUDA 12
# - Ollama version is current (ollama --version)
# - Windows GPU scheduling is enabled (Device Manager → Display adapters → Properties)
```

---

## Minimal Web App Template

A single-file HTML chat UI that covers: model loading from `/api/tags`, streaming fetch, `<think>` tag stripping, abort support, and CORS notes. Use as a starting point for browser-based Ollama apps.

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Ollama Chat</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: system-ui, sans-serif; max-width: 720px; margin: 0 auto; padding: 1rem; }
    #chat { height: 60vh; overflow-y: auto; border: 1px solid #ccc; border-radius: 8px; padding: 1rem; margin-bottom: 1rem; white-space: pre-wrap; }
    .msg { margin-bottom: 0.75rem; }
    .msg.user { color: #0057b7; }
    .msg.assistant { color: #333; }
    #input-row { display: flex; gap: 0.5rem; }
    #prompt { flex: 1; padding: 0.5rem; font-size: 1rem; border: 1px solid #ccc; border-radius: 6px; resize: none; }
    button { padding: 0.5rem 1rem; border: none; border-radius: 6px; cursor: pointer; font-size: 1rem; }
    #send { background: #0057b7; color: #fff; }
    #stop { background: #c00; color: #fff; display: none; }
    #model-select { margin-bottom: 1rem; padding: 0.4rem; font-size: 1rem; }
    #status { font-size: 0.85rem; color: #888; margin-bottom: 0.5rem; }
  </style>
</head>
<body>
  <h2>Ollama Chat</h2>
  <div id="status">Connecting…</div>
  <select id="model-select"></select>
  <div id="chat"></div>
  <div id="input-row">
    <textarea id="prompt" rows="2" placeholder="Type a message…"></textarea>
    <button id="send">Send</button>
    <button id="stop">Stop</button>
  </div>

  <script>
    // ── Config ─────────────────────────────────────────────
    // CORS: Ollama must be started with OLLAMA_ORIGINS="*" for cross-origin access (see skill §CORS)
    const OLLAMA_URL = 'http://localhost:11434';   // use config.ollama_url
    const KEEP_ALIVE = '30m';                      // use config.keep_alive
    const CTX_TOKENS = 65536;                      // use config.preferred_context_tokens
    const EXCLUDE_RE = [/embed/i, /cloud/i];       // hide non-chat models

    const chat = document.getElementById('chat');
    const promptEl = document.getElementById('prompt');
    const sendBtn = document.getElementById('send');
    const stopBtn = document.getElementById('stop');
    const modelSel = document.getElementById('model-select');
    const statusEl = document.getElementById('status');
    const messages = [];
    let controller = null;

    // ── Load models ────────────────────────────────────────
    async function loadModels() {
      try {
        const res = await fetch(`${OLLAMA_URL}/api/tags`, { signal: AbortSignal.timeout(5000) });
        const data = await res.json();
        const chatModels = data.models.filter(m => !EXCLUDE_RE.some(re => re.test(m.name)));
        modelSel.innerHTML = chatModels.map(m =>
          `<option value="${m.name}">${m.name}</option>`
        ).join('');
        statusEl.textContent = `Connected — ${chatModels.length} models available`;
      } catch (e) {
        statusEl.textContent = `Connection failed: ${e.message}`;
      }
    }

    // ── Strip <think> tags from reasoning models ───────────
    function stripThink(text) {
      text = text.replace(/<think>([\s\S]*?)<\/think>/gi, '');       // complete blocks
      text = text.replace(/<think>[\s\S]*$/gi, '[thinking…]');       // partial (mid-stream)
      return text;
    }

    // ── Send message ───────────────────────────────────────
    async function sendMessage() {
      const text = promptEl.value.trim();
      if (!text) return;
      promptEl.value = '';

      messages.push({ role: 'user', content: text });
      appendMsg('user', text);

      controller = new AbortController();
      sendBtn.style.display = 'none';
      stopBtn.style.display = 'inline-block';

      let full = '';
      const el = appendMsg('assistant', '');

      try {
        const res = await fetch(`${OLLAMA_URL}/api/chat`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: modelSel.value,
            messages,
            stream: true,
            keep_alive: KEEP_ALIVE,
            options: { num_ctx: CTX_TOKENS },
          }),
          signal: controller.signal,
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);

        const reader = res.body.getReader();
        const decoder = new TextDecoder();

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          for (const line of decoder.decode(value, { stream: true }).split('\n')) {
            if (!line.trim()) continue;
            try {
              const chunk = JSON.parse(line);
              full += chunk?.message?.content ?? '';
              el.textContent = stripThink(full);
              chat.scrollTop = chat.scrollHeight;
              if (chunk?.done) break;
            } catch { /* partial JSON */ }
          }
        }
      } catch (e) {
        if (e.name === 'AbortError') full += '\n[stopped]';
        else el.textContent = `Error: ${e.message}`;
      }

      messages.push({ role: 'assistant', content: full });
      sendBtn.style.display = 'inline-block';
      stopBtn.style.display = 'none';
    }

    function appendMsg(role, text) {
      const div = document.createElement('div');
      div.className = `msg ${role}`;
      div.textContent = text;
      chat.appendChild(div);
      chat.scrollTop = chat.scrollHeight;
      return div;
    }

    // ── Events ─────────────────────────────────────────────
    sendBtn.onclick = sendMessage;
    stopBtn.onclick = () => controller?.abort();
    promptEl.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
    });

    loadModels();
  </script>
</body>
</html>
```

**Notes:**
- Set `OLLAMA_URL` to your server (e.g., `http://192.168.0.150:11434`)
- Requires `OLLAMA_ORIGINS="*"` on the server (see CORS section above)
- Enter sends, Shift+Enter adds a newline
- Stop button aborts mid-stream via `AbortController`
- Reasoning models (`qwen3`, `qwq`) have `<think>` tags stripped automatically

---

## Sources

- [Ollama GitHub](https://github.com/ollama/ollama)
- [Ollama API Documentation](https://github.com/ollama/ollama/blob/main/docs/api.md)
- [Model Library](https://ollama.com/library)
- [Ollama FAQ](https://github.com/ollama/ollama/blob/main/docs/faq.md)
