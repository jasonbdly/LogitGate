[🏠 README](../../README.md) · [📚 Docs Hub](../README.md) · [🔬 Deep Architecture](../architecture.md) · [🧭 Visual Guide](../eli5/how_logitgate_works.md) · [🚀 Power-User](../advanced/distillation_and_lora.md) · [📊 Benchmarks](../benchmarks.md)

---

# Backends & Sidecars (⚡ Quick Notes)

Provider configuration matrix, HTTP retry tuning, and sidecar routing for models that do not expose token log-probabilities.

---

## 1. Provider Configuration Matrix

**Problem & deployment**: Decouples your evaluation rubrics from inference infrastructure so the exact same gate code runs against local laptops (`OllamaBackend`, `LlamaCppBackend`), GPU serving clusters (`OpenAICompatBackend` with vLLM/SGLang), cloud logprob APIs (`GeminiBackend`, OpenAI), and offline CI (`StubBackend`).

| Provider | URI Scheme | Class Name | Logprobs Supported | Best For |
| :--- | :--- | :--- | :---: | :--- |
| **Ollama** | `ollama://localhost:11434/model` | `OllamaBackend` | Yes (`top_logprobs`) | Local quantized (GGUF) models on developer laptops & workstations |
| **vLLM / SGLang** | `vllm://localhost:8000/v1/model` | `OpenAICompatBackend` | Yes (`top_logprobs`) | High-throughput server clusters & prefix caching |
| **OpenAI API** | `openai://gpt-4o-mini` | `OpenAICompatBackend` | Yes (`logprobs=True`) | Hosted commercial API evaluation |
| **Google Gemini** | `gemini://gemini-2.5-flash` | `GeminiBackend` | Yes (`response_logprobs`) | Fast cloud evaluation with large context windows |
| **llama.cpp** | `llamacpp://localhost:8080` | `LlamaCppBackend` | Yes (`probs`) | C++ in-process binding or standalone HTTP daemon |
| **Recurrent PyTorch** | `recurrent://model?num_loops=2` | `RecurrentPyTorchBackend` | Yes (Full logits) | Fixed-$K$ recurrent depth looping (see [Recurrent & Hardware](../advanced/recurrent_and_hardware.md)) |
| **Offline Stub** | `stub://default` | `StubBackend` | Yes (Synthetic) | Unit tests, CI plumbing checks, zero GPU required |

### Copy-Paste Configuration Recipes

```python
import os
from logitgate import LogitGate
from logitgate.backends import (
    GeminiBackend,
    OllamaBackend,
    OpenAICompatBackend,
    StubBackend,
)

# 1. Ollama (local server)
b_ollama = OllamaBackend(model="qwen2.5:7b", base_url="http://localhost:11434")

# 2. vLLM / SGLang (OpenAI compatible endpoint)
b_vllm = OpenAICompatBackend(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://localhost:8000/v1",
)

# 3. Google Gemini
b_gemini = GeminiBackend(
    model="gemini-2.5-flash",
    api_key=os.environ.get("GEMINI_API_KEY"),
)

# 4. OpenAI
b_openai = OpenAICompatBackend(
    model="gpt-4o-mini",
    api_key=os.environ.get("OPENAI_API_KEY"),
    base_url="https://api.openai.com/v1",
)

# 5. Offline Stub for CI
b_stub = StubBackend(default_prob=0.95)

# Pass backend directly to gate or set via environment variable
gate = LogitGate("Does the code follow PEP 8?", backend=b_ollama)
```

<details>
<summary>💡 <b>Why this works</b></summary>

Different model servers format their next-word probability scores differently under the hood. LogitGate translates Ollama, OpenAI/vLLM, llama.cpp, and Gemini responses into one common score automatically, so you can switch between a small model on your laptop and a cloud server by changing a single connection string.
</details>

[🔬 Systems Architecture & Client Pooling](../architecture.md)

---

## 2. HTTP Lifecycle, Transient Retries & Rate Limits

**Problem & deployment**: Keeps high-throughput batch evaluation and live guardrail services resilient against transient `429`/`503` rate limits and brief network blips without retrying permanent `4xx` configuration or auth errors.

`OllamaBackend`, `OpenAICompatBackend`, `GeminiBackend`, and `LlamaCppBackend` all implement transient HTTP retries and connection pooling via `_HTTPClientMixin` (`_post_with_retry()` / `_apost_with_retry()`). Default retry settings are `timeout=30.0`, `max_retries=2`, `retry_backoff_base=0.25`, `retry_max_wait=5.0` on `OllamaBackend`, `OpenAICompatBackend`, and `GeminiBackend`, and `timeout=30.0`, `max_retries=2`, `retry_backoff_base=0.5`, `retry_max_wait=10.0` on `LlamaCppBackend`.

### Transient Retries & Exponential Backoff

All four HTTP backends (`OllamaBackend`, `OpenAICompatBackend`, `GeminiBackend`, and `LlamaCppBackend`) retry only transient failures (`{408, 429, 502, 503, 504}` and `httpx.TransportError`). Permanent client errors (`4xx` such as 400 Bad Request, 401 Unauthorized, 404 Not Found) fail immediately without wasted retry cycles.

```python
from logitgate.backends import OllamaBackend

backend = OllamaBackend(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
    timeout=45.0,             # Default: 30.0s
    max_retries=3,            # Up to 3 retry attempts on transient errors (default: 2)
    retry_backoff_base=0.5,   # Exponential backoff base in seconds (default: 0.25)
    retry_max_wait=10.0,      # Ceiling cap on individual backoff sleep (default: 5.0)
)
```

### Server Rate Limits (`Retry-After`)

When an endpoint returns HTTP `429 Too Many Requests` or `503 Service Unavailable` with a `Retry-After` header, `_HTTPClientMixin` parses numeric seconds via `float()` (clamped by `retry_max_wait`) and falls back to exponential backoff on non-numeric values.

### Async Event Loop Reuse Guarantee

When sharing a backend across sequential `asyncio.run(...)` calls, internal async HTTP sessions cleanly detect when the prior event loop has closed, instantiating fresh event-loop-bound clients automatically to avoid `RuntimeError: Event loop is closed`.

---

## 3. Solving No-Logprob Models (`sidecar_backend`, `GeminiBackend` & Escalation)

**Problem & deployment**: Lets teams running frontier models without public logprobs (Anthropic Claude, OpenAI `o1`/`o3-mini`, Groq, Amazon Bedrock) keep sub-100ms Layer 1 gating in CI suites and live apps by delegating first-token scoring to a fast logprob-capable sidecar (`OllamaBackend`, vLLM, or `GeminiBackend`).

Several popular commercial APIs do not expose token log-probabilities:
- **Anthropic Claude** (Claude 3.5 Sonnet, Claude 3.7 Sonnet)
- **OpenAI Reasoning Models** (`o1`, `o3-mini`)
- **Groq Hosted Endpoints**
- **Amazon Bedrock Converse API**

LogitGate resolves this with two explicit routing strategies:

- **Choose Strategy A (`sidecar`)** when you want sub-100 ms Layer 1 gating on every request using a fast logprob-capable local GPU or cloud sidecar (`OllamaBackend`, vLLM, or `GeminiBackend`).
- **Choose Strategy B (`escalate`)** when no logprob-capable sidecar is available or when you want the primary model itself to produce a full Layer 2 `JudgeGate` critique on every item.

> [!TIP]
> When constructing `OpenAICompatBackend` directly for a known non-logprob model (such as `o1`, `o3-mini`, or Groq endpoints), pass `supports_logprobs=False` so LogitGate routes directly to your sidecar or escalation path without waiting for an initial failed logprob probe.

### Strategy A: Sidecar Evaluation (`on_unsupported_logprobs="sidecar"`)

Keep the primary frontier model for candidate generation or Layer 2 escalation, and delegate Layer 1 first-token logit evaluation via `sidecar_backend` (with optional `sidecar_model` override) to either a local GPU model (e.g., `ollama://localhost:11434/qwen2.5:3b`) or a cloud logprob backend such as `GeminiBackend` (`gemini://gemini-2.5-flash`).

```python
from logitgate import LogitGate
from logitgate.backends import GeminiBackend

# Option 1: Local GPU sidecar (zero cloud logprob cost, ~20ms per check)
gate_local_sidecar = LogitGate(
    rubric="Is the answer concise and strictly factual?",
    backend="openai://o3-mini",  # Primary model lacks logprobs
    on_unsupported_logprobs="sidecar",
    sidecar_backend="ollama://localhost:11434/qwen2.5:3b",
)

# Option 2: Cloud GeminiBackend sidecar when no local GPU is available
gate_cloud_sidecar = LogitGate(
    rubric="Is the answer concise and strictly factual?",
    backend="openai://o3-mini",
    on_unsupported_logprobs="sidecar",
    sidecar_backend=GeminiBackend(model="gemini-2.5-flash"),
)

candidate = "The transaction completed on Tuesday."
verdict = gate_local_sidecar.evaluate(candidate)
print(f"Passed: {verdict.passed} via sidecar: {verdict.triggered_layer}")
```

### Strategy B: Escalation Routing (`on_unsupported_logprobs="escalate"`)

When no logprob sidecar is available, chaining `LogitGate(..., on_unsupported_logprobs="escalate") >> JudgeGate(...)` skips the Layer 1 logit probe (`DecisionStatus.AMBIGUOUS`) and escalates directly to Layer 2 (`JudgeGate`), prompting the primary model to generate a structured text critique and verdict.

```python
from logitgate import JudgeGate, LogitGate

cascade = (
    LogitGate(
        rubric="Does the output strictly adhere to the requested schema?",
        backend="openai://o3-mini",
        on_unsupported_logprobs="escalate",
    )
    >> JudgeGate(backend="openai://o3-mini")
)

candidate = "{'data': [1, 2, 3]}"
verdict = cascade.evaluate(candidate)
print(f"Passed: {verdict.passed} via {verdict.triggered_layer} escalated critique")
```

<details>
<summary>💡 <b>Why this works</b></summary>

Large closed models like Claude or OpenAI `o3` are great at writing answers, but their APIs hide internal word probabilities. Sidecar mode lets a fast helper model (such as a compact 3B local model or Gemini Flash) handle the quick pass/fail gauge read, keeping checks under 100 ms even when your main model is closed.
</details>

[🔬 Production Use Cases & Sidecar Deployments](../use_cases.md)

---

[🏠 README](../../README.md) · [📚 Docs Hub](../README.md) · [🔬 Deep Architecture](../architecture.md) · [🧭 Visual Guide](../eli5/how_logitgate_works.md) · [🚀 Power-User](../advanced/distillation_and_lora.md) · [📊 Benchmarks](../benchmarks.md)
