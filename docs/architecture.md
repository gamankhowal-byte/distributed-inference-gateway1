# Architecture

## Overview

The gateway is a compact simulation of an LLM serving stack. It has four main responsibilities:

1. Accept generation requests through FastAPI.
2. Plan request order using FIFO or priority scheduling.
3. Run a small Hugging Face causal language model and inspect its KV cache.
4. Store latency and memory metrics in SQLite for dashboard analysis.

```text
Client / Streamlit
      |
      v
FastAPI /generate
      |
      v
SmartScheduler ----> SQLite logs
      |
      v
ModelRunner ----> Transformers model ----> KV cache inspector
      |
      v
Response metrics
```

## Components

### FastAPI Gateway

`app/main.py` exposes:

- `GET /health`
- `GET /logs`
- `POST /generate`

The generate endpoint validates prompt, max token count, priority, scheduling policy, max batch size, and max wait time. It returns generated text plus timing and memory metrics.

### Scheduler

`app/scheduler.py` contains `SmartScheduler`.

FIFO mode chooses oldest requests first. Priority mode chooses lower numeric priority first, then older requests for tie breaking. The scheduler supports max batch size and max waiting time, which are the two levers commonly used to trade throughput against tail latency.

### Model Runner

`app/model_runner.py` lazily loads `distilgpt2`. Lazy loading keeps unit tests fast and avoids downloading model weights unless the API actually generates text.

The runner manually performs a first forward pass to measure TTFT, then decodes token-by-token so ITL can be estimated from the remaining decode time.

### KV Cache Inspector

`app/kv_cache.py` estimates KV cache memory with:

```text
batch_size * num_layers * 2 * num_heads * seq_len * head_dim * bytes_per_element
```

It also summarizes `past_key_values` for both legacy tuple format and newer Transformers `DynamicCache`.

### Metrics

`app/metrics.py` calculates:

- TTFT
- ITL
- tokens/sec
- queue wait time
- KV cache MB
- memory pressure label

### Persistence

`app/database.py` uses SQLite. This keeps the project easy to run locally while still demonstrating observability and request history.

### Dashboard

`dashboard/streamlit_app.py` provides:

- Request generation UI
- FIFO vs priority scheduling comparison
- KV cache growth charts
- Recent logs from SQLite

## Why Inference Becomes Memory-Bandwidth Bound

During decode, every new token needs attention over the accumulated keys and values from prior tokens. As sequence length grows, each decode step reads more KV cache. Larger batches multiply this memory traffic. Eventually the limiting factor is not only compute; it is how quickly the system can move KV cache data through memory.

## Production Extensions

This project is intentionally laptop-friendly, but maps to production ideas:

- Replace local model runner with vLLM, TensorRT-LLM, or TGI.
- Add continuous batching instead of one-request batches.
- Use Redis or Kafka for distributed queues.
- Add Prometheus metrics and tracing.
- Add admission control based on estimated KV memory pressure.
- Route requests across multiple model workers.
