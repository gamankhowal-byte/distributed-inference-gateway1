# Distributed LLM Inference Gateway

A runnable portfolio project that demonstrates why LLM inference often becomes memory-bandwidth bound, how KV cache memory grows with batch size and sequence length, and how scheduling policy affects queue wait, TTFT, ITL, and perceived latency.

The default model is `distilgpt2` so the project returns meaningful English while still running on a normal laptop CPU. You can switch to another causal language model by setting `GATEWAY_MODEL_NAME` or by changing `ModelRunner(model_name=...)` in `app/main.py`.

## Features

- FastAPI `/generate` endpoint with prompt, max token, priority, and scheduling policy inputs.
- FastAPI `/health/model` endpoint that runs a small "What is AI?" generation sanity check.
- KV cache estimator using `batch_size * num_layers * 2 * num_heads * seq_len * head_dim * bytes_per_element`.
- Safe inspection for legacy `past_key_values` tuples and newer Transformers `DynamicCache`.
- FIFO and priority scheduler with max batch size and max wait time controls.
- Metrics for TTFT, ITL, tokens/sec, queue wait, KV cache MB, and memory pressure.
- Streamlit dashboard for generation, scheduler comparison, KV cache charts, and SQLite request logs.
- Unit tests for scheduler behavior, KV cache math, and the API surface.
- Docker and Docker Compose support.

## Project Structure

```text
distributed-inference-gateway/
  app/
    main.py
    scheduler.py
    kv_cache.py
    metrics.py
    database.py
    model_runner.py
  dashboard/
    streamlit_app.py
  tests/
    test_scheduler.py
    test_kv_cache.py
    test_api.py
  docs/
    architecture.md
    interview_explanation.md
  requirements.txt
  Dockerfile
  docker-compose.yml
  README.md
  .gitignore
```

## Setup

```bash
cd distributed-inference-gateway
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

## Run

Start the API:

```bash
uvicorn app.main:app --reload
```

Start the dashboard in another terminal:

```bash
streamlit run dashboard/streamlit_app.py
```

Run tests:

```bash
pytest
```

Run with Docker Compose:

```bash
docker compose up --build
```

API: `http://localhost:8000`

Dashboard: `http://localhost:8501`

## Example API Call

```bash
curl -X POST http://localhost:8000/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"Explain KV cache simply.\",\"max_tokens\":16,\"priority\":1,\"policy\":\"priority\"}"
```

## Screenshots

Add screenshots here after running locally:

- `docs/screenshots/dashboard-generate.png`
- `docs/screenshots/kv-cache-growth.png`
- `docs/screenshots/scheduler-comparison.png`

## What This Demonstrates

LLM inference has two phases:

- Prefill: process the prompt and create initial KV cache. TTFT is strongly affected by prompt length and queue wait.
- Decode: generate one token at a time while reading all previous KV cache. ITL is affected by memory bandwidth, sequence length, batch size, and scheduling.

The dashboard intentionally separates these ideas so reviewers can see the systems thinking rather than just a model demo.

## Notes

This project does not claim production benchmark numbers. Metrics are measured locally for the selected small model and hardware. The KV cache estimator is intentionally transparent so the relationship between batch, context length, and memory is easy to inspect.
