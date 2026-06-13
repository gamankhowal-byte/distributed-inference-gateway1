# Interview Explanation

## One-Minute Pitch

I built a distributed LLM inference gateway simulator that shows the serving bottlenecks behind modern LLM applications. It has a FastAPI inference API, a Streamlit dashboard, a smart scheduler, a KV cache inspector, SQLite observability, tests, and Docker support.

The main idea is that LLM serving is not just "call a model." The system has to manage queueing, batching, prompt prefill, decode latency, and KV cache growth. The dashboard makes those tradeoffs visible.

## What To Emphasize

- I separated prefill and decode by measuring TTFT and ITL.
- I estimated KV cache memory from transformer dimensions instead of treating memory as a black box.
- I implemented FIFO and priority scheduling to show how policy changes queue wait and perceived latency.
- I kept the default model tiny so the project runs on a normal laptop.
- I added tests around the scheduler and KV cache formula because those are core systems contracts.

## Technical Deep Dive

During prefill, the model processes the entire prompt and creates the initial KV cache. This phase strongly affects time to first token.

During decode, each generated token reuses the existing KV cache and appends one new key/value entry per layer. Decode is sequential, and each step reads more cache as context length grows. That is why inference can become memory-bandwidth bound, especially for long contexts and larger batches.

The KV cache estimate is:

```text
B * L * 2 * H * S * D * bytes
```

Where:

- `B` is batch size
- `L` is number of layers
- `2` accounts for keys and values
- `H` is number of attention heads
- `S` is sequence length
- `D` is head dimension
- `bytes` is dtype size

## Scheduling Explanation

FIFO is fair and predictable, but urgent requests can wait behind large low-priority work. Priority scheduling improves latency for important requests but can starve low-priority traffic if not controlled.

Max batch size and max waiting time represent a common serving tradeoff:

- Larger batches improve throughput.
- Waiting for batches can increase TTFT.
- Smaller or priority batches can improve interactive latency.

## MAANG-Style Framing

This project demonstrates systems thinking across model execution, memory estimation, API design, observability, and scheduling. It is not claiming production-scale throughput. It is a clear, testable miniature of the same tradeoffs used in real LLM serving systems.

## Good Interview Sound Bite

"I wanted to show that LLM inference performance is a serving systems problem, not just a modeling problem. The gateway measures TTFT and ITL, estimates KV cache growth from model dimensions, and compares scheduling policies so you can see the latency-throughput tradeoff directly."

## Possible Follow-Up Extensions

- Continuous batching with a background worker.
- Streaming responses over Server-Sent Events.
- Token budget admission control.
- Multi-worker routing based on estimated memory pressure.
- Prometheus metrics.
- Synthetic load generator for repeatable experiments.
