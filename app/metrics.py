from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationMetrics:
    ttft_ms: float
    itl_ms: float
    total_latency_ms: float
    tokens_per_sec: float
    queue_wait_ms: float
    kv_cache_mb: float
    memory_pressure: str


def calculate_itl(total_latency_ms: float, ttft_ms: float, generated_tokens: int) -> float:
    if generated_tokens <= 1:
        return 0.0
    return max(total_latency_ms - ttft_ms, 0.0) / (generated_tokens - 1)


def calculate_tokens_per_sec(generated_tokens: int, total_latency_ms: float) -> float:
    if total_latency_ms <= 0:
        return 0.0
    return generated_tokens / (total_latency_ms / 1000.0)


def memory_pressure_label(kv_cache_mb: float, laptop_budget_mb: float = 2048.0) -> str:
    ratio = kv_cache_mb / laptop_budget_mb if laptop_budget_mb else 0.0
    if ratio >= 0.75:
        return "high"
    if ratio >= 0.35:
        return "medium"
    return "low"
