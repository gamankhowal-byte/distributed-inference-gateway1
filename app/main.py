from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.database import init_db, log_request, recent_logs
from app.model_runner import ModelRunner
from app.scheduler import ScheduledRequest, SchedulingPolicy, SmartScheduler


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Distributed LLM Inference Gateway",
    version="0.1.0",
    lifespan=lifespan,
)
runner = ModelRunner()


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    max_tokens: int = Field(16, ge=1, le=256)
    priority: int = Field(5, ge=0, le=10)
    policy: Literal["fifo", "priority"] = "fifo"
    max_batch_size: int = Field(4, ge=1, le=16)
    max_wait_ms: int = Field(50, ge=0, le=1000)


class GenerateResponse(BaseModel):
    generated_text: str
    generated_tokens: int
    ttft_ms: float
    itl_ms: float
    total_latency_ms: float
    tokens_per_sec: float
    queue_wait_ms: float
    estimated_kv_cache_mb: float
    memory_pressure: str
    batch_size: int
    policy: str
    kv_cache: dict[str, Any]
    past_key_values: dict[str, Any]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/model")
def model_health() -> dict[str, str]:
    try:
        return runner.health_check()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model health check failed: {exc}") from exc


@app.get("/logs")
def logs(limit: int = 50) -> list[dict]:
    return recent_logs(limit=limit)


@app.post("/generate", response_model=GenerateResponse)
def generate(payload: GenerateRequest) -> GenerateResponse:
    request = ScheduledRequest(
        prompt=payload.prompt,
        max_tokens=payload.max_tokens,
        priority=payload.priority,
    )
    scheduler = SmartScheduler(
        policy=SchedulingPolicy(payload.policy),
        max_batch_size=payload.max_batch_size,
        max_wait_ms=payload.max_wait_ms,
    )
    batch = scheduler.plan_batch_now([request])
    queue_wait_ms = (time.perf_counter() - request.created_at) * 1000

    try:
        result = runner.generate(
            prompt=payload.prompt,
            max_tokens=payload.max_tokens,
            queue_wait_ms=queue_wait_ms,
            batch_size=len(batch),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

    metrics = result["metrics"]
    record = {
        "prompt": payload.prompt,
        "generated_text": result["generated_text"],
        "priority": payload.priority,
        "policy": payload.policy,
        "batch_size": len(batch),
        "max_tokens": payload.max_tokens,
        **metrics,
    }
    log_request(record)

    return GenerateResponse(
        generated_text=result["generated_text"],
        generated_tokens=result["generated_tokens"],
        ttft_ms=metrics["ttft_ms"],
        itl_ms=metrics["itl_ms"],
        total_latency_ms=metrics["total_latency_ms"],
        tokens_per_sec=metrics["tokens_per_sec"],
        queue_wait_ms=metrics["queue_wait_ms"],
        estimated_kv_cache_mb=metrics["kv_cache_mb"],
        memory_pressure=metrics["memory_pressure"],
        batch_size=len(batch),
        policy=payload.policy,
        kv_cache=result["kv_cache"],
        past_key_values=result["past_key_values"],
    )
