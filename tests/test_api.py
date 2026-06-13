from fastapi.testclient import TestClient

from app.main import app


def test_generate_endpoint(monkeypatch, tmp_path) -> None:
    from app import main

    monkeypatch.setattr(main, "DEFAULT_DB_PATH", tmp_path / "logs.db", raising=False)
    monkeypatch.setattr(main, "log_request", lambda record: None)

    class DummyRunner:
        def generate(self, prompt: str, max_tokens: int, queue_wait_ms: float, batch_size: int):
            return {
                "generated_text": prompt + " done",
                "generated_tokens": max_tokens,
                "kv_cache": {"total_bytes": 1024},
                "past_key_values": {"format": "test", "layers": 1, "seq_len": 2},
                "metrics": {
                    "ttft_ms": 10.0,
                    "itl_ms": 2.0,
                    "total_latency_ms": 20.0,
                    "tokens_per_sec": 50.0,
                    "queue_wait_ms": queue_wait_ms,
                    "kv_cache_mb": 0.001,
                    "memory_pressure": "low",
                },
            }

    monkeypatch.setattr(main, "runner", DummyRunner())
    client = TestClient(app)
    response = client.post(
        "/generate",
        json={"prompt": "hello", "max_tokens": 3, "priority": 1, "policy": "priority"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["generated_text"] == "hello done"
    assert body["policy"] == "priority"
    assert body["estimated_kv_cache_mb"] == 0.001
