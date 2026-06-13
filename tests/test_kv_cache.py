import pytest

from app.kv_cache import estimate_kv_cache, estimate_kv_cache_bytes


def test_estimate_kv_cache_bytes() -> None:
    assert estimate_kv_cache_bytes(2, 4, 8, 16, 64, 2) == 2 * 4 * 2 * 8 * 16 * 64 * 2


def test_estimate_kv_cache_mb() -> None:
    estimate = estimate_kv_cache(
        batch_size=1,
        num_layers=2,
        num_heads=2,
        seq_len=128,
        head_dim=64,
        dtype="float32",
    )
    assert estimate.total_bytes == 1 * 2 * 2 * 2 * 128 * 64 * 4
    assert estimate.mb == pytest.approx(0.25)


def test_rejects_negative_dimensions() -> None:
    with pytest.raises(ValueError):
        estimate_kv_cache_bytes(1, -1, 2, 3, 4, 2)
