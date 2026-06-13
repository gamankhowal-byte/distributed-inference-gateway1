from __future__ import annotations

from dataclasses import dataclass
from typing import Any


DTYPE_BYTES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "int8": 1,
}


@dataclass(frozen=True)
class KVCacheEstimate:
    batch_size: int
    num_layers: int
    num_heads: int
    seq_len: int
    head_dim: int
    bytes_per_element: int
    total_bytes: int

    @property
    def mb(self) -> float:
        return self.total_bytes / (1024 * 1024)


def estimate_kv_cache_bytes(
    batch_size: int,
    num_layers: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    bytes_per_element: int = 2,
) -> int:
    """Approximate transformer KV cache memory in bytes.

    Formula: B * L * 2(K,V) * H * S * D * bytes_per_element.
    """
    values = [batch_size, num_layers, num_heads, seq_len, head_dim, bytes_per_element]
    if any(v < 0 for v in values):
        raise ValueError("KV cache dimensions must be non-negative")
    return batch_size * num_layers * 2 * num_heads * seq_len * head_dim * bytes_per_element


def estimate_kv_cache(
    batch_size: int,
    num_layers: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    dtype: str = "float16",
) -> KVCacheEstimate:
    bytes_per_element = DTYPE_BYTES.get(dtype, 2)
    total = estimate_kv_cache_bytes(
        batch_size=batch_size,
        num_layers=num_layers,
        num_heads=num_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        bytes_per_element=bytes_per_element,
    )
    return KVCacheEstimate(
        batch_size=batch_size,
        num_layers=num_layers,
        num_heads=num_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        bytes_per_element=bytes_per_element,
        total_bytes=total,
    )


def config_to_kv_shape(config: Any) -> tuple[int, int, int]:
    num_layers = getattr(config, "n_layer", None) or getattr(config, "num_hidden_layers", None)
    num_heads = getattr(config, "n_head", None) or getattr(config, "num_attention_heads", None)
    hidden_size = getattr(config, "n_embd", None) or getattr(config, "hidden_size", None)
    if not all([num_layers, num_heads, hidden_size]):
        raise ValueError("Model config does not expose layer/head/hidden-size fields")
    return int(num_layers), int(num_heads), int(hidden_size) // int(num_heads)


def inspect_past_key_values(past_key_values: Any) -> dict[str, int | str]:
    """Return a small shape summary for legacy tuples and DynamicCache objects."""
    if past_key_values is None:
        return {"format": "none", "layers": 0, "seq_len": 0}

    if hasattr(past_key_values, "get_seq_length"):
        seq_len = int(past_key_values.get_seq_length())
        layers = len(past_key_values) if hasattr(past_key_values, "__len__") else 0
        return {"format": "dynamic_cache", "layers": layers, "seq_len": seq_len}

    if isinstance(past_key_values, (tuple, list)) and past_key_values:
        first_layer = past_key_values[0]
        if isinstance(first_layer, (tuple, list)) and first_layer:
            key = first_layer[0]
            seq_len = int(key.shape[-2]) if hasattr(key, "shape") else 0
            return {"format": "tuple", "layers": len(past_key_values), "seq_len": seq_len}

    return {"format": type(past_key_values).__name__, "layers": 0, "seq_len": 0}
