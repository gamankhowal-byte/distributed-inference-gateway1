from __future__ import annotations

import logging
import os
import time
from dataclasses import asdict
from typing import Any

from app.kv_cache import config_to_kv_shape, estimate_kv_cache, inspect_past_key_values
from app.metrics import (
    GenerationMetrics,
    calculate_itl,
    calculate_tokens_per_sec,
    memory_pressure_label,
)


logger = logging.getLogger(__name__)
DEFAULT_MODEL_NAME = os.getenv("GATEWAY_MODEL_NAME", "distilgpt2")


class ModelRunner:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        logger.info("Configured text-generation model checkpoint=%s", self.model_name)

    @property
    def tokenizer(self) -> Any:
        self._load()
        return self._tokenizer

    @property
    def model(self) -> Any:
        self._load()
        return self._model

    def _load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Model dependencies are not installed. Run `pip install -r requirements.txt`."
            ) from exc

        self._torch = torch
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading text-generation model checkpoint=%s device=%s", self.model_name, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
        if getattr(self._model.config, "is_encoder_decoder", False):
            raise RuntimeError(f"{self.model_name} is not a causal text-generation model")
        model_checkpoint = getattr(self._model.config, "_name_or_path", self.model_name)
        tokenizer_checkpoint = getattr(self._tokenizer, "name_or_path", self.model_name)
        if model_checkpoint != tokenizer_checkpoint:
            raise RuntimeError(
                f"Model/tokenizer checkpoint mismatch: model={model_checkpoint} "
                f"tokenizer={tokenizer_checkpoint}"
            )
        self._model.to(self.device)
        self._model.eval()
        logger.info(
            "Loaded model=%s tokenizer=%s",
            model_checkpoint,
            tokenizer_checkpoint,
        )

    def _generation_token_ids(self) -> tuple[int, int]:
        eos_token_id = self.tokenizer.eos_token_id
        if eos_token_id is None:
            eos_token_id = getattr(self.model.config, "eos_token_id", None)
        if eos_token_id is None:
            eos_token_id = self.tokenizer.pad_token_id
        if eos_token_id is None:
            eos_token_id = self.tokenizer.unk_token_id
        if eos_token_id is None:
            eos_token_id = 0

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = eos_token_id
        return int(eos_token_id), int(pad_token_id)

    def health_check(self) -> dict[str, str]:
        result = self.generate("What is AI?", max_tokens=32)
        response = result["generated_text"]
        return {
            "model_name": self.model_name,
            "prompt": "What is AI?",
            "response": response,
            "healthy": str(_looks_like_meaningful_english(response)).lower(),
        }

    def generate(
        self,
        prompt: str,
        max_tokens: int,
        queue_wait_ms: float = 0.0,
        batch_size: int = 1,
    ) -> dict[str, Any]:
        if not 1 <= max_tokens <= 256:
            raise ValueError("max_tokens must be between 1 and 256")

        self._load()
        torch = self._torch
        with torch.inference_mode():
            encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            input_len = int(encoded["input_ids"].shape[-1])
            eos_token_id, pad_token_id = self._generation_token_ids()

            start = time.perf_counter()
            first = self.model(**encoded, use_cache=True)
            ttft_ms = (time.perf_counter() - start) * 1000
            past_summary = inspect_past_key_values(first.past_key_values)

            generated_ids = self.model.generate(
                **encoded,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )

            total_latency_ms = (time.perf_counter() - start) * 1000
            generated_tokens = max(int(generated_ids.shape[-1]) - input_len, 0)
            new_token_ids = generated_ids[0][input_len:]
            decoded = self.tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()

            layers, heads, head_dim = config_to_kv_shape(self.model.config)
            seq_len = input_len + generated_tokens
            dtype = "float16" if self.device == "cuda" else "float32"
            kv = estimate_kv_cache(batch_size, layers, heads, seq_len, head_dim, dtype=dtype)
            metrics = GenerationMetrics(
                ttft_ms=ttft_ms,
                itl_ms=calculate_itl(total_latency_ms, ttft_ms, generated_tokens),
                total_latency_ms=total_latency_ms,
                tokens_per_sec=calculate_tokens_per_sec(generated_tokens, total_latency_ms),
                queue_wait_ms=queue_wait_ms,
                kv_cache_mb=kv.mb,
                memory_pressure=memory_pressure_label(kv.mb),
            )
            return {
                "generated_text": decoded,
                "generated_tokens": generated_tokens,
                "kv_cache": asdict(kv),
                "past_key_values": past_summary,
                "metrics": asdict(metrics),
            }


def _looks_like_meaningful_english(text: str) -> bool:
    words = [word.strip(".,!?;:()[]{}\"'").lower() for word in text.split()]
    words = [word for word in words if word]
    if len(words) < 4:
        return False
    unique_ratio = len(set(words)) / len(words)
    common_words = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "can",
        "for",
        "in",
        "intelligence",
        "is",
        "it",
        "learning",
        "machine",
        "of",
        "or",
        "that",
        "the",
        "to",
        "uses",
        "with",
    }
    return unique_ratio >= 0.5 and any(word in common_words for word in words)
