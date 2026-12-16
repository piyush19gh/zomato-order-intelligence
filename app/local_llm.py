from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_MAX_NEW_TOKENS = 48
DEFAULT_CPU_THREADS = 4


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    generated_tokens: int
    elapsed_seconds: float


class LocalLLM:
    """Lazy, process-local CPU backend for Qwen2.5-0.5B-Instruct."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        cpu_threads: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.cpu_threads = cpu_threads or int(os.environ.get("LOCAL_LLM_CPU_THREADS", DEFAULT_CPU_THREADS))
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()
        self._load_info: dict[str, Any] | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def load_info(self) -> dict[str, Any] | None:
        return self._load_info

    def _configure_threads(self) -> None:
        threads = max(1, int(self.cpu_threads))
        torch.set_num_threads(threads)
        # avoid excessive interop parallelism on CPU
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # can only be set once in some runtimes; safe to ignore
            pass

    def load(self) -> dict[str, Any]:
        if self.is_loaded:
            return dict(self._load_info or {})
        with self._lock:
            if self.is_loaded:
                return dict(self._load_info or {})
            self._configure_threads()
            t0 = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=True)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
            model.to("cpu")
            model.eval()
            load_seconds = time.perf_counter() - t0
            model_revision = getattr(model.config, "_commit_hash", None) or getattr(model.config, "revision", None)
            if not model_revision:
                model_revision = getattr(getattr(model, "generation_config", None), "_commit_hash", None)
            if not model_revision:
                # try to infer from cached snapshot path
                try:
                    from huggingface_hub import snapshot_download
                    # not calling download; instead inspect model.name_or_path
                    name_or_path = getattr(model, "name_or_path", None) or self.model_id
                    p = Path(str(name_or_path))
                    if p.exists():
                        # .../snapshots/<rev>
                        if p.name and len(p.name) >= 12:
                            model_revision = p.name
                except Exception:
                    pass
            if not model_revision:
                # fallback: look in default cache
                try:
                    cache = Path(os.environ.get('HF_HOME', Path.home()/'.cache'/'huggingface')) / 'hub' / ('models--' + self.model_id.replace('/','--')) / 'snapshots'
                    if cache.exists():
                        snaps = sorted(cache.iterdir())
                        if snaps:
                            model_revision = snaps[-1].name
                except Exception:
                    pass
            param_count = int(sum(p.numel() for p in model.parameters()))
            mem_bytes = int(sum(p.numel() * p.element_size() for p in model.parameters()))
            self._tokenizer = tokenizer
            self._model = model
            self._load_info = {
                "model_id": self.model_id,
                "model_revision": model_revision,
                "dtype": "float32",
                "device": "cpu",
                "cpu_threads": max(1, int(self.cpu_threads)),
                "load_seconds": load_seconds,
                "parameter_count": param_count,
                "approx_parameter_memory_mb": mem_bytes / (1024 * 1024),
                "transformers_version": __import__("transformers").__version__,
                "torch_version": torch.__version__,
            }
            return dict(self._load_info)

    def _build_inputs(self, messages: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        assert self._tokenizer is not None
        tokenizer = self._tokenizer
        # transformers 5.x returns BatchEncoding by default; request dict and pass through
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        except TypeError:
            # older API fallback
            input_ids = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            encoded = {"input_ids": input_ids}
            if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id is not None:
                encoded["attention_mask"] = (input_ids != tokenizer.pad_token_id).long()
        if not isinstance(encoded, dict):
            # BatchEncoding behaves like dict but be explicit
            encoded = dict(encoded)
        # move to CPU explicitly
        return {k: v.to("cpu") for k, v in encoded.items() if hasattr(v, "to")}

    def generate_messages(self, messages: list[dict[str, str]], max_new_tokens: int | None = None) -> GenerationResult:
        self.load()
        assert self._model is not None and self._tokenizer is not None
        inputs = self._build_inputs(messages)
        input_len = int(inputs["input_ids"].shape[-1])
        max_new = int(max_new_tokens or self.max_new_tokens)
        t0 = time.perf_counter()
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - t0
        generated_ids = output_ids[0, input_len:]
        text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        return GenerationResult(
            text=text.strip(),
            prompt_tokens=input_len,
            generated_tokens=int(generated_ids.shape[-1]),
            elapsed_seconds=elapsed,
        )

    def generate_text(self, prompt: str, max_new_tokens: int | None = None) -> GenerationResult:
        messages = [{"role": "user", "content": prompt}]
        return self.generate_messages(messages, max_new_tokens=max_new_tokens)


_backend: LocalLLM | None = None


def get_backend() -> LocalLLM:
    global _backend
    if _backend is None:
        _backend = LocalLLM()
    return _backend


def generate_chat(messages: list[dict[str, str]], max_new_tokens: int | None = None) -> GenerationResult:
    return get_backend().generate_messages(messages, max_new_tokens=max_new_tokens)
