"""Batched generation with Gemma 4 through transformers (no vLLM needed). Gemma's template opens an empty thought channel."""

from __future__ import annotations

import time
from typing import Any

MODEL = "google/gemma-4-26B-A4B-it"
_END = "<turn|>"


def clean_reply(raw: str) -> str:
    return raw.split(_END, 1)[0].replace("<pad>", "").strip()


class GemmaRunner:
    def __init__(self, model_path: str = MODEL, max_new_tokens: int = 400, temperature: float = 0.0) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoTokenizer, Gemma4ForConditionalGeneration  # noqa: PLC0415

        from pathlib import Path  # noqa: PLC0415
        from huggingface_hub import file_exists  # noqa: PLC0415

        is_adapter = (Path(model_path) / "adapter_config.json").exists() if Path(model_path).exists() else (
            model_path != MODEL and file_exists(model_path, "adapter_config.json")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL if is_adapter else model_path)
        self.tokenizer.padding_side = "left"
        if is_adapter:
            from peft import PeftModel  # noqa: PLC0415

            base = Gemma4ForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": 0})
            self.model = PeftModel.from_pretrained(base, model_path).merge_and_unload()
        else:
            self.model = Gemma4ForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map={"": 0})
        self.model.eval()
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        self.last_tokens = 0

    def chat_batch(self, conversations: list[list[dict[str, Any]]], batch_size: int = 128) -> list[str]:
        import torch  # noqa: PLC0415

        replies: list[str] = []
        self.last_tokens = 0
        for start in range(0, len(conversations), batch_size):
            chunk = conversations[start : start + batch_size]
            texts = [self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chunk]
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            sampling = ({"do_sample": True, "temperature": self.temperature, "top_p": 0.95, "top_k": 0}
                        if self.temperature > 0 else {"do_sample": False})
            t0 = time.monotonic()
            with torch.no_grad():
                out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                          pad_token_id=self.tokenizer.pad_token_id, **sampling)
            width = inputs["input_ids"].shape[1]
            print(f"[gemma] batch {start // batch_size + 1}: {len(chunk)} prompts, prompt_len={width}, "
                  f"{time.monotonic() - t0:.0f}s", flush=True)
            for row in out:
                gen = row[width:]
                self.last_tokens += int((gen != self.tokenizer.pad_token_id).sum())
                replies.append(clean_reply(self.tokenizer.decode(gen, skip_special_tokens=False)))
        return replies
