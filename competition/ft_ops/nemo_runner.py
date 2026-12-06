"""Batched generation with NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (supports PEFT adapters)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
_END = "<|im_end|>"


def clean_reply(raw: str) -> str:
    text = raw.split(_END, 1)[0]
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


class NemoRunner:
    def __init__(self, model_path: str = MODEL, max_new_tokens: int = 384, temperature: float = 0.0) -> None:
        import torch  # noqa: PLC0415
        from huggingface_hub import file_exists  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        is_adapter = (
            (Path(model_path) / "adapter_config.json").exists()
            if Path(model_path).exists()
            else (model_path != MODEL and file_exists(model_path, "adapter_config.json"))
        )
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL if is_adapter else model_path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if is_adapter:
            import json as _json  # noqa: PLC0415
            from huggingface_hub import hf_hub_download  # noqa: PLC0415
            from safetensors.torch import load_file  # noqa: PLC0415

            cfg_p = Path(model_path) / "adapter_config.json" if Path(model_path).exists() else Path(hf_hub_download(model_path, "adapter_config.json"))
            w_p = Path(model_path) / "adapter_model.safetensors" if Path(model_path).exists() else Path(hf_hub_download(model_path, "adapter_model.safetensors"))
            acfg = _json.loads(cfg_p.read_text(encoding="utf-8"))
            scale = float(acfg["lora_alpha"]) / float(acfg["r"])
            tensors = load_file(str(w_p), device="cuda:0")
            base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
            params = dict(base.named_parameters())
            merged = 0
            for k, a in tensors.items():
                if not k.endswith(".lora_A.weight"):
                    continue
                b = tensors[k.replace(".lora_A.weight", ".lora_B.weight")]
                target = k.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")
                if target in params:
                    p = params[target]
                    p.data.addmm_(b.to(p.dtype), a.to(p.dtype), beta=1.0, alpha=scale)
                    merged += 1
            print(f"[nemo] folded {merged} LoRA tensors from {model_path} (scale={scale})", flush=True)
            self.model = base
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map={"": 0})
        self.model.eval()
        self.max_new_tokens, self.temperature = max_new_tokens, temperature

    def chat_batch(self, conversations: list[list[dict[str, Any]]], batch_size: int = 64) -> list[str]:
        import torch  # noqa: PLC0415

        replies: list[str] = []
        for start in range(0, len(conversations), batch_size):
            chunk = conversations[start : start + batch_size]
            texts = [
                self.tokenizer.apply_chat_template(
                    c, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                for c in chunk
            ]
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            sampling = (
                {"do_sample": True, "temperature": self.temperature, "top_p": 0.95, "top_k": 0}
                if self.temperature > 0
                else {"do_sample": False}
            )
            t0 = time.monotonic()
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    **sampling,
                )
            width = inputs["input_ids"].shape[1]
            print(
                f"[nemo] batch {start // batch_size + 1}: {len(chunk)} prompts, prompt_len={width}, "
                f"{time.monotonic() - t0:.1f}s",
                flush=True,
            )
            for row in out:
                replies.append(clean_reply(self.tokenizer.decode(row[width:], skip_special_tokens=False)))
        return replies
