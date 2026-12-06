"""Inference runner for Mistral-Small-4-119B-2603 (base BF16 + PEFT LoRA adapter) across multi-GPU device_map='auto'."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

DEFAULT_BASE = "mistralai/Mistral-Small-4-119B-2603"


def _is_adapter_path(model_path: str) -> bool:
    p = Path(model_path)
    if p.exists():
        return (p / "adapter_config.json").exists()
    from huggingface_hub import HfApi  # noqa: PLC0415

    try:
        files = HfApi().list_repo_files(model_path)
        return "adapter_config.json" in files
    except Exception:  # noqa: BLE001
        return False


class MistralRunner:
    def __init__(
        self,
        model_path: str,
        *,
        base_model: str | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        is_adapter = _is_adapter_path(model_path)
        if is_adapter:
            if Path(model_path).exists():
                cfg = json.loads((Path(model_path) / "adapter_config.json").read_text())
            else:
                from huggingface_hub import hf_hub_download  # noqa: PLC0415

                cfg = json.loads(Path(hf_hub_download(model_path, "adapter_config.json")).read_text())
            resolved_base = base_model or cfg.get("base_model_name_or_path") or DEFAULT_BASE
        else:
            resolved_base = model_path

        self.tokenizer = AutoTokenizer.from_pretrained(resolved_base, trust_remote_code=False)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        n_gpus = torch.cuda.device_count()
        max_mem = {i: "86GiB" for i in range(n_gpus)} if n_gpus > 0 else None
        self.model = AutoModelForImageTextToText.from_pretrained(
            resolved_base,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            max_memory=max_mem,
            trust_remote_code=False,
        )
        if is_adapter:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, model_path)
            self.model = self.model.merge_and_unload()
        self.model.eval()

    def _render(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def chat_batch(self, batch_messages: list[list[dict[str, str]]], batch_size: int = 8) -> list[str]:
        outputs: list[str] = []
        first_dev = next(self.model.parameters()).device
        for i in range(0, len(batch_messages), batch_size):
            chunk = [self._render(m) for m in batch_messages[i : i + batch_size]]
            enc = self.tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(first_dev)
            gen_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if self.temperature > 0.0:
                gen_kwargs.update({"do_sample": True, "temperature": self.temperature, "top_p": 0.95})
            else:
                gen_kwargs["do_sample"] = False
            gen = self.model.generate(**enc, **gen_kwargs)
            prompt_len = enc["input_ids"].shape[1]
            for row in gen:
                txt = self.tokenizer.decode(row[prompt_len:], skip_special_tokens=True).strip()
                # Strip any thinking blocks if emitted
                if "[/THINK]" in txt:
                    txt = txt.split("[/THINK]", 1)[-1].strip()
                outputs.append(txt)
        return outputs
