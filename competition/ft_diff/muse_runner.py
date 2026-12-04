"""Batched greedy/sampled generation with Muse-Glimmer through transformers (no vLLM needed)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
_ANSWER_MARK = "to=user<|message|>"
_END_MARKS = ("<|eot|>", "<|eom|>", "<|im_end|>", "<|endoftext|>")


def split_generation(raw: str) -> tuple[str, str | None]:
    """(reasoning, answer) of a raw generation; answer is None when the turn never reached the user channel."""
    reasoning = ""
    if "to=self<|message|>" in raw:
        reasoning = raw.split("to=self<|message|>", 1)[1].split("<|eom|>", 1)[0].strip()
    if _ANSWER_MARK not in raw:
        return reasoning, None
    return reasoning, final_answer(raw)


def final_answer(raw: str) -> str:
    """The user-facing part of a generation: text after the last `to=user<|message|>`, cut at the turn end."""
    text = raw.rsplit(_ANSWER_MARK, 1)[1] if _ANSWER_MARK in raw else raw
    for mark in _END_MARKS:
        text = text.split(mark, 1)[0]
    return text.strip()


class MuseRunner:
    def __init__(
        self,
        model_path: str = MODEL,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        effort: str = "low",
        template: str = TEMPLATE,
    ) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration  # noqa: PLC0415

        hub = model_path == MODEL
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, revision=REVISION if hub else None)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = MuseGlimmerForConditionalGeneration.from_pretrained(
            model_path, revision=REVISION if hub else None, torch_dtype=torch.bfloat16, device_map={"": 0}
        )
        self.model.eval()
        self.template = Path(template).read_text(encoding="utf-8")
        self.max_new_tokens, self.temperature, self.effort = max_new_tokens, temperature, effort
        self.last_tokens = 0

    def chat_batch(self, conversations: list[list[dict[str, Any]]], batch_size: int = 96) -> list[str]:
        """The final answer text for each conversation. `last_tokens` is the total generated tokens of the call."""
        return [final_answer(raw) for raw in self.generate_raw(conversations, batch_size)]

    def generate_raw(self, conversations: list[list[dict[str, Any]]], batch_size: int = 96) -> list[str]:
        """Each generation as decoded text with the channel markers kept. `last_tokens` totals the generated tokens."""
        import torch  # noqa: PLC0415

        answers: list[str] = []
        self.last_tokens = 0
        for start in range(0, len(conversations), batch_size):
            chunk = conversations[start : start + batch_size]
            texts = [
                self.tokenizer.apply_chat_template(
                    c, chat_template=self.template, tokenize=False, add_generation_prompt=True,
                    reasoning_effort=self.effort,
                )
                for c in chunk
            ]
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            t0 = time.monotonic()
            sampling = (
                {"do_sample": True, "temperature": self.temperature, "top_p": 0.95, "top_k": 0}
                if self.temperature > 0
                else {"do_sample": False}
            )
            with torch.no_grad():
                out = self.model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens, pad_token_id=self.tokenizer.pad_token_id, **sampling
                )
            width = inputs["input_ids"].shape[1]
            print(f"[muse] batch {start // batch_size + 1}: {len(chunk)} prompts, prompt_len={width}, "
                  f"{time.monotonic() - t0:.0f}s", flush=True)
            for row in out:
                gen = row[width:]
                self.last_tokens += int((gen != self.tokenizer.pad_token_id).sum())
                answers.append(self.tokenizer.decode(gen, skip_special_tokens=False))
        return answers
