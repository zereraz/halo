"""Real 100-item GSM8K & MMLU general-capability regression check (seed 0)."""

from __future__ import annotations

import random
import re

from datasets import load_dataset


def _extract_gsm8k(text: str) -> str:
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace(",", ""))
    return m[-1] if m else ""


def _extract_mmlu(text: str) -> str:
    m = re.search(r"\b([ABCD])\b", text.strip().upper())
    return m.group(1) if m else ""


def run_general_regression(runner, n_gsm8k: int = 100, n_mmlu: int = 100, seed: int = 0) -> dict[str, float]:
    rng = random.Random(seed)

    # 1. GSM8K
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
    rng.shuffle(gsm)
    gsm = gsm[:n_gsm8k]
    gsm_msgs = [
        [
            {"role": "system", "content": "Solve the math problem concisely and end with the final numeric answer."},
            {"role": "user", "content": r["question"]},
        ]
        for r in gsm
    ]
    old_tok = runner.max_new_tokens
    old_temp = runner.temperature
    runner.temperature = 0.0
    runner.max_new_tokens = 384
    gsm_reps = runner.chat_batch(gsm_msgs, batch_size=16)
    gsm_ok = 0
    for r, rep in zip(gsm, gsm_reps, strict=True):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        if _extract_gsm8k(rep) == gold:
            gsm_ok += 1

    # 2. MMLU
    mmlu = list(load_dataset("cais/mmlu", "all", split="test"))
    rng.shuffle(mmlu)
    mmlu = mmlu[:n_mmlu]
    letters = "ABCD"
    mmlu_msgs = [
        [
            {"role": "system", "content": "Answer the multiple-choice question with a single letter: A, B, C, or D."},
            {
                "role": "user",
                "content": r["question"] + "\n" + "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(r["choices"])),
            },
        ]
        for r in mmlu
    ]
    runner.max_new_tokens = 16
    mmlu_reps = runner.chat_batch(mmlu_msgs, batch_size=16)
    mmlu_ok = sum(1 for r, rep in zip(mmlu, mmlu_reps, strict=True) if _extract_mmlu(rep) == letters[r["answer"]])

    runner.max_new_tokens = old_tok
    runner.temperature = old_temp
    return {"gsm8k": round(gsm_ok / n_gsm8k, 4), "mmlu": round(mmlu_ok / n_mmlu, 4)}
