"""GSM8K and MMLU spot checks (100 fixed items each, exact match) so a tuned model can be compared with its base."""

from __future__ import annotations

import random
import re
from typing import Any

_BOXED = re.compile(r"\\boxed\{([^{}]+)\}")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _norm(text: str) -> str:
    text = text.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        value = float(text)
    except ValueError:
        return text
    return str(int(value)) if value == int(value) else str(value)


def run_general(runner: Any, n: int = 100, seed: int = 0) -> dict[str, float]:
    from datasets import load_dataset  # noqa: PLC0415

    saved = runner.max_new_tokens
    runner.max_new_tokens = 2048
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    g_idx = random.Random(seed).sample(range(len(gsm)), n)
    prompts = [
        [{"role": "user", "content": gsm[i]["question"] + "\n\nSolve step by step and put the final numeric answer in \\boxed{}."}]
        for i in g_idx
    ]
    replies = runner.chat_batch(prompts)
    hits = 0
    for i, reply in zip(g_idx, replies, strict=True):
        boxed = _BOXED.findall(reply)
        got = boxed[-1] if boxed else (_NUM.findall(reply) or [""])[-1]
        hits += _norm(got) == _norm(gsm[i]["answer"].split("####")[-1])
    gsm_score = hits / n

    mmlu = load_dataset("cais/mmlu", "all", split="test")
    m_idx = random.Random(seed).sample(range(len(mmlu)), n)
    prompts = []
    for i in m_idx:
        row = mmlu[i]
        opts = "\n".join(f"{c}) {t}" for c, t in zip("ABCD", row["choices"], strict=True))
        prompts.append([{"role": "user", "content": f"{row['question']}\n{opts}\n\nAnswer with only the letter (A, B, C or D)."}])
    replies = runner.chat_batch(prompts)
    hits = 0
    for i, reply in zip(m_idx, replies, strict=True):
        m = re.search(r"\b([ABCD])\b", reply.upper())
        hits += bool(m) and m.group(1) == "ABCD"[mmlu[i]["answer"]]
    runner.max_new_tokens = saved
    return {"gsm8k": round(gsm_score, 4), "mmlu": round(hits / n, 4)}
