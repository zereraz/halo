"""Non-saturated general-regression check on GSM8K (test) and MMLU (test) for gpt-oss-20b.

Uses the exact same `Generator` (harmony channel splitting, reasoning effort low, greedy decoding) as OSSContract.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from competition.ft_gptoss_contract.gen import Generator

_BOXED = re.compile(r"\\boxed\{([^{}]+)\}")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _norm_num(text: str) -> str:
    text = text.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        value = float(text)
    except ValueError:
        return text
    return str(int(value)) if value == int(value) else str(value)


def gsm8k_items(n: int, seed: int) -> list[dict]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = random.Random(seed).sample(range(len(ds)), n)
    return [
        {
            "prompt": ds[i]["question"] + "\n\nSolve step by step and put the final numeric answer in \\boxed{}.",
            "answer": _norm_num(ds[i]["answer"].split("####")[-1]),
        }
        for i in idx
    ]


def mmlu_items(n: int, seed: int) -> list[dict]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = random.Random(seed).sample(range(len(ds)), n)
    items = []
    for i in idx:
        row = ds[i]
        opts = "\n".join(f"{letter}) {text}" for letter, text in zip("ABCD", row["choices"], strict=True))
        items.append(
            {
                "prompt": f"{row['question']}\n{opts}\n\nAnswer with only the letter (A, B, C or D).",
                "answer": "ABCD"[row["answer"]],
            }
        )
    return items


def score_gsm8k(text: str, answer: str) -> float:
    boxed = _BOXED.findall(text)
    got = boxed[-1] if boxed else (_NUM.findall(text) or [""])[-1]
    return 1.0 if _norm_num(got) == answer else 0.0


def score_mmlu(text: str, answer: str) -> float:
    m = re.search(r"\b([ABCD])\b", text.strip().upper())
    return 1.0 if m and m.group(1) == answer else 0.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    gen = Generator(a.model, max_new_tokens=1024)
    report = {"model": a.model, "n_per_benchmark": a.n, "seed": a.seed}
    for name, items, scorer in [("gsm8k", gsm8k_items(a.n, a.seed), score_gsm8k),
                                ("mmlu", mmlu_items(a.n, a.seed), score_mmlu)]:
        res = gen.run([it["prompt"] for it in items], temperature=0.0, batch_size=100)
        scores = [scorer(final, it["answer"]) for (_, _, final), it in zip(res, items, strict=True)]
        report[name] = round(sum(scores) / len(scores), 4)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
