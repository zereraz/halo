"""Non-saturated general-regression check on real public benchmarks: GSM8K (test) and MMLU (test).

Fixed-seed item sample, greedy decoding, exact-match scoring. Run on the base and the tuned model; the drop is the
regression. IFEval is not included (its scorer needs extra packages the rerun image lacks).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from competition.ft_agent.eval_suite import HFRunner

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
            "prompt": [{"role": "user", "content": ds[i]["question"] + "\n\nSolve step by step and put the final "
                                                                    "numeric answer in \\boxed{}."}],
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
                "prompt": [{"role": "user", "content": f"{row['question']}\n{opts}\n\nAnswer with only the letter "
                                                       "(A, B, C or D)."}],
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    runner = HFRunner(args.model, max_new_tokens=768)
    report = {"model": args.model, "n_per_benchmark": args.n, "seed": args.seed}
    for name, items, scorer in [("gsm8k", gsm8k_items(args.n, args.seed), score_gsm8k),
                                ("mmlu", mmlu_items(args.n, args.seed), score_mmlu)]:
        replies = runner.chat_batch([(it["prompt"], None) for it in items], batch_size=100)
        scores = [scorer(r.get("content") or "", it["answer"]) for r, it in zip(replies, items, strict=True)]
        report[name] = round(sum(scores) / len(scores), 4)
    print(json.dumps(report, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
