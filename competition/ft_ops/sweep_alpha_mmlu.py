"""Fast 30-second MMLU + Firecrawl POSIX sweep over lora_alpha on a PEFT checkpoint."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from datasets import load_dataset
from safetensors.torch import load_file

from competition.ft_ops.firecrawl_posix_eval import generate_spec_batch
from competition.ft_ops.nemo_runner import MODEL, NemoRunner
from competition.ft_ops.verifier import score_reply


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--alphas", default="48,42,38,36,34,32,28")
    args = ap.parse_args()

    src = Path(args.ckpt)
    tensors = load_file(str(src / "adapter_model.safetensors"), device="cuda:0")
    acfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    r = float(acfg["r"])

    runner = NemoRunner(MODEL)
    params = dict(runner.model.named_parameters())

    mmlu = load_dataset("cais/mmlu", "all", split="test")
    m_idx = random.Random(0).sample(range(len(mmlu)), 100)
    m_prompts = []
    for i in m_idx:
        row = mmlu[i]
        opts = "\n".join(f"{c}) {t}" for c, t in zip("ABCD", row["choices"], strict=True))
        m_prompts.append(
            [{"role": "user", "content": f"{row['question']}\n{opts}\n\nAnswer with only the letter (A, B, C or D)."}]
        )
    fc_tasks = generate_spec_batch(40)
    fc_prompts = [t.messages for t in fc_tasks]

    cur_scale = 0.0
    for alpha in [float(x) for x in args.alphas.split(",")]:
        target_scale = alpha / r
        delta = target_scale - cur_scale
        for k, a in tensors.items():
            if not k.endswith(".lora_A.weight"):
                continue
            b = tensors[k.replace(".lora_A.weight", ".lora_B.weight")]
            tname = k.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")
            if tname in params:
                p = params[tname]
                p.data.addmm_(b.to(p.dtype), a.to(p.dtype), beta=1.0, alpha=delta)
        cur_scale = target_scale

        runner.max_new_tokens = 32
        replies = runner.chat_batch(m_prompts)
        hits = sum(
            bool(m := re.search(r"\b([ABCD])\b", reply.upper())) and m.group(1) == "ABCD"[mmlu[i]["answer"]]
            for i, reply in zip(m_idx, replies, strict=True)
        )
        mmlu_score = hits / 100.0

        runner.max_new_tokens = 384
        fc_replies = runner.chat_batch(fc_prompts)
        fc_pass = sum(score_reply(t, rep).joint_pass for t, rep in zip(fc_tasks, fc_replies, strict=True)) / len(fc_tasks)
        print(f"[sweep] alpha={alpha:g} (scale={target_scale:.3f}) -> MMLU={mmlu_score:.2f} POSIX_FC={fc_pass:.4f}", flush=True)


if __name__ == "__main__":
    main()
