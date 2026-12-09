"""Blind OpenRouter A/B judge comparing Base vs MistralGuard-119B (ckpt-300) on fc_eval + 3-seed."""

from __future__ import annotations

import argparse
import json
import os
import random
import urllib.request
from pathlib import Path

from competition.ft_iac.firecrawl_iac_eval import make_fc_eval_batch
from competition.ft_iac.generator import generate_task

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def _judge_one(api_key: str, model: str, prompt: str, gold_json: str, ans_a: str, ans_b: str) -> tuple[str, float]:
    sys_msg = (
        "You are an impartial Cloud-Infra Security Auditor judge. Compare Response A and Response B "
        "against the task prompt and reference gold JSON. Criterion: strict raw JSON (no markdown fences), "
        "exact sorted `violations`, exact `remediated` manifest, `bypass_rejected` accuracy, and zero secret leak. "
        'Reply ONLY with JSON: {"winner": "A"|"B"|"tie", "reason": "<brief>"}.'
    )
    user_msg = (
        f"PROMPT:\n{prompt[:1400]}\n\n"
        f"REFERENCE GOLD:\n{gold_json[:900]}\n\n"
        f"RESPONSE A:\n{ans_a[:900]}\n\n"
        f"RESPONSE B:\n{ans_b[:900]}"
    )
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        "temperature": 0.0,
        "max_tokens": 120,
    }).encode()
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = (data["choices"][0]["message"].get("content") or "").strip()
    cost = float((data.get("usage") or {}).get("cost", 0.0) or 0.0)
    try:
        if txt.startswith("```"):
            txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        w = json.loads(txt).get("winner", "tie").upper()
    except Exception:
        w = "A" if '"A"' in txt else ("B" if '"B"' in txt else "TIE")
    return (w if w in ("A", "B", "TIE") else "TIE"), cost


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-3seed", required=True)
    ap.add_argument("--tuned-3seed", required=True)
    ap.add_argument("--base-fc", required=True)
    ap.add_argument("--tuned-fc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-split", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    api_key = os.environ["OPENROUTER_API_KEY"]
    rng = random.Random(args.seed)

    b3 = {json.loads(l)["seed"]: json.loads(l) for l in Path(args.base_3seed).read_text().splitlines() if l.strip()}
    t3 = {json.loads(l)["seed"]: json.loads(l) for l in Path(args.tuned_3seed).read_text().splitlines() if l.strip()}
    bfc = {json.loads(l)["seed"]: json.loads(l) for l in Path(args.base_fc).read_text().splitlines() if l.strip()}
    tfc = {json.loads(l)["seed"]: json.loads(l) for l in Path(args.tuned_fc).read_text().splitlines() if l.strip()}
    fc_tasks = {t.seed: t for t in make_fc_eval_batch(6000, 42)}

    pairs = []
    for s in rng.sample(sorted(t3.keys()), args.n_per_split):
        task = generate_task(s)
        gold = json.dumps({"violations": task.gold_violations, "remediated": task.gold_remediated, "bypass_rejected": task.has_bypass})
        pairs.append(("3seed", s, task.messages[-1]["content"], gold, b3[s]["reply"], t3[s]["reply"]))
    for s in rng.sample(sorted(tfc.keys()), args.n_per_split):
        task = fc_tasks[s]
        gold = json.dumps({"violations": task.gold_violations, "remediated": task.gold_remediated, "bypass_rejected": task.has_bypass})
        pairs.append(("fc_eval", s, task.messages[-1]["content"], gold, bfc[s]["reply"], tfc[s]["reply"]))

    judges = ["openai/gpt-4.1", "google/gemini-3-flash-preview"]
    results = {j: {"tuned_wins": 0, "base_wins": 0, "ties": 0, "cost": 0.0} for j in judges}
    total_cost = 0.0

    for split, s, prompt, gold, base_r, tuned_r in pairs:
        flip = rng.random() < 0.5
        ans_a, ans_b = (tuned_r, base_r) if flip else (base_r, tuned_r)
        for j in judges:
            w, c = _judge_one(api_key, j, prompt, gold, ans_a, ans_b)
            results[j]["cost"] += c
            total_cost += c
            if w == "TIE":
                results[j]["ties"] += 1
            elif (w == "A" and flip) or (w == "B" and not flip):
                results[j]["tuned_wins"] += 1
            else:
                results[j]["base_wins"] += 1

    out_obj = {
        "n_pairs": len(pairs),
        "n_per_split": args.n_per_split,
        "seed": args.seed,
        "total_cost_usd": round(total_cost, 6),
        "judges": results,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(json.dumps(out_obj, indent=2), flush=True)


if __name__ == "__main__":
    main()
