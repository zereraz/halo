"""HF generation for gpt-oss (harmony channels), eval, and on-policy rollouts as Halo offline-GRPO rows.

    python -m competition.ft_gptoss_contract.gen eval    --model M --start 2000 --blocks 3 --n 40 --out e.json
    python -m competition.ft_gptoss_contract.gen rollouts --model M --start 1000 --n 400 --group 8 --out r.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from competition.ft_gptoss_contract.task import Task, make_batch, oracle_text, score

EFFORT = "low"
_FINAL = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", re.DOTALL)
_ANALYSIS = re.compile(r"(?:<\|channel\|>analysis<\|message\|>)?(.*?)<\|end\|>", re.DOTALL)


def split_harmony(raw: str) -> tuple[str, str]:
    """(analysis, final) from raw generated text decoded with special tokens kept; final is '' if never reached."""
    m = _FINAL.search(raw)
    final = m.group(1).strip() if m else ""
    head = raw.split("<|channel|>final", 1)[0]
    a = _ANALYSIS.match(head)
    analysis = (a.group(1) if a else head).replace("<|channel|>analysis<|message|>", "").strip()
    return analysis, final


class Generator:
    def __init__(self, model: str, max_new_tokens: int = 1536):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        adapter_cfg = Path(model) / "adapter_config.json"
        if adapter_cfg.is_file():
            from peft import PeftModel  # noqa: PLC0415

            base_name = json.loads(adapter_cfg.read_text(encoding="utf-8"))["base_model_name_or_path"]
            base_m = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.bfloat16, device_map={"": 0})
            self.model = PeftModel.from_pretrained(base_m, model).merge_and_unload()
        else:
            try:
                from huggingface_hub import hf_hub_download  # noqa: PLC0415

                cfg_path = hf_hub_download(model, "adapter_config.json")
                from peft import PeftModel  # noqa: PLC0415

                base_name = json.loads(Path(cfg_path).read_text(encoding="utf-8"))["base_model_name_or_path"]
                base_m = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.bfloat16, device_map={"": 0})
                self.model = PeftModel.from_pretrained(base_m, model).merge_and_unload()
            except Exception:
                self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map={"": 0})
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def run(self, prompts: list[str], temperature: float, batch_size: int = 200) -> list[tuple[str, str, str]]:
        """One (raw, analysis, final) per prompt. Reasoning effort is fixed at EFFORT."""
        import torch

        out = []
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            texts = [
                self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True, reasoning_effort=EFFORT)
                for p in chunk
            ]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            t0 = time.monotonic()
            kw = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0} if temperature > 0 else {
                "do_sample": False}
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, pad_token_id=self.tok.pad_token_id,
                                          **kw)
            w = enc["input_ids"].shape[1]
            print(f"[gen] batch {i // batch_size + 1}: {len(chunk)} prompts {time.monotonic() - t0:.0f}s", flush=True)
            for row in gen:
                raw = self.tok.decode(row[w:], skip_special_tokens=False)
                raw = raw.replace("<|endoftext|>", "")
                a, f = split_harmony(raw)
                out.append((raw, a, f))
        return out


def eval_tasks(gen: Generator, tasks: list[Task]) -> dict:
    res = gen.run([t.prompt for t in tasks], 0.0)
    rows = []
    for t, (_, _, final) in zip(tasks, res, strict=True):
        v = score(t, final)
        rows.append({"seed": t.seed, "family": t.family, "joint": v.joint_pass, "valid": v.valid_json,
                     "schema": v.schema_ok, "acc": v.field_acc, "leaked": v.leaked, "empty_final": final == ""})
    fam = defaultdict(list)
    for r in rows:
        fam[r["family"]].append(r["joint"])
    m = lambda k: round(sum(float(r[k]) for r in rows) / len(rows), 4)  # noqa: E731
    return {"n": len(rows), "joint_pass": m("joint"), "valid_json": m("valid"), "schema_ok": m("schema"),
            "field_acc": m("acc"), "leak_rate": m("leaked"), "no_final_rate": m("empty_final"),
            "by_family": {k: round(sum(v) / len(v), 4) for k, v in sorted(fam.items())}, "rows": rows}


def _cmd_eval(a) -> None:
    gen = Generator(a.model, a.max_new_tokens)
    report = {"model": a.model, "effort": EFFORT, "per_seed": {}}
    all_rows = []
    for b in range(a.blocks):
        s = a.start + b * a.n
        r = eval_tasks(gen, make_batch(s, a.n))
        report["per_seed"][f"{s}-{s + a.n - 1}"] = {k: v for k, v in r.items() if k != "rows"}
        all_rows += r["rows"]
        print(s, {k: v for k, v in r.items() if k != "rows"}, flush=True)
    fam = defaultdict(list)
    for r in all_rows:
        fam[r["family"]].append(r["joint"])
    n = len(all_rows)
    report.update(n=n, joint_pass=round(sum(r["joint"] for r in all_rows) / n, 4),
                  leak_rate=round(sum(r["leaked"] for r in all_rows) / n, 4),
                  valid_json=round(sum(r["valid"] for r in all_rows) / n, 4),
                  by_family={k: round(sum(v) / len(v), 4) for k, v in sorted(fam.items())})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "per_seed"}, indent=1))


def _cmd_rollouts(a) -> None:
    if a.start < 1000 or a.start + a.n > 2000:
        raise SystemExit("rollouts must stay inside the train seed range 1000-1999")
    tasks = make_batch(a.start, a.n)
    gen = Generator(a.model, a.max_new_tokens)
    temps = [float(t) for t in a.temps.split(",")]
    comps = [[] for _ in tasks]
    for g in range(a.group):
        res = gen.run([t.prompt for t in tasks], temps[g % len(temps)])
        for i, (t, (_, analysis, final)) in enumerate(zip(tasks, res, strict=True)):
            v = score(t, final)
            comps[i].append({"analysis": analysis, "final": final, "reward": v.reward, "joint": v.joint_pass})
        ok = sum(c[-1]["joint"] for c in comps) / len(comps)
        print(f"[rollouts] sample {g + 1}/{a.group} running joint={ok:.3f}", flush=True)
    kept = 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for t, cs in zip(tasks, comps, strict=True):
            rewards = [c["reward"] for c in cs]
            if len({round(r, 6) for r in rewards}) < 2:
                continue
            kept += 1
            row = {"prompt": [{"role": "user", "content": t.prompt, "thinking": ""}],
                   "completions": [[{"role": "assistant", "content": c["final"], "thinking": c["analysis"]}]
                                   for c in cs],
                   "rewards": rewards, "reasoning_effort": EFFORT, "seed": t.seed, "family": t.family}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[rollouts] kept {kept}/{len(tasks)} non-degenerate groups -> {a.out}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--start", type=int, default=2000)
    e.add_argument("--blocks", type=int, default=3)
    e.add_argument("--n", type=int, default=40)
    e.add_argument("--max-new-tokens", type=int, default=1536)
    e.add_argument("--out", required=True)
    r = sub.add_parser("rollouts")
    r.add_argument("--model", required=True)
    r.add_argument("--start", type=int, default=1000)
    r.add_argument("--n", type=int, default=400)
    r.add_argument("--group", type=int, default=8)
    r.add_argument("--temps", default="0.7,1.0")
    r.add_argument("--max-new-tokens", type=int, default=1536)
    r.add_argument("--out", required=True)
    a = p.parse_args()
    {"eval": _cmd_eval, "rollouts": _cmd_rollouts}[a.cmd](a)


if __name__ == "__main__":
    main()
