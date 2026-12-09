"""Fold a PEFT LoRA adapter into base Nemotron-3.5-30B-A3B, or block-concatenate two PEFT LoRA adapters bit-exactly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def cmd_merge(args: argparse.Namespace) -> None:
    acfg = json.loads((Path(args.adapter) / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(acfg["lora_alpha"]) / float(acfg["r"])
    tensors = load_file(str(Path(args.adapter) / "adapter_model.safetensors"), device="cuda:0")

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map={"": 0})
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
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"[merge] Folded {merged} LoRA pairs (scale={scale}) into {out}", flush=True)


def cmd_concat(args: argparse.Namespace) -> None:
    p1, p2, out = Path(args.adapter1), Path(args.adapter2), Path(args.out)
    cfg1 = json.loads((p1 / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((p2 / "adapter_config.json").read_text(encoding="utf-8"))
    r1, r2 = int(cfg1["r"]), int(cfg2["r"])
    s1 = float(cfg1["lora_alpha"]) / float(r1)
    s2 = float(cfg2["lora_alpha"]) / float(r2)

    t1 = load_file(str(p1 / "adapter_model.safetensors"), device="cpu")
    t2 = load_file(str(p2 / "adapter_model.safetensors"), device="cpu")
    assert set(t1.keys()) == set(t2.keys()), "Adapter key mismatch!"

    r_out = r1 + r2
    alpha_out = int(round(s1 * r_out))
    s_out = float(alpha_out) / float(r_out)

    merged_tensors: dict[str, torch.Tensor] = {}
    max_diff = 0.0
    pairs = 0
    for k in sorted(t1.keys()):
        if not k.endswith(".lora_A.weight"):
            continue
        kb = k.replace(".lora_A.weight", ".lora_B.weight")
        a1, b1 = t1[k].float(), t1[kb].float()
        a2, b2 = t2[k].float(), t2[kb].float()
        # Rescale b1, b2 by (s_i / s_out) so s_out * (B_cat @ A_cat) == s1*(b1@a1) + s2*(b2@a2) identically
        b1_adj = b1 * (s1 / s_out)
        b2_adj = b2 * (s2 / s_out)
        a_cat = torch.cat([a1, a2], dim=0).to(t1[k].dtype).contiguous()
        b_cat = torch.cat([b1_adj, b2_adj], dim=1).to(t1[kb].dtype).contiguous()
        merged_tensors[k] = a_cat
        merged_tensors[kb] = b_cat

        ref_delta = s1 * (b1 @ a1) + s2 * (b2 @ a2)
        cat_delta = s_out * (b_cat.float() @ a_cat.float())
        diff = float((ref_delta - cat_delta).abs().max().item())
        if diff > max_diff:
            max_diff = diff
        pairs += 1

    out.mkdir(parents=True, exist_ok=True)
    cfg_out = dict(cfg1)
    cfg_out["base_model_name_or_path"] = args.public_base
    cfg_out["r"] = r_out
    cfg_out["lora_alpha"] = alpha_out
    (out / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")
    save_file(merged_tensors, str(out / "adapter_model.safetensors"))
    print(
        f"[concat] Combined {pairs} LoRA pairs into r={r_out}, alpha={alpha_out} at {out} (max_abs_diff={max_diff:.3e})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("merge")
    m.add_argument("--base", default="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)

    c = sub.add_parser("concat")
    c.add_argument("--adapter1", required=True)
    c.add_argument("--adapter2", required=True)
    c.add_argument("--public-base", default="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
    c.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "merge":
        cmd_merge(args)
    else:
        cmd_concat(args)


if __name__ == "__main__":
    main()
