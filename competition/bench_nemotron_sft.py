"""Official 12-point (1k..32k x {1, max}) 3-interleaved-repeat Base vs Head benchmark for opt-nemotron."""
import argparse
import ast
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

BASE_REPO = "/opt/dlami/nvme/wt/nemotron_base"
HEAD_REPO = "/opt/dlami/nvme/wt/nemo_w4"
DATA_PATH = "/opt/dlami/nvme/tmp/ultrachat_nemotron_8k.jsonl"

BASE_YAML = """model_name_or_path: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
model_revision: a9904d24bcc1d289a1950fa9d2b978c47cf903b9
moe_balancing: bias_update
use_grouped_gemm: true
use_peft: true
lora_r: 32
lora_alpha: 64
lora_target_modules:
- q_proj
- k_proj
- v_proj
- o_proj
- in_proj
- out_proj
- up_proj
- down_proj
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
pad_token: <unk>
assistant_message_template: "<|im_start|>assistant\\n"
learning_rate: 1.0e-04
max_length: {seq}
packing: true
train_on_completions_only: true
remove_unused_columns: false
conversation_field: messages
dataset:
- {data}
per_device_train_batch_size: {batch}
per_device_eval_batch_size: 1
gradient_accumulation_steps: 1
max_steps: {steps}
train_sampling_strategy: sequential
average_tokens_across_devices: true
optim: adamw_torch_fused
lr_scheduler_type: constant
warmup_steps: 0
weight_decay: 0.0
max_grad_norm: 1.0
seed: 42
data_seed: 42
save_strategy: "no"
eval_strategy: "no"
output_dir: {out_dir}
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 2
enable_efficiency_metrics: true
"""


def parse_metrics(stdout: str, steady_from: int = 3) -> dict:
    steps = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and "'loss':" in line and "'step_tokens_per_second':" in line:
            try:
                steps.append(ast.literal_eval(line))
            except Exception:
                pass
    if len(steps) < steady_from:
        return {"ok": False, "n_steps": len(steps)}
    steady = steps[steady_from - 1 :]
    tps = [float(s["step_tokens_per_second"]) for s in steady]
    st = [float(s["step_time_seconds"]) for s in steady]
    losses = [float(s["loss"]) for s in steps]
    peak = max(float(s.get("training_peak_allocated_gb", s.get("peak_allocated_gb", 0.0))) for s in steps)
    return {
        "ok": True,
        "n_steps": len(steps),
        "steady_tok_s": round(statistics.mean(tps), 2),
        "steady_step_s": round(statistics.mean(st), 4),
        "step1_loss": round(losses[0], 5),
        "loss_mean": round(statistics.mean(losses), 5),
        "peak_gb": round(peak, 2),
    }


def run_point(side: str, seq: int, batch: int, steps: int = 6) -> dict:
    repo = BASE_REPO if side == "base" else HEAD_REPO
    cfg_path = Path(f"/opt/dlami/nvme/tmp/cfg_{side}_{seq}x{batch}.yaml")
    out_dir = f"/opt/dlami/nvme/tmp/out_{side}_{seq}x{batch}"
    cfg_path.write_text(BASE_YAML.format(seq=seq, batch=batch, steps=steps, data=DATA_PATH, out_dir=out_dir))
    env = {
        **os.environ,
        "PYTHONPATH": repo,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TRITON_CACHE_DIR": f"/opt/dlami/nvme/tmp/triton_cache_{side}",
    }
    t0 = time.perf_counter()
    p = subprocess.run(
        ["python", "scripts/training/sft.py", str(cfg_path), "--report_to=none"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    wall = round(time.perf_counter() - t0, 2)
    if p.returncode != 0:
        oom = "OutOfMemoryError" in (p.stderr + p.stdout)
        return {"ok": False, "oom": oom, "rc": p.returncode, "wall_s": wall, "err": (p.stderr or p.stdout)[-300:]}
    m = parse_metrics(p.stdout, steady_from=3)
    m["wall_s"] = wall
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--points",
        default="1024x1,1024x32,2048x1,2048x16,4096x1,4096x8,8192x1,8192x4,16384x1,16384x2,32768x1",
    )
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pts = [tuple(int(x) for x in s.split("x")) for s in args.points.split(",")]
    results = []
    for seq, batch in pts:
        b_runs, h_runs = [], []
        for r in range(args.repeats):
            bm = run_point("base", seq, batch, args.steps)
            hm = run_point("head", seq, batch, args.steps)
            b_runs.append(bm)
            h_runs.append(hm)
            print(f"[{seq}x{batch} rep {r + 1}/{args.repeats}] BASE={bm} | HEAD={hm}", flush=True)
        b_med = statistics.median(x["steady_tok_s"] for x in b_runs)
        h_med = statistics.median(x["steady_tok_s"] for x in h_runs)
        rec = {
            "label": f"seq {seq // 1024}k, batch {batch}",
            "seq": seq,
            "batch": batch,
            "baseline": round(b_med, 2),
            "value": round(h_med, 2),
            "speedup": round(h_med / b_med, 4),
            "base_peak_gb": max(x["peak_gb"] for x in b_runs),
            "head_peak_gb": max(x["peak_gb"] for x in h_runs),
            "base_step1_loss": b_runs[0]["step1_loss"],
            "head_step1_loss": h_runs[0]["step1_loss"],
            "base_loss_mean": b_runs[0]["loss_mean"],
            "head_loss_mean": h_runs[0]["loss_mean"],
            "loss_diff": round(abs(b_runs[0]["loss_mean"] - h_runs[0]["loss_mean"]), 5),
            "base_wall_median_s": round(statistics.median(x["wall_s"] for x in b_runs), 2),
            "head_wall_median_s": round(statistics.median(x["wall_s"] for x in h_runs), 2),
            "base_runs": b_runs,
            "head_runs": h_runs,
        }
        results.append(rec)
        geomean = math.exp(sum(math.log(x["speedup"]) for x in results) / len(results))
        print(
            f"==> {rec['label']:18s}: {b_med:7.1f} -> {h_med:7.1f} tok/s ({rec['speedup']:.4f}x) "
            f"| peak {rec['base_peak_gb']} -> {rec['head_peak_gb']} GB | loss_diff={rec['loss_diff']} | geomean_so_far={geomean:.4f}x",
            flush=True,
        )
        # Checkpoint after every point!
        out_p.write_text(
            json.dumps(
                {
                    "model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
                    "revision": "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
                    "hardware": "RTX 6000 PRO",
                    "repeats": args.repeats,
                    "steps": args.steps,
                    "geomean_speedup": round(geomean, 4),
                    "oom_points": ["seq 32k, batch 2 (OOM on both base and head in 96 GiB VRAM; batch 1 is max at 32k)"],
                    "points": results,
                },
                indent=2,
            )
            + "\n"
        )
    print(f"FINAL SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
