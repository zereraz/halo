"""NemoOps-30B stages on Modal 1x B200. No secrets in this file."""

import json
import os
import subprocess
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
REPO = os.environ.get("NO_REPO", ".")
OUT = Path(os.environ.get("NO_RESULTS", "results"))
BASE = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"

app = modal.App("nemoops")
vol = modal.Volume.from_name("halo-nemo-ft", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/repo",
        "HF_HOME": "/vol/hf",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_dir(REPO, "/repo", copy=False, ignore=[".git", "**/__pycache__", "**/.venv"])
)
VOL = {"/vol": vol}


@app.function(image=image, gpu="B200", timeout=2400, volumes=VOL)
def run_eval(model: str, seeds: str, num_tasks: int, tag: str, general: bool = False) -> dict:
    os.makedirs("/vol/results", exist_ok=True)
    out = f"/vol/results/{tag}.json"
    cmd = [
        "python", "-m", "competition.ft_ops.eval_suite",
        "--model", model, "--seeds", seeds, "--num-tasks", str(num_tasks),
        "--output-json", out, "--dump-replies", f"/vol/results/{tag}_replies.jsonl",
    ] + (["--general"] if general else [])
    subprocess.run(cmd, cwd="/repo", check=True)
    vol.commit()
    return json.loads(Path(out).read_text())


@app.local_entrypoint()
def eval_model(model: str = BASE, seeds: str = "2000,2001,2002", num_tasks: int = 40, tag: str = "base", general: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    res = run_eval.remote(model, seeds, num_tasks, tag, general)
    (OUT / f"no_{tag}.json").write_text(json.dumps(res, indent=2))
    print("RESULT", tag, json.dumps({k: v for k, v in res.items() if k != "per_seed"}))


@app.function(image=image, gpu="B200", timeout=3600, volumes=VOL)
def run_rollouts(num_prompts: int = 400, group_size: int = 8) -> str:
    out = "/vol/data/nemoops_onpolicy.jsonl"
    subprocess.run(
        ["python", "-m", "competition.ft_ops.rollouts", "--num-prompts", str(num_prompts), "--group-size", str(group_size), "--output", out],
        cwd="/repo",
        check=True,
    )
    vol.commit()
    return out


@app.local_entrypoint()
def rollouts(num_prompts: int = 400, group_size: int = 8):
    print(run_rollouts.remote(num_prompts, group_size))


@app.function(image=image, gpu="B200", timeout=5400, volumes=VOL)
def run_train(epochs: float = 2.0, lr: str = "5e-5", tag: str = "nemoops") -> str:
    import yaml

    out = f"/vol/ckpt/{tag}"
    cfg = yaml.safe_load(Path("/repo/competition/ft_ops/configs/offline_grpo_nemo.yaml").read_text())
    cfg.update({"dataset": ["/vol/data/nemoops_offline_grpo.jsonl"], "output_dir": out, "num_train_epochs": epochs, "learning_rate": float(lr)})
    Path("/tmp/run.yaml").write_text(yaml.safe_dump(cfg))
    r = subprocess.run(["python", "scripts/training/grpo/offline.py", "/tmp/run.yaml"], cwd="/repo")
    vol.commit()
    print("returncode", r.returncode, subprocess.run(["bash", "-c", f"ls {out}"], capture_output=True, text=True).stdout)
    return str(r.returncode)


@app.local_entrypoint()
def train(epochs: float = 2.0, lr: str = "5e-5", tag: str = "nemoops"):
    print(run_train.remote(epochs, lr, tag))


@app.function(image=image, gpu="B200", timeout=5400, volumes=VOL)
def run_final(ckpt: str, tag: str = "nemoops") -> dict:
    results = {}
    runs = [
        ("no_tuned", ckpt, "2000,2001,2002", True),
        ("no_tuned_fresh", ckpt, "9999", False),
        ("no_base_fresh", BASE, "9999", False),
        ("no_base_general", BASE, "2000", True),
    ]
    for name, model_path, seeds, general in runs:
        out = f"/vol/results/{name}.json"
        subprocess.run(
            ["python", "-m", "competition.ft_ops.eval_suite", "--model", model_path, "--seeds", seeds, "--num-tasks", "40", "--output-json", out]
            + (["--general"] if general else []),
            cwd="/repo",
            check=True,
        )
        results[name] = json.loads(Path(out).read_text())
        vol.commit()
    return results


@app.local_entrypoint()
def final(ckpt: str, tag: str = "nemoops"):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, res in run_final.remote(ckpt, tag).items():
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=2))
        print("RESULT", name, json.dumps({k: v for k, v in res.items() if k != "per_seed"}))
