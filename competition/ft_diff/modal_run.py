"""GlimmerDiff stages on Modal, one B200 each. No secrets in this file.

    modal run competition/ft_diff/modal_run.py::eval_model --model meta-models/Muse-Glimmer-30B --tag base
"""

import json
import os
import subprocess
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
REPO = os.environ.get("GD_REPO", ".")
OUT = Path(os.environ.get("GD_RESULTS", "results"))
BASE = "meta-models/Muse-Glimmer-30B"

app = modal.App("glimmerdiff")
vol = modal.Volume.from_name("halo-glimmer-ft", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/repo", "HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(REPO, "/repo", copy=False, ignore=[".git", "**/__pycache__", "**/.venv"])
)
VOL = {"/vol": vol}


@app.function(image=image, gpu="B200", timeout=2400, volumes=VOL)
def run_eval(model: str, seeds: str, num_tasks: int, tag: str, general: bool = False) -> dict:
    os.makedirs("/vol/results", exist_ok=True)
    out = f"/vol/results/{tag}.json"
    cmd = ["python", "-m", "competition.ft_diff.eval_suite", "--model", model, "--seeds", seeds,
           "--num-tasks", str(num_tasks), "--output-json", out,
           "--dump-replies", f"/vol/results/{tag}_replies.jsonl"] + (["--general"] if general else [])
    subprocess.run(cmd, cwd="/repo", check=True)
    vol.commit()
    return json.loads(Path(out).read_text())


@app.local_entrypoint()
def eval_model(model: str = BASE, seeds: str = "2000,2001,2002", num_tasks: int = 40, tag: str = "base",
               general: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    res = run_eval.remote(model, seeds, num_tasks, tag, general)
    (OUT / f"gd_{tag}.json").write_text(json.dumps(res, indent=2))
    print("RESULT", tag, json.dumps({k: v for k, v in res.items() if k != "per_seed"}))


@app.function(image=image, gpu="B200", timeout=4500, volumes=VOL)
def run_rollouts(num_prompts: int, group_size: int) -> str:
    out = "/vol/data/glimmerdiff_offline_grpo.jsonl"
    subprocess.run(["python", "-m", "competition.ft_diff.rollouts", "--num-prompts", str(num_prompts),
                    "--group-size", str(group_size), "--output", out], cwd="/repo", check=True)
    vol.commit()
    return out


@app.local_entrypoint()
def rollouts(num_prompts: int = 300, group_size: int = 8):
    print(run_rollouts.remote(num_prompts, group_size))


@app.function(image=image, gpu="B200", timeout=5400, volumes=VOL)
def run_train(epochs: float = 2.0, lr: str = "3e-5", tag: str = "glimmerdiff") -> str:
    import yaml

    out = f"/vol/ckpt/{tag}"
    cfg = yaml.safe_load(Path("/repo/competition/ft_diff/configs/offline_grpo_glimmer.yaml").read_text())
    cfg.update({"dataset": ["/vol/data/glimmerdiff_offline_grpo.jsonl"], "output_dir": out,
                "num_train_epochs": epochs, "learning_rate": float(lr)})
    Path("/tmp/run.yaml").write_text(yaml.safe_dump(cfg))
    r = subprocess.run(["python", "scripts/training/grpo/offline.py", "/tmp/run.yaml"], cwd="/repo")
    vol.commit()
    listing = subprocess.run(["bash", "-c", f"ls {out} {out}/checkpoint-* 2>&1 | head -40"],
                             capture_output=True, text=True).stdout
    print("returncode", r.returncode, "\n", listing)
    return listing


@app.local_entrypoint()
def train(epochs: float = 2.0, lr: str = "3e-5", tag: str = "glimmerdiff"):
    print(run_train.remote(epochs, lr, tag))


@app.function(image=image, gpu="B200", timeout=6000, volumes=VOL)
def run_final(ckpt: str, tag: str = "glimmerdiff") -> dict:
    """Merge the LoRA adapter into the base, then score the tuned model and the base on the same tasks."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration

    from competition.ft_diff.muse_runner import REVISION

    merged = f"/vol/ckpt/{tag}-merged"
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = MuseGlimmerForConditionalGeneration.from_pretrained(BASE, revision=REVISION, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, ckpt).merge_and_unload()
    model.save_pretrained(merged)
    tok.save_pretrained(merged)
    del model
    torch.cuda.empty_cache()
    results = {}
    runs = [("gd_tuned", merged, "2000,2001,2002", True), ("gd_tuned_fresh", merged, "9999", False),
            ("gd_base_fresh", BASE, "9999", False), ("gd_base_general", BASE, "2000", True)]
    for name, model_path, seeds, general in runs:
        out = f"/vol/results/{name}.json"
        subprocess.run(["python", "-m", "competition.ft_diff.eval_suite", "--model", model_path, "--seeds", seeds,
                        "--num-tasks", "40", "--output-json", out, "--dump-replies", f"/vol/results/{name}_replies.jsonl"]
                       + (["--general"] if general else []), cwd="/repo", check=True)
        results[name] = json.loads(Path(out).read_text())
        vol.commit()
    return results


@app.local_entrypoint()
def final(ckpt: str, tag: str = "glimmerdiff"):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, res in run_final.remote(ckpt, tag).items():
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=2))
        print("RESULT", name, json.dumps({k: v for k, v in res.items() if k != "per_seed"}))
