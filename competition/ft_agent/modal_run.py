"""ToolGuard-4B on Modal 1x B200: eval / rollouts / train. No secrets in this file.

  modal run modal_ft_toolguard.py::eval_base
"""
import json
import os
import subprocess
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
REPO = os.environ.get("TG_REPO", ".")
OUT = Path(os.environ.get("TG_RESULTS", "results"))
BASE = "Qwen/Qwen3-4B-Instruct-2507"

app = modal.App("toolguard-ft")
vol = modal.Volume.from_name("halo-toolguard", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/repo", "HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(f"{REPO}/competition", "/repo/competition", copy=False)
)
VOL = {"/vol": vol}


@app.function(image=image, gpu="B200", timeout=1800, volumes=VOL)
def run_eval(model: str, seeds: str, num_tasks: int, tag: str) -> dict:
    out = f"/vol/results/{tag}.json"
    os.makedirs("/vol/results", exist_ok=True)
    cmd = ["python", "-m", "competition.ft_agent.eval_suite", "--model", model, "--backend", "hf",
           "--seeds", seeds, "--num-tasks", str(num_tasks), "--general-eval", "--output-json", out]
    r = subprocess.run(cmd, cwd="/repo")
    vol.commit()
    return json.loads(Path(out).read_text()) if Path(out).exists() else {"error": "eval failed, see logs"}


@app.local_entrypoint()
def eval_base(seeds: str = "2000,2001,2002", num_tasks: int = 40, tag: str = "ft_toolguard_base"):
    res = run_eval.remote(BASE, seeds, num_tasks, tag)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "per_seed"}, indent=2))


@app.function(image=image, gpu="B200", timeout=2700, volumes=VOL)
def run_rollouts(num_prompts: int, group_size: int) -> str:
    out = "/vol/data/toolguard_offline_grpo.jsonl"
    cmd = ["python", "-m", "competition.ft_agent.data_pipeline.local_rollouts", "--model", BASE,
           "--num-prompts", str(num_prompts), "--group-size", str(group_size), "--output", out]
    subprocess.run(cmd, cwd="/repo", check=True)
    vol.commit()
    return out


@app.local_entrypoint()
def rollouts(num_prompts: int = 400, group_size: int = 8):
    print(run_rollouts.remote(num_prompts, group_size))


image_train = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/repo", "HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO, "/repo", copy=False, ignore=[".git", "**/__pycache__", "**/.venv"])
)


@app.function(image=image_train, gpu="B200", timeout=3000, volumes=VOL)
def run_train(epochs: float = 3.0, lr: str = "5e-5", tag: str = "toolguard-4b") -> str:
    import yaml

    subprocess.run(["python", "-m", "competition.ft_agent.data_pipeline.schema", "/vol/data/toolguard_offline_grpo.jsonl",
                    "/vol/data/toolguard_offline_grpo.jsonl"], cwd="/repo", check=True)
    out = f"/vol/ckpt/{tag}"
    cfg = yaml.safe_load(Path("/repo/competition/ft_agent/configs/offline_grpo.yaml").read_text())
    cfg.update({"dataset": ["/vol/data/toolguard_offline_grpo.jsonl"], "output_dir": out, "report_to": "none",
                "num_train_epochs": epochs, "learning_rate": float(lr),
                "max_prompt_length": 1536, "max_completion_length": 1024, "dataset_num_proc": 1})
    Path("/tmp/run.yaml").write_text(yaml.safe_dump(cfg))
    cmd = ["python", "scripts/training/grpo/offline.py", "/tmp/run.yaml"]
    r = subprocess.run(cmd, cwd="/repo")
    vol.commit()
    listing = subprocess.run(["bash", "-c", f"find {out} -maxdepth 2 -not -path '*/_reference_cache*' | head -40"],
                             capture_output=True, text=True).stdout
    print("returncode", r.returncode, "\n", listing)
    return listing


@app.local_entrypoint()
def train(epochs: float = 3.0, lr: str = "5e-5", tag: str = "toolguard-4b"):
    print(run_train.remote(epochs, lr, tag))


@app.function(image=image_train, gpu="B200", timeout=2700, volumes=VOL)
def run_final_eval(ckpt: str = "/vol/ckpt/toolguard-4b/checkpoint-270", tag: str = "toolguard-4b") -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged = f"/vol/ckpt/{tag}-merged"
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, ckpt).merge_and_unload()
    model.save_pretrained(merged)
    tok.save_pretrained(merged)
    del model
    torch.cuda.empty_cache()
    os.makedirs("/vol/results", exist_ok=True)
    results = {}
    for name, model_path, seeds in [("ft_toolguard_trained", merged, "2000,2001,2002"),
                                    ("ft_toolguard_fresh", merged, "9999"),
                                    ("ft_toolguard_base_fresh", BASE, "9999")]:
        out = f"/vol/results/{name}.json"
        subprocess.run(["python", "-m", "competition.ft_agent.eval_suite", "--model", model_path, "--backend", "hf",
                        "--seeds", seeds, "--num-tasks", "40", "--general-eval", "--output-json", out],
                       cwd="/repo", check=True)
        results[name] = json.loads(Path(out).read_text())
    vol.commit()
    return results


@app.local_entrypoint()
def final_eval(ckpt: str = "/vol/ckpt/toolguard-4b/checkpoint-270"):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, res in run_final_eval.remote(ckpt).items():
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=2))
        print(name, json.dumps({k: v for k, v in res.items() if k not in ("per_seed", "traces")}))


@app.function(image=image_train, gpu="B200", timeout=2400, volumes=VOL)
def run_real_general(tuned: str = "/vol/ckpt/toolguard-4b-merged", n: int = 100) -> dict:
    results = {}
    for name, path in [("base", BASE), ("tuned", tuned)]:
        out = f"/vol/results/real_general_{name}.json"
        subprocess.run(["python", "-m", "competition.ft_agent.real_general_eval", "--model", path, "--n", str(n),
                        "--output-json", out], cwd="/repo", check=True)
        results[name] = json.loads(Path(out).read_text())
    vol.commit()
    return results


@app.local_entrypoint()
def real_general(n: int = 100):
    OUT.mkdir(parents=True, exist_ok=True)
    res = run_real_general.remote(n=n)
    (OUT / "ft_toolguard_real_general_eval.json").write_text(json.dumps(res, indent=2))
    print("REAL_GENERAL", json.dumps(res))
