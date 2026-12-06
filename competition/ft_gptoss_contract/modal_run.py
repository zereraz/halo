"""OSSContract on Modal 1x B200. No secrets in this file.

  modal run competition/ft_gptoss_contract/modal_run.py::eval_cmd --model unsloth/gpt-oss-20b-BF16 --tag base
"""
import json
import os
import subprocess
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
REPO = os.environ.get("OSSC_REPO", ".")
OUT = Path(os.environ.get("OSSC_RESULTS", "results"))
BASE = "unsloth/gpt-oss-20b-BF16"
app = modal.App("osscontract-ft")
vol = modal.Volume.from_name("halo-gptoss-ft", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/repo", "HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO, "/repo", copy=False, ignore=[".git", "**/__pycache__", "**/.venv"])
)
V = {"/vol": vol}


def _sh(cmd: list[str]) -> int:
    print("[modal]", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd="/repo").returncode


@app.function(image=image, gpu="B200", timeout=3000, volumes=V)
def run_eval(model: str, start: int, blocks: int, n: int, tag: str) -> dict:
    out = f"/vol/results/{tag}.json"
    rc = _sh(["python", "-m", "competition.ft_gptoss_contract.gen", "eval", "--model", model, "--start", str(start),
              "--blocks", str(blocks), "--n", str(n), "--out", out])
    vol.commit()
    return json.loads(Path(out).read_text()) if Path(out).exists() else {"error": f"rc={rc}"}


@app.local_entrypoint()
def eval_cmd(model: str = BASE, start: int = 2000, blocks: int = 3, n: int = 40, tag: str = "base"):
    res = run_eval.remote(model, start, blocks, n, tag)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ossc_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_seed"}, indent=1))


@app.function(image=image, gpu="B200", timeout=5400, volumes=V)
def run_rollouts(model: str, n: int, group: int, out: str) -> str:
    rc = _sh(["python", "-m", "competition.ft_gptoss_contract.gen", "rollouts", "--model", model, "--n", str(n),
              "--group", str(group), "--out", out])
    vol.commit()
    return f"rc={rc} {out}"


@app.local_entrypoint()
def rollouts_cmd(model: str = BASE, n: int = 300, group: int = 8, out: str = "/vol/data/ossc_rollouts.jsonl"):
    print(run_rollouts.remote(model, n, group, out))


@app.function(image=image, gpu="B200", timeout=5400, volumes=V)
def run_train(tag: str, overrides: str = "{}") -> str:
    import yaml

    cfg = yaml.safe_load(Path("/repo/competition/ft_gptoss_contract/configs/offline_grpo.yaml").read_text())
    cfg.update(json.loads(overrides))
    cfg["output_dir"] = f"/vol/ckpt/{tag}"
    Path("/tmp/run.yaml").write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    rc = subprocess.run(["python", "scripts/training/grpo/offline.py", "/tmp/run.yaml"], cwd="/repo", env=env).returncode
    vol.commit()
    listing = subprocess.run(["bash", "-c", f"find /vol/ckpt/{tag} -maxdepth 2 | head -40"], capture_output=True,
                             text=True).stdout
    return f"rc={rc}\n{listing}"


@app.local_entrypoint()
def train_cmd(tag: str = "ossc", overrides: str = "{}"):
    print(run_train.remote(tag, overrides))


@app.function(image=image, gpu="B200", timeout=3000, volumes=V)
def run_merge_eval(adapter: str, tag: str, start: int, blocks: int, n: int) -> dict:
    """Merge the LoRA adapter into the BF16 base on the volume, then run the same eval."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged = f"/vol/ckpt/{tag}-merged"
    if not Path(merged).exists():
        tok = AutoTokenizer.from_pretrained(BASE)
        m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
        m.save_pretrained(merged)
        tok.save_pretrained(merged)
        vol.commit()
    return run_eval.local(merged, start, blocks, n, tag)


@app.local_entrypoint()
def merge_eval_cmd(adapter: str, tag: str = "trained", start: int = 2000, blocks: int = 3, n: int = 40):
    res = run_merge_eval.remote(adapter, tag, start, blocks, n)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ossc_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_seed"}, indent=1))
