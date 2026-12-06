"""GemmaSQL stages on Modal, one B200 each. No secrets in this file.

    modal run competition/ft_sql/modal_run.py::eval_model --model google/gemma-4-26B-A4B-it --tag base
"""

import json
import os
import subprocess
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
REPO = os.environ.get("GS_REPO", ".")
OUT = Path(os.environ.get("GS_RESULTS", "results"))
BASE = "google/gemma-4-26B-A4B-it"

app = modal.App("gemmasql")
vol = modal.Volume.from_name("halo-gemma-ft", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/repo", "HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(REPO, "/repo", copy=False, ignore=[".git", "**/__pycache__", "**/.venv"])
)
VOL = {"/vol": vol}


@app.function(image=image, gpu="B200", timeout=3000, volumes=VOL)
def run_eval(model: str, seeds: str, num_tasks: int, tag: str, general: bool = False) -> dict:
    os.makedirs("/vol/results", exist_ok=True)
    out = f"/vol/results/{tag}.json"
    cmd = ["python", "-m", "competition.ft_sql.eval_suite", "--model", model, "--seeds", seeds, "--num-tasks", str(num_tasks),
           "--output-json", out, "--dump-replies", f"/vol/results/{tag}_replies.jsonl"] + (["--general"] if general else [])
    subprocess.run(cmd, cwd="/repo", check=True)
    vol.commit()
    return json.loads(Path(out).read_text())


@app.local_entrypoint()
def eval_model(model: str = BASE, seeds: str = "2000,2001,2002", num_tasks: int = 40, tag: str = "base", general: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    res = run_eval.remote(model, seeds, num_tasks, tag, general)
    (OUT / f"gs_{tag}.json").write_text(json.dumps(res, indent=2))
    print("RESULT", tag, json.dumps({k: v for k, v in res.items() if k != "per_seed"}))
