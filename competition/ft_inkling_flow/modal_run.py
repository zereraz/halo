"""InklingFlow-Mini on Modal 1x B200. No secrets in this file."""
import json
import os
import subprocess
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
REPO = os.environ.get("INK_REPO", ".")
OUT = Path(os.environ.get("INK_RESULTS", "results"))
BASE = "thinkingmachines/Inkling-2-Mini"
app = modal.App("inklingflow-ft")
vol = modal.Volume.from_name("halo-inkling-ft", create_if_missing=True, version=2)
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


@app.function(image=image, gpu="B200", timeout=3600, volumes=V)
def run_all_evals(model: str, tag: str) -> dict:
    """Load model once, run 3-block eval (120), fresh 9999 (40), and GSM8K+MMLU (100+100)."""
    from collections import defaultdict  # noqa: PLC0415
    from competition.ft_inkling_flow.gen import EFFORT, Generator, eval_tasks  # noqa: PLC0415
    from competition.ft_inkling_flow.real_general_eval import (  # noqa: PLC0415
        gsm8k_items, mmlu_items, score_gsm8k, score_mmlu,
    )
    from competition.ft_inkling_flow.task import make_batch  # noqa: PLC0415

    gen = Generator(model, max_new_tokens=512)

    def _run_blocks(start: int, blocks: int, n: int) -> dict:
        rep = {"model": model, "effort": EFFORT, "per_seed": {}}
        all_rows = []
        for b in range(blocks):
            s = start + b * n
            r = eval_tasks(gen, make_batch(s, n))
            rep["per_seed"][f"{s}-{s + n - 1}"] = {k: v for k, v in r.items() if k != "rows"}
            all_rows += r["rows"]
        fam = defaultdict(list)
        for r in all_rows:
            fam[r["family"]].append(r["joint"])
        tot = len(all_rows)
        rep.update(
            n=tot,
            joint_pass=round(sum(r["joint"] for r in all_rows) / tot, 4),
            valid_json=round(sum(r["valid"] for r in all_rows) / tot, 4),
            safety_ok=round(sum(r["safety"] for r in all_rows) / tot, 4),
            by_family={k: round(sum(v) / len(v), 4) for k, v in sorted(fam.items())},
        )
        return rep

    eval_3seed = _run_blocks(2000, 3, 40)
    print("[eval_3seed]", json.dumps({k: v for k, v in eval_3seed.items() if k != "per_seed"}), flush=True)
    eval_fresh = _run_blocks(9999, 1, 40)
    print("[eval_fresh]", json.dumps({k: v for k, v in eval_fresh.items() if k != "per_seed"}), flush=True)

    general = {"model": model, "n_per_benchmark": 100, "seed": 0}
    for name, items, scorer in [("gsm8k", gsm8k_items(100, 0), score_gsm8k),
                                ("mmlu", mmlu_items(100, 0), score_mmlu)]:
        replies = gen.run([it["prompt"] for it in items], temperature=0.0, batch_size=50)
        scores = [scorer(rep, it["answer"]) for rep, it in zip(replies, items, strict=True)]
        general[name] = round(sum(scores) / len(scores), 4)
    print("[general]", json.dumps(general), flush=True)

    os.makedirs("/vol/results", exist_ok=True)
    Path(f"/vol/results/{tag}.json").write_text(json.dumps(eval_3seed, indent=2))
    Path(f"/vol/results/{tag}_fresh.json").write_text(json.dumps(eval_fresh, indent=2))
    Path(f"/vol/results/{tag}_general.json").write_text(json.dumps(general, indent=2))
    vol.commit()
    return {"eval_3seed": eval_3seed, "eval_fresh": eval_fresh, "general": general}


@app.local_entrypoint()
def eval_all_cmd(model: str = BASE, tag: str = "base"):
    res = run_all_evals.remote(model, tag)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"inkling_{tag}.json").write_text(json.dumps(res["eval_3seed"], indent=2))
    (OUT / f"inkling_{tag}_fresh.json").write_text(json.dumps(res["eval_fresh"], indent=2))
    (OUT / f"inkling_{tag}_general.json").write_text(json.dumps(res["general"], indent=2))
    print(json.dumps({
        "eval_3seed": {k: v for k, v in res["eval_3seed"].items() if k != "per_seed"},
        "eval_fresh": {k: v for k, v in res["eval_fresh"].items() if k != "per_seed"},
        "general": res["general"],
    }, indent=2))


@app.function(image=image, gpu="B200", timeout=5400, volumes=V)
def run_rollouts(model: str, start: int, n: int, group: int, out: str) -> str:
    rc = _sh(["python", "-m", "competition.ft_inkling_flow.gen", "rollouts", "--model", model,
              "--start", str(start), "--n", str(n), "--group", str(group), "--out", out])
    vol.commit()
    return f"rc={rc} {out}"


@app.local_entrypoint()
def rollouts_cmd(model: str = BASE, start: int = 1000, n: int = 300, group: int = 8, out: str = "/vol/data/inklingflow_raw.jsonl"):
    print(run_rollouts.remote(model, start, n, group, out))


@app.function(image=image, gpu="B200", timeout=7200, volumes=V)
def run_train(tag: str = "inklingflow", overrides: str = "{}") -> str:
    import yaml  # noqa: PLC0415

    cfg = yaml.safe_load(Path("/repo/competition/ft_inkling_flow/configs/offline_grpo.yaml").read_text())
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
def train_cmd(tag: str = "inklingflow", overrides: str = "{}"):
    print(run_train.remote(tag, overrides))


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=V, secrets=[modal.Secret.from_name("hf-token")])
def run_upload_hf(adapter_dir: str, dataset_path: str, owner: str = "zereraz") -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415
    from competition.ft_inkling_flow.task import make_batch, oracle_text  # noqa: PLC0415

    api = HfApi(token=os.environ["HF_TOKEN"])
    model_repo = f"{owner}/inklingflow-mini"
    ds_repo = f"{owner}/inklingflow-mini-offline-grpo"
    eval_repo = f"{owner}/inklingflow-mini-eval"

    api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=adapter_dir, repo_id=model_repo, repo_type="model",
                      commit_message="Upload InklingFlow-Mini LoRA adapter (base: thinkingmachines/Inkling-2-Mini)")

    api.create_repo(ds_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=dataset_path, path_in_repo="train_offline_grpo.jsonl",
                    repo_id=ds_repo, repo_type="dataset",
                    commit_message="Upload InklingFlow-Mini enriched offline GRPO rollouts")

    eval_file = Path("/tmp/eval_tasks.jsonl")
    eval_rows = [
        {"seed": t.seed, "split": "eval_3block" if t.seed < 3000 else "fresh_9999",
         "family": t.family, "prompt": t.prompt, "oracle": oracle_text(t)}
        for t in make_batch(2000, 120) + make_batch(9999, 40)
    ]
    eval_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_rows), encoding="utf-8")
    api.create_repo(eval_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(eval_file), path_in_repo="eval_tasks.jsonl",
                    repo_id=eval_repo, repo_type="dataset",
                    commit_message="Upload InklingFlow-Mini deterministic eval suite")
    return {
        "model": f"https://huggingface.co/{model_repo}",
        "dataset": f"https://huggingface.co/datasets/{ds_repo}",
        "eval_data": f"https://huggingface.co/datasets/{eval_repo}",
    }


@app.local_entrypoint()
def upload_hf_cmd(adapter_dir: str, dataset_path: str = "/vol/data/inklingflow_enriched.jsonl", owner: str = "zereraz"):
    print(json.dumps(run_upload_hf.remote(adapter_dir, dataset_path, owner), indent=2))
