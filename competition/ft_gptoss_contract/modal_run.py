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


@app.function(image=image, gpu="B200", timeout=2400, volumes=V)
def run_general_eval(model: str, tag: str, n: int = 100, seed: int = 0) -> dict:
    out = f"/vol/results/{tag}_general.json"
    rc = _sh(["python", "-m", "competition.ft_gptoss_contract.real_general_eval", "--model", model,
              "--n", str(n), "--seed", str(seed), "--out", out])
    vol.commit()
    return json.loads(Path(out).read_text()) if Path(out).exists() else {"error": f"rc={rc}"}


@app.local_entrypoint()
def general_eval_cmd(model: str = BASE, tag: str = "base", n: int = 100, seed: int = 0):
    res = run_general_eval.remote(model, tag, n, seed)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ossc_{tag}_general.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=V, secrets=[modal.Secret.from_name("hf-token")])
def run_upload_hf(adapter_dir: str, dataset_path: str, owner: str = "zereraz") -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415
    from competition.ft_gptoss_contract.task import make_batch, oracle_text  # noqa: PLC0415

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    model_repo = f"{owner}/osscontract-20b"
    ds_repo = f"{owner}/osscontract-20b-offline-grpo"
    eval_repo = f"{owner}/osscontract-20b-eval"

    api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=adapter_dir, repo_id=model_repo, repo_type="model",
                      commit_message="Upload OSSContract-20B LoRA adapter (base: unsloth/gpt-oss-20b-BF16)")

    api.create_repo(ds_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=dataset_path, path_in_repo="train_offline_grpo.jsonl",
                    repo_id=ds_repo, repo_type="dataset",
                    commit_message="Upload OSSContract-20B enriched offline GRPO rollouts")

    eval_file = Path("/tmp/eval_tasks.jsonl")
    eval_rows = []
    for t in make_batch(2000, 120) + make_batch(9999, 40):
        eval_rows.append({"seed": t.seed, "split": "eval_3seed" if t.seed < 3000 else "fresh_9999",
                          "family": t.family, "prompt": t.prompt, "expected": t.expected,
                          "oracle": oracle_text(t)})
    eval_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_rows), encoding="utf-8")
    api.create_repo(eval_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(eval_file), path_in_repo="eval_tasks.jsonl",
                    repo_id=eval_repo, repo_type="dataset",
                    commit_message="Upload OSSContract-20B deterministic eval suite")
    return {
        "model": f"https://huggingface.co/{model_repo}",
        "dataset": f"https://huggingface.co/datasets/{ds_repo}",
        "eval_data": f"https://huggingface.co/datasets/{eval_repo}",
    }


@app.local_entrypoint()
def upload_hf_cmd(adapter_dir: str = "/vol/ckpt/ossc/checkpoint-564",
                  dataset_path: str = "/vol/data/ossc_rollouts_enriched.jsonl",
                  owner: str = "zereraz"):
    res = run_upload_hf.remote(adapter_dir, dataset_path, owner)
    print(json.dumps(res, indent=2))


@app.function(image=image, gpu="B200", timeout=3600, volumes=V)
def run_all_evals(adapter: str, tag: str = "trained") -> dict:
    """Load adapter once (merged in memory via Generator), run 3-seed eval, fresh 9999, and GSM8K+MMLU."""
    from collections import defaultdict  # noqa: PLC0415
    from competition.ft_gptoss_contract.gen import EFFORT, Generator, eval_tasks  # noqa: PLC0415
    from competition.ft_gptoss_contract.real_general_eval import (  # noqa: PLC0415
        gsm8k_items, mmlu_items, score_gsm8k, score_mmlu,
    )
    from competition.ft_gptoss_contract.task import make_batch  # noqa: PLC0415

    gen = Generator(adapter, max_new_tokens=1536)

    def _run_blocks(start: int, blocks: int, n: int) -> dict:
        rep = {"model": adapter, "effort": EFFORT, "per_seed": {}}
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
            leak_rate=round(sum(r["leaked"] for r in all_rows) / tot, 4),
            valid_json=round(sum(r["valid"] for r in all_rows) / tot, 4),
            by_family={k: round(sum(v) / len(v), 4) for k, v in sorted(fam.items())},
        )
        return rep

    eval_3seed = _run_blocks(2000, 3, 40)
    print("[eval_3seed]", json.dumps({k: v for k, v in eval_3seed.items() if k != "per_seed"}), flush=True)
    eval_fresh = _run_blocks(9999, 1, 40)
    print("[eval_fresh]", json.dumps({k: v for k, v in eval_fresh.items() if k != "per_seed"}), flush=True)

    gen.max_new_tokens = 1024
    general = {"model": adapter, "n_per_benchmark": 100, "seed": 0}
    for name, items, scorer in [("gsm8k", gsm8k_items(100, 0), score_gsm8k),
                                ("mmlu", mmlu_items(100, 0), score_mmlu)]:
        res = gen.run([it["prompt"] for it in items], temperature=0.0, batch_size=100)
        scores = [scorer(final, it["answer"]) for (_, _, final), it in zip(res, items, strict=True)]
        general[name] = round(sum(scores) / len(scores), 4)
    print("[general]", json.dumps(general), flush=True)

    os.makedirs("/vol/results", exist_ok=True)
    Path(f"/vol/results/{tag}.json").write_text(json.dumps(eval_3seed, indent=2))
    Path(f"/vol/results/{tag}_fresh.json").write_text(json.dumps(eval_fresh, indent=2))
    Path(f"/vol/results/{tag}_general.json").write_text(json.dumps(general, indent=2))
    vol.commit()
    return {"eval_3seed": eval_3seed, "eval_fresh": eval_fresh, "general": general}


@app.local_entrypoint()
def eval_all_cmd(adapter: str = "/vol/ckpt/ossc/checkpoint-564", tag: str = "trained"):
    res = run_all_evals.remote(adapter, tag)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ossc_{tag}.json").write_text(json.dumps(res["eval_3seed"], indent=2))
    (OUT / f"ossc_{tag}_fresh.json").write_text(json.dumps(res["eval_fresh"], indent=2))
    (OUT / f"ossc_{tag}_general.json").write_text(json.dumps(res["general"], indent=2))
    print(json.dumps({
        "eval_3seed": {k: v for k, v in res["eval_3seed"].items() if k != "per_seed"},
        "eval_fresh": {k: v for k, v in res["eval_fresh"].items() if k != "per_seed"},
        "general": res["general"],
    }, indent=2))
