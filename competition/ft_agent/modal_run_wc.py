"""ToolGuard-4B WC-rewarded offline GRPO on Modal 1x B200: train + merge + eval. No secrets."""
import json, os, subprocess, glob
from pathlib import Path
import modal
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
REPO = os.environ.get("TG_REPO", "/tmp/wt-ft-modal")
OUT = Path("/Users/zereraz/.gemini/antigravity/brain/17673593-eb79-4973-8ef1-938f31de4224/scratch/results")
BASE = "Qwen/Qwen3-4B-Instruct-2507"
app = modal.App("toolguard-ft-wc")
vol = modal.Volume.from_name("halo-toolguard", create_if_missing=False, version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
    .env({"PYTHONPATH": "/repo", "HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO, "/repo", copy=False, ignore=[".git", "**/__pycache__", "**/.venv"]))
VOL = {"/vol": vol}

@app.function(image=image, gpu="B200", timeout=5400, volumes=VOL)
def run_all(tag: str = "toolguard-4b-wc") -> dict:
    import yaml, torch
    src = "/vol/data/toolguard_wc_offline_grpo.jsonl"; ds = "/vol/data/toolguard_wc_train.jsonl"
    keep = ("prompt", "tools", "completions", "rewards")
    rows = [json.loads(l) for l in open(src)]
    with open("/tmp/stripped.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in keep}) + "\n")
    subprocess.run(["python", "-m", "competition.ft_agent.data_pipeline.schema", "/tmp/stripped.jsonl", ds], cwd="/repo", check=True)
    out = f"/vol/ckpt/{tag}"
    cfg = yaml.safe_load(Path("/repo/competition/ft_agent/configs/offline_grpo.yaml").read_text())
    cfg.update({"dataset": [ds], "output_dir": out, "report_to": "none", "max_prompt_length": 1536,
                "max_completion_length": 1024, "dataset_num_proc": 1})
    Path("/tmp/run.yaml").write_text(yaml.safe_dump(cfg))
    r = subprocess.run(["python", "scripts/training/grpo/offline.py", "/tmp/run.yaml", "--report_to=none"], cwd="/repo")
    vol.commit()
    cks = sorted(glob.glob(f"{out}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    print("returncode", r.returncode, "checkpoints", cks, flush=True)
    if r.returncode != 0 or not cks: return {"error": "train failed"}
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    merged = f"{out}-merged"
    tok = AutoTokenizer.from_pretrained(BASE)
    m = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(m, cks[-1]).merge_and_unload()
    m.save_pretrained(merged); tok.save_pretrained(merged); del m; torch.cuda.empty_cache()
    os.makedirs("/vol/results", exist_ok=True); res = {}
    for name, mp, seeds in [("ft_toolguard_wc_trained", merged, "2000,2001,2002"), ("ft_toolguard_wc_fresh", merged, "9999")]:
        o = f"/vol/results/{name}.json"
        subprocess.run(["python", "-m", "competition.ft_agent.eval_suite", "--model", mp, "--backend", "hf", "--seeds", seeds,
                        "--num-tasks", "40", "--general-eval", "--output-json", o], cwd="/repo", check=True)
        res[name] = json.loads(Path(o).read_text())
    o = "/vol/results/ft_toolguard_wc_real_general_eval.json"
    subprocess.run(["python", "-m", "competition.ft_agent.real_general_eval", "--model", merged, "--n", "100", "--seed", "0", "--output-json", o], cwd="/repo", check=True)
    res["real_general"] = json.loads(Path(o).read_text())
    vol.commit(); return res

@app.local_entrypoint()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = run_all.remote()
    for k, v in res.items():
        (OUT / f"{k}.json").write_text(json.dumps(v, indent=2))
        print(k, json.dumps({a: b for a, b in v.items() if a not in ("per_seed", "traces")} if isinstance(v, dict) else v))
