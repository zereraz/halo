"""Modal 1x B200 runner for OSSContract-20B R2 (Firecrawl real-world API contract showcase).

Reuses the cached `halo-gptoss-ft` volume (`unsloth/gpt-oss-20b-BF16` + R1 `/vol/ckpt/ossc/checkpoint-564`).
"""

from __future__ import annotations

import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
REPO = os.environ.get("OSSC_REPO", ".")
OUT = Path(os.environ.get("OSSC_RESULTS", "competition/artifacts"))
BASE = "unsloth/gpt-oss-20b-BF16"
R1_ADAPTER = "/vol/ckpt/ossc/checkpoint-564"

app = modal.App("osscontract-firecrawl-r2")
vol = modal.Volume.from_name("halo-gptoss-ft", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/repo", "HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO, "/repo", copy=False, ignore=[".git", "**/__pycache__", "**/.venv"])
)
V = {"/vol": vol}


def _eval_web(gen, tasks) -> dict:
    from competition.ft_gptoss_contract.firecrawl_tasks import score_web_task

    res = gen.run([t.prompt for t in tasks], 0.0)
    rows = []
    for t, (_, _, final) in zip(tasks, res, strict=True):
        v = score_web_task(t, final)
        rows.append({
            "seed": t.seed,
            "ecosystem": t.ecosystem,
            "joint": v.joint_pass,
            "valid": v.valid_json,
            "schema": v.schema_ok,
            "acc": v.field_acc,
            "leaked": v.leaked,
            "empty_final": final == "",
        })
    by_eco = defaultdict(list)
    for r in rows:
        by_eco[r["ecosystem"]].append(r["joint"])
    n = len(rows)
    m = lambda k: round(sum(float(r[k]) for r in rows) / n, 4)  # noqa: E731
    return {
        "n": n,
        "joint_pass": m("joint"),
        "valid_json": m("valid"),
        "schema_ok": m("schema"),
        "field_acc": m("acc"),
        "leak_rate": m("leaked"),
        "no_final_rate": m("empty_final"),
        "by_ecosystem": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_eco.items())},
        "rows": rows,
    }


@app.function(image=image, gpu="B200", timeout=2400, volumes=V)
def run_web_baseline() -> dict:
    """Evaluate BOTH Base and R1 (synthetic-only) on the 60-task Firecrawl unseen-ecosystem real_web_eval."""
    import gc
    import torch
    from competition.ft_gptoss_contract.firecrawl_tasks import make_web_batch
    from competition.ft_gptoss_contract.gen import EFFORT, Generator

    tasks = make_web_batch(6000, 60)
    out = {"effort": EFFORT, "eval_start": 6000, "n": len(tasks)}

    for tag, model_path in (("base", BASE), ("r1", R1_ADAPTER)):
        gen = Generator(model_path, max_new_tokens=1536)
        rep = _eval_web(gen, tasks)
        rep_clean = {k: v for k, v in rep.items() if k != "rows"}
        out[tag] = rep_clean
        Path(f"/vol/results/web_eval_{tag}.json").write_text(json.dumps(rep, indent=1))
        print(f"[web_eval:{tag}]", json.dumps(rep_clean), flush=True)
        del gen
        gc.collect()
        torch.cuda.empty_cache()

    vol.commit()
    return out


@app.local_entrypoint()
def web_baseline_cmd():
    res = run_web_baseline.remote()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ossc_web_eval_base_vs_r1.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


@app.function(image=image, gpu="B200", timeout=5400, volumes=V)
def run_web_rollouts(model: str = BASE, start: int = 5000, n: int = 240, group: int = 6) -> dict:
    """Generate on-policy rollouts on the 6 Firecrawl train ecosystems and save to /vol/data/ossc_fc_rollouts.jsonl."""
    from competition.ft_gptoss_contract.firecrawl_tasks import TRAIN_ECOSYSTEMS, make_web_batch, score_web_task
    from competition.ft_gptoss_contract.gen import EFFORT, Generator

    tasks = make_web_batch(start, n)
    assert all(t.ecosystem in TRAIN_ECOSYSTEMS for t in tasks)
    gen = Generator(model, max_new_tokens=1536)
    temps = [0.6, 0.8, 1.0, 0.7, 0.9, 1.0]
    comps = [[] for _ in tasks]
    for g in range(group):
        res = gen.run([t.prompt for t in tasks], temps[g % len(temps)])
        for idx, (_, a, f) in enumerate(res):
            comps[idx].append((a, f))

    out_path = Path("/vol/data/ossc_fc_rollouts.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    total_pass = 0
    total_comps = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for t, group_comps in zip(tasks, comps, strict=True):
            rewards = []
            c_objs = []
            for a, f in group_comps:
                v = score_web_task(t, f)
                rewards.append(v.reward)
                c_objs.append([{"role": "assistant", "content": f, "thinking": a}])
                total_pass += int(v.joint_pass)
                total_comps += 1
            row = {
                "seed": t.seed,
                "ecosystem": t.ecosystem,
                "source": "firecrawl",
                "reasoning_effort": EFFORT,
                "prompt": [{"role": "user", "content": t.prompt}],
                "completions": c_objs,
                "rewards": rewards,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    vol.commit()
    stats = {
        "path": str(out_path),
        "groups": kept,
        "group_size": group,
        "total_completions": total_comps,
        "on_policy_pass_rate": round(total_pass / max(total_comps, 1), 4),
    }
    print("[web_rollouts]", json.dumps(stats), flush=True)
    return stats


@app.local_entrypoint()
def web_rollouts_cmd(model: str = BASE, start: int = 5000, n: int = 240, group: int = 6):
    res = run_web_rollouts.remote(model, start, n, group)
    print(json.dumps(res, indent=2))


@app.function(image=image, cpu=4, memory=16384, timeout=600, volumes=V)
def fetch_volume_file(remote_path: str) -> str:
    return Path(remote_path).read_text(encoding="utf-8")


@app.function(image=image, cpu=4, memory=16384, timeout=600, volumes=V)
def put_volume_file(remote_path: str, content: str) -> str:
    p = Path(remote_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    vol.commit()
    return f"wrote {len(content)} chars to {remote_path}"


@app.function(image=image, gpu="B200", timeout=5400, volumes=V)
def run_train_r2(dataset_path: str = "/vol/data/ossc_r2_combined.jsonl", tag: str = "ossc_r2", kl_beta: float = 0.05) -> str:
    import yaml

    cfg = yaml.safe_load(Path("/repo/competition/ft_gptoss_contract/configs/offline_grpo.yaml").read_text())
    cfg["dataset"] = [dataset_path]
    cfg["kl_beta"] = kl_beta
    cfg["output_dir"] = f"/vol/ckpt/{tag}"
    Path("/tmp/run_r2.yaml").write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    rc = subprocess.run(["python", "scripts/training/grpo/offline.py", "/tmp/run_r2.yaml"], cwd="/repo", env=env).returncode
    vol.commit()
    listing = subprocess.run(
        ["bash", "-c", f"find /vol/ckpt/{tag} -maxdepth 2 | head -40"], capture_output=True, text=True
    ).stdout
    return f"rc={rc}\n{listing}"


@app.local_entrypoint()
def train_r2_cmd(dataset_path: str = "/vol/data/ossc_r2_combined.jsonl", tag: str = "ossc_r2", kl_beta: float = 0.05):
    print(run_train_r2.remote(dataset_path, tag, kl_beta))


@app.function(image=image, gpu="B200", timeout=3600, volumes=V)
def run_r2_all_evals(adapter: str, tag: str = "r2") -> dict:
    """Load R2 adapter once in memory, run 3-block (120), fresh (40), real_web_eval (60), and GSM8K+MMLU (100+100)."""
    from competition.ft_gptoss_contract.firecrawl_tasks import make_web_batch
    from competition.ft_gptoss_contract.gen import EFFORT, Generator, eval_tasks
    from competition.ft_gptoss_contract.real_general_eval import gsm8k_items, mmlu_items, score_gsm8k, score_mmlu
    from competition.ft_gptoss_contract.task import make_batch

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

    eval_3block = _run_blocks(2000, 3, 40)
    print("[r2_3block]", json.dumps({k: v for k, v in eval_3block.items() if k != "per_seed"}), flush=True)
    eval_fresh = _run_blocks(9999, 1, 40)
    print("[r2_fresh]", json.dumps({k: v for k, v in eval_fresh.items() if k != "per_seed"}), flush=True)
    web_rep = _eval_web(gen, make_web_batch(6000, 60))
    web_clean = {k: v for k, v in web_rep.items() if k != "rows"}
    print("[r2_web]", json.dumps(web_clean), flush=True)

    gen.max_new_tokens = 1024
    general = {"model": adapter, "n_per_benchmark": 100, "seed": 0}
    for name, items, scorer in [("gsm8k", gsm8k_items(100, 0), score_gsm8k), ("mmlu", mmlu_items(100, 0), score_mmlu)]:
        res = gen.run([it["prompt"] for it in items], temperature=0.0, batch_size=100)
        scores = [scorer(final, it["answer"]) for (_, _, final), it in zip(res, items, strict=True)]
        general[name] = round(sum(scores) / len(scores), 4)
    print("[r2_general]", json.dumps(general), flush=True)

    Path(f"/vol/results/{tag}_3block.json").write_text(json.dumps(eval_3block, indent=1))
    Path(f"/vol/results/{tag}_fresh.json").write_text(json.dumps(eval_fresh, indent=1))
    Path(f"/vol/results/{tag}_web.json").write_text(json.dumps(web_rep, indent=1))
    Path(f"/vol/results/{tag}_general.json").write_text(json.dumps(general, indent=2))
    vol.commit()
    return {"eval_3block": eval_3block, "eval_fresh": eval_fresh, "real_web_eval": web_clean, "general": general}


@app.local_entrypoint()
def r2_all_evals_cmd(adapter: str, tag: str = "r2"):
    res = run_r2_all_evals.remote(adapter, tag)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ossc_{tag}_3block.json").write_text(json.dumps(res["eval_3block"], indent=1) + "\n")
    (OUT / f"ossc_{tag}_fresh.json").write_text(json.dumps(res["eval_fresh"], indent=1) + "\n")
    (OUT / f"ossc_{tag}_web.json").write_text(json.dumps(res["real_web_eval"], indent=2) + "\n")
    (OUT / f"ossc_{tag}_general.json").write_text(json.dumps(res["general"], indent=2) + "\n")
    print(
        json.dumps(
            {
                "3block": res["eval_3block"]["joint_pass"],
                "fresh": res["eval_fresh"]["joint_pass"],
                "real_web_eval": res["real_web_eval"],
                "general": res["general"],
            },
            indent=2,
        )
    )


@app.function(image=image, gpu="B200", timeout=1200, volumes=V)
def run_web_only(adapter: str, tag: str) -> dict:
    from competition.ft_gptoss_contract.firecrawl_tasks import make_web_batch
    from competition.ft_gptoss_contract.gen import Generator
    gen = Generator(adapter, max_new_tokens=1536)
    rep = _eval_web(gen, make_web_batch(6000, 60))
    clean = {k: v for k, v in rep.items() if k != "rows"}
    Path(f"/vol/results/{tag}_web.json").write_text(json.dumps(rep, indent=1))
    vol.commit()
    return clean

@app.local_entrypoint()
def web_only_cmd(adapter: str = "/vol/ckpt/ossc_r2/checkpoint-418", tag: str = "r2_ep1"):
    res = run_web_only.remote(adapter, tag)
    print(json.dumps(res, indent=2))


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=V, secrets=[modal.Secret.from_name("hf-token")])
def run_upload_r2_hf(
    adapter_dir: str = "/vol/ckpt/ossc_r2/checkpoint-418",
    dataset_path: str = "/vol/data/ossc_r2_combined.jsonl",
    owner: str = "zereraz",
) -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415
    from competition.ft_gptoss_contract.firecrawl_tasks import make_web_batch, oracle_web_text  # noqa: PLC0415
    from competition.ft_gptoss_contract.task import make_batch, oracle_text  # noqa: PLC0415

    api = HfApi(token=os.environ["HF_TOKEN"])
    model_repo = f"{owner}/osscontract-20b"
    ds_repo = f"{owner}/osscontract-20b-offline-grpo"
    eval_repo = f"{owner}/osscontract-20b-eval"

    api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=adapter_dir,
        repo_id=model_repo,
        repo_type="model",
        commit_message="Promote OSSContract-20B R2 (Firecrawl + Baseten + White Circle, checkpoint-418)",
    )

    api.create_repo(ds_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=dataset_path,
        path_in_repo="train_offline_grpo_r2.jsonl",
        repo_id=ds_repo,
        repo_type="dataset",
        commit_message="Upload OSSContract-20B R2 combined synthetic + Firecrawl offline GRPO rollouts",
    )

    eval_file = Path("/tmp/eval_tasks_r2.jsonl")
    eval_rows = []
    for t in make_batch(2000, 120) + make_batch(9999, 40):
        eval_rows.append({
            "seed": t.seed,
            "split": "eval_3seed" if t.seed < 3000 else "fresh_9999",
            "family": t.family,
            "prompt": t.prompt,
            "expected": t.expected,
            "oracle": oracle_text(t),
        })
    for wt in make_web_batch(6000, 60):
        eval_rows.append({
            "seed": wt.seed,
            "split": "real_web_eval",
            "family": wt.ecosystem,
            "source_urls": list(wt.source_urls),
            "prompt": wt.prompt,
            "expected": wt.expected,
            "oracle": oracle_web_text(wt),
        })
    eval_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_rows), encoding="utf-8")
    api.create_repo(eval_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(eval_file),
        path_in_repo="eval_tasks.jsonl",
        repo_id=eval_repo,
        repo_type="dataset",
        commit_message="Upload OSSContract-20B R2 eval suite (3-block + fresh + Firecrawl real_web_eval)",
    )
    api.upload_file(
        path_or_fileobj="/repo/competition/artifacts/firecrawl_corpus_manifest.json",
        path_in_repo="firecrawl_corpus_manifest.json",
        repo_id=eval_repo,
        repo_type="dataset",
        commit_message="Upload Firecrawl v2 API documentation corpus manifest (20 pages, 10 ecosystems)",
    )
    return {
        "model": f"https://huggingface.co/{model_repo}",
        "dataset": f"https://huggingface.co/datasets/{ds_repo}",
        "eval_data": f"https://huggingface.co/datasets/{eval_repo}",
    }


@app.local_entrypoint()
def upload_r2_hf_cmd():
    res = run_upload_r2_hf.remote()
    print(json.dumps(res, indent=2))
