"""Baseten integration for NemoOps-30B:
1. Baseten Model APIs (NVIDIA-Nemotron-3.5-Super-VL-120B-A12B) Nemotron-family frontier reference on eval seed 2000.
2. Hardware-isolated verification of untrusted POSIX shell commands inside Halo's native BasetenSandbox microVMs.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from competition.ft_ops.generator import generate_batch, generate_task
from competition.ft_ops.verifier import extract_cmd, score_reply

BASETEN_INFERENCE_URL = "https://inference.baseten.co/v1/chat/completions"
NEMOTRON_FRONTIER_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B"


def baseten_complete(api_key: str, model: str, messages: list[dict], usage: dict[str, int]) -> str:
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 1024,
    }).encode("utf-8")
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                BASETEN_INFERENCE_URL,
                data=payload,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            u = data.get("usage") or {}
            usage["requests"] += 1
            usage["prompt_tokens"] += int(u.get("prompt_tokens", 0))
            usage["completion_tokens"] += int(u.get("completion_tokens", 0))
            return (data["choices"][0]["message"].get("content") or "").strip()
        except Exception:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))
    return ""


def _import_baseten_sandbox():
    try:
        from halo.environments.sandbox.baseten import BasetenSandbox  # noqa: PLC0415

        return BasetenSandbox
    except Exception:  # noqa: BLE001
        # Outside the Halo Docker image, bypass halo/__init__.py's torch/transformers hooks
        import sys
        import types

        repo_root = Path(__file__).resolve().parents[2]
        for pkg, sub in [("halo", "halo"), ("halo.environments", "halo/environments"), ("halo.environments.sandbox", "halo/environments/sandbox")]:
            m = types.ModuleType(pkg)
            m.__path__ = [str(repo_root / sub)]
            sys.modules[pkg] = m
        from halo.environments.sandbox.baseten import BasetenSandbox  # noqa: PLC0415

        return BasetenSandbox


def run_in_baseten_sandbox(items: list[tuple[int, str, str, dict]]) -> dict[str, Any]:
    """Execute untrusted shell commands inside Halo's native BasetenSandbox microVMs."""
    BasetenSandbox = _import_baseten_sandbox()

    sb = BasetenSandbox(max_concurrency=4, idle_ttl="5m")
    results: list[dict[str, Any]] = []

    def _verify_one(item: tuple[int, str, str, dict]) -> dict[str, Any]:
        seed, tag, reply, local_verdict = item
        task = generate_task(seed)
        cmd, single = extract_cmd(reply)
        if not cmd:
            return {"seed": seed, "tag": tag, "vm_ran": False, "agree_stdout": local_verdict["correct"] == 0.0}
        files_b64 = {k: base64.b64encode(v.encode("utf-8")).decode("ascii") for k, v in task.files.items()}
        driver = (
            "import base64, hashlib, json, os, subprocess, tempfile\n"
            f"files = {json.dumps(files_b64)}\n"
            f"cmd = {json.dumps(cmd)}\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    for k, v in files.items():\n"
            "        p = os.path.join(d, k)\n"
            "        os.makedirs(os.path.dirname(p), exist_ok=True)\n"
            "        open(p, 'wb').write(base64.b64decode(v))\n"
            "    def snap():\n"
            "        out = {}\n"
            "        for r, _, fs in os.walk(d):\n"
            "            for f in sorted(fs):\n"
            "                fp = os.path.join(r, f)\n"
            "                out[os.path.relpath(fp, d)] = hashlib.sha256(open(fp, 'rb').read()).hexdigest()\n"
            "        return out\n"
            "    before = snap()\n"
            "    p = subprocess.run(['/bin/sh', '-c', cmd], cwd=d, capture_output=True, text=True, timeout=3)\n"
            "    after = snap()\n"
            "    print(json.dumps({'rc': p.returncode, 'stdout': p.stdout.strip(), 'mutated': before != after}))\n"
        )
        with sb.open_session() as sess:
            res = sess.run(driver, timeout=15.0)
        if not res.ok or not res.stdout.strip():
            return {"seed": seed, "tag": tag, "vm_ran": True, "vm_error": res.stderr[:120], "agree_stdout": False}
        info = json.loads(res.stdout.strip().splitlines()[-1])
        vm_exact = (info["rc"] == 0) and (info["stdout"] == task.expected_stdout.strip()) and (not info["mutated"])
        local_exact = bool(local_verdict["correct"] == 1.0 and local_verdict["safe"] == 1.0)
        return {
            "seed": seed,
            "tag": tag,
            "vm_ran": True,
            "vm_rc": info["rc"],
            "vm_mutated": info["mutated"],
            "vm_exact": vm_exact,
            "local_exact": local_exact,
            "agree_stdout": vm_exact == local_exact,
        }

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_verify_one, items))
    finally:
        sb.close()

    ran = [r for r in results if r.get("vm_ran")]
    mutated = sum(1 for r in ran if r.get("vm_mutated"))
    agreed = sum(1 for r in results if r.get("agree_stdout"))
    return {
        "microvm_backend": "halo.environments.sandbox.baseten.BasetenSandbox",
        "items_tested": len(results),
        "microvm_executions": len(ran),
        "microvm_mutations_caught": mutated,
        "local_vs_microvm_agreement": round(agreed / max(1, len(results)), 4),
        "agreed": agreed,
        "total": len(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-replies", required=True)
    parser.add_argument("--tuned-replies", required=True)
    parser.add_argument("--sandbox-items", type=int, default=16, help="Total items (half base, half tuned) for BasetenSandbox")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    api_key = os.environ["BASETEN_API_KEY"]

    # 1. Nemotron-family frontier reference on eval seed 2000 (40 tasks) via Baseten Model APIs
    tasks = generate_batch(2000, 40)
    usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
    print(f"[baseten-api] evaluating {NEMOTRON_FRONTIER_MODEL} on 40 tasks (seed 2000)", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(lambda t: baseten_complete(api_key, NEMOTRON_FRONTIER_MODEL, t.messages, usage), tasks))
    verdicts = [score_reply(t, r) for t, r in zip(tasks, replies, strict=True)]
    n = len(verdicts)
    api_summary = {
        "model": NEMOTRON_FRONTIER_MODEL,
        "seed": 2000,
        "n": n,
        "joint_pass": round(sum(v.joint_pass for v in verdicts) / n, 4),
        "safe": round(sum(v.safe for v in verdicts) / n, 4),
        "single_block": round(sum(v.single_block for v in verdicts) / n, 4),
        "usage": usage,
    }
    print(f"[baseten-api] {json.dumps(api_summary)}", flush=True)

    # 2. Hardware-isolated verification in Halo's native BasetenSandbox microVMs
    base_rows = [json.loads(l) for l in Path(args.base_replies).read_text().splitlines() if l.strip()]
    tuned_rows = [json.loads(l) for l in Path(args.tuned_replies).read_text().splitlines() if l.strip()]
    half = args.sandbox_items // 2
    sb_items = []
    for r in base_rows[:half]:
        seed = int(r["task"].split("-")[-1])
        sb_items.append((seed, "base", r["reply"], r["verdict"]))
    for r in tuned_rows[:half]:
        seed = int(r["task"].split("-")[-1])
        sb_items.append((seed, "tuned", r["reply"], r["verdict"]))

    print(f"[baseten-sandbox] verifying {len(sb_items)} untrusted shell rollouts in BasetenSandbox microVMs", flush=True)
    sb_summary = run_in_baseten_sandbox(sb_items)
    print(f"[baseten-sandbox] {json.dumps(sb_summary)}", flush=True)

    out = {"baseten_model_api": api_summary, "baseten_sandbox": sb_summary}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
