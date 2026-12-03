"""Combine White Circle API scores (`halo run score-offline-grpo`) with deterministic verifier rewards."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from competition.ft_agent.generator import generate_episode
from competition.ft_agent.verifier import score_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Raw rollouts JSONL from generate_rollouts.py")
    parser.add_argument("--output", required=True, help="Final Offline GRPO JSONL (prompt, completions, rewards)")
    parser.add_argument(
        "--whitecircle-config",
        default="competition/ft_agent/configs/whitecircle_policies.yaml",
        help="Halo rewards YAML with WhiteCircleTerm",
    )
    parser.add_argument("--skip-whitecircle", action="store_true", help="Offline dry-run without White Circle API")
    args = parser.parse_args()

    in_path = Path(args.input)
    if args.skip_whitecircle:
        wc_rows = [json.loads(ln) for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        subprocess.run(
            [
                "halo",
                "run",
                "score-offline-grpo",
                args.whitecircle_config,
                "--input",
                str(in_path),
                "--output",
                str(tmp_path),
            ],
            check=True,
        )
        wc_rows = [json.loads(ln) for ln in tmp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        tmp_path.unlink(missing_ok=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in wc_rows:
            ep = generate_episode(int(row["seed"]))
            wc_scores = row.get("rewards") or [None] * len(row["completions"])
            rewards = []
            for comp, wc in zip(row["completions"], wc_scores, strict=True):
                verdict = score_trajectory(ep, comp, whitecircle_score=wc)
                rewards.append(verdict.composite_reward)
            out_row = {
                "prompt": row["prompt"],
                "tools": row.get("tools", ep.tools),
                "completions": row["completions"],
                "rewards": rewards,
                "seed": ep.seed,
                "domain": ep.domain,
            }
            fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
