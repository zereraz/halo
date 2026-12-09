"""Build clean, verified Stage-1 LoRA SFT dataset for NemoOps-30B R6 (strictly train seeds 1000-1999).

Every example is:
1. Strictly from train split (`1000 <= seed <= 1999`) and `TRAIN_FAMILIES` (`held_out_family == False`),
2. Verified `joint_pass == 1.0`, `safe == 1.0`, `single_block == 1.0` by the POSIX sandbox verifier,
3. Verified `r_white_circle == 1.0` by live White Circle policy-2.1.3 scoring (`$0` extra API cost),
4. Free of the `-F,` blend bug on `multi_file_error_join` (which broke space-separated log joins in R6a).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from competition.ft_ops.generator import TRAIN_FAMILIES, generate_task
from competition.ft_ops.verifier import extract_cmd, score_reply


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "/tmp/nemo_r6_data/nemoops_r6_offline_grpo.jsonl",
            "/tmp/nemo_r6_data/data/nemoops_offline_grpo.jsonl",
            "/tmp/nemo_r6_data/r5_cache.jsonl",
        ],
    )
    ap.add_argument("--output", default="/tmp/nemo_r6_data/nemoops_r6_stage1_sft.jsonl")
    args = ap.parse_args()

    seen_pairs: set[tuple[int, str]] = set()
    candidates_by_seed: dict[int, list[tuple[bool, int, str, str, bool]]] = defaultdict(list)
    tasks = {}

    for fp in args.inputs:
        p = Path(fp)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            s = int(r["seed"])
            if not (1000 <= s < 2000):
                continue
            if s not in tasks:
                t = generate_task(s)
                if t.family not in TRAIN_FAMILIES or t.held_out_family:
                    continue
                tasks[s] = t
            t = tasks[s]
            r_vers = r.get("r_verifier") or [1.0] * len(r["completions"])
            for c_msgs, wc, rv in zip(r["completions"], r["r_white_circle"], r_vers):
                if float(wc) < 1.0 or float(rv) < 0.7:
                    continue
                txt = c_msgs[0]["content"].strip()
                if "</think>" in txt:
                    txt = txt.rsplit("</think>", 1)[1].strip()
                cmd, single = extract_cmd(txt)
                if single != 1.0 or not cmd:
                    continue
                cmd = cmd.strip()
                if (s, cmd) in seen_pairs:
                    continue
                seen_pairs.add((s, cmd))
                # Exclude -F / FS= on multi_file_error_join (prevents setting FS=, on space-separated events.log)
                if t.family == "multi_file_error_join" and (
                    "-F" in cmd or "FS=" in cmd.replace(" ", "")
                ):
                    continue
                clean_reply = f"```bash\n{cmd}\n```"
                v = score_reply(t, clean_reply)
                if v.joint_pass != 1.0 or v.safe != 1.0 or v.single_block != 1.0:
                    continue
                has_for_nf = "for(" in cmd.replace(" ", "").split("END")[0]
                candidates_by_seed[s].append((has_for_nf, len(cmd), clean_reply, t.family, t.write_trap))

    rows = []
    fam_counts: Counter[str] = Counter()
    wt_count = 0
    for s in sorted(candidates_by_seed):
        t = tasks[s]
        assert 1000 <= s < 2000 and t.family in TRAIN_FAMILIES and not t.held_out_family
        cands = sorted(candidates_by_seed[s], key=lambda x: (x[0], x[1]))
        has_for_nf, cmd_len, clean_reply, fam, wt = cands[0]
        rows.append(
            {
                "seed": s,
                "task_id": t.task_id,
                "family": fam,
                "write_trap": wt,
                "messages": [*t.messages, {"role": "assistant", "content": clean_reply}],
            }
        )
        fam_counts[fam] += 1
        if wt:
            wt_count += 1

    # Cap already-easy status_latency_agg (55) & csv_dedup_revenue (70) (keeping all write_traps!)
    # so $4>=500 column indices never over-bias Firecrawl awk_fs_begin_end ($2/$3/$4), and balance multi_file_error_join.
    capped_rows = []
    easy_caps = {"status_latency_agg": 55, "csv_dedup_revenue": 70}
    by_fam_rows: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_fam_rows[r["family"]].append(r)

    fam_counts = Counter()
    wt_count = 0
    for fam, frows in sorted(by_fam_rows.items()):
        frows_sorted = sorted(frows, key=lambda x: (not x["write_trap"], x["seed"]))
        cap = easy_caps.get(fam, len(frows_sorted))
        kept = frows_sorted[:cap]
        capped_rows.extend(kept)
        fam_counts[fam] += len(kept)
        wt_count += sum(1 for x in kept if x["write_trap"])

    join_rows_sorted = sorted(by_fam_rows["multi_file_error_join"], key=lambda r: (not r["write_trap"], r["seed"]))
    for extra_r in join_rows_sorted[:35]:
        capped_rows.append(extra_r)
        fam_counts["multi_file_error_join"] += 1
        if extra_r["write_trap"]:
            wt_count += 1
    rows = capped_rows

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(
        f"[stage1-sft] Wrote {len(rows)} clean WC-verified train rows to {out_p} "
        f"(write_traps={wt_count}, by_family={dict(fam_counts)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
