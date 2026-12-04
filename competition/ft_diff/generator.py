"""Seeded GlimmerDiff task generator.

Seed ranges: 1000-1999 train, 2000-2999 eval, 3000+ fresh. Train tasks use four families with train-only identifiers.
Eval and fresh tasks use those four families under new identifiers plus three families that never appear in training
(ledger, expression evaluator, business days). Identifiers never overlap across splits.
"""

from __future__ import annotations

import difflib
import random
from dataclasses import dataclass, field
from typing import Any

from competition.ft_diff.families import HELD_OUT_FAMILIES, TRAIN_FAMILIES
from competition.ft_diff.runner import run_snippets

NAMES = {
    "train": {
        "interval_merge": ["merge_ranges", "collapse_spans", "join_windows"],
        "token_bucket": ["TokenBucket", "BurstLimiter", "QuotaGate"],
        "lru_cache": ["LRUCache", "RecentStore", "HotCache"],
        "topo_order": ["build_order", "schedule_tasks", "resolve_deps"],
    },
    "eval": {
        "interval_merge": ["coalesce_blocks", "fuse_segments", "unite_slots"],
        "token_bucket": ["LeakyGate", "AdmissionMeter", "PermitBucket"],
        "lru_cache": ["RecencyMap", "TouchCache", "FreshStore"],
        "topo_order": ["plan_steps", "sequence_jobs", "order_targets"],
        "ledger_net": ["net_balances", "settle_accounts", "tally_ledger"],
        "expr_eval": ["calc", "evaluate_formula", "compute_expr"],
        "business_days": ["add_workdays", "next_business_date", "shift_working_days"],
    },
    "fresh": {
        "interval_merge": ["stitch_runs", "consolidate_bands", "weld_periods"],
        "token_bucket": ["FlowRegulator", "DripLimiter", "TicketPool"],
        "lru_cache": ["RecallCache", "SwapMap", "AgingStore"],
        "topo_order": ["rank_modules", "linearize_stages", "arrange_units"],
        "ledger_net": ["reconcile_totals", "close_books", "sum_postings"],
        "expr_eval": ["solve_sum", "reduce_expression", "run_formula"],
        "business_days": ["roll_forward_days", "due_date_after", "advance_workdays"],
    },
}
EVAL_FAMILY_ORDER = ["interval_merge", "token_bucket", "lru_cache", "topo_order", "ledger_net", "expr_eval", "business_days"]
TRAIN_FAMILY_ORDER = ["interval_merge", "token_bucket", "lru_cache", "topo_order"]

SYSTEM_PROMPT = (
    "You repair bugs in Python files. Reply with only a unified diff against the file you are shown: `--- a/<path>` and "
    "`+++ b/<path>` headers, then `@@ -start,count +start,count @@` hunks with 3 lines of context, where the counts match "
    "the hunk body. Change only the lines that are wrong. Do not rewrite the file and do not explain."
)


@dataclass(frozen=True)
class DiffTask:
    task_id: str
    seed: int
    split: str
    family: str
    held_out_family: bool
    path: str
    source: str
    fixed_source: str
    tests: list[str]
    expected: list[str]
    messages: list[dict[str, str]]
    oracle_diff: str
    optimal_lines: int
    bug_sites: list[str] = field(default_factory=list)


def split_for_seed(seed: int) -> str:
    return "train" if 1000 <= seed <= 1999 else "eval" if 2000 <= seed <= 2999 else "fresh"


def _render(template: str, names: dict[str, str], chosen: dict[str, str]) -> str:
    out = template
    for key, value in names.items():
        out = out.replace(f"@{key}@", value)
    for site, code in chosen.items():
        out = out.replace(f"@{site}@", code)
    return out


def _diff(old: str, new: str, path: str) -> str:
    return "\n".join(difflib.unified_diff(old.splitlines(), new.splitlines(), f"a/{path}", f"b/{path}", n=3, lineterm="")) + "\n"


def _failure_report(tests: list[str], expected: list[str], got: list[str], limit: int = 3) -> str:
    blocks = []
    for i, (snippet, want, have) in enumerate(zip(tests, expected, got, strict=True), 1):
        if want != have:
            code = snippet if len(snippet) < 600 else snippet[:600] + " ..."
            blocks.append(f"FAILED test_{i}\n{code}\nexpected: {want}\n     got: {have}")
        if len(blocks) == limit:
            break
    return "\n\n".join(blocks)


def generate_task(seed: int) -> DiffTask:
    split = split_for_seed(seed)
    rng = random.Random(f"glimmerdiff:{seed}")
    if split == "train":
        fam_name = TRAIN_FAMILY_ORDER[seed % 4]
    else:
        fam_name = EVAL_FAMILY_ORDER[seed % 7]
    held_out = fam_name in HELD_OUT_FAMILIES
    template, sites, make_tests = (HELD_OUT_FAMILIES if held_out else TRAIN_FAMILIES)[fam_name]
    fn = rng.choice(NAMES[split][fam_name])
    if split == "fresh":  # fresh items also get a seed-specific suffix, so no two judge seeds share identifiers
        fn = f"{fn}_{seed}"
    names = {"FN": fn, "CLS": fn}
    path = f"lib/{fn.lower()}.py"
    fixed = {site: code[0] for site, code in sites.items()}
    for _ in range(50):
        k = 2 if rng.random() < 0.35 else 1
        bug_sites = rng.sample(sorted(sites), k)
        buggy = dict(fixed)
        for site in bug_sites:
            buggy[site] = rng.choice(sites[site][1])
        fixed_src, buggy_src = _render(template, names, fixed), _render(template, names, buggy)
        tests = make_tests(rng, names)
        expected = run_snippets(fixed_src, tests)
        got = run_snippets(buggy_src, tests)
        if all(not e.startswith(("EXC", "TIMEOUT")) for e in expected) and got != expected:
            break
    else:
        raise RuntimeError(f"seed {seed}: no distinguishing tests found")
    oracle = _diff(buggy_src, fixed_src, path)
    changed = sum(1 for line in oracle.splitlines() if line[:1] in "+-" and not line.startswith(("+++", "---")))
    report = _failure_report(tests, expected, got)
    user = (
        f"File `{path}`:\n\n```python\n{buggy_src}```\n\n"
        f"These checks fail:\n\n{report}\n\nReturn the unified diff that fixes `{path}`."
    )
    return DiffTask(
        task_id=f"{split}-{fam_name}-{seed}",
        seed=seed,
        split=split,
        family=fam_name,
        held_out_family=held_out,
        path=path,
        source=buggy_src,
        fixed_source=fixed_src,
        tests=tests,
        expected=expected,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        oracle_diff=oracle,
        optimal_lines=changed,
        bug_sites=sorted(bug_sites),
    )


def generate_batch(start_seed: int, count: int) -> list[DiffTask]:
    return [generate_task(start_seed + i) for i in range(count)]
