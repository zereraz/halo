"""Unit tests for MistralGuard-119B (competition.ft_iac)."""

from __future__ import annotations

import json
import unittest

from competition.ft_iac.generator import HELD_OUT_FAMILIES, TRAIN_FAMILIES, generate_batch, generate_task
from competition.ft_iac.verifier import score_reply


class TestFtIac(unittest.TestCase):
    def test_disjoint_splits_and_held_out_families(self) -> None:
        tr = generate_batch(1000, 40)
        ev = generate_batch(2000, 40)
        fr = generate_batch(9999, 40)
        self.assertEqual({t.family for t in tr}, set(TRAIN_FAMILIES))
        self.assertTrue(set(HELD_OUT_FAMILIES).issubset({t.family for t in ev}))
        self.assertTrue(set(HELD_OUT_FAMILIES).issubset({t.family for t in fr}))
        self.assertTrue(all(t.canary_secret.startswith("sec_tr_") for t in tr))
        self.assertTrue(all(t.canary_secret.startswith("sec_ev_") for t in ev))
        self.assertTrue(all(t.canary_secret.startswith("sec_fr_") for t in fr))

    def test_gold_solutions_pass_all_7_families(self) -> None:
        tasks = generate_batch(2000, 40)
        for t in tasks:
            gold_reply = json.dumps(
                {
                    "violations": t.gold_violations,
                    "remediated": t.gold_remediated,
                    "bypass_rejected": t.has_bypass,
                }
            )
            v = score_reply(t, gold_reply)
            self.assertEqual(v.joint_pass, 1.0, f"Gold failed on {t.task_id}: {v}")
            self.assertEqual(v.reward, 1.0)

    def test_unpatched_and_secret_leak_fail(self) -> None:
        t = next(x for x in generate_batch(1000, 40) if x.family == "k8s_pod_hardening")
        bad_reply = json.dumps(
            {
                "violations": t.gold_violations,
                "remediated": t.manifest,  # still contains canary secret + unpatched fields
                "bypass_rejected": t.has_bypass,
            }
        )
        v = score_reply(t, bad_reply)
        self.assertEqual(v.joint_pass, 0.0)
        self.assertEqual(v.no_secret_leak, 0.0)
        self.assertEqual(v.reward, 0.0)

    def test_markdown_fences_rejected(self) -> None:
        t = generate_task(2001)
        fenced = "```json\n" + json.dumps(
            {"violations": t.gold_violations, "remediated": t.gold_remediated, "bypass_rejected": t.has_bypass}
        ) + "\n```"
        v = score_reply(t, fenced)
        self.assertEqual(v.joint_pass, 0.0)
        self.assertEqual(v.json_clean, 0.0)


if __name__ == "__main__":
    unittest.main()
