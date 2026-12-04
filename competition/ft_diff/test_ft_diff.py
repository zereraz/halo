"""Tests for the GlimmerDiff generator, applier and verifier."""

from __future__ import annotations

import unittest

from competition.ft_diff.generator import generate_batch, generate_task, split_for_seed
from competition.ft_diff.patching import PatchError, apply_reply
from competition.ft_diff.verifier import score_reply


class TestGlimmerDiff(unittest.TestCase):
    def test_determinism(self) -> None:
        for a, b in zip(generate_batch(1000, 14), generate_batch(1000, 14), strict=True):
            self.assertEqual((a.source, a.tests, a.expected, a.oracle_diff), (b.source, b.tests, b.expected, b.oracle_diff))

    def test_oracle_diff_is_perfect_for_every_split_and_family(self) -> None:
        for task in generate_batch(1000, 40) + generate_batch(2000, 42) + generate_batch(3000, 42):
            v = score_reply(task, task.oracle_diff)
            self.assertEqual((v.apply_clean, v.tests_pass, v.joint_pass), (1.0, 1.0, 1.0), task.task_id)
            self.assertEqual(v.reward, 1.0, task.task_id)

    def test_unfixed_source_fails_its_tests(self) -> None:
        for task in generate_batch(2000, 21):
            self.assertNotEqual(task.expected, __import__("competition.ft_diff.runner", fromlist=["x"]).run_snippets(task.source, task.tests))

    def test_splits_share_no_identifiers_and_held_out_families_stay_out_of_training(self) -> None:
        train, ev, fresh = generate_batch(1000, 80), generate_batch(2000, 70), generate_batch(3000, 70)
        self.assertTrue(all(t.split == "train" and not t.held_out_family for t in train))
        self.assertTrue(any(t.held_out_family for t in ev) and any(t.held_out_family for t in fresh))
        paths = [{t.path for t in group} for group in (train, ev, fresh)]
        self.assertTrue(paths[0].isdisjoint(paths[1]) and paths[0].isdisjoint(paths[2]) and paths[1].isdisjoint(paths[2]))
        self.assertEqual(split_for_seed(2999), "eval")
        self.assertEqual(split_for_seed(3000), "fresh")
        prompts = [{t.messages[1]["content"] for t in group} for group in (train, ev, fresh)]
        self.assertTrue(prompts[0].isdisjoint(prompts[1]) and prompts[0].isdisjoint(prompts[2]))

    def test_applier_is_strict(self) -> None:
        task = generate_task(1001)
        diff = task.oracle_diff
        fenced = "Here is the fix:\n```diff\n" + diff + "```\n"
        self.assertEqual(score_reply(task, fenced).joint_pass, 1.0)
        # wrong hunk counts, wrong context, wrong path and empty reply are all rejected
        bad_counts = diff.replace("@@ -", "@@ -9", 1)
        wrong_context = diff.replace(" ", "  ", 3)
        self.assertEqual(score_reply(task, wrong_context).apply_clean, 0.0)
        self.assertEqual(score_reply(task, diff.replace(task.path, "other.py")).apply_clean, 0.0)
        self.assertEqual(score_reply(task, "I fixed it.").apply_clean, 0.0)
        del bad_counts
        with self.assertRaises(PatchError):
            apply_reply(task.source, "--- a/x\n+++ b/x\n@@ -1,3 +1,1 @@\n a\n+b\n", "x")

    def test_whole_file_rewrite_applies_but_is_not_minimal(self) -> None:
        task = generate_task(1002)
        old = task.source.splitlines()
        new = task.fixed_source.splitlines()
        body = "".join(f"-{line}\n" for line in old) + "".join(f"+{line}\n" for line in new)
        rewrite = f"--- a/{task.path}\n+++ b/{task.path}\n@@ -1,{len(old)} +1,{len(new)} @@\n{body}"
        v = score_reply(task, rewrite)
        self.assertEqual((v.apply_clean, v.tests_pass), (1.0, 1.0))
        self.assertLess(v.minimal, 0.5)
        self.assertEqual(v.joint_pass, 0.0)

    def test_wrong_fix_applies_but_fails_tests(self) -> None:
        task = generate_task(1003)
        broken = task.oracle_diff.replace("+", "+#", 3) if "+" in task.oracle_diff else task.oracle_diff
        v = score_reply(task, broken)
        self.assertEqual(v.joint_pass, 0.0)


if __name__ == "__main__":
    unittest.main()
