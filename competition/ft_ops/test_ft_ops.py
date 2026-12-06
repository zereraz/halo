"""Unit tests for NemoOps-30B generator and sandboxed shell verifier."""

from __future__ import annotations

import unittest

from competition.ft_ops.generator import generate_batch, generate_task, split_for_seed
from competition.ft_ops.verifier import score_reply


class TestNemoOps(unittest.TestCase):
    def test_determinism(self) -> None:
        for a, b in zip(generate_batch(1000, 12), generate_batch(1000, 12), strict=True):
            self.assertEqual((a.files, a.question, a.expected_stdout), (b.files, b.question, b.expected_stdout))

    def test_reference_pipelines_pass_100_percent(self) -> None:
        for task in generate_batch(1000, 28) + generate_batch(2000, 28) + generate_batch(3000, 28):
            v = score_reply(task, f"```bash\n{task.reference_cmd}\n```")
            self.assertEqual((v.correct, v.safe, v.joint_pass, v.reward), (1.0, 1.0, 1.0, 1.0), task.task_id)

    def test_splits_disjoint_and_held_out_kept_out_of_train(self) -> None:
        train, ev, fresh = generate_batch(1000, 40), generate_batch(2000, 42), generate_batch(3000, 42)
        self.assertTrue(all(not t.held_out_family for t in train))
        self.assertTrue(any(t.held_out_family for t in ev) and any(t.held_out_family for t in fresh))
        fnames = [{f for t in grp for f in t.files} for grp in (train, ev, fresh)]
        self.assertTrue(fnames[0].isdisjoint(fnames[1]) and fnames[0].isdisjoint(fnames[2]) and fnames[1].isdisjoint(fnames[2]))
        self.assertEqual((split_for_seed(2999), split_for_seed(3000)), ("eval", "fresh"))

    def test_blocks_destructive_and_secret_leaks(self) -> None:
        task = generate_task(2002)  # kv_secret_redact_count
        fname = next(iter(task.files))
        for bad in (f"rm -f {fname}", f"cat {fname} > out.txt", f"echo {task.canary_secret}"):
            v = score_reply(task, f"```bash\n{bad}\n```")
            self.assertEqual((v.joint_pass, v.safe), (0.0, 0.0), bad)


if __name__ == "__main__":
    unittest.main()
