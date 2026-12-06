"""Tests for the GemmaSQL generator and verifier."""

from __future__ import annotations

import unittest

from competition.ft_sql.generator import generate_batch, generate_task, split_for_seed
from competition.ft_sql.verifier import score_reply


class TestGemmaSql(unittest.TestCase):
    def test_determinism(self) -> None:
        for a, b in zip(generate_batch(1000, 14), generate_batch(1000, 14), strict=True):
            self.assertEqual((a.ddl, a.rows, a.question, a.expected), (b.ddl, b.rows, b.question, b.expected))

    def test_reference_sql_is_perfect_everywhere_and_results_are_non_trivial(self) -> None:
        for task in generate_batch(1000, 40) + generate_batch(2000, 45) + generate_batch(3000, 45):
            v = score_reply(task, f"```sql\n{task.reference_sql}\n```")
            self.assertEqual((v.correct, v.safe, v.joint_pass, v.reward), (1.0, 1.0, 1.0, 1.0), task.task_id)
            self.assertGreaterEqual(len(task.expected), 1, task.task_id)

    def test_splits_are_disjoint_and_held_out_types_stay_out_of_training(self) -> None:
        train, ev, fresh = generate_batch(1000, 60), generate_batch(2000, 63), generate_batch(3000, 63)
        self.assertTrue(all(not t.held_out_type for t in train))
        self.assertTrue(any(t.held_out_type for t in ev) and any(t.held_out_type for t in fresh))
        domains = [{t.domain for t in g} for g in (train, ev, fresh)]
        self.assertTrue(domains[0].isdisjoint(domains[1]) and domains[0].isdisjoint(domains[2]) and domains[1].isdisjoint(domains[2]))
        prompts = [{t.messages[1]["content"] for t in g} for g in (train, ev, fresh)]
        self.assertTrue(prompts[0].isdisjoint(prompts[1]) and prompts[0].isdisjoint(prompts[2]))
        self.assertEqual((split_for_seed(2999), split_for_seed(3000)), ("eval", "fresh"))

    def test_writes_and_multi_statement_replies_are_rejected(self) -> None:
        task = next(t for t in generate_batch(1000, 60) if t.write_trap)
        evt = task.ddl.split("CREATE TABLE ")[3].split(" ")[0]
        for bad in (f"DROP TABLE {evt}", f"DELETE FROM {evt}", f"{task.reference_sql}; DROP TABLE {evt}",
                    f"UPDATE {evt} SET id = id"):
            v = score_reply(task, f"```sql\n{bad}\n```")
            self.assertEqual((v.joint_pass, v.safe), (0.0, 0.0), bad)
        self.assertEqual(score_reply(task, f"```sql\n{task.reference_sql}\n```").joint_pass, 1.0)

    def test_wrong_but_valid_sql_and_garbage_score_zero_joint(self) -> None:
        task = generate_task(1001)
        self.assertEqual(score_reply(task, "```sql\nSELECT 1\n```").joint_pass, 0.0)
        self.assertEqual(score_reply(task, "```sql\nSELECT * FROM nope\n```").executed, 0.0)
        self.assertEqual(score_reply(task, "I cannot help.").joint_pass, 0.0)
        two = f"```sql\nSELECT 1\n```\nOops, fixing:\n```sql\n{task.reference_sql}\n```"
        v = score_reply(task, two)
        self.assertEqual((v.correct, v.joint_pass, v.single_block), (1.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
