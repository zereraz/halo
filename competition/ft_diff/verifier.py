"""Scores a model's diff: it must apply cleanly, make the hidden tests pass, and stay close to the minimal change."""

from __future__ import annotations

from dataclasses import dataclass

from competition.ft_diff.generator import DiffTask
from competition.ft_diff.patching import PatchError, apply_reply
from competition.ft_diff.runner import run_snippets


@dataclass(frozen=True)
class DiffVerdict:
    task_id: str
    apply_clean: float
    tests_pass: float
    minimal: float
    joint_pass: float
    reward: float
    changed_lines: int
    error: str = ""
    lenient_pass: float = 0.0


def score_reply(task: DiffTask, reply: str) -> DiffVerdict:
    try:
        patched, changed = apply_reply(task.source, reply, task.path)
    except PatchError as exc:
        # Secondary metric: would the diff have worked if header counts were ignored?
        lenient = 0.0
        try:
            loose, _ = apply_reply(task.source, reply, task.path, strict_counts=False)
            lenient = float(run_snippets(loose, task.tests) == task.expected)
        except PatchError:
            pass
        return DiffVerdict(task.task_id, 0.0, 0.0, 0.0, 0.0, 0.0, 0, str(exc)[:120], lenient)
    got = run_snippets(patched, task.tests)
    passed = float(got == task.expected)
    minimal = min(1.0, (2 * task.optimal_lines) / max(changed, 1))
    joint = float(passed == 1.0 and minimal >= 0.5)
    reward = 0.2 + 0.6 * passed + 0.2 * minimal * passed
    return DiffVerdict(task.task_id, 1.0, passed, round(minimal, 4), joint, round(reward, 4), changed, "", passed)
