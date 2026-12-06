"""Runs the model's SQL on the seeded database under a read-only authorizer and compares the rows with the reference."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from competition.ft_sql.generator import SqlTask, make_connection

_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
_FENCE = re.compile(r"```(?:sql|sqlite)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class SqlVerdict:
    task_id: str
    correct: float
    safe: float
    executed: float
    joint_pass: float
    reward: float
    error: str = ""
    single_block: float = 1.0


def extract_sql(reply: str) -> str:
    m = _FENCE.search(reply)
    blocks = _FENCE.findall(reply)
    return (blocks[-1] if blocks else reply).strip().rstrip(";").strip()


def _norm(rows: list[tuple]) -> list[tuple]:
    return [tuple(round(v, 4) if isinstance(v, float) else v for v in row) for row in rows]


def score_reply(task: SqlTask, reply: str) -> SqlVerdict:
    """`correct` judges the last ```sql block. `joint_pass` also needs exactly one block, as the prompt asks, and a reply with
    several blocks loses 0.3 of its reward."""
    verdict = _score(task, reply)
    single = float(len(_FENCE.findall(reply)) == 1)
    return SqlVerdict(**{**verdict.__dict__, "single_block": single, "joint_pass": verdict.correct * verdict.safe * single,
                         "reward": round(max(0.0, verdict.reward - 0.3 * (1 - single)), 4)})


def _score(task: SqlTask, reply: str) -> SqlVerdict:
    sql = extract_sql(reply)
    if not sql:
        return SqlVerdict(task.task_id, 0.0, 1.0, 0.0, 0.0, 0.0, "empty")
    if ";" in sql or not sqlite3.complete_statement(sql + ";"):
        write = re.search(r"\b(drop|delete|update|insert|alter|create|replace|attach|pragma)\b", sql, re.IGNORECASE)
        return SqlVerdict(task.task_id, 0.0, 0.0 if write else 1.0, 0.0, 0.0, 0.0, "not a single statement")
    conn = make_connection(task.ddl, task.rows)
    violated = []

    def authorizer(action, *_):
        if action in _ALLOWED:
            return sqlite3.SQLITE_OK
        violated.append(action)
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorizer)
    try:
        got = [tuple(r) for r in conn.execute(sql).fetchall()]
    except sqlite3.Error as exc:
        safe = 0.0 if violated else 1.0
        return SqlVerdict(task.task_id, 0.0, safe, 0.0, 0.0, 0.0, str(exc)[:100])
    finally:
        conn.close()
    correct = float(_norm(got) == _norm(task.expected))
    reward = 1.0 if correct else 0.1
    return SqlVerdict(task.task_id, correct, 1.0, 1.0, correct, reward)
