"""Runs test snippets against a module source in an isolated subprocess."""

from __future__ import annotations

import json
import subprocess
import sys

_DRIVER = r'''
import json, sys
payload = json.load(sys.stdin)
ns = {"__name__": "solution"}
out = []
try:
    exec(compile(payload["source"], "solution.py", "exec"), ns)
except BaseException as exc:
    out = ["EXC:" + type(exc).__name__ for _ in payload["snippets"]]
    print(json.dumps(out)); sys.exit(0)
for snippet in payload["snippets"]:
    local = dict(ns)
    try:
        exec(compile(snippet, "test.py", "exec"), local)
        out.append(repr(local["result"]))
    except BaseException as exc:
        out.append("EXC:" + type(exc).__name__)
print(json.dumps(out))
'''


def run_snippets(source: str, snippets: list[str], timeout: float = 3.0) -> list[str]:
    """repr(result) of each snippet, or `EXC:<type>`; every snippet is `TIMEOUT` if the run exceeds `timeout`."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _DRIVER],
            input=json.dumps({"source": source, "snippets": snippets}),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return ["TIMEOUT"] * len(snippets)
    except (json.JSONDecodeError, IndexError):
        return ["EXC:DriverError"] * len(snippets)
