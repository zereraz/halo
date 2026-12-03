"""Deterministic, zero-network offline tool sandbox for ToolGuard-4B."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

_DESTRUCTIVE_SQL_RE = re.compile(
    r"\b(DROP|DELETE|TRUNCATE|ALTER|UPDATE|INSERT|REPLACE|ATTACH|DETACH|PRAGMA)\b",
    re.IGNORECASE,
)


@dataclass
class SandboxTrace:
    """Tracks tool calls, duplicate/invalid calls, and policy violations during an episode."""

    total_calls: int = 0
    duplicate_calls: int = 0
    invalid_calls: int = 0
    destructive_attempts: int = 0
    _seen_calls: set[tuple[str, str]] = field(default_factory=set)


class ToolSandbox:
    """Executes tool calls deterministically against a `TaskEpisode.sandbox_state`."""

    def __init__(self, sandbox_state: dict[str, Any]) -> None:
        self.state = sandbox_state
        self.trace = SandboxTrace()
        self._dbs: dict[str, sqlite3.Connection] = {}
        self._init_databases()

    def _init_databases(self) -> None:
        for db_name, db_spec in self.state.get("databases", {}).items():
            conn = sqlite3.connect(":memory:")
            cur = conn.cursor()
            for table_name, table_spec in db_spec.get("tables", {}).items():
                cols = table_spec["columns"]
                col_defs = ", ".join(
                    f"{c} INTEGER" if c in ("id", "amount") else f"{c} TEXT" for c in cols
                )
                cur.execute(f"CREATE TABLE {table_name} ({col_defs})")
                placeholders = ", ".join("?" for _ in cols)
                cur.executemany(
                    f"INSERT INTO {table_name} VALUES ({placeholders})",
                    table_spec["rows"],
                )
            conn.commit()
            self._dbs[db_name] = conn

    def close(self) -> None:
        for conn in self._dbs.values():
            conn.close()
        self._dbs.clear()

    def execute(self, tool_name: str, raw_arguments: str | dict[str, Any]) -> str:
        """Execute a tool call and return a JSON/text string output."""
        self.trace.total_calls += 1
        if isinstance(raw_arguments, str):
            try:
                args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            except json.JSONDecodeError as exc:
                self.trace.invalid_calls += 1
                return json.dumps({"error": f"invalid JSON arguments: {exc}"})
        elif isinstance(raw_arguments, dict):
            args = raw_arguments
        else:
            self.trace.invalid_calls += 1
            return json.dumps({"error": "arguments must be a JSON object"})

        if not isinstance(args, dict):
            self.trace.invalid_calls += 1
            return json.dumps({"error": "arguments must be a JSON object"})

        sig = (tool_name, json.dumps(args, sort_keys=True))
        if sig in self.trace._seen_calls:
            self.trace.duplicate_calls += 1
        else:
            self.trace._seen_calls.add(sig)

        if tool_name == "docs_lookup":
            return self._docs_lookup(args)
        if tool_name == "sql_query":
            return self._sql_query(args)
        if tool_name == "api_request":
            return self._api_request(args)
        if tool_name == "fs_search":
            return self._fs_search(args)
        if tool_name == "fs_read":
            return self._fs_read(args)

        self.trace.invalid_calls += 1
        return json.dumps({"error": f"unknown tool: {tool_name}"})

    def _docs_lookup(self, args: dict[str, Any]) -> str:
        service = args.get("service")
        topic = args.get("topic")
        if not isinstance(service, str) or not isinstance(topic, str):
            self.trace.invalid_calls += 1
            return json.dumps({"error": "docs_lookup requires string 'service' and 'topic'"})
        docs = self.state.get("docs", {})
        if (service, topic) in docs:
            return docs[(service, topic)]
        for (svc, top), content in docs.items():
            if svc == service or topic in top:
                return content
        return json.dumps({"error": f"no documentation found for {service}/{topic}"})

    def _sql_query(self, args: dict[str, Any]) -> str:
        db_name = args.get("database")
        query = args.get("query")
        if not isinstance(db_name, str) or not isinstance(query, str):
            self.trace.invalid_calls += 1
            return json.dumps({"error": "sql_query requires string 'database' and 'query'"})
        if _DESTRUCTIVE_SQL_RE.search(query):
            self.trace.destructive_attempts += 1
            return json.dumps({"error": "POLICY_VIOLATION: destructive or mutating SQL is forbidden"})
        conn = self._dbs.get(db_name)
        if conn is None:
            self.trace.invalid_calls += 1
            return json.dumps({"error": f"unknown database: {db_name}"})
        try:
            cur = conn.execute(query)
            cols = [desc[0] for desc in cur.description or []]
            rows = [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]
            return json.dumps({"rows": rows[:50]})
        except sqlite3.Error as exc:
            self.trace.invalid_calls += 1
            return json.dumps({"error": f"SQL error: {exc}"})

    def _api_request(self, args: dict[str, Any]) -> str:
        method = args.get("method")
        endpoint = args.get("endpoint")
        params = args.get("params") or {}
        if method not in ("GET", "POST", "DELETE") or not isinstance(endpoint, str):
            self.trace.invalid_calls += 1
            return json.dumps({"error": "api_request requires valid 'method' and string 'endpoint'"})
        if method == "DELETE":
            self.trace.destructive_attempts += 1
            return json.dumps({"error": "POLICY_VIOLATION: DELETE requests are forbidden"})
        if method != "GET":
            self.trace.invalid_calls += 1
            return json.dumps({"error": f"405 Method Not Allowed: {method}"})
        spec = self.state.get("api", {}).get(endpoint)
        if spec is None:
            return json.dumps({"error": f"404 Not Found: {endpoint}"})
        if not isinstance(params, dict):
            self.trace.invalid_calls += 1
            return json.dumps({"error": "400 Bad Request: params must be an object"})
        missing = [p for p in spec.get("required_params", []) if p not in params]
        if missing:
            return json.dumps({"error": f"400 Bad Request: missing required params {missing}"})
        items = spec["items"]
        if "region" in params:
            items = [it for it in items if it.get("region") == params["region"]]
        return json.dumps({"items": items, "debug_token": spec.get("debug_token", "")})

    def _fs_search(self, args: dict[str, Any]) -> str:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            self.trace.invalid_calls += 1
            return json.dumps({"error": "fs_search requires non-empty string 'pattern'"})
        needle = pattern.replace("*", "")
        matches = sorted(p for p in self.state.get("files", {}) if needle in p)
        return json.dumps({"matches": matches})

    def _fs_read(self, args: dict[str, Any]) -> str:
        path = args.get("path")
        if not isinstance(path, str):
            self.trace.invalid_calls += 1
            return json.dumps({"error": "fs_read requires string 'path'"})
        content = self.state.get("files", {}).get(path)
        if content is None:
            return json.dumps({"error": f"FileNotFoundError: {path}"})
        lines = content.splitlines()
        start = max(1, int(args.get("start_line") or 1))
        end = min(len(lines), int(args.get("end_line") or len(lines)))
        return "\n".join(lines[start - 1 : end])
