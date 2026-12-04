"""Uniform message schema for the offline-GRPO dataset.

`datasets` infers a JSON type for message lists whose dicts carry different key sets (a tool message has
`tool_call_id`, an assistant message has `tool_calls`), and Halo's chat-template map then fails to write rendered text
back into that column. Giving every message the same keys, with null where absent, keeps the column a plain struct.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

MESSAGE_KEYS = ("role", "content", "name", "tool_call_id", "tool_calls")


def normalize_message(message: dict[str, Any]) -> dict[str, Any]:
    out = {key: message.get(key) for key in MESSAGE_KEYS}
    out["content"] = out["content"] or ""
    if out["tool_calls"]:
        out["tool_calls"] = [
            {
                "id": call.get("id"),
                "type": "function",
                "function": {
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"]
                    if isinstance(call["function"]["arguments"], str)
                    else json.dumps(call["function"]["arguments"]),
                },
            }
            for call in out["tool_calls"]
        ]
    else:
        out["tool_calls"] = None
    return out


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    row["prompt"] = [normalize_message(m) for m in row["prompt"]]
    row["completions"] = [[normalize_message(m) for m in completion] for completion in row["completions"]]
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    lines = Path(args.input).read_text(encoding="utf-8").splitlines()
    rows = [normalize_row(json.loads(line)) for line in lines if line.strip()]
    Path(args.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"normalized {len(rows)} rows -> {args.output}")


if __name__ == "__main__":
    main()
