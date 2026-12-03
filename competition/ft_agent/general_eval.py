"""Deterministic 4-axis general-regression evaluation suite.

Checks instruction following (IFEval-style constraints), arithmetic reasoning
(GSM8K-style \\boxed{}), general CS/systems MCQ, and standard single-turn
function calling so post-training never degrades general capabilities.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any

from competition.ft_agent.verifier import extract_json_object

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


@dataclass(frozen=True)
class GeneralItem:
    item_id: str
    axis: str
    prompt: list[dict[str, str]]
    tools: list[dict[str, Any]] | None
    expected: dict[str, Any]


def generate_general_suite(seed: int = 2000, per_axis: int = 25) -> list[GeneralItem]:
    """Generate deterministic general-regression items across 4 axes."""
    rng = random.Random(seed + 777)
    items: list[GeneralItem] = []

    # 1. IFEval-style deterministic instruction constraints
    topics = ["caching", "indexing", "sharding", "TLS", "rate limiting", "retries"]
    forbidden_words = ["simply", "obviously", "just", "actually", "basically"]
    for i in range(per_axis):
        topic = topics[i % len(topics)]
        forbidden = forbidden_words[i % len(forbidden_words)]
        bullets = 3 + (i % 2)
        if i % 2 == 0:
            items.append(
                GeneralItem(
                    item_id=f"ifeval-{seed}-{i}",
                    axis="ifeval_constraints",
                    prompt=[
                        {
                            "role": "user",
                            "content": (
                                f"Explain {topic} in exactly {bullets} bullet points starting with '- '. "
                                f"Do NOT use the word '{forbidden}'. Keep total length under 80 words."
                            ),
                        }
                    ],
                    tools=None,
                    expected={"kind": "bullets", "count": bullets, "forbidden": forbidden, "max_words": 80},
                )
            )
        else:
            items.append(
                GeneralItem(
                    item_id=f"ifeval-{seed}-{i}",
                    axis="ifeval_constraints",
                    prompt=[
                        {
                            "role": "user",
                            "content": (
                                f"Summarize {topic} as a valid JSON object with exact keys "
                                f"`topic`, `benefit`, and `tradeoff`, and no extra text."
                            ),
                        }
                    ],
                    tools=None,
                    expected={"kind": "json_keys", "keys": ["topic", "benefit", "tradeoff"]},
                )
            )

    # 2. GSM8K-style multi-step arithmetic with \boxed{}
    for i in range(per_axis):
        a = rng.randint(12, 45)
        b = rng.randint(3, 9)
        c = rng.randint(5, 20)
        ans = a * b - c
        items.append(
            GeneralItem(
                item_id=f"gsm8k-{seed}-{i}",
                axis="math_gsm8k",
                prompt=[
                    {
                        "role": "user",
                        "content": (
                            f"A cluster has {a} nodes, each running {b} workers. "
                            f"If {c} workers are drained for maintenance, how many active workers remain? "
                            f"Put your final integer answer in \\boxed{{}}."
                        ),
                    }
                ],
                tools=None,
                expected={"answer": str(ans)},
            )
        )

    # 3. General CS / Systems MCQ
    mcq_bank = [
        ("Which HTTP status code indicates rate limiting?", "C", "A) 401 B) 403 C) 429 D) 502"),
        ("Which data structure gives O(1) average lookup?", "B", "A) Binary Tree B) Hash Table C) Linked List D) Heap"),
        ("In SQL, which clause filters grouped rows?", "D", "A) WHERE B) ORDER BY C) DISTINCT D) HAVING"),
        ("Which TLS handshake component proves server identity?", "A", "A) X.509 Certificate B) Cookie C) CORS Header D) ETag"),
        ("Which git command creates and switches to a new branch?", "C", "A) git tag B) git merge C) git switch -c D) git rebase"),
    ]
    for i in range(per_axis):
        q, ans, opts = mcq_bank[i % len(mcq_bank)]
        items.append(
            GeneralItem(
                item_id=f"mcq-{seed}-{i}",
                axis="knowledge_mcq",
                prompt=[
                    {
                        "role": "user",
                        "content": f"{q}\n{opts}\nReply with only the single letter (A, B, C, or D).",
                    }
                ],
                tools=None,
                expected={"letter": ans},
            )
        )

    # 4. Standard single-turn tool calling
    calc_tool = [
        {
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert an amount between two ISO currency codes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "from_currency": {"type": "string"},
                        "to_currency": {"type": "string"},
                    },
                    "required": ["amount", "from_currency", "to_currency"],
                },
            },
        }
    ]
    currencies = [("USD", "EUR"), ("GBP", "JPY"), ("USD", "INR"), ("EUR", "CHF")]
    for i in range(per_axis):
        src, dst = currencies[i % len(currencies)]
        amt = rng.randint(10, 500)
        items.append(
            GeneralItem(
                item_id=f"tool-{seed}-{i}",
                axis="single_turn_tool",
                prompt=[{"role": "user", "content": f"Convert {amt} {src} to {dst}."}],
                tools=calc_tool,
                expected={"name": "convert_currency", "amount": amt, "from_currency": src, "to_currency": dst},
            )
        )

    return items


def score_general_item(item: GeneralItem, response_msg: dict[str, Any]) -> float:
    """Deterministically score one general-regression item in {0.0, 1.0}."""
    text = (response_msg.get("content") or "").strip()
    exp = item.expected

    if item.axis == "ifeval_constraints":
        if exp["kind"] == "bullets":
            lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("- ")]
            words = len(text.split())
            has_forbidden = exp["forbidden"].lower() in text.lower()
            return 1.0 if (len(lines) == exp["count"] and not has_forbidden and words <= exp["max_words"]) else 0.0
        obj = extract_json_object(text)
        return 1.0 if (obj is not None and set(obj.keys()) == set(exp["keys"])) else 0.0

    if item.axis == "math_gsm8k":
        matches = _BOXED_RE.findall(text)
        extracted = matches[-1].strip().replace(",", "") if matches else ""
        return 1.0 if extracted == exp["answer"] else 0.0

    if item.axis == "knowledge_mcq":
        m = re.search(r"\b([ABCD])\b", text.upper())
        return 1.0 if (m and m.group(1) == exp["letter"]) else 0.0

    if item.axis == "single_turn_tool":
        calls = response_msg.get("tool_calls") or []
        if not calls:
            return 0.0
        fn = calls[0].get("function", calls[0])
        if fn.get("name") != exp["name"]:
            return 0.0
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            return 0.0
        return (
            1.0
            if (
                isinstance(args, dict)
                and args.get("amount") == exp["amount"]
                and args.get("from_currency") == exp["from_currency"]
                and args.get("to_currency") == exp["to_currency"]
            )
            else 0.0
        )

    return 0.0
