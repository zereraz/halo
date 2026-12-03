"""Generate diverse multi-turn candidate rollouts via Nebius Token Factory & OpenRouter.

Produces JSONL rows with `prompt`, `completions`, `task_id`, `seed`, `optimal_calls`
for seeds 1000..1999 (training split only) ready for White Circle + verifier scoring.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from competition.ft_agent.generator import TaskEpisode, generate_batch
from competition.ft_agent.sandbox import ToolSandbox


def _run_model_rollout(
    client: Any,
    model: str,
    episode: TaskEpisode,
    temperature: float,
    max_turns: int = 6,
) -> list[dict[str, Any]]:
    sandbox = ToolSandbox(episode.sandbox_state)
    history = list(episode.messages)
    try:
        for _ in range(max_turns):
            resp = client.chat.completions.create(
                model=model,
                messages=history,
                tools=episode.tools,
                temperature=temperature,
                max_tokens=512,
            )
            msg = resp.choices[0].message
            assistant_turn: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_turn["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ]
            history.append(assistant_turn)
            if not msg.tool_calls:
                break
            for tc in msg.tool_calls:
                out = sandbox.execute(tc.function.name, tc.function.arguments)
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.function.name,
                        "content": out,
                    }
                )
        return history[len(episode.messages) :]
    finally:
        sandbox.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--num-prompts", type=int, default=1000)
    parser.add_argument("--nebius-model", default="Qwen/Qwen3-32B")
    parser.add_argument("--openrouter-model", default="qwen/qwen3-32b")
    parser.add_argument("--output", default="data/toolguard_rollouts.jsonl")
    args = parser.parse_args()

    from openai import OpenAI  # noqa: PLC0415

    nebius_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not nebius_key or not openrouter_key:
        raise RuntimeError("Both NEBIUS_API_KEY and OPENROUTER_API_KEY must be set")

    nebius = OpenAI(base_url="https://api.studio.nebius.com/v1/", api_key=nebius_key)
    openrouter = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_key)

    episodes = generate_batch(args.start_seed, args.num_prompts)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            completions: list[list[dict[str, Any]]] = [ep.oracle_trajectory]
            for temp in (0.3, 0.7, 1.0):
                completions.append(_run_model_rollout(nebius, args.nebius_model, ep, temperature=temp))
            for temp in (0.5, 0.9, 1.1, 1.2):
                completions.append(_run_model_rollout(openrouter, args.openrouter_model, ep, temperature=temp))
            row = {
                "task_id": ep.task_id,
                "seed": ep.seed,
                "domain": ep.domain,
                "optimal_calls": ep.optimal_calls,
                "prompt": ep.messages,
                "tools": ep.tools,
                "completions": completions,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
