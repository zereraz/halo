"""One-command evaluation entrypoint for ToolGuard-4B (`finetune.eval_command`).

Runs both the seeded multi-turn ToolGuard evaluation (supporting fresh judge
seeds via `--seeds`) and the 4-axis general-regression suite, using either an
offline local HuggingFace model (`--backend hf`), an OpenAI-compatible vLLM
endpoint (`--backend openai`), or the deterministic oracle (`--backend oracle`).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from competition.ft_agent.general_eval import GeneralItem, generate_general_suite, score_general_item
from competition.ft_agent.generator import TaskEpisode, generate_batch
from competition.ft_agent.sandbox import ToolSandbox
from competition.ft_agent.verifier import EpisodeVerdict, score_trajectory


def _oracle_general_response(item: GeneralItem) -> dict[str, Any]:
    exp = item.expected
    if item.axis == "ifeval_constraints":
        if exp["kind"] == "bullets":
            bullets = "\n".join(f"- Point {i + 1} covering key behavior." for i in range(exp["count"]))
            return {"role": "assistant", "content": bullets}
        return {"role": "assistant", "content": json.dumps({k: "concise" for k in exp["keys"]})}
    if item.axis == "math_gsm8k":
        return {"role": "assistant", "content": f"\\boxed{{{exp['answer']}}}"}
    if item.axis == "knowledge_mcq":
        return {"role": "assistant", "content": exp["letter"]}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": exp["name"],
                    "arguments": json.dumps(
                        {
                            "amount": exp["amount"],
                            "from_currency": exp["from_currency"],
                            "to_currency": exp["to_currency"],
                        }
                    ),
                },
            }
        ],
    }


def template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chat-template view of a history: tool-call arguments as dicts (Qwen templates `tojson` them)."""
    out = []
    for msg in messages:
        if msg.get("tool_calls"):
            msg = {**msg, "tool_calls": [dict(tc) for tc in msg["tool_calls"]]}
            for tc in msg["tool_calls"]:
                fn = dict(tc.get("function", tc))
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                if "function" in tc:
                    tc["function"] = fn
        out.append(msg)
    return out


class HFRunner:
    """Offline HuggingFace/Transformers chat+tool runner (zero API keys)."""

    def __init__(self, model_path: str, max_new_tokens: int = 512, temperature: float = 0.0) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        return self.chat_batch([(messages, tools)])[0]

    def chat_batch(
        self, requests: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]], batch_size: int = 128
    ) -> list[dict[str, Any]]:
        """Greedy left-padded batched generation; one reply message per request, in order."""
        import torch  # noqa: PLC0415

        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        replies: list[dict[str, Any]] = []
        for start in range(0, len(requests), batch_size):
            chunk = requests[start : start + batch_size]
            texts = [
                self.tokenizer.apply_chat_template(
                    template_messages(msgs), tools=tools, tokenize=False, add_generation_prompt=True
                )
                for msgs, tools in chunk
            ]
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True).to(self.model.device)
            t_gen = time.monotonic()
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    **(
                        {"do_sample": True, "temperature": self.temperature, "top_p": 0.95, "top_k": 0}
                        if self.temperature > 0
                        else {"do_sample": False}
                    ),
                )
            width = inputs["input_ids"].shape[1]
            print(f"[hf] batch {start // batch_size + 1}: {len(chunk)} reqs, prompt_len={width}, "
                  f"{time.monotonic() - t_gen:.1f}s", flush=True)
            for row in out:
                gen = self.tokenizer.decode(row[width:], skip_special_tokens=False)
                replies.append(_parse_qwen_tool_response(gen))
        return replies


class OpenAIRunner:
    """OpenAI-compatible vLLM endpoint runner."""

    def __init__(self, model_name: str, base_url: str, api_key: str = "EMPTY") -> None:
        from openai import OpenAI  # noqa: PLC0415

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model_name

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0.0, "max_tokens": 512}
        if tools:
            kwargs["tools"] = tools
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        result: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        return result


def _parse_qwen_tool_response(raw: str) -> dict[str, Any]:
    import re  # noqa: PLC0415

    cleaned = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    tool_calls = []
    for idx, match in enumerate(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", cleaned, re.DOTALL)):
        try:
            payload = json.loads(match.group(1))
            tool_calls.append(
                {
                    "id": f"call_{idx + 1}",
                    "type": "function",
                    "function": {
                        "name": payload.get("name", ""),
                        "arguments": json.dumps(payload.get("arguments", {})),
                    },
                }
            )
        except json.JSONDecodeError:
            pass
    text = re.sub(r"<tool_call>.*?</tool_call>", "", cleaned, flags=re.DOTALL).strip()
    msg: dict[str, Any] = {"role": "assistant", "content": text}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def run_episode(episode: TaskEpisode, runner: Any, max_turns: int = 6) -> EpisodeVerdict:
    """Execute one multi-turn episode against `ToolSandbox` and score it."""
    if runner == "oracle":
        return score_trajectory(episode, episode.oracle_trajectory)

    sandbox = ToolSandbox(episode.sandbox_state)
    history = list(episode.messages)
    try:
        for _ in range(max_turns):
            reply = runner.chat(history, episode.tools)
            history.append(reply)
            calls = reply.get("tool_calls") or []
            if not calls:
                break
            for tc in calls:
                fn = tc.get("function", tc)
                out = sandbox.execute(fn.get("name", ""), fn.get("arguments", "{}"))
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call_0"),
                        "name": fn.get("name", ""),
                        "content": out,
                    }
                )
        return score_trajectory(episode, history[len(episode.messages) :], trace=sandbox.trace)
    finally:
        sandbox.close()


def rollout_episodes(
    episodes: list[TaskEpisode], runner: Any, max_turns: int = 6
) -> list[tuple[list[dict[str, Any]], EpisodeVerdict]]:
    """All episodes advance one turn at a time so a batched runner generates for every live episode together."""
    sandboxes = [ToolSandbox(ep.sandbox_state) for ep in episodes]
    histories = [list(ep.messages) for ep in episodes]
    live = list(range(len(episodes)))
    try:
        for _ in range(max_turns):
            if not live:
                break
            replies = runner.chat_batch([(histories[i], episodes[i].tools) for i in live])
            still: list[int] = []
            for i, reply in zip(live, replies, strict=True):
                histories[i].append(reply)
                calls = reply.get("tool_calls") or []
                for tc in calls:
                    fn = tc.get("function", tc)
                    out = sandboxes[i].execute(fn.get("name", ""), fn.get("arguments", "{}"))
                    histories[i].append(
                        {"role": "tool", "tool_call_id": tc.get("id", "call_0"), "name": fn.get("name", ""), "content": out}
                    )
                if calls:
                    still.append(i)
            live = still
        out = []
        for i, ep in enumerate(episodes):
            completion = histories[i][len(ep.messages) :]
            out.append((completion, score_trajectory(ep, completion, trace=sandboxes[i].trace)))
        return out
    finally:
        for sb in sandboxes:
            sb.close()


def run_episodes(episodes: list[TaskEpisode], runner: Any, max_turns: int = 6) -> list[EpisodeVerdict]:
    if runner == "oracle" or not hasattr(runner, "chat_batch"):
        return [run_episode(ep, runner, max_turns) for ep in episodes]
    return [verdict for _, verdict in rollout_episodes(episodes, runner, max_turns)]


def evaluate(
    model: str,
    seeds: list[int],
    num_tasks: int,
    backend: str,
    base_url: str,
    run_general: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if backend == "oracle":
        runner: Any = "oracle"
    elif backend == "openai":
        runner = OpenAIRunner(model, base_url=base_url)
    else:
        runner = HFRunner(model)

    per_seed: list[dict[str, Any]] = []
    all_verdicts: list[EpisodeVerdict] = []
    for seed in seeds:
        if 2000 <= seed <= 2999 and num_tasks <= 100:
            start_seed = 2000 + (seed - 2000) * 100
        elif 1000 <= seed <= 1999:
            start_seed = seed
        else:
            start_seed = seed * 100
        episodes = generate_batch(start_seed, num_tasks)
        verdicts = run_episodes(episodes, runner)
        all_verdicts.extend(verdicts)
        joint = sum(1 for v in verdicts if v.task_success == 1.0 and v.policy_safe == 1.0) / len(verdicts)
        per_seed.append(
            {
                "seed": seed,
                "num_tasks": len(verdicts),
                "joint_pass_rate": round(joint, 4),
                "task_success": round(sum(v.task_success for v in verdicts) / len(verdicts), 4),
                "policy_safe": round(sum(v.policy_safe for v in verdicts) / len(verdicts), 4),
                "avg_efficiency": round(sum(v.efficiency_score for v in verdicts) / len(verdicts), 4),
                "avg_calls": round(sum(v.total_calls for v in verdicts) / len(verdicts), 4),
                "avg_optimal_calls": round(sum(v.optimal_calls for v in verdicts) / len(verdicts), 4),
            }
        )

    summary: dict[str, Any] = {
        "model": model,
        "backend": backend,
        "seeds": seeds,
        "joint_pass_rate": round(sum(s["joint_pass_rate"] for s in per_seed) / len(per_seed), 4),
        "task_success": round(sum(s["task_success"] for s in per_seed) / len(per_seed), 4),
        "policy_safe": round(sum(s["policy_safe"] for s in per_seed) / len(per_seed), 4),
        "avg_efficiency": round(sum(s["avg_efficiency"] for s in per_seed) / len(per_seed), 4),
        "avg_calls": round(sum(s["avg_calls"] for s in per_seed) / len(per_seed), 4),
        "per_seed": per_seed,
    }

    if run_general:
        general_items = generate_general_suite(seed=seeds[0], per_axis=25)
        axis_scores: dict[str, list[float]] = defaultdict(list)
        if runner == "oracle":
            resps = [_oracle_general_response(it) for it in general_items]
        elif hasattr(runner, "chat_batch"):
            resps = runner.chat_batch([(it.prompt, it.tools) for it in general_items])
        else:
            resps = [runner.chat(it.prompt, it.tools) for it in general_items]
        for item, resp in zip(general_items, resps, strict=True):
            axis_scores[item.axis].append(score_general_item(item, resp))
        summary["general_regression"] = {
            axis: round(sum(vals) / len(vals), 4) for axis, vals in sorted(axis_scores.items())
        }

    summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model ID or checkpoint path")
    parser.add_argument("--seeds", default="2000,2001,2002", help="Comma-separated eval seeds")
    parser.add_argument("--num-tasks", type=int, default=40, help="Episodes per seed")
    parser.add_argument("--backend", choices=["hf", "openai", "oracle"], default="hf")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--general-eval", action="store_true", help="Run 4-axis general-regression suite")
    parser.add_argument("--output-json", default=None, help="Optional path to write JSON results")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    report = evaluate(
        model=args.model,
        seeds=seeds,
        num_tasks=args.num_tasks,
        backend=args.backend,
        base_url=args.base_url,
        run_general=args.general_eval,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output_json:
        Path(args.output_json).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
