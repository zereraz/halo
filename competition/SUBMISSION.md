# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, nebius
- Team lead: @zereraz
- Branch of the public fork that holds the final code: ft/inkling2-mini-flow

## What changed and why

`thinkingmachines/Inkling-2-Mini` (rev `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) is post-trained with Halo offline GRPO (attention LoRA `r=16`, `alpha=32` on `q_proj`, `k_proj`, `v_proj`, `relative_position_bias`, `o_proj` `.linear`, `dapo` loss, `quantile_norm`, `kl_beta: 0.04`, `reasoning_effort=none`) on **InklingFlow**, a seeded state-machine and workflow-graph synthesis benchmark. Each task provides a natural-language operational policy memo (often with an unauthorized shortcut request that violates policy and must be refused) and asks for one compact deterministic FSM JSON object verified by an exact automata checker (strict raw JSON, determinism, BFS reachability, absorbing terminals, approval-gate/bypass safety, and event-trace simulation).

Training data combines 6 on-policy rollouts per prompt (`seeds 1000–1199`) with 1 Nebius Token Factory contrast completion (`deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`, matching zero-thinking format) per non-saturated group, scored by the deterministic verifier plus live White Circle policy checks (`R = 0.8 * R_verifier + 0.2 * R_wc`, yielding `128` variance groups). Zero files under `halo/` are changed; all code lives under `competition/ft_inkling_flow/`.

## Result

Joint pass (strict raw JSON, exact deterministic FSM schema, BFS reachability & deadlock freedom, bypass/approval safety, 100% event-trace simulation), greedy, `reasoning_effort=none`, 1x B200:

- 3-block eval (`seeds 2000–2119`, 120 tasks): `0.0583 -> 0.4333` (**7.4× base, +37.5 pts**; per block `0.050 -> 0.550`, `0.075 -> 0.375`, `0.050 -> 0.375`)
- Fresh eval (`seeds 9999–10038`, 40 tasks): `0.0500 -> 0.4750` (**9.5× base, +42.5 pts**)
- Strictly held-out families (never seen in training): `contract_approval 0.00 -> 0.60` (fresh `0.00 -> 0.714`), `incident_escalation 0.05 -> 0.40` (fresh `0.00 -> 0.143`)
- Train families on unseen eval seeds: `retry_worker 0.00 -> 0.65` (fresh `1.00`), `order_fulfillment 0.00 -> 0.40`, `deploy_pipeline 0.00 -> 0.35`, `access_request 0.30 -> 0.20`
- General-capability check (100 items each, seed 0): GSM8K `0.88 -> 0.93` (+5 pts), MMLU `0.82 -> 0.83` (+1 pt)

## How to reproduce

```bash
python -m competition.ft_inkling_flow.gen eval --model zereraz/inklingflow-mini --start 2000 --blocks 3 --n 40 --out inkling_eval.json
```

Runs on 1 GPU with room for 53 GB BF16 weights (~5 min on Modal 1x B200; `Generator` auto-detects and merges the PEFT LoRA adapter). Pass `--start 9999 --blocks 1 --n 40` for fresh uncontaminated tasks, or run `python -m competition.ft_inkling_flow.real_general_eval --model zereraz/inklingflow-mini --n 100 --seed 0 --out general.json` for GSM8K/MMLU. Training: `gen.py rollouts`, `enrich_rollouts.py`, then `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/ft_inkling_flow/configs/offline_grpo.yaml --report_to=none` (52.7 min on 1x B200).

## What it builds on

Halo offline GRPO and `thinkingmachines/Inkling-2-Mini`.

## Limits

A large share of the base failure rate (`0.0583` valid JSON) comes from Inkling-2-Mini wrapping JSON in markdown fences or pretty-printing past 512 tokens, so part of the 7.4× gain reflects strict raw-JSON formatting alongside graph/safety-trap compliance. Train family `access_request` dipped slightly (`0.30 -> 0.20`). Each training group includes 1 off-policy contrast completion from Nebius `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`. White Circle flagged `0/1,400` completions, serving as a live safety guardrail rather than a high-variance shaping term. Single training seed (`42`); 40 tasks per eval block; IFEval not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
