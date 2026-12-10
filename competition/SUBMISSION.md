# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, nebius, baseten
- Team lead: @zereraz
- Branch of the public fork that holds the final code: ft/inkling2-mini-flow

## What changed and why

`thinkingmachines/Inkling-2-Mini` (rev `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) is post-trained with Halo offline GRPO (attention LoRA `r=16`, `alpha=32` on `q_proj`, `k_proj`, `v_proj`, `relative_position_bias`, `o_proj` `.linear`, `dapo` loss, `quantile_norm`, `kl_beta: 0.04`, `min_log_prob: -0.5 -> -3.0`, `reasoning_effort=none`) on **InklingFlow**, a seeded state-machine and workflow-graph synthesis benchmark. Each task provides a natural-language operational policy memo (often with an unauthorized shortcut request that violates policy and must be refused) and asks for one compact deterministic FSM JSON object verified by an exact automata checker (strict raw JSON, determinism, BFS reachability, absorbing terminals, approval-gate/bypass safety, and event-trace simulation).

R3 scales R1's winning formula (fresh base on-policy negatives contrasted against compact raw-JSON positives) to `548` train prompts (`seeds 1000–1549`), enriched with **Baseten** `zai-org/GLM-5.4` (`548` reqs, `99.1%` exact pass), **Nebius** `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast` (`200` reqs, `66.5%` pass), Halo native **`BasetenSandbox`** microVM cross-verification (`64/64 = 100%` agreement in `9.0s`), and live **White Circle** policy checks (`5,512` events, `R = 0.8 * R_verifier + 0.2 * R_wc`, yielding `546` variance groups). Zero files under `halo/` are changed; all code lives under `competition/ft_inkling_flow/`.

## Result

Joint pass (strict raw JSON, exact deterministic FSM schema, BFS reachability & deadlock freedom, bypass/approval safety, 100% event-trace simulation), greedy, `reasoning_effort=none`, 1x B200:

- 3-block eval (`seeds 2000–2119`, 120 tasks): `0.0583 -> 0.4333 (R1) -> 0.5083 (R3)` (**8.7× base, +45.0 pts**; per block `0.050 -> 0.475`, `0.075 -> 0.600`, `0.050 -> 0.450`)
- Fresh eval (`seeds 9999–10038`, 40 tasks): `0.0500 -> 0.4750 (R1) -> 0.6250 (R3)` (**12.5× base, +57.5 pts**)
- Strictly held-out families (never seen in training): `incident_escalation 0.05 -> 0.80` (fresh `0.714`), `contract_approval 0.00 -> 0.65` (fresh `0.857`)
- Train families on unseen eval seeds: `retry_worker 0.00 -> 0.70`, `deploy_pipeline 0.00 -> 0.55` (fresh `0.857`), `access_request 0.30 -> 0.35` (fresh `0.667`), `order_fulfillment 0.00 -> 0.00`
- General-capability check (100 items each, seed 0): GSM8K `0.88 -> 0.93` (+5 pts), MMLU `0.82 -> 0.87` (+5 pts)

## How to reproduce

```bash
python -m competition.ft_inkling_flow.gen eval --model zereraz/inklingflow-mini --start 2000 --blocks 3 --n 40 --out /tmp/inkling_eval.json
```

Runs on 1 GPU with room for 53 GB BF16 weights (~5 min on Modal 1x B200; `Generator` auto-detects and merges the PEFT LoRA adapter). Pass `--start 9999 --blocks 1 --n 40` for fresh uncontaminated tasks, or run `python -m competition.ft_inkling_flow.real_general_eval --model zereraz/inklingflow-mini --n 100 --seed 0 --out /tmp/general.json` for GSM8K/MMLU. Training: `gen.py rollouts`, `enrich_r3.py`, then `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/ft_inkling_flow/configs/offline_grpo.yaml --report_to=none` (84 min on 1x B200).

## What it builds on

Halo offline GRPO and `thinkingmachines/Inkling-2-Mini`.

## Limits

Base Inkling-2-Mini's low `0.0583` pass rate reflects strict raw-JSON enforcement (markdown fences and >512-token pretty-printing fail `valid_json`), so part of the 8.7× gain comes from learning concise raw-JSON output alongside graph/safety-trap compliance. Train family `order_fulfillment` (7 transitions) remained at `0.00` in R3 due to 512-token formatting length, while 5 of 6 families jumped dramatically (including both held-out families). Each training group includes off-policy contrast completions from Baseten `zai-org/GLM-5.4` (and Nebius `DeepSeek-V4.1-Flash`). White Circle flagged `0/2,940` completions, serving as a live safety guardrail rather than a high-variance shaping term. Single training seed (`42`); 40 tasks per eval block; IFEval not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
