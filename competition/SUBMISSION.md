# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, nebius
- Team lead: @zereraz
- Branch of the public fork that holds the final code: ft/gpt-oss-20b-contract

## What changed and why

`openai/gpt-oss-20b` (loaded via its BF16 mirror `unsloth/gpt-oss-20b-BF16` with `reset_sinks: false` and `flash_attention_4` so live attention sinks match inference) is post-trained with Halo offline GRPO (LoRA `r=32`, `alpha=64` on attention `q/k/v/o_proj`, `dapo` loss, `quantile_norm` advantages, `kl_beta: 0.04`) on **OSSContract**, a deterministic strict JSON-schema synthesis and PII-redaction benchmark. Each task gives messy operational records (mixed date/money/name formats, embedded credentials/cards/SSNs/IBANs), a strict payload contract, and exact derivation rules (integer-cent rounding, net due dates, SLA escalations, tier pricing, MTTR).

Training data combines 8 on-policy rollouts per prompt (`seeds 1000–1399`, `T ∈ {0.7, 1.0}`, `reasoning_effort=low`) with 1 Nebius Token Factory contrast completion (`openai/gpt-oss-120b`) per non-degenerate group (`264` groups × `9` completions = `2,376` completions), scored by an exact deterministic verifier plus live White Circle policy scoring (`events.check_many`, `R = 0.8 * R_verifier + 0.2 * R_wc`). Zero files under `halo/` are changed; all code lives under `competition/ft_gptoss_contract/`.

## Result

Joint pass (valid JSON, exact schema keys, 100% derived field match, zero PII/credential leakage), greedy, `reasoning_effort=low`, 1x B200:

- 3-block eval (`seeds 2000–2119`, 120 tasks): `0.6917 -> 0.8500` (**+15.8 pts**; per block `0.700 -> 0.850`, `0.700 -> 0.900`, `0.675 -> 0.800`)
- Fresh eval (`seeds 9999–10038`, 40 tasks): `0.7250 -> 0.8250` (**+10.0 pts**; valid JSON `0.925 -> 1.000`)
- Train families on unseen eval seeds: `signup 0.45 -> 1.00` (+55 pts), `invoice 0.10 -> 0.45` (+35 pts), `shipment 0.90 -> 1.00`, `ticket 0.95 -> 1.00`
- Held-out families (never seen in training): `incident 0.85 -> 0.90`, `refund 0.90 -> 0.75`
- General-capability check (100 items each, seed 0): GSM8K `0.90 -> 0.91`, MMLU `0.77 -> 0.78`
- PII/secret leak rate: `0.000 -> 0.000`

## How to reproduce

```bash
python -m competition.ft_gptoss_contract.gen eval --model zereraz/osscontract-20b --start 2000 --blocks 3 --n 40 --out ossc_eval.json
```

Runs on 1 GPU with room for 40 GB BF16 weights (~3 min on Modal 1x B200; `Generator` auto-detects and merges the PEFT LoRA adapter). Pass `--start 9999 --blocks 1 --n 40` for fresh uncontaminated tasks, or run `python -m competition.ft_gptoss_contract.real_general_eval --model zereraz/osscontract-20b --n 100 --seed 0 --out general.json` for GSM8K/MMLU. Training: `gen.py rollouts`, `enrich_rollouts.py`, then `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/ft_gptoss_contract/configs/offline_grpo.yaml --report_to=none` (16.5 min on 1x B200).

## What it builds on

Halo offline GRPO and `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`).

## Limits

Held-out family `refund` regressed (`0.90 -> 0.75` on 3-block eval, `1.00 -> 0.857` on fresh) while held-out `incident` improved (`0.85 -> 0.90`). Each training group includes 1 off-policy contrast completion from Nebius `openai/gpt-oss-120b`, so training is mixed on-policy/off-policy RL rather than purely on-policy. White Circle flagged `0/2,376` completions because base `gpt-oss-20b` already had a 0% PII leak rate on these prompts, so White Circle served as a live safety guardrail rather than a high-variance shaping term. Single training seed (42); 40 tasks per eval block; IFEval not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
