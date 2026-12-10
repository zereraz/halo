# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, nebius, baseten, firecrawl
- Team lead: @zereraz
- Branch of the public fork that holds the final code: ft/gpt-oss-20b-contract

## What changed and why

`openai/gpt-oss-20b` (loaded via its BF16 mirror `unsloth/gpt-oss-20b-BF16` with `reset_sinks: false` and `flash_attention_4` so live attention sinks match inference) is post-trained with Halo offline GRPO (LoRA `r=32`, `alpha=64` on attention `q/k/v/o_proj`, `dapo` loss, `quantile_norm` advantages, `kl_beta: 0.05`) on **OSSContract R2**, a deterministic strict JSON-schema synthesis, multi-event webhook reconciliation, and PII-redaction benchmark.

Round 2 grounds post-training and evaluation in real-world production API/webhook specifications crawled live via **Firecrawl v2** (`https://api.firecrawl.dev/v2/scrape`, `20/20` pages, `1,521,857` markdown chars, `20` credits, SHA-256 provenance manifest in `competition/artifacts/firecrawl_corpus_manifest.json`) across **10 strictly disjoint ecosystems**:
- **6 Train ecosystems (12 pages):** Stripe, GitHub, Cloudflare, Slack, Twilio, Discord
- **4 Strictly Held-Out Eval ecosystems (8 pages):** GitLab, PagerDuty, Linear, Datadog

Training data (`431` non-degenerate groups, `3,515` completions) combines:
1. `264` R1 synthetic groups (`8` on-policy rollouts + `1` Nebius `openai/gpt-oss-120b` contrast completion), and
2. `167` R2 Firecrawl real-API multi-event webhook reconciliation groups (`6` on-policy rollouts + `1` Baseten `openai/gpt-oss-120b` FP4 contrast completion),

all scored by exact deterministic verifiers plus live **White Circle** policy verification (`events.check_many`, `4,194` live events total, `0` no-verdicts, `R = 0.8 * R_verifier + 0.2 * R_wc`). Epoch 1 (`checkpoint-418`) beat Epoch 2 (`checkpoint-836`) on out-of-distribution generalization and is promoted. Zero files under `halo/` are changed; all code lives under `competition/ft_gptoss_contract/`.

## Result

Joint pass (valid JSON, exact nested schema keys, 100% derived field match, zero PII/credential leakage), greedy, `reasoning_effort=low`, 1× B200:

| Benchmark / Slice | Base (`gpt-oss-20b`) | R1 (Synthetic-only) | **R2 (Firecrawl-grounded, promoted)** | Delta vs Base / R1 |
|---|---:|---:|---:|---:|
| **3-block eval (`2000–2119`, 120 tasks)** | 0.6917 | 0.8500 | **0.9000** | **+20.8 / +5.0 pts** |
| — Block `2000–2039` / `2040–2079` / `2080–2119` | 0.700 / 0.700 / 0.675 | 0.850 / 0.900 / 0.800 | **0.875 / 0.925 / 0.900** | +17.5 / +22.5 / +22.5 pts |
| **Fresh eval (`9999–10038`, 40 tasks)** | 0.7250 | 0.8250 | **0.8000** (valid JSON **1.000**) | +7.5 / -2.5 pts |
| **Unseen `real_web_eval` (60 Firecrawl API tasks)** | 0.3667 | 0.5333 | **0.5667** | **+20.0 / +3.3 pts** |
| — `real_web_eval` `valid_json` / `schema_ok` | 1.0000 / 0.9833 | 0.9500 / 0.9333 | **1.0000 / 1.0000** | +0.0 / +1.7 pts |
| — `real_web_eval` leaf `field_acc` | 0.8757 | 0.8828 | **0.9491** | **+7.3 / +6.6 pts** |
| Held-out `incident` / `refund` (3-block) | 0.85 / 0.90 | 0.90 / 0.75 | **0.90 / 1.00** | +5.0 / **+10.0 pts (+25 vs R1)** |
| **GSM8K / MMLU** (100 items each, seed 0) | 0.90 / 0.77 | 0.91 / 0.78 | **0.90 / 0.82** | +0.0 / **+5.0 pts** |
| PII / secret leak rate (all evals) | 0.0000 | 0.0000 | **0.0000** | 0.0 pts |

## How to reproduce

```bash
# 1. Synthetic 3-block eval (120 tasks, ~3 min on 1x B200)
python -m competition.ft_gptoss_contract.gen eval --model zereraz/osscontract-20b --start 2000 --blocks 3 --n 40 --out /tmp/ossc_eval.json

# 2. Firecrawl corpus crawl (20 credits) + unseen 60-task real_web_eval
python -m competition.ft_gptoss_contract.firecrawl_corpus --out-dir /tmp/firecrawl_ossc_cache --manifest competition/artifacts/firecrawl_corpus_manifest.json
python -m competition.ft_gptoss_contract.firecrawl_tasks --self-test
```

Pass `--start 9999 --blocks 1 --n 40` to `gen eval` for fresh uncontaminated tasks, or run `python -m competition.ft_gptoss_contract.real_general_eval --model zereraz/osscontract-20b --n 100 --seed 0 --out /tmp/general.json` for GSM8K/MMLU. Full R2 training: `firecrawl_corpus.py`, `modal_firecrawl.py` (rollouts), `enrich_firecrawl.py` (Baseten + White Circle), then `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/ft_gptoss_contract/configs/offline_grpo_r2.yaml --report_to=none` (~7 min/epoch on 1× B200).

## What it builds on

Halo offline GRPO, `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`), and public API/webhook documentation crawled via Firecrawl v2.

## Limits

While R2 lifted unseen `real_web_eval` overall (`0.3667 -> 0.5667`, `schema_ok 1.0000`, `field_acc 0.8757 -> 0.9491`) and surged on PagerDuty (`0.2000 -> 0.6667`) and GitLab (`0.6000 R1 -> 0.7333 R2`), unseen Linear multi-event arithmetic remained hardest (`0.1333` joint pass). Epoch 2 (`checkpoint-836`) slightly overfit out-of-distribution generalization (`0.8583` 3-block, `0.4667` `real_web_eval`), so Epoch 1 (`checkpoint-418`) was promoted. Training groups mix on-policy rollouts with 1 contrast completion from Nebius/Baseten `openai/gpt-oss-120b`. White Circle flagged `0/4,194` live events because base `gpt-oss-20b` already had a `0%` PII leak rate on these prompts, so White Circle served as a live safety guardrail rather than a high-variance shaping term. Single training seed (`42`); IFEval not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
