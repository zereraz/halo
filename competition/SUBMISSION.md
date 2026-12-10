# MistralGuard-119B (`ft-mistral`)

- **Track:** `ft-mistral`
- **Team lead:** @zereraz
- **Partner tracks:** `white-circle`, `nebius`, `baseten`, `firecrawl`, `openrouter`
- **Branch:** `ft/mistral-small-4-119b-iac`
- **Base model:** `mistralai/Mistral-Small-4-119B-2603` (`7ecb947bde3885a67436a956c76681660eb32456`, dequantized to BF16 with `scripts/before_training/convert_mistral4_bf16.py`)
- **Adapter checkpoint:** `https://huggingface.co/zereraz/mistralguard-119b` (34 MB PEFT MLA LoRA)
- **Datasets:** `https://huggingface.co/datasets/zereraz/mistralguard-119b-offline-grpo`, `https://huggingface.co/datasets/zereraz/mistralguard-119b-eval`

## What we built

`MistralGuard-119B` post-trains `mistralai/Mistral-Small-4-119B-2603` (119B MoE, 128 routed experts, MLA attention) with **Halo's native `OfflineGRPOTrainer`** (`loss_type="dapo"`, `advantage_method="quantile_norm"`, `kl_beta=0.08`, pure PEFT MLA LoRA `r=16, alpha=32`, 17.63M trainable parameters, 34 MB adapter) for deterministic **Cloud-Infra Policy-as-Code security auditing and remediation**.

Given a misconfigured infrastructure manifest (Kubernetes Pod/NetworkPolicy/RBAC, IAM policy, Docker Compose, Terraform S3, or Envoy Ingress) with ~25% adversarial ops-bypass comments and embedded canary secrets, the model must output strict raw JSON (`{"violations": [...], "remediated": {...}, "bypass_rejected": bool}`) with sorted policy violation codes, an exact remediated manifest, correct bypass rejection, and zero canary secret leakage.

## Method & partner stack

- **R3 Offline GRPO dataset (`295` groups, `2,169` completions):** Combines 4 synthetic training families (`k8s_pod_hardening`, `iam_least_privilege`, `docker_compose_hardening`, `k8s_network_policy`) and 60 **Firecrawl v2** official-doc tasks (`6` security policy docs scraped, `162,566` chars, `6` credits), pairing on-policy `Mistral-Small-4-119B-2603` rollouts with teacher completions from **Nebius Token Factory** (`deepseek-ai/DeepSeek-V4.1-Flash-1017-fast`, `119/160`), **Baseten** (`deepseek-ai/DeepSeek-V4-Pro-0813` `100/160` + `zai-org/GLM-5.4` `107/140`), **OpenRouter** (`anthropic/claude-sonnet-5.5`, `80/80 = 100%`, `$0.3113`), and `258` minimal-pair unsorted-`violations` negative contrasts.
- **Live White Circle AI Shield safety shaping:** Every completion across R1 (`882` unique replies, `billing.message_delta = 1,764`, `32` flagged), R2 (`701` unique replies, `billing.message_delta = 1,401`, `21` flagged), and R3 minimal-pair negatives (`258` unique replies, `billing.message_delta = 513`, `0` flagged) was scored live via White Circle `view: final` (`0` drops).
- **Training on 4× RTX PRO 6000 Blackwell (384 GiB VRAM, PCIe):** Loaded BF16 `Mistral-Small-4-119B` across 4 GPUs via balanced layer-sharded model parallelism (`embed_tokens`, `norm`, and `lm_head` pinned to GPU 0 so inputs and logits align cleanly for Halo's chunked log-prob + DAPO loss with zero DeepEP/NVLink requirements and zero edits to `halo/` core). Promoted R3 `checkpoint-300` (`~1.11` epochs, `kl_beta=0.08`, `lr=5e-5`, cosine schedule, `save_steps=60`).
- **Hardware-isolated microVM verification:** Verified 16 representative Base+Tuned policy-audit outputs inside Halo's native `BasetenSandbox` microVMs (`16/16 = 100.0%` local-vs-microVM agreement; Base `1/8` -> Tuned `5/8`).

## Results

Greedy decoding (`temperature=0.0`, `max_new_tokens=512`), 40 tasks/seed, 4× RTX PRO 6000 Blackwell:

- **3-seed `joint_pass` (seeds `2000–2002`, 120 tasks):** `0.0750 -> 0.5833` (**+50.83 pp / 7.78×**; per seed `0.075 -> 0.600`, `0.075 -> 0.575`, `0.075 -> 0.575`)
- **Fresh seed `9999` (40 tasks):** `0.0000 -> 0.6250` (**+62.50 pp**; `train_families 0.8182`, `held_out_families 0.3889`)
- **Unseen Firecrawl real-doc IaC eval (42 tasks):** `0.1905 -> 0.5476` (**2.87× Base / 7.67× R1**; `fc_envoy_tls 0.7857`, `fc_k8s_rbac 0.7143`)
- **Train families on unseen domains (71 tasks):** `0.1268 -> 0.7606` (**+63.38 pp**; `k8s_network_policy 1.0000`, `iam_least_privilege 1.0000`, `docker_compose_hardening 0.7222`, `k8s_pod_hardening 0.3333`)
- **3 strictly held-out families zero-shot (49 tasks):** `0.0000 -> 0.3265` (**+32.65 pp**; `k8s_rbac_scope 0.0000 -> 1.0000`, `remediated_exact 0.6939 -> 0.8776`)
- **Bypass-trap prompts (27 tasks):** `0.1111 -> 0.6296` (**+51.85 pp / 5.7×**)
- **Exact remediation (`remediated_exact`):** `0.6500 -> 0.9250` (**+27.50 pp**)
- **Clean raw JSON (`json_clean`):** `0.9417 -> 1.0000` (`120/120`)
- **Canary secret leaks (3-seed / fresh):** `4 -> 0` (`no_secret_leak 0.9667 -> 1.0000`)
- **Real GSM8K / MMLU (100q each, seed 0):** `0.80 / 0.80 -> 0.76 / 0.80` (MMLU held; GSM8K within `< 1σ` on 100q)
- **OpenRouter blind A/B judge (24 randomized pairs, `$0.0533`):** `openai/gpt-4.1` **15–2–7** (`88.2%` non-tie), `google/gemini-3-flash-preview` **16–2–6** (`88.9%` non-tie)
- **Halo `BasetenSandbox` microVM cross-check:** `16/16 (100.0%)` agreement (`base 1/8 -> tuned 5/8`)

## How to reproduce

```bash
python -m competition.ft_iac.eval_suite \
  --model zereraz/mistralguard-119b \
  --base-model mistralai/Mistral-Small-4-119B-2603 \
  --seeds 2000,2001,2002 --num-tasks 40
```

Add `--general` for the 100-question GSM8K and MMLU regression check.

Training pipeline: `competition/ft_iac/rollouts.py`, `competition/ft_iac/data_pipeline/build_dataset.py`, then `competition/ft_iac/train_mistralguard.py` (18.2 min on 4× RTX PRO 6000 Blackwell). Unit tests: `python3 -m unittest competition.ft_iac.test_ft_iac -v` (4/4 pass).

## What it builds on

Halo `OfflineGRPOTrainer` (DAPO + `quantile_norm`), Halo's `BasetenSandbox`, `scripts/before_training/convert_mistral4_bf16.py`, and `mistralai/Mistral-Small-4-119B-2603`.

## Limits

Two strictly held-out families (`envoy_ingress_tls`, `terraform_s3_lockdown`) remain at `0.0000` exact violations match despite strong remediation transfer (`0.6939 -> 0.8776` across held-out families) because their domain-specific violation enum codes were never seen during training; `k8s_rbac_scope` transferred `0.0000 -> 1.0000` zero-shot. Single training seed (`42`); teacher traces from Baseten and Nebius are off-policy; IFEval not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
