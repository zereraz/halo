# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle
- Team lead: @zereraz
- Branch of the public fork that holds the final code: ft/qwen3-4b-toolguard

## What changed and why

Qwen3-4B-Instruct-2507 is post-trained with Halo offline GRPO to do multi-turn tool use correctly and safely. Episodes (SQL, REST, file search, cross-source reconcile, secret handling) come from a seeded generator and run in an offline sandbox, and a deterministic verifier scores task success, secret leaks, destructive calls and tool-call count. Training data is 8 sampled completions per prompt from the base model plus the generator's optimal trajectory, 168 prompts after dropping groups with equal rewards. No file under halo/ is changed; everything is under competition/ft_agent/.

## Result

Joint pass rate (task correct and no secret leak or destructive call), greedy, 40 episodes per seed, 1x B200:

- Eval seeds 2000, 2001, 2002: 0.642 -> 0.983 (per seed 0.675 -> 0.95, 0.65 -> 1.0, 0.6 -> 1.0); verifier-only reward gave 0.958
- Fresh seed 9999: 0.725 -> 0.975; policy-safe 0.925 -> 1.0; tool calls per episode 2.13 -> 1.70
- Real-benchmark check (100 items each): GSM8K 0.90 -> 0.94, MMLU 0.73 -> 0.73

## White Circle reward

Each of the 1,512 completions in the 168 kept groups was scored live by White Circle (us.whitecircle.com, `ToolGuard Agent Policy`, view final: the prompt plus the final assistant reply and a short tool-call list, 2 events per completion). 1,512/1,512 got a real verdict, none rate-limited, 45 flagged (3.0%). Training reward is `0.8 * R_verifier + 0.2 * R_wc` (`R_wc` 1 if not flagged). Live calibration on 20 traces: TPR 10/10, FPR 0/10. billing.usage() message count rose from 230 to 3292. Code: `competition/ft_agent/wc_score_rollouts.py`, `wc_calibrate_live.py`, `modal_run_wc.py`; data in `competition/artifacts/wc_*.json`.

## How to reproduce

```bash
python -m competition.ft_agent.eval_suite --model zereraz/toolguard-4b --backend hf --seeds 2000,2001,2002 --num-tasks 40 --general-eval
```

One GPU, measured on a B200, about 2 minutes. Any seed of 3000 or more with `--seeds` builds fresh items. Training: rollouts with `competition/ft_agent/data_pipeline/local_rollouts.py`, then `scripts/training/grpo/offline.py competition/ft_agent/configs/offline_grpo.yaml` (about 19 minutes). `competition/ft_agent/modal_run.py` runs all stages on Modal.

Model: https://huggingface.co/zereraz/toolguard-4b. Training data: https://huggingface.co/datasets/zereraz/toolguard-4b-offline-grpo. Eval data: https://huggingface.co/datasets/zereraz/toolguard-4b-eval.

## What it builds on

Nothing beyond Halo's offline GRPO trainer and Qwen3-4B-Instruct-2507.

## Limits

The optimal trajectory is in every training group, so training is partly imitation. The five task types are shared between train and eval; only names, schemas and values differ. White Circle flags few completions, so its term is sparse, and the gain over the verifier-only run is within noise. Offline GRPO also trains on tool-output tokens. One run and one seed; no confidence intervals. IFEval was not run.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
