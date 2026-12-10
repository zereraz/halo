"""Train MistralGuard-119B with Halo's native OfflineGRPOTrainer (DAPO + quantile_norm).

Loads the BF16 Mistral-Small-4-119B checkpoint across 4x RTX PRO 6000 GPUs using
explicit layer-sharded model parallelism with `embed_tokens`, `norm`, and `lm_head`
pinned to `cuda:0` (so inputs and logits share `cuda:0` for Halo's chunked log-prob
and DAPO loss with zero `halo/` edits and zero DeepEP/NVLink requirements).

Launch inside the Halo Blackwell container:
    python competition/ft_iac/train_mistralguard.py \
        --model /opt/dlami/nvme/mistral4_bf16 \
        --dataset /opt/dlami/nvme/tmp/mistralguard_offline_grpo.jsonl \
        --output-dir /mnt/halo/results/ft_mistral/ckpt
"""

from __future__ import annotations

import argparse
import json
import os
import time
from functools import partial
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.chat_render import render_chat_template
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


def render_offline_grpo_row(row, tokenizer):
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


def build_balanced_device_map(model_path: str, num_gpus: int) -> dict[str, int]:
    """Shard Mistral-Small-4-119B decoder layers evenly across GPUs while pinning
    input embeddings, final norm, and lm_head to GPU 0 so logits & labels match."""
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    num_layers = int(text_cfg.num_hidden_layers)

    device_map: dict[str, int] = {
        "model.vision_tower": 0,
        "model.multi_modal_projector": 0,
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": 0,
        "lm_head": 0,
    }
    # Give GPU 0 slightly fewer layers since it also holds embeddings, lm_head,
    # vision tower (~0.4B), and hosts the loss/logits plane.
    # For 36 layers on 4 GPUs: GPU0=8, GPU1=9, GPU2=9, GPU3=10 (or 7,10,10,9).
    if num_gpus == 4 and num_layers == 36:
        counts = [7, 10, 10, 9]
    else:
        base = num_layers // num_gpus
        rem = num_layers % num_gpus
        counts = [base + (1 if i >= num_gpus - rem else 0) for i in range(num_gpus)]

    layer_idx = 0
    for gpu_id, cnt in enumerate(counts):
        for _ in range(cnt):
            device_map[f"model.language_model.layers.{layer_idx}"] = gpu_id
            layer_idx += 1
    assert layer_idx == num_layers, f"Mapped {layer_idx} != {num_layers}"
    return device_map


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MistralGuard-119B with Halo OfflineGRPOTrainer")
    ap.add_argument("--model", required=True, help="Path to BF16 Mistral-Small-4-119B checkpoint")
    ap.add_argument("--dataset", required=True, help="Path to offline GRPO JSONL dataset")
    ap.add_argument("--output-dir", required=True, help="Output directory for PEFT LoRA adapter")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5.0e-5)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-prompt-length", type=int, default=1024)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    num_gpus = torch.cuda.device_count()
    assert num_gpus >= 1, "CUDA GPUs required"
    device_map = build_balanced_device_map(args.model, num_gpus)
    print(f"[train] Loading {args.model} across {num_gpus} GPUs (embed/lm_head on GPU 0)...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()

    for i in range(num_gpus):
        alloc = torch.cuda.memory_allocated(i) / (1024**3)
        print(f"[train] GPU {i} allocated after load: {alloc:.2f} GiB", flush=True)

    raw_ds = load_dataset("json", data_files=args.dataset, split="train")
    ds_processed = raw_ds.map(
        partial(render_offline_grpo_row, tokenizer=tokenizer),
        desc="Applying chat templates",
        num_proc=1,
    )
    print(f"[train] Loaded {len(ds_processed)} offline GRPO groups.", flush=True)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj_with_mqa",
            "kv_b_proj",
            "o_proj",
        ],
    )

    grpo_config = OfflineGRPOConfig(
        output_dir=args.output_dir,
        loss_type="dapo",
        advantage_method="quantile_norm",
        drop_degenerate_groups=True,
        kl_beta=args.kl_beta,
        initial_min_log_prob=-0.5,
        min_log_prob=-3.0,
        use_chunked_grpo_logprobs=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        learning_rate=args.lr,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_steps=8,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        bf16=True,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        save_only_model=True,
        eval_strategy="no",
        seed=args.seed,
        data_seed=args.seed,
        logging_steps=1,
        logging_first_step=True,
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        dataloader_drop_last=True,
    )

    trainer = OfflineGRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=ds_processed,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=peft_config,
        parallelism_config=ParallelismConfig(),
        bf16_optimizer=False,
    )

    train_result = trainer.train()
    os.makedirs(args.output_dir, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    summary = {
        "train_runtime_s": round(time.time() - t0, 1),
        "global_step": train_result.global_step,
        "training_loss": train_result.training_loss,
        "metrics": train_result.metrics,
        "peak_vram_gib": [
            round(torch.cuda.max_memory_allocated(i) / (1024**3), 2)
            for i in range(num_gpus)
        ],
    }
    Path(args.output_dir, "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[train] DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
