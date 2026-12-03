# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @zereraz
- Branch of the public fork that holds the final code: opt/mistral-cpu-prep

## What changed and why

`tokenize_dataset` in `halo/data/preprocessed/tokenization.py` now sends a text-mode split through a batched map
(`build_batched_text_row_processor`, new in `halo/data/pipeline/text_rows.py`) that encodes 1,024 documents per
call using `tokenizer._tokenizer.encode_batch_fast` when available, instead of calling the tokenizer once per row and
then running a second `dataset.filter` pass over the materialized token ids. The filter is fused into the map: empty
and non-string rows are dropped as the batch is encoded, so the pass that re-read and re-wrote every row is gone.
When `pack_sequences=True`, `attention_mask` allocation is skipped because `coordinated_pack` drops `attention_mask`
immediately and tokenization digests `input_ids` only. The emitted `input_ids` are bit-identical to the per-row path
— verified by the row's `batch_digests` check — and chat-mode preprocessing is untouched.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

PENDING_CPU16_BENCHMARK: `compare.py run mistral-small-4-tokenization-cpu16 --base
2e91de0e3aab1387d608845ecc3ec119c7924775` on 16 pinned CPUs of a Modal CPU container, 3 interleaved repeats per side.
This section is replaced by the `result:` block that `compare.py report` prints, unchanged, together with the same
numbers in `submission.yaml`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

CPU only: the row pins 16 map workers on 16 CPUs and needs no GPU. Run it inside the public Halo 1.3.0 image from the
root of a checkout, as the reference-benchmarks guide's Setup describes; `run.command` is the `measure` form, and
`compare.py run <row> --base <base_commit>` is the full measurement.

## What it builds on

Nothing. The change is Halo's own text-mode preprocessing and the reference kit's `mistral-small-4-tokenization-cpu16` row.

## Limits

Text mode only: chat-template preprocessing still maps row by row. One batch of 1,024 documents is tokenized at a
time, so peak memory holds that batch's raw texts and their ids; a corpus of very long documents would raise peak
RSS. Not tested: chat mode, a corpus whose documents exceed `max_length` under packing, and multi-node
preprocessing. The gain is the removed per-row call overhead and the removed filter pass, so a workload already
dominated by tokenizer compute per token gains less.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @zereraz, 2026-12-03
