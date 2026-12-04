# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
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

- **Headline (`mistral-small-4-data-processing-cpu16`, `rows/s`):** `3237.5` -> `5297.7` (**`1.6364x`, `+63.64%`**)
- **Conditions:** CPU only, 16 map workers on CPUs 0-15 (Modal x86_64 Linux CPU container, public Halo 1.3.0 image),
  3 interleaved repeats per side + 1 discarded warm-up launch per side, base `2e91de0e3aab1387d608845ecc3ec119c7924775`.
  Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`.
  Median seconds from launch to exit (base/head, head warm-up): `56.1/44.2`, `47.5` (warm-up ratio `1.09`).
- **Measured point:** `whole sample`: `3237.5` -> `5297.7` `rows/s`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

CPU only: the row pins 16 map workers on 16 CPUs and needs no GPU (~2 minutes for one `measure` launch). Run it
inside the public Halo 1.3.0 image from the root of a checkout; `compare.py run mistral-small-4-data-processing-cpu16
--base 2e91de0e3aab1387d608845ecc3ec119c7924775` is the full interleaved measurement.

## What it builds on

Nothing. The change is Halo's own text-mode preprocessing and the reference kit's `mistral-small-4-data-processing-cpu16` row.

## Limits

Text mode only: chat-template preprocessing still maps row by row. One batch of 1,024 documents is tokenized at a
time, so peak memory holds that batch's raw texts and their ids; a corpus of very long documents would raise peak
RSS. Not tested: chat mode, a corpus whose documents exceed `max_length` under packing, and multi-node
preprocessing.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @zereraz, 2026-12-03
