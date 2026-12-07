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
- Branch of the public fork that holds the final code: opt/mistral-cpu-wave2

## What changed and why

Inside single-process `scratch_dataset_maps` bakes, offline text preprocessing now eliminates three major sources of
multiprocess serialization and intermediate disk I/O: (1) `load_input_dataset` (`halo/data/preprocessed/prepare_dataset_tool.py`)
reads local Parquet inputs directly into memory via `pyarrow.parquet.read_table`, avoiding HuggingFace `datasets`'
cold-cache Arrow disk write; (2) `tokenize_dataset` (`halo/data/preprocessed/tokenization.py` and
`halo/data/pipeline/text_rows.py`) runs `encode_batch_fast` in 1,024-document streaming chunks across COW-forked
workers (`gc.disable()` to prevent `PyGC_Head` copy-on-write page faults, zero `ForkingPickler` serialization of the
Mistral Tekken tokenizer), dropping empty/non-string rows in-place, skipping dead `attention_mask` allocation under
packing, and streaming Arrow IPC batches into anonymous Linux `memfd` RAM descriptors that the parent memory-maps
back zero-copy; and (3) `coordinated_pack` (`halo/data/pipeline/coordinated_map.py`) runs TRL's exact 1,000-row batch
BFD packer across COW-forked workers into `memfd`/`mmap` Arrow IPC shards without pickling the dataset or writing
intermediate disk shards. Every output `input_ids` and `seq_lengths` row is bit-identical to the baseline.

## Result

- **Headline (`mistral-small-4-data-processing-cpu16`, `rows/s`):** `2965.7` -> `6057.3` (**`2.0425x`, `+104.25%`**)
- **Conditions:** CPU only, 16 map workers on CPUs 0-15 (Modal x86_64 Linux CPU container, public Halo 1.3.0 image),
  3 interleaved repeats per side + 1 discarded warm-up launch per side, base `2e91de0e3aab1387d608845ecc3ec119c7924775`.
  Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`.
  Median seconds from launch to exit (base/head, head warm-up): `63.2/43.5`, `43.2` (clock/launch saved: `17.2/19.7` s;
  warm-up ratio `0.98`; process-tree CPU share `0.67/0.65`).
- **Measured point:** `whole sample`: `2965.7` -> `6057.3` `rows/s`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

CPU only: the row pins 16 map workers on 16 CPUs and needs no GPU (~2 minutes for one `measure` launch). Run it
inside the public Halo 1.3.0 image from the root of a checkout; `compare.py run mistral-small-4-data-processing-cpu16
--base 2e91de0e3aab1387d608845ecc3ec119c7924775` is the full interleaved measurement.

## What it builds on

Nothing. The change is Halo's own text-mode preprocessing and packing pipeline, measured on the reference kit's
`mistral-small-4-data-processing-cpu16` row.

## Limits

The zero-pickle COW fork + `memfd`/`mmap` IPC path activates inside single-process `scratch_dataset_maps` bakes on
POSIX hosts with `os.fork`; multi-rank training dataset maps continue using on-disk rank-coordinated caches so
followers share the writer's output. Text mode only: chat-template preprocessing still maps row by row. Input Parquet
files and intermediate Arrow IPC shards reside in RAM during the bake, so corpora larger than host memory should use
sharded inputs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @zereraz, 2026-12-03
