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
- Branch of the public fork that holds the final code: opt/mistral-cpu-wave3

## What changed and why

Inside single-process `scratch_dataset_maps` bakes, offline text tokenization and preprocessing now eliminate static
shard skew, Python token-list reallocation, multiprocess pickling, and intermediate disk I/O: (1) `load_input_dataset`
and `run_dataset_preparation` (`halo/data/preprocessed/prepare_dataset_tool.py`) read local Parquet inputs directly
into memory via `pyarrow.parquet.read_table(..., memory_map=False, pre_buffer=True)` with declared-column projection
and 2-thread overlap alongside `load_tokenizer`, avoiding HuggingFace `datasets`' cold-cache Arrow disk write and
`mmap` minor page-fault storms; (2) `fork_dynamic_ipc_arrow_batches` (`halo/data/pipeline/coordinated_map.py`)
dynamically dispatches 256-document chunks across COW-forked workers (`gc.disable()`, zero `ForkingPickler`
serialization of the 131k-vocab Mistral Tekken tokenizer) over a lock-free 4-byte OS pipe queue into anonymous `memfd`
RAM Arrow IPC files memory-mapped back zero-copy, removing `1.24x` static UTF-8 shard byte skew (`81% -> 94%` 16-CPU
utilization); (3) `tokenize_text_dataset_forked` (`halo/data/pipeline/text_rows.py`, `halo/data/preprocessed/tokenization.py`)
appends EOS inside Rust via a probe-verified in-place `TemplateProcessing` post-processor before `PyList` creation
(eliminating 100,000 Python list `realloc` copies), validates strings via C++ `pc.binary_length`, and elides dead
`attention_mask` allocation under packing; and (4) `coordinated_pack` (`halo/data/pipeline/coordinated_map.py`)
dynamically work-steals 1,000-row BFD packing batches with `_fast_pack_bfd_truncate`, skipping no-op `pc.filter` and
`pc.list_slice` copies. Every output `input_ids` and `seq_lengths` row is bit-identical to the baseline.

## Result

- **Headline (`mistral-small-4-tokenization-cpu16`, `text-tokens/s`):** `3916245.4` -> `8646903.4` (**`2.2080x`, `+120.80%`**)
- **Conditions:** CPU only, 16 map workers on CPUs 0-15 (Modal x86_64 Linux CPU container, public Halo 1.3.0 image),
  3 interleaved repeats per side + 1 discarded warm-up launch per side, base `2e91de0e3aab1387d608845ecc3ec119c7924775`.
  Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`.
  Median seconds from launch to exit (base/head, head warm-up): `50.9/37.5`, `48.5` (clock/launch saved: `14.6/13.4` s;
  warm-up ratio `1.11`; process-tree CPU share `0.70/0.76`).
- **Measured point:** `whole sample`: `3916245.4` -> `8646903.4` `text-tokens/s` (and in the same job on
  `mistral-small-4-data-processing-cpu16`: `3323.7` -> `6412.7` `rows/s`, `1.9294x`, `+92.94%`, all 4 checks passed).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

CPU only: the row pins 16 map workers on 16 CPUs and needs no GPU (~2 minutes for one `measure` launch). Run it
inside the public Halo 1.3.0 image from the root of a checkout; `compare.py run mistral-small-4-tokenization-cpu16
--base 2e91de0e3aab1387d608845ecc3ec119c7924775` is the full interleaved measurement.

## What it builds on

Nothing. The change is Halo's own text-mode tokenization, preprocessing, and packing pipeline, measured on the
reference kit's `mistral-small-4-tokenization-cpu16` and `mistral-small-4-data-processing-cpu16` rows.

## Limits

The dynamic OS-pipe work-stealing COW fork + Rust EOS post-processor + `memfd`/`mmap` IPC path activates inside
single-process `scratch_dataset_maps` bakes on POSIX hosts with `os.fork` and fast HuggingFace tokenizers
(`tokenizer_backend: hf`); multi-rank training dataset maps continue using on-disk rank-coordinated caches so
followers share the writer's output. Text mode only: chat-template preprocessing still maps row by row. Input Parquet
files and intermediate Arrow IPC batches reside in RAM during the bake, so corpora larger than host memory should use
sharded inputs.

## Acknowledgment

- Rules read and accepted by: <!-- to be filled by the team lead -->
