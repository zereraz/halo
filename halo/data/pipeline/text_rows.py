"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import os
from collections.abc import Callable
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.coordinated_map import fork_dynamic_ipc_arrow_batches
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def build_batched_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    include_attention_mask: bool = True,
) -> Callable[[dict[str, list[Any]]], dict[str, list[Any]]]:
    """Batched raw-text processor that drops empty/non-str rows in-place and encodes once per batch.
    Produces identical ``input_ids`` (and ``attention_mask`` when requested) to :func:`build_text_row_processor`
    followed by filtering."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    use_fast_backend = bool(getattr(tokenizer, "is_fast", False) and hasattr(tokenizer, "_tokenizer"))
    use_hf_batch = not use_fast_backend and hasattr(tokenizer, "batch_encode_plus")

    def process_batch(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        empty = {"input_ids": [], "attention_mask": []} if include_attention_mask else {"input_ids": []}
        texts = batch.get(text_field)
        if not texts:
            return empty
        valid_texts = [t for t in texts if isinstance(t, str) and t]
        if not valid_texts:
            return empty
        if use_fast_backend:
            encoded = [enc.ids for enc in tokenizer._tokenizer.encode_batch_fast(valid_texts, add_special_tokens=False)]
        elif use_hf_batch:
            encoded = tokenizer(
                valid_texts,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]
        else:
            encoded = [tokenizer(t, add_special_tokens=False, truncation=False)["input_ids"] for t in valid_texts]

        input_ids: list[list[int]] = []
        for ids in encoded:
            if cap is not None and len(ids) > cap:
                ids = ids[:cap]
            if add_eos:
                ids = [*ids, eos_id] if not use_fast_backend else (ids.append(eos_id) or ids)
            if ids:
                input_ids.append(ids)
        if include_attention_mask:
            return {"input_ids": input_ids, "attention_mask": [[1] * len(ids) for ids in input_ids]}
        return {"input_ids": input_ids}

    return process_batch


def tokenize_text_dataset_forked(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    num_proc: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    include_attention_mask: bool = True,
) -> Dataset:
    """Zero-pickle COW-forked raw-text tokenization with lock-free dynamic work-stealing and Rust EOS post-processing."""
    fields = [pa.field("input_ids", pa.list_(pa.int32()))]
    if include_attention_mask:
        fields.append(pa.field("attention_mask", pa.list_(pa.int32())))
    schema = pa.schema(fields)
    if text_field not in dataset.column_names or len(dataset) == 0:
        from datasets.table import InMemoryTable

        return Dataset(
            InMemoryTable(pa.Table.from_pydict({f.name: [] for f in fields}, schema=schema)),
            fingerprint="empty00000000000",
        )

    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    fast_tok = tokenizer._tokenizer
    text_col = dataset.data.column(text_field)
    is_str_col = pa.types.is_string(text_col.type) or pa.types.is_large_string(text_col.type)
    n_rows = len(text_col)
    chunk_size = max(256, (n_rows + 3999) // 4000)
    num_tasks = (n_rows + chunk_size - 1) // chunk_size
    w_count = max(1, min(num_proc, num_tasks))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    eos_str = tokenizer.convert_ids_to_tokens(eos_id) if add_eos and hasattr(tokenizer, "convert_ids_to_tokens") else None
    orig_pp = fast_tok.post_processor
    orig_trunc = fast_tok.truncation
    orig_pad = fast_tok.padding
    use_rust_eos = False
    if cap is None and add_eos and isinstance(eos_str, str) and eos_str:
        try:
            expected_probe = fast_tok.encode("a", add_special_tokens=False).ids + [int(eos_id)]
            fast_tok.post_processor = TemplateProcessing(
                single=["$A", eos_str],
                special_tokens=[(eos_str, int(eos_id))],
            )
            fast_tok.no_truncation()
            fast_tok.no_padding()
            if fast_tok.encode("a", add_special_tokens=True).ids == expected_probe:
                use_rust_eos = True
            else:
                fast_tok.post_processor = orig_pp
                if orig_trunc is not None:
                    fast_tok.enable_truncation(**orig_trunc)
                if orig_pad is not None:
                    fast_tok.enable_padding(**orig_pad)
        except Exception:
            fast_tok.post_processor = orig_pp
            if orig_trunc is not None:
                fast_tok.enable_truncation(**orig_trunc)
            if orig_pad is not None:
                fast_tok.enable_padding(**orig_pad)

    def _tokenize_chunk(tid: int) -> pa.RecordBatch | None:
        s = tid * chunk_size
        sl = text_col.slice(s, min(chunk_size, n_rows - s))
        if is_str_col and sl.null_count == 0 and (pc.min(pc.binary_length(sl)).as_py() or 0) > 0:
            valid = sl.to_pylist()
        else:
            valid = [t for t in sl.to_pylist() if isinstance(t, str) and t]
        if not valid:
            return None
        if use_rust_eos:
            out = [enc_item.ids for enc_item in fast_tok.encode_batch_fast(valid, add_special_tokens=True)]
        elif cap is None and add_eos:
            out = []
            for enc_item in fast_tok.encode_batch_fast(valid, add_special_tokens=False):
                ids = enc_item.ids
                ids.append(eos_id)
                out.append(ids)
        else:
            out = []
            for enc_item in fast_tok.encode_batch_fast(valid, add_special_tokens=False):
                ids = enc_item.ids
                if cap is not None and len(ids) > cap:
                    ids = ids[:cap]
                if add_eos:
                    ids.append(eos_id)
                if ids:
                    out.append(ids)
        if not out:
            return None
        ids_arr = pa.array(out, type=pa.list_(pa.int32()))
        arrays = [ids_arr]
        if include_attention_mask:
            ones = pa.repeat(pa.scalar(1, pa.int32()), len(ids_arr.values))
            arrays.append(pa.ListArray.from_arrays(ids_arr.offsets, ones))
        return pa.record_batch(arrays, schema=schema)

    fp_seed = f"tok|{getattr(dataset, '_fingerprint', '')}|{max_length}|{text_field}|{add_eos}|{cap}|{include_attention_mask}"
    try:
        return fork_dynamic_ipc_arrow_batches(w_count, num_tasks, schema, _tokenize_chunk, fp_seed)
    finally:
        if use_rust_eos:
            fast_tok.post_processor = orig_pp
            if orig_trunc is not None:
                fast_tok.enable_truncation(**orig_trunc)
            if orig_pad is not None:
                fast_tok.enable_padding(**orig_pad)
