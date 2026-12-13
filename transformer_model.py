"""ruBert candidate span scorer with chat-level softmax and sliding windows."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from avito_price import (
    Chat,
    Candidate,
    NONE,
    build_candidate_examples,
    extract_candidates,
    prediction_from_scores,
)

MODEL_NAME = "ai-forever/ruBert-base"
MAX_LENGTH = 384
OVERLAP = 96
WINDOW_CONTENT = MAX_LENGTH - 2
WINDOW_STEP = WINDOW_CONTENT - OVERLAP

FEATURE_NAMES = (
    "candidate_count_bucket", "buyer_numeric_count", "candidate_len", "message_position",
    "message_position_bucket", "relative_start", "candidate_rank_fraction", "candidate_is_max",
    "candidate_is_min", "value_log10", "relative_to_chat_max", "repeat_count", "upper_bound",
    "ambiguous", "has_numeric_digits", "has_decimal_mark", "has_grouping_space", "offer_cue_before",
    "offer_cue_after", "direct_offer", "question_nearby", "budget_nearby", "discount_nearby",
    "delivery_or_exchange_nearby", "date_or_duration_nearby", "measure_or_quantity_nearby",
    "negation_nearby", "seller_same_text", "seller_same_value",
)
RANK_FEATURE_NAMES = frozenset({
    "buyer_numeric_count", "candidate_rank_fraction", "candidate_is_max",
    "candidate_is_min", "value_log10", "relative_to_chat_max",
})


@dataclass
class EncodedChat:
    chat: Chat
    candidates: list[Candidate]
    windows: np.ndarray
    masks: np.ndarray
    candidate_windows: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    numeric_features: np.ndarray


def load_tokenizer(model_path: str | Path):
    # This is a BERT WordPiece tokenizer; Transformers 5 otherwise emits a generic
    # Mistral-regex warning for local configs without tokenizer_config.json.
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), use_fast=True, local_files_only=True, fix_mistral_regex=False,
    )
    if not tokenizer.is_fast:
        raise RuntimeError("ruBert tokenizer must be fast to preserve offset_mapping")
    for token in ("[unused1]", "[unused2]", "[SEP]", "[CLS]"):
        if tokenizer.convert_tokens_to_ids(token) == tokenizer.unk_token_id:
            raise RuntimeError(f"required role/special token is missing: {token}")
    return tokenizer


def serialize_chat(chat: Chat, include_seller_context: bool = True) -> tuple[str, list[int]]:
    pieces: list[str] = [f"Категория {chat.vertical} [SEP] "]
    message_offsets: list[int] = []
    size = len(pieces[0])
    for message in chat.messages:
        if message.side and not include_seller_context:
            message_offsets.append(0)
            continue
        marker = "[unused2] " if message.side else "[unused1] "
        pieces.append(marker)
        size += len(marker)
        message_offsets.append(size)
        pieces.append(message.text)
        size += len(message.text)
        pieces.append(" [SEP] ")
        size += len(" [SEP] ")
    return "".join(pieces), message_offsets


def _candidate_feature_vector(feature_dict: dict[str, Any]) -> np.ndarray:
    values = np.asarray([float(feature_dict.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite ruBert candidate features: {feature_dict}")
    # Keep outlier numeric ratios in a stable range for the FP16 candidate head.
    return np.clip(values, -100.0, 100.0)


def encode_chat(
    chat: Chat,
    tokenizer,
    include_seller_context: bool = True,
    numeric_rank: bool = True,
) -> EncodedChat:
    candidates = extract_candidates(chat)
    serialized, message_offsets = serialize_chat(chat, include_seller_context=include_seller_context)
    tokenized = tokenizer(
        serialized,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    input_ids = tokenized["input_ids"]
    offsets = tokenized["offset_mapping"]
    if not input_ids:
        input_ids = []
        offsets = []
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    if cls_id is None or sep_id is None or pad_id is None:
        raise RuntimeError("tokenizer lacks BERT CLS/SEP/PAD token IDs")

    window_ranges: list[tuple[int, int]] = []
    start = 0
    while start < len(input_ids):
        end = min(start + WINDOW_CONTENT, len(input_ids))
        window_ranges.append((start, end))
        if end == len(input_ids):
            break
        start += WINDOW_STEP
    if not window_ranges:
        window_ranges = [(0, 0)]

    windows = np.full((len(window_ranges), MAX_LENGTH), pad_id, dtype=np.int32)
    masks = np.zeros((len(window_ranges), MAX_LENGTH), dtype=np.int32)
    for window_index, (start, end) in enumerate(window_ranges):
        sequence = [cls_id, *input_ids[start:end], sep_id]
        windows[window_index, :len(sequence)] = sequence
        masks[window_index, :len(sequence)] = 1

    examples = build_candidate_examples(chat, candidates)
    candidate_windows: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    numeric: list[np.ndarray] = []
    usable_candidates: list[Candidate] = []
    for candidate_index, candidate in enumerate(candidates):
        char_start = message_offsets[candidate.message_index] + candidate.start
        char_end = message_offsets[candidate.message_index] + candidate.end
        token_indices = [
            token_index for token_index, (token_start, token_end) in enumerate(offsets)
            if token_end > token_start and token_start < char_end and token_end > char_start
        ]
        if not token_indices:
            continue
        first, last = token_indices[0], token_indices[-1]
        possible: list[tuple[int, int]] = []
        for window_index, (start, end) in enumerate(window_ranges):
            if start <= first and last < end:
                # Prefer the window that leaves the most context around this span.
                margin = min(first - start, end - 1 - last)
                possible.append((margin, window_index))
        if not possible:
            continue
        _, window_index = max(possible)
        window_start, _ = window_ranges[window_index]
        candidate_windows.append(window_index)
        starts.append(first - window_start + 1)
        ends.append(last - window_start + 1)
        feature_vector = _candidate_feature_vector(examples[candidate_index]["features"])
        if not include_seller_context:
            for name in ("seller_same_text", "seller_same_value"):
                feature_vector[FEATURE_NAMES.index(name)] = 0.0
        if not numeric_rank:
            for name in RANK_FEATURE_NAMES:
                feature_vector[FEATURE_NAMES.index(name)] = 0.0
        numeric.append(feature_vector)
        usable_candidates.append(candidate)

    if len(usable_candidates) != len(candidates):
        candidates = usable_candidates
    return EncodedChat(
        chat=chat,
        candidates=candidates,
        windows=windows,
        masks=masks,
        candidate_windows=np.asarray(candidate_windows, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        ends=np.asarray(ends, dtype=np.int64),
        numeric_features=np.asarray(numeric, dtype=np.float32).reshape((-1, len(FEATURE_NAMES))),
    )


def mean_span_states(hidden: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    """Pool the inclusive token span from each row of hidden states."""
    positions = torch.arange(hidden.shape[1], device=starts.device)[None, :]
    inside_span = (positions >= starts[:, None]) & (positions <= ends[:, None])
    span_totals = (hidden * inside_span.unsqueeze(-1)).sum(1)
    span_lengths = (ends - starts + 1).clamp(min=1)
    return span_totals / span_lengths.unsqueeze(-1)


class CandidateBert(nn.Module):
    """Score buyer spans and the NONE answer in separate model heads."""

    def __init__(self, encoder: nn.Module, hidden_size: int = 768):
        super().__init__()
        self.encoder = encoder
        self.candidate_head = nn.Sequential(
            nn.Linear(hidden_size * 3 + len(FEATURE_NAMES), hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 1),
        )
        self.none_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_windows: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        numeric_features: torch.Tensor,
        chat_windows: Sequence[tuple[int, int]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls_states = hidden[:, 0]
        none_states = torch.stack([cls_states[start:end].mean(0) for start, end in chat_windows])
        none_scores = self.none_head(none_states).squeeze(-1)
        if candidate_windows.numel() == 0:
            return hidden.new_empty((0,)), none_scores
        candidate_hidden = hidden[candidate_windows]
        span_rows = torch.arange(len(starts), device=starts.device)
        start_states = candidate_hidden[span_rows, starts]
        end_states = candidate_hidden[span_rows, ends]
        span_states = mean_span_states(candidate_hidden, starts, ends)
        combined = torch.cat((start_states, end_states, span_states, numeric_features), dim=-1)
        candidate_scores = self.candidate_head(combined).squeeze(-1)
        return candidate_scores, none_scores


def _new_model(model_path: str | Path, device: torch.device, gradient_checkpointing: bool = True) -> CandidateBert:
    encoder = AutoModel.from_pretrained(str(model_path), local_files_only=True)
    if gradient_checkpointing and hasattr(encoder, "gradient_checkpointing_enable"):
        try:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            encoder.gradient_checkpointing_enable()
    if hasattr(encoder.config, "use_cache"):
        encoder.config.use_cache = False
    hidden = getattr(encoder.config, "hidden_size", 768)
    return CandidateBert(encoder, hidden_size=hidden).to(device)


def _prepare_batch(encoded: Sequence[EncodedChat], device: torch.device):
    all_windows: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    chat_windows: list[tuple[int, int]] = []
    span_windows: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    numeric: list[np.ndarray] = []
    offsets: list[int] = []
    current = 0
    for item in encoded:
        count = len(item.windows)
        all_windows.append(item.windows)
        all_masks.append(item.masks)
        chat_windows.append((current, current + count))
        offsets.append(current)
        span_windows.extend((item.candidate_windows + current).tolist())
        starts.extend(item.starts.tolist())
        ends.extend(item.ends.tolist())
        if len(item.numeric_features):
            numeric.append(item.numeric_features)
        current += count
    input_ids = torch.as_tensor(np.concatenate(all_windows), dtype=torch.long, device=device)
    attention = torch.as_tensor(np.concatenate(all_masks), dtype=torch.long, device=device)
    span_window_tensor = torch.as_tensor(span_windows, dtype=torch.long, device=device)
    start_tensor = torch.as_tensor(starts, dtype=torch.long, device=device)
    end_tensor = torch.as_tensor(ends, dtype=torch.long, device=device)
    if numeric:
        feature_tensor = torch.as_tensor(np.concatenate(numeric), dtype=torch.float32, device=device)
    else:
        feature_tensor = torch.empty((0, len(FEATURE_NAMES)), dtype=torch.float32, device=device)
    return input_ids, attention, span_window_tensor, start_tensor, end_tensor, feature_tensor, chat_windows, offsets


def _batches(encoded: Sequence[EncodedChat], indices: Sequence[int], max_windows: int = 8, max_chats: int = 16):
    current: list[int] = []
    current_windows = 0
    for index in indices:
        count = len(encoded[index].windows)
        if current and (len(current) >= max_chats or current_windows + count > max_windows):
            yield current
            current, current_windows = [], 0
        current.append(index)
        current_windows += count
    if current:
        yield current


def _chat_loss(
    encoded: Sequence[EncodedChat], batch_indices: Sequence[int],
    candidate_scores: torch.Tensor, none_scores: torch.Tensor,
    hard_negative_by_chat: dict[str, set[str]] | None = None,
    hard_negative_weight: float = 1.0,
) -> torch.Tensor:
    losses = []
    cursor = 0
    for batch_position, index in enumerate(batch_indices):
        item = encoded[index]
        count = len(item.candidates)
        # Keep the shared-softmax normalization and accumulation in FP32 even when
        # the encoder/head run under FP16 autocast.
        local_scores = candidate_scores[cursor:cursor + count].float()
        cursor += count
        local_none = none_scores[batch_position:batch_position + 1].float()
        denominator_scores = local_scores
        if hard_negative_weight > 1.0 and hard_negative_by_chat:
            mined = hard_negative_by_chat.get(item.chat.chat_id, set())
            if mined:
                positives = {
                    candidate.text for candidate in item.candidates
                    if item.chat.target != NONE and candidate.text == item.chat.target
                }
                weight_mask = torch.as_tensor(
                    [candidate.text in mined and candidate.text not in positives for candidate in item.candidates],
                    dtype=torch.bool, device=local_scores.device,
                )
                if weight_mask.any():
                    denominator_scores = local_scores + weight_mask.to(local_scores.dtype) * math.log(hard_negative_weight)
        all_scores = torch.cat((denominator_scores, local_none))
        denominator = torch.logsumexp(all_scores, dim=0)
        if item.chat.target == NONE:
            losses.append(denominator - local_none[0])
        else:
            positive = [position for position, candidate in enumerate(item.candidates) if candidate.text == item.chat.target]
            if positive:
                losses.append(denominator - torch.logsumexp(local_scores[positive], dim=0))
    return torch.stack(losses).sum() if losses else candidate_scores.float().sum() * 0.0


def _trainable_indices(encoded: Sequence[EncodedChat], indices: Sequence[int]) -> list[int]:
    return [
        index for index in indices
        if encoded[index].chat.target == NONE
        or any(candidate.text == encoded[index].chat.target for candidate in encoded[index].candidates)
    ]


def train_fold(
    encoded: Sequence[EncodedChat], train_indices: Sequence[int], model_path: str | Path,
    seed: int = 42, epochs: int = 2, max_windows: int = 8, effective_batch_chats: int = 16,
    log_prefix: str = "fold", hard_negative_by_chat: dict[str, set[str]] | None = None,
    hard_negative_weight: float = 1.0,
) -> tuple[CandidateBert, list[dict[str, Any]]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; ruBert training was explicitly requested")
    device = torch.device("cuda")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = _new_model(model_path, device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 2e-5},
            {"params": list(model.candidate_head.parameters()) + list(model.none_head.parameters()), "lr": 1e-4},
        ],
        weight_decay=0.01,
    )
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=True)
    use_fp16 = True
    supervised = _trainable_indices(encoded, train_indices)
    epoch_logs: list[dict[str, Any]] = []
    optimizer.zero_grad(set_to_none=True)
    accumulation_chats = 0
    step = 0
    for epoch in range(epochs):
        model.train()
        order = list(supervised)
        random.Random(seed + epoch).shuffle(order)
        micro_batches = list(_batches(encoded, order, max_windows=max_windows))
        losses: list[float] = []
        started = time.time()
        for batch_number, batch_indices in enumerate(micro_batches):
            packed = _prepare_batch([encoded[index] for index in batch_indices], device)
            input_ids, attention, span_windows, starts, ends, numeric, chat_windows, _ = packed
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
                candidate_scores, none_scores = model(
                    input_ids, attention, span_windows, starts, ends, numeric, chat_windows
                )
            if not torch.isfinite(candidate_scores).all() or not torch.isfinite(none_scores).all():
                offending = [encoded[index].chat.chat_id for index in batch_indices]
                raise FloatingPointError(f"non-finite ruBert logits in {log_prefix} microbatch {batch_number + 1}: {offending[:8]}")
            loss_sum = _chat_loss(
                encoded, batch_indices, candidate_scores, none_scores,
                hard_negative_by_chat=hard_negative_by_chat,
                hard_negative_weight=hard_negative_weight,
            )
            if not torch.isfinite(loss_sum):
                offending = [encoded[index].chat.chat_id for index in batch_indices]
                raise FloatingPointError(f"non-finite ruBert loss in {log_prefix} microbatch {batch_number + 1}: {offending[:8]}")
            scaler.scale(loss_sum).backward()
            accumulation_chats += len(batch_indices)
            losses.append(float(loss_sum.detach().float().cpu()) / max(1, len(batch_indices)))
            final_micro = batch_number + 1 == len(micro_batches)
            if accumulation_chats >= effective_batch_chats or final_micro:
                scaler.unscale_(optimizer)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulation_chats)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accumulation_chats = 0
                step += 1
            if (batch_number + 1) % 100 == 0 or final_micro:
                print(
                    f"{log_prefix} epoch {epoch + 1}/{epochs}: microbatch {batch_number + 1}/{len(micro_batches)} "
                    f"loss={np.mean(losses[-100:]):.4f} cuda={torch.cuda.memory_allocated() / 1024**3:.2f}GiB",
                    flush=True,
                )
        epoch_logs.append(
            {
                "epoch": epoch + 1,
                "mean_chat_loss": float(np.mean(losses)) if losses else None,
                "microbatches": len(micro_batches),
                "optimizer_steps_total": step,
                "supervised_chats": len(supervised),
                "elapsed_seconds": time.time() - started,
            }
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return model, epoch_logs


@torch.no_grad()
def predict_indices(
    model: CandidateBert,
    encoded: Sequence[EncodedChat],
    indices: Sequence[int],
    max_windows: int = 12,
) -> dict[int, dict[str, Any]]:
    device = next(model.parameters()).device
    model.eval()
    outputs: dict[int, dict[str, Any]] = {}
    for batch_indices in _batches(encoded, indices, max_windows=max_windows, max_chats=16):
        packed = _prepare_batch([encoded[index] for index in batch_indices], device)
        input_ids, attention, span_windows, starts, ends, numeric, chat_windows, _ = packed
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            candidate_scores, none_scores = model(
                input_ids, attention, span_windows, starts, ends, numeric, chat_windows
            )
        candidate_scores = candidate_scores.float().cpu().tolist()
        none_scores = none_scores.float().cpu().tolist()
        cursor = 0
        for batch_position, index in enumerate(batch_indices):
            item = encoded[index]
            count = len(item.candidates)
            local = candidate_scores[cursor:cursor + count]
            cursor += count
            outputs[index] = prediction_from_scores(item.candidates, local, none_scores[batch_position])
    return outputs


def save_checkpoint(model: CandidateBert, path: str | Path, extra: dict[str, Any] | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_name": MODEL_NAME,
            "max_length": MAX_LENGTH,
            "overlap": OVERLAP,
            "feature_names": FEATURE_NAMES,
            "extra": extra or {},
        },
        path,
    )
