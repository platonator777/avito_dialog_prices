"""Single-run ruRoBERTa candidate scorer with role-aware windows and contrast loss."""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from avito_price import (
    Chat,
    Candidate,
    DELIVERY_RE,
    DISCOUNT_RE,
    MEASURE_RE,
    NONE,
    OFFER_AFTER_RE,
    OFFER_RE,
    candidate_features,
    comparable_value,
    compatible_currency,
    extract_candidates,
    prediction_from_scores,
)
from transformer_model import FEATURE_NAMES as BASE_FEATURE_NAMES
from transformer_model import MAX_LENGTH, OVERLAP, RANK_FEATURE_NAMES, mean_span_states


MODEL_NAME = "ai-forever/ruRoberta-large"
ROLE_TOKENS = ("<buyer>", "<seller>")
V3_FEATURE_NAMES = tuple(
    [name for name in BASE_FEATURE_NAMES if name not in RANK_FEATURE_NAMES and name != "seller_same_text"]
    + [
        "seller_same_exact",
        "seller_first_named",
        "seller_repeated_later",
        "short_reply_after_budget_question",
        "sentence_offer_before",
        "sentence_offer_after",
        "sentence_discount",
        "sentence_delivery_or_exchange",
        "sentence_measure_or_quantity",
        "sentence_negation",
        "candidate_has_unit",
        "candidate_is_nested",
        "candidate_has_longer_same_start",
        "candidate_continues_number",
        "comparable_offer_higher_count",
        "comparable_offer_lower_count",
        "context_present",
    ]
)
V3_RANK_FEATURES_REMOVED = sorted(RANK_FEATURE_NAMES)
ROLE_ID_MAP = {False: ROLE_TOKENS[0], True: ROLE_TOKENS[1]}


@dataclass
class EncodedChatV3:
    chat: Chat
    candidates: list[Candidate]
    windows: np.ndarray
    masks: np.ndarray
    candidate_windows: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    numeric_features: np.ndarray
    context_windows: np.ndarray
    context_starts: np.ndarray
    context_ends: np.ndarray
    candidate_context_indices: np.ndarray
    sample_weight: float = 1.0
    rival: str | None = None
    source: str = "real"


def load_tokenizer_v3(model_path: str | Path):
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), use_fast=True, local_files_only=True, fix_mistral_regex=False,
    )
    if not tokenizer.is_fast:
        raise RuntimeError("ruRoBERTa tokenizer must be fast to preserve offset_mapping")
    config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    tokenizer_vocab_size = int(tokenizer.vocab_size)
    tokenizer.add_special_tokens({"additional_special_tokens": list(ROLE_TOKENS)})
    if len(tokenizer) != tokenizer_vocab_size + len(ROLE_TOKENS):
        raise RuntimeError(
            f"role markers were not registered exactly once: tokenizer={len(tokenizer)}, "
            f"base tokenizer={tokenizer_vocab_size}"
        )
    role_ids: dict[str, int] = {}
    for token in ROLE_TOKENS:
        token_id = tokenizer.convert_tokens_to_ids(token)
        encoded = tokenizer(token, add_special_tokens=False)["input_ids"]
        if token_id == tokenizer.unk_token_id or encoded != [token_id]:
            raise RuntimeError(f"role marker is not a single registered token: {token} => {encoded}")
        role_ids[token] = token_id
    if role_ids[ROLE_TOKENS[0]] == role_ids[ROLE_TOKENS[1]]:
        raise RuntimeError("buyer and seller role markers share an ID")
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None or tokenizer.pad_token_id is None:
        raise RuntimeError("tokenizer lacks BOS/SEP/PAD token IDs")
    serialized = (
        f"Категория Goods {tokenizer.sep_token} {ROLE_TOKENS[0]} покупатель {tokenizer.sep_token} "
        f"{ROLE_TOKENS[1]} продавец {tokenizer.sep_token}"
    )
    ids = tokenizer(serialized, add_special_tokens=False)["input_ids"]
    if ids.count(role_ids[ROLE_TOKENS[0]]) != 1 or ids.count(role_ids[ROLE_TOKENS[1]]) != 1:
        raise RuntimeError("full chat serialization does not preserve one token per role marker")
    if tokenizer.cls_token_id != tokenizer.bos_token_id or tokenizer.sep_token_id != tokenizer.eos_token_id:
        raise RuntimeError("ruRoBERTa BOS/SEP token IDs differ from the encoder's CLS/EOS IDs")
    # This checkpoint declares eight extra rows beyond the 50,257 entries
    # documented in its own model card. Those rows have no tokenizer IDs and
    # are removed by _new_model_v3 after adding the two role markers.
    if int(config.vocab_size) < tokenizer_vocab_size:
        raise RuntimeError(
            f"checkpoint vocabulary is smaller than its tokenizer: {config.vocab_size} < {tokenizer_vocab_size}"
        )
    return tokenizer


def serialize_chat_v3(chat: Chat, tokenizer) -> tuple[str, list[int]]:
    separator = tokenizer.sep_token
    if not separator:
        raise RuntimeError("ruRoBERTa tokenizer has no SEP/EOS token string")
    pieces: list[str] = [f"Категория {chat.vertical} {separator} "]
    message_offsets: list[int] = []
    size = len(pieces[0])
    for message in chat.messages:
        marker = ROLE_ID_MAP[message.side] + " "
        pieces.append(marker)
        size += len(marker)
        message_offsets.append(size)
        pieces.append(message.text)
        size += len(message.text)
        tail = f" {separator} "
        pieces.append(tail)
        size += len(tail)
    return "".join(pieces), message_offsets


def _sentence_context(text: str, start: int, end: int) -> str:
    boundaries = [match.start() for match in re.finditer(r"(?<!\d)[.!?;\n](?!\d)", text)]
    left = max((position + 1 for position in boundaries if position < start), default=0)
    right = min((position for position in boundaries if position >= end), default=len(text))
    return text[left:right]


def _seller_candidates_by_message(chat: Chat) -> list[Candidate]:
    output: list[Candidate] = []
    for message_index, message in enumerate(chat.messages):
        if not message.side:
            continue
        local = Chat(chat.chat_id, chat.vertical, [type(message)(False, message.text)], chat.target)
        output.extend(
            Candidate(
                message_index, candidate.start, candidate.end, candidate.text, candidate.value,
                candidate.currency, candidate.scale, candidate.kind, candidate.is_upper_bound,
                candidate.ambiguous,
            )
            for candidate in extract_candidates(local)
        )
    return output


def _valid_offer_context(chat: Chat, candidate: Candidate) -> tuple[bool, str]:
    message = chat.messages[candidate.message_index]
    sentence = _sentence_context(message.text, candidate.start, candidate.end)
    before = message.text[max(0, candidate.start - 55):candidate.start]
    after = message.text[candidate.end:min(len(message.text), candidate.end + 70)]
    discount = bool(DISCOUNT_RE.search(sentence))
    delivery = bool(DELIVERY_RE.search(sentence))
    has_explicit_price = bool(re.search(r"(?iu)\b(?:за|дам|даю|бюджет|максимум|предлагаю|предложу|готов\w*)\b", before))
    if (discount or delivery) and not has_explicit_price:
        return False, sentence
    return bool(OFFER_RE.search(before) or OFFER_AFTER_RE.search(after)), sentence


def _same_amount(left: Candidate, right: Candidate) -> bool:
    left_value = comparable_value(left)
    right_value = comparable_value(right)
    return (
        left.text == right.text
        or left_value is not None and left_value == right_value and compatible_currency(left, right)
    )


def _candidate_feature_dict(
    chat: Chat,
    candidates: Sequence[Candidate],
    candidate: Candidate,
    seller_candidates: Sequence[Candidate],
    preceding_seller: dict[int, int],
    context_present: bool,
) -> dict[str, float]:
    old = candidate_features(chat, candidates, candidate, seller_candidates=seller_candidates)
    message = chat.messages[candidate.message_index]
    sentence = _sentence_context(message.text, candidate.start, candidate.end)
    before = message.text[max(0, candidate.start - 55):candidate.start]
    after = message.text[candidate.end:min(len(message.text), candidate.end + 70)]
    seller_same = [item for item in seller_candidates if _same_amount(candidate, item)]
    prior_seller_index = preceding_seller.get(candidate.message_index)
    prior_seller_text = chat.messages[prior_seller_index].text if prior_seller_index is not None else ""
    other_candidates = [item for item in candidates if item is not candidate]
    nested = any(
        item.message_index == candidate.message_index
        and item.start <= candidate.start and candidate.end <= item.end
        and (item.start, item.end) != (candidate.start, candidate.end)
        for item in other_candidates
    )
    longer_same_start = any(
        item.message_index == candidate.message_index
        and item.start == candidate.start and item.end > candidate.end
        for item in other_candidates
    )
    continues = bool(re.match(r"(?iu)(?:\d|[.,]\d|[а-яё]{1,14})", message.text[candidate.end:]))
    this_is_offer, _ = _valid_offer_context(chat, candidate)
    higher = 0
    lower = 0
    if this_is_offer:
        for other in candidates:
            if other is candidate or other.message_index == candidate.message_index and not (
                candidate.end <= other.start or other.end <= candidate.start
            ):
                continue
            other_value = comparable_value(other)
            this_value = comparable_value(candidate)
            other_is_offer, _ = _valid_offer_context(chat, other)
            if this_value is None or other_value is None or not other_is_offer or not compatible_currency(candidate, other):
                continue
            higher += int(other_value > this_value)
            lower += int(other_value < this_value)
    prior_same = [item for item in seller_same if item.message_index < candidate.message_index]
    later_same = [item for item in seller_same if item.message_index > candidate.message_index]
    short_reply = len(candidate.text.strip()) <= 24 and bool(
        re.search(r"(?iu)(бюджет|сколько готовы|сколько рассчитываете|в какую сумму|какую сумму|на какую сумму|за сколько)", prior_seller_text)
    )
    features: dict[str, float] = {
        name: float(old.get(name, 0.0))
        for name in V3_FEATURE_NAMES
        if name in old
    }
    features.update({
        "seller_same_exact": float(any(candidate.text == item.text for item in seller_candidates)),
        "seller_first_named": float(bool(prior_same)),
        "seller_repeated_later": float(bool(later_same)),
        "short_reply_after_budget_question": float(short_reply),
        "sentence_offer_before": float(bool(OFFER_RE.search(before))),
        "sentence_offer_after": float(bool(OFFER_AFTER_RE.search(after))),
        "sentence_discount": float(bool(DISCOUNT_RE.search(sentence))),
        "sentence_delivery_or_exchange": float(bool(DELIVERY_RE.search(sentence))),
        "sentence_measure_or_quantity": float(bool(MEASURE_RE.search(sentence))),
        "sentence_negation": float(bool(re.search(r"(?iu)(дорого|не готов|не могу|не подходит|нет|не соглас\w*|не потяну)", sentence))),
        "candidate_has_unit": float(bool(re.search(r"(?iu)(?:₽|руб\w*|тыс\w*|млн\w*|к\b|доллар\w*|евро)", candidate.text))),
        "candidate_is_nested": float(nested),
        "candidate_has_longer_same_start": float(longer_same_start),
        "candidate_continues_number": float(continues),
        "comparable_offer_higher_count": float(min(higher, 5)),
        "comparable_offer_lower_count": float(min(lower, 5)),
        "context_present": float(context_present),
        "seller_same_value": float(any(_same_amount(candidate, item) for item in seller_candidates)),
        "seller_same_text": float(any(candidate.text == item.text for item in seller_candidates)),
        "offer_cue_before": float(bool(OFFER_RE.search(before))),
        "offer_cue_after": float(bool(OFFER_AFTER_RE.search(after))),
        "direct_offer": float(this_is_offer),
        "discount_nearby": float(bool(DISCOUNT_RE.search(sentence))),
        "delivery_or_exchange_nearby": float(bool(DELIVERY_RE.search(sentence))),
        "date_or_duration_nearby": float(bool(re.search(r"(?iu)(?:дней|день|часов|часа|месяц|лет|год|года|до\s+\d+\.\d+)", sentence))),
        "measure_or_quantity_nearby": float(bool(MEASURE_RE.search(sentence))),
        "negation_nearby": float(bool(re.search(r"(?iu)(дорого|не готов|не могу|не подходит|нет|не соглас\w*|не потяну)", sentence))),
    })
    return features


def _feature_array(values: dict[str, float]) -> np.ndarray:
    array = np.asarray([float(values.get(name, 0.0)) for name in V3_FEATURE_NAMES], dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"non-finite v3 candidate features: {values}")
    return np.clip(array, -100.0, 100.0)


def _token_positions(offsets: Sequence[tuple[int, int]], char_start: int, char_end: int) -> list[int]:
    return [
        index for index, (token_start, token_end) in enumerate(offsets)
        if token_end > token_start and token_start < char_end and token_end > char_start
    ]


def token_span_is_aligned(
    offsets: Sequence[tuple[int, int]], char_start: int, char_end: int,
) -> bool:
    positions = _token_positions(offsets, char_start, char_end)
    if not positions:
        return False
    first, last = positions[0], positions[-1]
    return int(offsets[first][0]) == char_start and int(offsets[last][1]) == char_end


def encode_chat_v3(
    chat: Chat,
    tokenizer,
    sample_weight: float = 1.0,
    rival: str | None = None,
    source: str = "real",
    candidates: Sequence[Candidate] | None = None,
) -> EncodedChatV3:
    """Align buyer candidates and preceding seller turns to RoBERTa windows."""
    candidates = list(candidates if candidates is not None else extract_candidates(chat))
    serialized, message_offsets = serialize_chat_v3(chat, tokenizer)
    header = f"Категория {chat.vertical} {tokenizer.sep_token} "
    header_len = len(header)
    full = tokenizer(serialized, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    input_ids = list(full["input_ids"])
    offsets = [(int(start), int(end)) for start, end in full["offset_mapping"]]
    header_ids = tokenizer(header, add_special_tokens=False)["input_ids"]
    if input_ids[:len(header_ids)] != header_ids:
        raise RuntimeError("category prefix tokenization does not match the serialized chat prefix")
    body_start = len(header_ids)
    role_ids = {
        False: int(tokenizer.convert_tokens_to_ids(ROLE_TOKENS[0])),
        True: int(tokenizer.convert_tokens_to_ids(ROLE_TOKENS[1])),
    }
    role_starts: list[int] = []
    message_ends: list[int] = []
    running = header_len
    for message in chat.messages:
        marker = ROLE_ID_MAP[message.side]
        role_starts.append(running)
        running += len(marker) + len(" ") + len(message.text) + len(f" {tokenizer.sep_token} ")
        message_ends.append(running)

    body_capacity = MAX_LENGTH - 1 - len(header_ids) - 1 - 1
    if body_capacity <= OVERLAP:
        raise RuntimeError("category and role prefix leave no room for a useful token window")
    window_ranges: list[tuple[int, int, int]] = []
    start = body_start
    if start >= len(input_ids):
        window_ranges.append((body_start, body_start, role_ids[False]))
    else:
        while start < len(input_ids):
            end = min(start + body_capacity, len(input_ids))
            token_char = offsets[start][0] if offsets[start][1] > offsets[start][0] else header_len
            message_index = next(
                (index for index, (role_start, turn_end) in enumerate(zip(role_starts, message_ends))
                 if role_start <= token_char < turn_end),
                0,
            )
            role_id = role_ids[False]
            if input_ids[start] in role_ids.values():
                role_id = input_ids[start]
            elif chat.messages:
                role_id = role_ids[chat.messages[message_index].side]
            window_ranges.append((start, end, role_id))
            if end == len(input_ids):
                break
            start += body_capacity - OVERLAP

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    windows = np.full((len(window_ranges), MAX_LENGTH), pad_id, dtype=np.int32)
    masks = np.zeros((len(window_ranges), MAX_LENGTH), dtype=np.int32)
    role_prefixes: list[int] = []
    for window_index, (start, end, role_id) in enumerate(window_ranges):
        # If this chunk already begins at the role marker, it is the prefix role token.
        starts_at_role = bool(start < len(input_ids) and input_ids[start] == role_id)
        role_prefix = 0 if starts_at_role else 1
        role_prefixes.append(role_prefix)
        body = input_ids[start:end]
        content = [*header_ids, *([] if starts_at_role else [role_id]), *body]
        sequence = [cls_id, *content, sep_id]
        if len(sequence) > MAX_LENGTH:
            raise AssertionError(f"v3 window has {len(sequence)} tokens, maximum is {MAX_LENGTH}")
        windows[window_index, :len(sequence)] = sequence
        masks[window_index, :len(sequence)] = 1

    seller_candidates = _seller_candidates_by_message(chat)
    preceding_seller: dict[int, int] = {}
    last_seller: int | None = None
    for message_index, message in enumerate(chat.messages):
        if message.side:
            last_seller = message_index
        elif last_seller is not None:
            preceding_seller[message_index] = last_seller
    seller_token_ranges: dict[int, tuple[int, int]] = {}
    for seller_index in set(preceding_seller.values()):
        char_start = role_starts[seller_index]
        char_end = message_offsets[seller_index] + len(chat.messages[seller_index].text)
        positions = _token_positions(offsets, char_start, char_end)
        if positions:
            seller_token_ranges[seller_index] = (positions[0], positions[-1] + 1)

    candidate_windows: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    context_message_for_candidate: list[int | None] = []
    usable_candidates: list[Candidate] = []
    for candidate in candidates:
        char_start = message_offsets[candidate.message_index] + candidate.start
        char_end = message_offsets[candidate.message_index] + candidate.end
        token_indices = _token_positions(offsets, char_start, char_end)
        if not token_indices:
            continue
        first, last = token_indices[0], token_indices[-1]
        possible: list[tuple[int, int, int, int]] = []
        seller_index = preceding_seller.get(candidate.message_index)
        seller_range = seller_token_ranges.get(seller_index) if seller_index is not None else None
        for window_index, (window_start, window_end, _) in enumerate(window_ranges):
            if window_start <= first and last < window_end:
                margin = min(first - window_start, window_end - 1 - last)
                seller_full = int(bool(seller_range and window_start <= seller_range[0] and seller_range[1] <= window_end))
                overlap = (
                    max(0, min(window_end, seller_range[1]) - max(window_start, seller_range[0]))
                    if seller_range else 0
                )
                possible.append((seller_full, overlap, margin, window_index))
        if not possible:
            continue
        _, _, _, window_index = max(possible)
        window_start, window_end, _ = window_ranges[window_index]
        role_prefix = role_prefixes[window_index]
        content_start = 1 + len(header_ids) + role_prefix
        candidate_windows.append(window_index)
        starts.append(content_start + first - window_start)
        ends.append(content_start + last - window_start)
        context_message_for_candidate.append(seller_index if seller_range else None)
        usable_candidates.append(candidate)

    # Pool each preceding seller message once. If several candidate windows can
    # carry it, select the window used by the most of those candidates.
    message_to_window: dict[int, int] = {}
    for seller_index in set(index for index in context_message_for_candidate if index is not None):
        counts: dict[int, int] = {}
        for candidate_index, message_index in enumerate(context_message_for_candidate):
            if message_index == seller_index:
                counts[candidate_windows[candidate_index]] = counts.get(candidate_windows[candidate_index], 0) + 1
        if counts:
            message_to_window[seller_index] = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
    context_windows: list[int] = []
    context_starts: list[int] = []
    context_ends: list[int] = []
    context_index_by_message: dict[int, int] = {}
    for seller_index, context_window in sorted(message_to_window.items()):
        seller_start, seller_end = seller_token_ranges[seller_index]
        window_start, window_end, _ = window_ranges[context_window]
        clipped_start = max(window_start, seller_start)
        clipped_end = min(window_end, seller_end)
        if clipped_start >= clipped_end:
            continue
        role_prefix = role_prefixes[context_window]
        content_start = 1 + len(header_ids) + role_prefix
        context_index_by_message[seller_index] = len(context_windows)
        context_windows.append(context_window)
        context_starts.append(content_start + clipped_start - window_start)
        context_ends.append(content_start + clipped_end - window_start - 1)
    candidate_context_indices = [
        context_index_by_message.get(message_index, -1)
        if message_index is not None and candidate_windows[index] == message_to_window.get(message_index)
        else -1
        for index, message_index in enumerate(context_message_for_candidate)
    ]

    numeric: list[np.ndarray] = []
    for candidate_index, candidate in enumerate(usable_candidates):
        features = _candidate_feature_dict(
            chat, candidates, candidate, seller_candidates, preceding_seller,
            context_present=candidate_context_indices[candidate_index] >= 0,
        )
        numeric.append(_feature_array(features))

    return EncodedChatV3(
        chat=chat,
        candidates=usable_candidates,
        windows=windows,
        masks=masks,
        candidate_windows=np.asarray(candidate_windows, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        ends=np.asarray(ends, dtype=np.int64),
        numeric_features=np.asarray(numeric, dtype=np.float32).reshape((-1, len(V3_FEATURE_NAMES))),
        context_windows=np.asarray(context_windows, dtype=np.int64),
        context_starts=np.asarray(context_starts, dtype=np.int64),
        context_ends=np.asarray(context_ends, dtype=np.int64),
        candidate_context_indices=np.asarray(candidate_context_indices, dtype=np.int64),
        sample_weight=float(sample_weight),
        rival=rival,
        source=source,
    )


class CandidateRobertaV3(nn.Module):
    """Score buyer spans with the preceding seller turn as additional context."""

    def __init__(self, encoder: nn.Module, hidden_size: int):
        super().__init__()
        self.encoder = encoder
        self.candidate_head = nn.Sequential(
            nn.Linear(hidden_size * 4 + len(V3_FEATURE_NAMES), hidden_size),
            nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_size, 1),
        )
        self.none_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_size // 2, 1),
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
        context_windows: torch.Tensor,
        context_starts: torch.Tensor,
        context_ends: torch.Tensor,
        candidate_context_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # A long chat may require several overlapping windows even when the
        # microbatch limit is one. Encode windows serially so the large encoder
        # never materializes a multi-window activation batch on the 8 GiB card.
        hidden_parts = [
            self.encoder(input_ids=input_ids[index:index + 1], attention_mask=attention_mask[index:index + 1]).last_hidden_state
            for index in range(input_ids.shape[0])
        ]
        hidden = torch.cat(hidden_parts, dim=0)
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
        context_states = hidden.new_zeros((context_windows.numel(), hidden.shape[-1]))
        if context_windows.numel():
            context_states = mean_span_states(hidden[context_windows], context_starts, context_ends)
        presence = candidate_context_indices >= 0
        candidate_context = hidden.new_zeros((candidate_windows.numel(), hidden.shape[-1]))
        if context_states.numel() and presence.any():
            candidate_context[presence] = context_states[candidate_context_indices[presence]]
        numeric = numeric_features.to(start_states.dtype)
        combined = torch.cat((start_states, end_states, span_states, candidate_context, numeric), dim=-1)
        candidate_scores = self.candidate_head(combined).squeeze(-1)
        return candidate_scores, none_scores


def _new_model_v3(model_path: str | Path, tokenizer, device: torch.device) -> CandidateRobertaV3:
    config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    if tokenizer.pad_token_id is None:
        raise RuntimeError("ruRoBERTa tokenizer has no PAD token ID")
    # The published config says PAD=1, which collides with <s>; the vocabulary
    # and fast tokenizer both define <pad>=0. Use the tokenizer's actual ID.
    config.pad_token_id = int(tokenizer.pad_token_id)
    encoder = AutoModel.from_pretrained(str(model_path), config=config, local_files_only=True)
    if len(tokenizer) != encoder.get_input_embeddings().num_embeddings:
        encoder.resize_token_embeddings(len(tokenizer))
    if encoder.get_input_embeddings().num_embeddings != len(tokenizer):
        raise RuntimeError("tokenizer and model embedding sizes differ after role token registration")
    if int(encoder.config.pad_token_id) != int(tokenizer.pad_token_id):
        raise RuntimeError("effective encoder PAD ID differs from the fast tokenizer")
    for name in ("word_embeddings", "position_embeddings"):
        embedding = getattr(encoder.embeddings, name, None)
        if embedding is not None and embedding.padding_idx != tokenizer.pad_token_id:
            raise RuntimeError(f"Roberta {name} padding index differs from the tokenizer")
    if hasattr(encoder, "gradient_checkpointing_enable"):
        try:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            encoder.gradient_checkpointing_enable()
    if hasattr(encoder.config, "use_cache"):
        encoder.config.use_cache = False
    hidden = getattr(encoder.config, "hidden_size", 768)
    return CandidateRobertaV3(encoder, hidden_size=hidden).to(device)


def prepare_batch_v3(encoded: Sequence[EncodedChatV3], device: torch.device):
    all_windows: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    chat_windows: list[tuple[int, int]] = []
    span_windows: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    numeric: list[np.ndarray] = []
    context_windows: list[int] = []
    context_starts: list[int] = []
    context_ends: list[int] = []
    candidate_context_indices: list[int] = []
    current_window = 0
    current_context = 0
    for item in encoded:
        count = len(item.windows)
        all_windows.append(item.windows)
        all_masks.append(item.masks)
        chat_windows.append((current_window, current_window + count))
        span_windows.extend((item.candidate_windows + current_window).tolist())
        starts.extend(item.starts.tolist())
        ends.extend(item.ends.tolist())
        if len(item.numeric_features):
            numeric.append(item.numeric_features)
        context_windows.extend((item.context_windows + current_window).tolist())
        context_starts.extend(item.context_starts.tolist())
        context_ends.extend(item.context_ends.tolist())
        candidate_context_indices.extend(
            (index + current_context) if index >= 0 else -1
            for index in item.candidate_context_indices.tolist()
        )
        current_window += count
        current_context += len(item.context_windows)
    windows = np.concatenate(all_windows)
    masks = np.concatenate(all_masks)
    active = int(masks.sum(axis=1).max())
    active = min(MAX_LENGTH, int(math.ceil(active / 8) * 8))
    input_ids = torch.as_tensor(windows[:, :active], dtype=torch.long, device=device)
    attention = torch.as_tensor(masks[:, :active], dtype=torch.long, device=device)
    span_window_tensor = torch.as_tensor(span_windows, dtype=torch.long, device=device)
    start_tensor = torch.as_tensor(starts, dtype=torch.long, device=device)
    end_tensor = torch.as_tensor(ends, dtype=torch.long, device=device)
    feature_tensor = (
        torch.as_tensor(np.concatenate(numeric), dtype=torch.float32, device=device)
        if numeric else torch.empty((0, len(V3_FEATURE_NAMES)), dtype=torch.float32, device=device)
    )
    context_window_tensor = torch.as_tensor(context_windows, dtype=torch.long, device=device)
    context_start_tensor = torch.as_tensor(context_starts, dtype=torch.long, device=device)
    context_end_tensor = torch.as_tensor(context_ends, dtype=torch.long, device=device)
    context_index_tensor = torch.as_tensor(candidate_context_indices, dtype=torch.long, device=device)
    return (
        input_ids, attention, span_window_tensor, start_tensor, end_tensor, feature_tensor, chat_windows,
        context_window_tensor, context_start_tensor, context_end_tensor, context_index_tensor,
        int(windows.shape[0] * MAX_LENGTH), int(windows.shape[0] * active),
    )


def _batches_v3(
    encoded: Sequence[EncodedChatV3],
    indices: Sequence[int],
    max_windows: int = 1,
    max_chats: int = 16,
    seed: int = 42,
) -> list[list[int]]:
    order = list(indices)
    random.Random(seed).shuffle(order)
    buckets: list[int] = []
    bucket_size = 128
    for offset in range(0, len(order), bucket_size):
        bucket = order[offset:offset + bucket_size]
        bucket.sort(key=lambda index: (len(encoded[index].windows), int(encoded[index].masks.sum(axis=1).max())))
        buckets.extend(bucket)
    batches: list[list[int]] = []
    current: list[int] = []
    current_windows = 0
    for index in buckets:
        count = len(encoded[index].windows)
        if current and (len(current) >= max_chats or current_windows + count > max_windows):
            batches.append(current)
            current, current_windows = [], 0
        current.append(index)
        current_windows += count
    if current:
        batches.append(current)
    random.Random(seed + 1).shuffle(batches)
    return batches


def _grouped_score(scores: torch.Tensor, candidates: Sequence[Candidate], target: str) -> torch.Tensor | None:
    positions = [index for index, candidate in enumerate(candidates) if candidate.text == target]
    if not positions:
        return None
    return torch.logsumexp(scores[positions], dim=0)


def chat_loss_v3(
    encoded: Sequence[EncodedChatV3],
    batch_indices: Sequence[int],
    candidate_scores: torch.Tensor,
    none_scores: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    weighted_losses: list[torch.Tensor] = []
    weight_sum = 0.0
    cursor = 0
    for batch_position, index in enumerate(batch_indices):
        item = encoded[index]
        count = len(item.candidates)
        local_scores = candidate_scores[cursor:cursor + count].float()
        cursor += count
        none_score = none_scores[batch_position].float()
        all_scores = torch.cat((local_scores, none_score.reshape(1)))
        denominator = torch.logsumexp(all_scores, dim=0)
        gold_score = none_score if item.chat.target == NONE else _grouped_score(local_scores, item.candidates, item.chat.target or "")
        if gold_score is None:
            raise ValueError(f"training chat has no exact gold candidate: {item.chat.chat_id}")
        loss = denominator - gold_score
        if item.rival not in (None, item.chat.target):
            rival_score = none_score if item.rival == NONE else _grouped_score(local_scores, item.candidates, item.rival)
            if rival_score is None:
                raise ValueError(f"contrast rival is not an exact candidate in {item.chat.chat_id}: {item.rival!r}")
            loss = loss + 0.2 * torch.nn.functional.softplus(rival_score - gold_score)
        sample_weight = float(item.sample_weight)
        weighted_losses.append(sample_weight * loss)
        weight_sum += sample_weight
    if not weighted_losses:
        return candidate_scores.float().sum() * 0.0, 0.0
    return torch.stack(weighted_losses).sum(), weight_sum


def _trainable_indices_v3(encoded: Sequence[EncodedChatV3]) -> list[int]:
    return [
        index for index, item in enumerate(encoded)
        if item.candidates and (item.chat.target == NONE or any(c.text == item.chat.target for c in item.candidates))
    ]


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _save_training_state(
    path: Path,
    model: CandidateRobertaV3,
    optimizer: torch.optim.Optimizer,
    scaler,
    epoch: int,
    next_batch: int,
    step: int,
    epoch_logs: list[dict[str, Any]],
    progress_state: dict[str, Any] | None = None,
) -> None:
    _atomic_torch_save({
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "next_batch": next_batch,
        "step": step,
        "epoch_logs": epoch_logs,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "overlap": OVERLAP,
        "feature_names": V3_FEATURE_NAMES,
        "progress_state": progress_state or {},
    }, path)


def train_one_model_v3(
    encoded: Sequence[EncodedChatV3],
    model_path: str | Path,
    tokenizer,
    checkpoint_path: str | Path,
    seed: int = 42,
    epochs: int = 2,
    max_windows: int = 1,
    effective_batch_chats: int = 16,
    resume: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    preflight_indices: Sequence[int] | None = None,
) -> tuple[CandidateRobertaV3, list[dict[str, Any]], dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; the required single ruRoBERTa training run cannot start")
    device = torch.device("cuda")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = _new_model_v3(model_path, tokenizer=tokenizer, device=device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 2e-5},
            {"params": list(model.candidate_head.parameters()) + list(model.none_head.parameters()), "lr": 1e-4},
        ],
        weight_decay=0.01,
        foreach=False,
    )
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=True)
    checkpoint = Path(checkpoint_path)
    start_epoch = 0
    next_batch = 0
    step = 0
    epoch_logs: list[dict[str, Any]] = []
    progress_state: dict[str, Any] = {}
    if resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"cannot resume: checkpoint not found at {checkpoint}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        _move_optimizer_state(optimizer, device)
        scaler.load_state_dict(saved["scaler"])
        start_epoch = int(saved["epoch"])
        next_batch = int(saved["next_batch"])
        step = int(saved["step"])
        epoch_logs = list(saved["epoch_logs"])
        progress_state = dict(saved.get("progress_state", {}))
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        if tuple(saved["feature_names"]) != V3_FEATURE_NAMES:
            raise RuntimeError("resume checkpoint was created by a different V3 feature schema")
    else:
        _save_training_state(checkpoint, model, optimizer, scaler, 0, 0, 0, [], {
            "elapsed_seconds": 0.0,
            "epoch_weighted_loss_total": 0.0,
            "epoch_weight_total": 0.0,
            "epoch_elapsed_seconds": 0.0,
            "padded_token_slots": 0,
            "active_token_slots": 0,
            "cuda_peak_memory_bytes": 0,
        })

    preflight_peak_bytes = 0
    if not resume and preflight_indices:
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        for index in sorted(set(preflight_indices)):
            packed = prepare_batch_v3([encoded[index]], device)
            (input_ids, attention, span_windows, starts, ends, numeric, chat_windows,
             context_windows, context_starts, context_ends, candidate_context_indices, _, _) = packed
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                candidate_scores, none_scores = model(
                    input_ids, attention, span_windows, starts, ends, numeric, chat_windows,
                    context_windows, context_starts, context_ends, candidate_context_indices,
                )
            if not torch.isfinite(candidate_scores).all() or not torch.isfinite(none_scores).all():
                raise FloatingPointError(f"non-finite logits in V3 preflight chat {encoded[index].chat.chat_id}")
            del packed, input_ids, attention, span_windows, starts, ends, numeric, chat_windows
            del context_windows, context_starts, context_ends, candidate_context_indices, candidate_scores, none_scores
        preflight_peak_bytes = int(torch.cuda.max_memory_allocated())
        torch.cuda.empty_cache()
        model.train()

    supervised = _trainable_indices_v3(encoded)
    if not supervised:
        raise RuntimeError("no supervised real or synthetic chats reached the trainer")
    optimizer.zero_grad(set_to_none=True)
    accumulation_weight = 0.0
    use_fp16 = True
    previous_peak_bytes = max(int(progress_state.get("cuda_peak_memory_bytes", 0)), preflight_peak_bytes)
    torch.cuda.reset_peak_memory_stats()
    overall_started = time.time() - float(progress_state.get("elapsed_seconds", 0.0))
    pad_original = int(progress_state.get("padded_token_slots", 0))
    pad_trimmed = int(progress_state.get("active_token_slots", 0))
    for epoch in range(start_epoch, epochs):
        model.train()
        batches = _batches_v3(encoded, supervised, max_windows=max_windows, seed=seed + epoch)
        first_batch = next_batch if epoch == start_epoch else 0
        if first_batch > len(batches):
            raise RuntimeError("resume checkpoint points beyond the current epoch")
        initial_epoch_elapsed = float(progress_state.get("epoch_elapsed_seconds", 0.0)) if epoch == start_epoch else 0.0
        started = time.time() - initial_epoch_elapsed
        weighted_loss_total = float(progress_state.get("epoch_weighted_loss_total", 0.0)) if epoch == start_epoch else 0.0
        weighted_total = float(progress_state.get("epoch_weight_total", 0.0)) if epoch == start_epoch else 0.0
        for batch_number in range(first_batch, len(batches)):
            batch_indices = batches[batch_number]
            packed = prepare_batch_v3([encoded[index] for index in batch_indices], device)
            (input_ids, attention, span_windows, starts, ends, numeric, chat_windows,
             context_windows, context_starts, context_ends, candidate_context_indices,
             original_slots, trimmed_slots) = packed
            pad_original += original_slots
            pad_trimmed += trimmed_slots
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
                candidate_scores, none_scores = model(
                    input_ids, attention, span_windows, starts, ends, numeric, chat_windows,
                    context_windows, context_starts, context_ends, candidate_context_indices,
                )
            if not torch.isfinite(candidate_scores).all() or not torch.isfinite(none_scores).all():
                ids = [encoded[index].chat.chat_id for index in batch_indices]
                raise FloatingPointError(f"non-finite V3 logits in microbatch {batch_number + 1}: {ids[:8]}")
            loss_sum, batch_weight = chat_loss_v3(encoded, batch_indices, candidate_scores, none_scores)
            if not torch.isfinite(loss_sum) or batch_weight <= 0:
                raise FloatingPointError(f"non-finite V3 loss at microbatch {batch_number + 1}")
            scaler.scale(loss_sum).backward()
            accumulation_weight += batch_weight
            weighted_loss_total += float(loss_sum.detach().float().cpu())
            weighted_total += batch_weight
            final_micro = batch_number + 1 == len(batches)
            did_step = False
            if accumulation_weight >= effective_batch_chats or final_micro:
                scaler.unscale_(optimizer)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulation_weight)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accumulation_weight = 0.0
                step += 1
                did_step = True
            if did_step and step % 100 == 0:
                current_peak = max(previous_peak_bytes, int(torch.cuda.max_memory_allocated()))
                progress_state = {
                    "elapsed_seconds": time.time() - overall_started,
                    "epoch_weighted_loss_total": weighted_loss_total,
                    "epoch_weight_total": weighted_total,
                    "epoch_elapsed_seconds": time.time() - started,
                    "padded_token_slots": pad_original,
                    "active_token_slots": pad_trimmed,
                    "cuda_peak_memory_bytes": current_peak,
                }
                _save_training_state(checkpoint, model, optimizer, scaler, epoch, batch_number + 1, step, epoch_logs, progress_state)
                if progress_callback:
                    progress_callback({
                        "epoch": epoch + 1, "microbatch": batch_number + 1, "microbatches": len(batches),
                        "optimizer_steps": step, "recent_mean_weighted_loss": weighted_loss_total / max(weighted_total, 1e-12),
                        "elapsed_seconds": time.time() - overall_started,
                        "cuda_peak_memory_bytes": current_peak,
                        "pad_slots_saved_fraction": 1.0 - pad_trimmed / max(pad_original, 1),
                    })
            if (batch_number + 1) % 100 == 0 or final_micro:
                print(
                    f"V3 epoch {epoch + 1}/{epochs}: microbatch {batch_number + 1}/{len(batches)} "
                    f"weighted_loss={weighted_loss_total / max(weighted_total, 1e-12):.4f} "
                    f"step={step} cuda={torch.cuda.memory_allocated() / 1024**3:.2f}GiB",
                    flush=True,
                )
        epoch_logs.append({
            "epoch": epoch + 1,
            "weighted_mean_chat_loss": weighted_loss_total / max(weighted_total, 1e-12),
            "microbatches": len(batches),
            "optimizer_steps_total": step,
            "supervised_chats": len(supervised),
            "elapsed_seconds": time.time() - started,
        })
        previous_peak_bytes = max(previous_peak_bytes, int(torch.cuda.max_memory_allocated()))
        progress_state = {
            "elapsed_seconds": time.time() - overall_started,
            "epoch_weighted_loss_total": 0.0,
            "epoch_weight_total": 0.0,
            "epoch_elapsed_seconds": 0.0,
            "padded_token_slots": pad_original,
            "active_token_slots": pad_trimmed,
            "cuda_peak_memory_bytes": previous_peak_bytes,
        }
        _save_training_state(checkpoint, model, optimizer, scaler, epoch + 1, 0, step, epoch_logs, progress_state)
        if progress_callback:
            progress_callback({
                "epoch": epoch + 1, "microbatch": len(batches), "microbatches": len(batches),
                "optimizer_steps": step, "recent_mean_weighted_loss": epoch_logs[-1]["weighted_mean_chat_loss"],
                "elapsed_seconds": time.time() - overall_started,
                "cuda_peak_memory_bytes": previous_peak_bytes,
                "pad_slots_saved_fraction": 1.0 - pad_trimmed / max(pad_original, 1),
            })
        next_batch = 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summary = {
        "fit_count": 1,
        "seed": seed,
        "optimizer": "AdamW",
        "epochs": epochs,
        "optimizer_steps": step,
        "elapsed_seconds": time.time() - overall_started,
        "cuda_peak_memory_bytes": max(previous_peak_bytes, int(torch.cuda.max_memory_allocated())),
        "cuda_peak_memory_gb": max(previous_peak_bytes, int(torch.cuda.max_memory_allocated())) / (1024 ** 3),
        "padded_token_slots": pad_original,
        "active_token_slots": pad_trimmed,
        "pad_slots_saved_fraction": 1.0 - pad_trimmed / max(pad_original, 1),
        "preflight_peak_memory_bytes": preflight_peak_bytes,
        "preflight_peak_memory_gb": preflight_peak_bytes / (1024 ** 3),
        "epoch_logs": epoch_logs,
    }
    return model, epoch_logs, summary


@torch.no_grad()
def predict_indices_v3(
    model: CandidateRobertaV3,
    encoded: Sequence[EncodedChatV3],
    indices: Sequence[int],
    max_windows: int = 1,
    seed: int = 13,
) -> dict[int, dict[str, Any]]:
    device = next(model.parameters()).device
    model.eval()
    outputs: dict[int, dict[str, Any]] = {}
    batches = _batches_v3(encoded, indices, max_windows=max_windows, max_chats=16, seed=seed)
    for batch_indices in batches:
        packed = prepare_batch_v3([encoded[index] for index in batch_indices], device)
        (input_ids, attention, span_windows, starts, ends, numeric, chat_windows,
         context_windows, context_starts, context_ends, candidate_context_indices, _, _) = packed
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            candidate_scores, none_scores = model(
                input_ids, attention, span_windows, starts, ends, numeric, chat_windows,
                context_windows, context_starts, context_ends, candidate_context_indices,
            )
        candidate_scores = candidate_scores.float().cpu().tolist()
        none_scores = none_scores.float().cpu().tolist()
        cursor = 0
        for batch_position, index in enumerate(batch_indices):
            item = encoded[index]
            count = len(item.candidates)
            outputs[index] = prediction_from_scores(
                item.candidates, candidate_scores[cursor:cursor + count], none_scores[batch_position], threshold=0.0,
            )
            cursor += count
    return outputs


def save_final_checkpoint_v3(model: CandidateRobertaV3, path: str | Path, extra: dict[str, Any]) -> None:
    _atomic_torch_save({
        "state_dict": model.state_dict(),
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "overlap": OVERLAP,
        "feature_names": V3_FEATURE_NAMES,
        "extra": extra,
    }, Path(path))
