"""Screen generated contrast pairs against the real conversation splits."""

import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Sequence

from avito_price import Chat, mask_numbers
from synthetic_v3 import SyntheticRecord

Signature = tuple[tuple[bool, str], ...]


def _signature(chat: Chat, *, mask: bool) -> Signature:
    if mask:
        return tuple((message.side, mask_numbers(message.text).casefold()) for message in chat.messages)
    return tuple((message.side, message.text) for message in chat.messages)


def _word_shingles(signature: Signature) -> set[str]:
    words = [
        f"{'S' if seller else 'B'}:{word}"
        for seller, text in signature
        for word in re.findall(r"(?iu)[a-zа-яё]+", text)
    ]
    if len(words) < 3:
        return set(words)
    return {" ".join(words[index:index + 3]) for index in range(len(words) - 2)}


def _signature_text(signature: Signature) -> str:
    return " ".join(f"{'S' if seller else 'B'}:{text}" for seller, text in signature)


def _duplicated_generated_pairs(records: Sequence[SyntheticRecord]) -> set[str]:
    """Drop all pairs that contain a repeated generated conversation."""
    first_pair_by_signature: dict[Signature, str] = {}
    dropped_pairs: set[str] = set()
    for record in records:
        signature = _signature(record.chat, mask=False)
        # A pair may itself repeat the same text with a different target.
        if signature in first_pair_by_signature:
            dropped_pairs.update((first_pair_by_signature[signature], record.pair_id))
        else:
            first_pair_by_signature[signature] = record.pair_id
    return dropped_pairs


def filter_synthetic_overlaps(
    records: Sequence[SyntheticRecord],
    fit: Sequence[Chat],
    val: Sequence[Chat],
    test: Sequence[Chat],
) -> list[SyntheticRecord]:
    """Remove a whole pair if either member overlaps real or generated text."""
    real_signatures = [_signature(chat, mask=True) for split in (fit, val, test) for chat in split]
    exact_signatures = set(real_signatures)
    real_shingles = [_word_shingles(signature) for signature in real_signatures]
    real_roles = [tuple(seller for seller, _ in signature) for signature in real_signatures]
    inverted_index: dict[str, set[int]] = defaultdict(set)
    for index, shingles in enumerate(real_shingles):
        for shingle in shingles:
            inverted_index[shingle].add(index)

    dropped_pairs = _duplicated_generated_pairs(records)
    for record in records:
        signature = _signature(record.chat, mask=True)
        if signature in exact_signatures:
            dropped_pairs.add(record.pair_id)
            continue

        text = _signature_text(signature)
        shingles = _word_shingles(signature)
        if len(text) < 55 or not shingles:
            continue
        roles = tuple(seller for seller, _ in signature)
        neighbor_counts: Counter[int] = Counter()
        for shingle in shingles:
            neighbor_counts.update(inverted_index.get(shingle, ()))
        for index, shared_count in neighbor_counts.most_common(5):
            neighbor_shingles = real_shingles[index]
            if roles != real_roles[index] or not neighbor_shingles:
                continue
            union_size = len(shingles | neighbor_shingles)
            if shared_count / union_size < 0.35:
                continue
            neighbor_text = _signature_text(real_signatures[index])
            if SequenceMatcher(None, text, neighbor_text).ratio() >= 0.94:
                dropped_pairs.add(record.pair_id)
                break

    return [record for record in records if record.pair_id not in dropped_pairs]
