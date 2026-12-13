"""Combine candidate probabilities and write validated Stepik answers."""

import csv
import gzip
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from avito_price import (
    NONE,
    Chat,
    candidate_available,
    extract_candidates,
    validate_answer_csv,
    write_answer_csv,
)

COMPONENTS = ("v1", "v3")
TIE_TOLERANCE = 1e-15
Distribution = dict[str, float]
Scores = dict[str, Distribution]


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require_hash(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"{path} does not match the recorded SHA-256.")


def normalize(distribution: Mapping[str, float]) -> Distribution:
    """Keep the original candidate order when summing floating-point scores."""
    clipped = {text: max(score, 0.0) for text, score in distribution.items()}
    total = sum(clipped.values())
    return {text: score / total for text, score in clipped.items()} if total else {NONE: 1.0}


def result_distribution(result: Mapping) -> Distribution:
    probabilities: Distribution = {}
    for candidate in result["candidate_groups"]:
        text = candidate["text"]
        probabilities[text] = max(probabilities.get(text, 0.0), candidate["probability"])
    probabilities[NONE] = result["none_probability"]
    # The original scoring and export stages each normalized the scores.
    return normalize(normalize(probabilities))


def rank_price(bert: Distribution, roberta: Distribution, penalty: float = 0.0) -> tuple[str, float]:
    """Return the top price and its margin above NONE after equal-weight averaging."""
    prices = (bert.keys() | roberta.keys()) - {NONE}
    if not prices:
        return NONE, -math.inf

    averages = {text: 0.5 * bert.get(text, 0.0) + 0.5 * roberta.get(text, 0.0) for text in prices}
    highest = max(averages.values())
    # Match the original lexicographic tie break for numerically equal scores.
    best_price = min(text for text, score in averages.items() if highest - score <= TIE_TOLERANCE)
    none_score = 0.5 * bert.get(NONE, 0.0) + 0.5 * roberta.get(NONE, 0.0)
    margin = highest - none_score
    if penalty:
        ranked_scores = sorted(averages.values(), reverse=True)
        runner_up = ranked_scores[1] if len(ranked_scores) > 1 else 0.0
        margin -= penalty * max(0.0, runner_up - none_score)
    return best_price, margin


def choose_prices(
    chats: Iterable[Chat],
    bert_scores: Scores,
    roberta_scores: Scores,
    thresholds: Mapping[str, float],
    *,
    penalty: float = 0.0,
) -> dict[str, str]:
    answers = {}
    for chat in chats:
        price, margin = rank_price(bert_scores[chat.chat_id], roberta_scores[chat.chat_id], penalty)
        answers[chat.chat_id] = price if margin >= thresholds[chat.vertical] else NONE
    return answers


def read_test_scores(path: Path, chats: Sequence[Chat], test_hash: str) -> dict[str, Scores]:
    scores: dict[str, Scores] = {component: {} for component in COMPONENTS}
    expected_ids = {chat.chat_id for chat in chats}
    with gzip.open(path, "rt", encoding="utf-8") as file:
        header = json.loads(next(file))
        if header["_manifest"]["test_csv_sha256"] != test_hash:
            raise ValueError("The score bundle was generated for a different test.csv.")
        if header["_row_count"] != len(chats) * len(COMPONENTS):
            raise ValueError("Unexpected row count in the score bundle.")
        for line in file:
            row = json.loads(line)
            component_scores = scores[row["component"]]
            chat_id = row["chat_id"]
            if chat_id in component_scores:
                raise ValueError(f"Duplicate score for {row['component']}/{chat_id}.")
            component_scores[chat_id] = row["distribution"]
    if any(set(component_scores) != expected_ids for component_scores in scores.values()):
        raise ValueError("Each component must score every test chat exactly once.")
    return scores


def validate_submission(path: Path, chats: Sequence[Chat]) -> dict[str, int]:
    metadata = validate_answer_csv(path, chats)
    by_id = {chat.chat_id: chat for chat in chats}
    prices = 0
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            price = row["target_price"]
            if None in row or not price or not price.strip():
                raise ValueError(f"Invalid answer row for {row['chat_id']!r}.")
            if price != NONE:
                chat = by_id[row["chat_id"]]
                if not candidate_available(chat, extract_candidates(chat), price):
                    raise ValueError(f"{chat.chat_id}: {price!r} is not a buyer candidate.")
                prices += 1
    return {"rows": metadata["rows"], "prices": prices, "none": metadata["rows"] - prices}


def publish_answer(path: Path, chats: Sequence[Chat], predictions: Mapping[str, str]) -> dict[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Validate a complete temporary file before replacing the output.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        write_answer_csv(temporary, chats, predictions)
        metadata = validate_submission(temporary, chats)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return metadata
