"""Score conversations with the two fine-tuned neural checkpoints."""

from pathlib import Path
from typing import Sequence

import torch
from transformers import AutoConfig, AutoModel

from avito_price import NONE, Chat, extract_candidates
from ensemble import Scores, result_distribution
from transformer_model import (
    FEATURE_NAMES,
    MAX_LENGTH,
    OVERLAP,
    CandidateBert,
    encode_chat,
    load_tokenizer,
    predict_indices,
)
from transformer_v3 import (
    V3_FEATURE_NAMES,
    CandidateRobertaV3,
    encode_chat_v3,
    load_tokenizer_v3,
    predict_indices_v3,
)

BERT_DIRECTORY = "rubert"
ROBERTA_DIRECTORY = "ruroberta"
BERT_CHECKPOINT = "v1_candidate_scorer.pt"
ROBERTA_CHECKPOINT = "v3_candidate_scorer.pt"


def _read_weights(path: Path, expected_features: Sequence[str]) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if (
        tuple(checkpoint["feature_names"]) != tuple(expected_features)
        or checkpoint["max_length"] != MAX_LENGTH
        or checkpoint["overlap"] != OVERLAP
    ):
        raise ValueError(f"{path} uses a different feature or window schema.")
    return checkpoint["state_dict"]


def score_bert(
    chats: Sequence[Chat], model_dir: Path, checkpoint: Path, device: torch.device
) -> Scores:
    tokenizer = load_tokenizer(model_dir)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    config.use_cache = False
    model = CandidateBert(AutoModel.from_config(config), config.hidden_size)
    model.load_state_dict(_read_weights(checkpoint, FEATURE_NAMES))
    model.to(device)

    encoded = [encode_chat(chat, tokenizer) for chat in chats]
    results = predict_indices(model, encoded, list(range(len(encoded))), max_windows=8)
    return {chat.chat_id: result_distribution(results[index]) for index, chat in enumerate(chats)}


def score_roberta(
    chats: Sequence[Chat], model_dir: Path, checkpoint: Path, device: torch.device
) -> Scores:
    tokenizer = load_tokenizer_v3(model_dir)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    config.pad_token_id = tokenizer.pad_token_id
    config.vocab_size = len(tokenizer)
    config.use_cache = False
    model = CandidateRobertaV3(AutoModel.from_config(config), config.hidden_size)
    model.load_state_dict(_read_weights(checkpoint, V3_FEATURE_NAMES))
    model.to(device)

    scores: Scores = {}
    encoded = []
    for chat in chats:
        candidates = extract_candidates(chat)
        if candidates:
            encoded.append(encode_chat_v3(chat, tokenizer, candidates=candidates))
        else:
            scores[chat.chat_id] = {NONE: 1.0}

    results = predict_indices_v3(model, encoded, list(range(len(encoded))), max_windows=1)
    for index, encoded_chat in enumerate(encoded):
        scores[encoded_chat.chat.chat_id] = result_distribution(results[index])
    return scores


def score_models(
    chats: Sequence[Chat], model_dir: Path, checkpoints: Path, device_name: str
) -> dict[str, Scores]:
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu or the replay command.")
        torch.backends.cuda.matmul.allow_tf32 = True

    print(f"Scoring {len(chats)} chats with ruBERT on {device}.", flush=True)
    bert = score_bert(
        chats, model_dir / BERT_DIRECTORY,
        checkpoints / BERT_DIRECTORY / BERT_CHECKPOINT, device,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"Scoring {len(chats)} chats with ruRoBERTa on {device}.", flush=True)
    roberta = score_roberta(
        chats, model_dir / ROBERTA_DIRECTORY,
        checkpoints / ROBERTA_DIRECTORY / ROBERTA_CHECKPOINT, device,
    )
    return {"v1": bert, "v3": roberta}
