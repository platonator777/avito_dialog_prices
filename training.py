"""Rebuild the final training sets and fine-tune the two selected scorers."""

import gzip
import hashlib
import json
import random
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from avito_price import (
    NONE,
    Candidate,
    Chat,
    candidate_available,
    chat_signature,
    clean_train,
    extract_candidates,
    load_csv,
)
from ensemble import require_hash
from synthetic_overlap import filter_synthetic_overlaps
from synthetic_v3 import SyntheticRecord, build_real_contrast_pairs, build_training_pairs

SEED = 42
EPOCHS = 2
EFFECTIVE_BATCH = 16
SYNTHETIC_WEIGHT = 0.5

# These are the exact base weight files used in the original fit.
BASE_MODELS = {
    "rubert": (
        "ai-forever/ruBert-base",
        "05f37a2ca9e333fd18f30cd0c96c68d274793c69",
        "6ab6521e029933cfd0731798544bf7d51876905752e760919c94e5eb4e37f851",
    ),
    "ruroberta": (
        "ai-forever/ruRoberta-large",
        "5192d064ca6ac67c14c40e017ce41612e010f05f",
        "291a66f96b85b5bde71c438b32833ec54884bf1d87b216950bbec30b9dcf407d",
    ),
}


@dataclass(frozen=True)
class TrainingExample:
    chat: Chat
    candidates: list[Candidate]
    rival: str | None = None
    source: str = "real"
    weight: float = 1.0


@dataclass(frozen=True)
class TrainingData:
    fit: list[Chat]
    roberta_examples: list[TrainingExample]


def _combine_training_splits(train: list[Chat], val: list[Chat]) -> list[Chat]:
    """Keep the original ordering, with train examples preceding val examples."""
    combined, _ = clean_train([*train, *val])
    train_ids = {chat.chat_id for chat in train}
    groups: dict[tuple[str, str], list[Chat]] = defaultdict(list)
    for chat in combined:
        groups[(chat.vertical, chat_signature(chat))].append(chat)

    def priority(chat: Chat) -> tuple[bool, str]:
        return chat.chat_id not in train_ids, chat.chat_id

    fit = [
        min(group, key=priority)
        for group in groups.values()
        if len({chat.target for chat in group}) == 1
    ]
    return sorted(fit, key=priority)


def _validate_fit(chats: list[Chat], recorded: dict) -> None:
    digest = hashlib.sha256()
    for chat in sorted(chats, key=lambda item: item.chat_id):
        digest.update(f"{chat.chat_id}\t{chat.target}\t{chat_signature(chat)}\n".encode("utf-8"))
    if len(chats) != recorded["source_fit_rows"] or digest.hexdigest() != recorded["fit_data_sha256"]:
        raise ValueError("Deduplication did not reproduce the archived train+val dataset.")


def _make_roberta_examples(
    real_chats: list[Chat], synthetic_records: list[SyntheticRecord], rivals: dict[str, str]
) -> tuple[list[TrainingExample], int]:
    examples = []
    for chat in real_chats:
        candidates = extract_candidates(chat)
        if candidates and (chat.target == NONE or candidate_available(chat, candidates, chat.target)):
            examples.append(TrainingExample(chat, candidates, rivals.get(chat.chat_id)))

    real_count = len(examples)
    for record in synthetic_records:
        chat = record.chat
        candidates = extract_candidates(chat)
        if not candidates or (chat.target != NONE and not candidate_available(chat, candidates, chat.target)):
            continue
        if record.rival not in (None, NONE) and not candidate_available(chat, candidates, record.rival):
            continue
        examples.append(TrainingExample(chat, candidates, record.rival, record.source, SYNTHETIC_WEIGHT))
    return examples, real_count


def prepare_training(data_dir: Path, artifacts: Path, work_dir: Path, recorded: dict) -> TrainingData:
    for name, digest in recorded["input_sha256"].items():
        require_hash(data_dir / f"{name}.csv", digest)
    train = load_csv(data_dir / "train.csv", labeled=True)
    val = load_csv(data_dir / "val.csv", labeled=True)
    test = load_csv(data_dir / "test.csv", labeled=False)
    fit = _combine_training_splits(train, val)
    _validate_fit(fit, recorded)

    clean_train_chats, _ = clean_train(train)
    fit_ids = {chat.chat_id for chat in fit}
    contrast_pool = [chat for chat in clean_train_chats if chat.chat_id in fit_ids]
    with tempfile.TemporaryDirectory() as temporary:
        oof_path = Path(temporary) / "inner_v1_oof.csv"
        with gzip.open(artifacts / "inner_v1_oof.csv.gz", "rb") as source, oof_path.open("wb") as target:
            shutil.copyfileobj(source, target)
        require_hash(oof_path, recorded["inner_oof_sha256"])
        contrasts, held_out, contrast_counts = build_real_contrast_pairs(
            contrast_pool, oof_path, seed=SEED + 111, min_training_pairs=300, max_training_pairs=400
        )

    held_out_ids = {pair.source.chat_id for pair in held_out}
    template_pool = [chat for chat in fit if chat.chat_id not in held_out_ids]
    templates, _ = build_training_pairs(template_pool, seed=SEED)
    # Test text participates only in the synthetic overlap check, as in the original fit.
    overlap_val = [*test, *val]
    templates = filter_synthetic_overlaps(templates, template_pool, overlap_val, test)

    source_ids = {pair.source.chat_id for pair in contrasts}
    other_chats = [chat for chat in template_pool if chat.chat_id not in source_ids]
    variants = filter_synthetic_overlaps(
        [pair.variant for pair in contrasts], other_chats, overlap_val, test
    )
    kept_source_ids = {record.source_chat_id for record in variants}
    contrast_pairs = [pair for pair in contrasts if pair.source.chat_id in kept_source_ids]
    template_ids = sorted({record.pair_id for record in templates})
    replaced_ids = set(random.Random(SEED + 907).sample(template_ids, len(contrast_pairs)))
    kept_templates = [record for record in templates if record.pair_id not in replaced_ids]
    rivals = {pair.source.chat_id: pair.variant.chat.target or NONE for pair in contrast_pairs}
    examples, real_count = _make_roberta_examples(template_pool, [*kept_templates, *variants], rivals)

    summary = {
        "fit_chats": len(fit),
        "contrast_pool_chats": len(contrast_pool),
        "contrast_candidates": contrast_counts,
        "contrast_pairs": len(contrast_pairs),
        "held_out_source_chats": len(held_out_ids),
        "kept_template_examples": len(kept_templates),
        "roberta_real_examples": real_count,
        "roberta_synthetic_examples": len(examples) - real_count,
    }
    original = json.loads((artifacts / "v3_synthetic_provenance.json").read_text(encoding="utf-8"))
    expected = {
        "contrast_candidates": original["real_contrast_candidates_by_vertical"],
        "contrast_pairs": original["real_contrast_pairs_used"],
        "held_out_source_chats": original["heldout_real_control_sources_excluded"],
        "kept_template_examples": original["template_examples_used"],
        **recorded["v3_example_counts"],
    }
    if any(summary[name] != count for name, count in expected.items()):
        raise ValueError(f"V3 training set differs from the original run: {summary}")

    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "training_data.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return TrainingData(fit, examples)


def _prepare_base_weights(tokenizers: Path, destination: Path) -> None:
    from huggingface_hub import hf_hub_download

    for directory, (repo, revision, digest) in BASE_MODELS.items():
        local_dir = destination / directory
        local_dir.mkdir(parents=True, exist_ok=True)
        weights = local_dir / "pytorch_model.bin"
        if not weights.is_file():
            hf_hub_download(repo, "pytorch_model.bin", revision=revision, local_dir=local_dir)
        require_hash(weights, digest)
        for config_file in (tokenizers / directory).iterdir():
            if config_file.suffix in {".json", ".txt"}:
                shutil.copyfile(config_file, local_dir / config_file.name)


def _fit_bert(chats: list[Chat], base_path: Path, checkpoint: Path) -> None:
    from transformer_model import encode_chat, load_tokenizer, save_checkpoint, train_fold

    tokenizer = load_tokenizer(base_path)
    encoded = [encode_chat(chat, tokenizer) for chat in chats]
    model, epochs = train_fold(
        encoded, list(range(len(encoded))), base_path,
        seed=SEED, epochs=EPOCHS, max_windows=4, effective_batch_chats=EFFECTIVE_BATCH,
        log_prefix="Final ruBERT",
    )
    temporary = checkpoint.with_suffix(".tmp")
    save_checkpoint(model, temporary, {"epoch_logs": epochs})
    temporary.replace(checkpoint)


def _fit_roberta(
    examples: list[TrainingExample], base_path: Path, checkpoint: Path, resume: bool
) -> None:
    from transformer_v3 import encode_chat_v3, load_tokenizer_v3, save_final_checkpoint_v3, train_one_model_v3

    tokenizer = load_tokenizer_v3(base_path)
    encoded = [
        encode_chat_v3(
            example.chat, tokenizer, candidates=example.candidates,
            rival=example.rival, source=example.source, sample_weight=example.weight,
        )
        for example in examples
    ]
    model, epochs, summary = train_one_model_v3(
        encoded, base_path, tokenizer, checkpoint.parent / "resume.pt",
        seed=SEED, epochs=EPOCHS, max_windows=1, effective_batch_chats=EFFECTIVE_BATCH,
        resume=resume,
    )
    save_final_checkpoint_v3(model, checkpoint, {"epoch_logs": epochs, "fit_summary": summary})


def train_models(
    data: TrainingData, tokenizers: Path, base_weights: Path, work_dir: Path, resume_v3: bool
) -> None:
    import torch

    from inference import BERT_CHECKPOINT, BERT_DIRECTORY, ROBERTA_CHECKPOINT, ROBERTA_DIRECTORY

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires an NVIDIA GPU accessible through CUDA.")
    if base_weights.resolve() == tokenizers.resolve():
        raise ValueError("Keep the base model downloads in a separate directory.")
    bert_checkpoint = work_dir / BERT_DIRECTORY / BERT_CHECKPOINT
    roberta_checkpoint = work_dir / ROBERTA_DIRECTORY / ROBERTA_CHECKPOINT
    resume_file = roberta_checkpoint.parent / "resume.pt"
    if resume_v3 and (not bert_checkpoint.is_file() or not resume_file.is_file()):
        raise FileNotFoundError("Resuming requires the completed ruBERT checkpoint and ruRoBERTa resume.pt.")

    _prepare_base_weights(tokenizers, base_weights)
    if not resume_v3:
        _fit_bert(data.fit, base_weights / BERT_DIRECTORY, bert_checkpoint)
        torch.cuda.empty_cache()
    _fit_roberta(data.roberta_examples, base_weights / ROBERTA_DIRECTORY, roberta_checkpoint, resume_v3)
    print(f"Finished training. To score test.csv, run predict --checkpoints \"{work_dir}\".", flush=True)
