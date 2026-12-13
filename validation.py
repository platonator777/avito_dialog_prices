"""Reproduce the grouped cross-validation metrics from archived model scores."""

import csv
import gzip
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from avito_price import Chat, clean_train, evaluation_metrics, load_csv, optimize_threshold_by_vertical
from ensemble import COMPONENTS, Scores, choose_prices, normalize, rank_price, require_hash

CALIBRATION = "inner_calibration"
EXTERNAL = "outer_external"


def _read_fold_scores(path: Path, fold: int, component: str) -> dict[str, Scores]:
    scores: dict[str, Scores] = {CALIBRATION: {}, EXTERNAL: {}}
    with gzip.open(path, "rt", encoding="utf-8") as file:
        header = json.loads(next(file))["_manifest"]
        if header["fold"] != fold or header["component"] != component:
            raise ValueError(f"{path} belongs to a different fold or component.")
        for line in file:
            row = json.loads(line)
            phase = scores[row["phase"]]
            chat_id = row["chat_id"]
            if chat_id in phase:
                raise ValueError(f"{path} contains duplicate scores for {chat_id}.")
            phase[chat_id] = normalize(row["distribution"])
    return scores


def _calibrate(chats: Sequence[Chat], scores: dict[str, Scores], penalty: float) -> Mapping[str, float]:
    prices, margins = {}, {}
    for chat in chats:
        chat_id = chat.chat_id
        prices[chat_id], margins[chat_id] = rank_price(
            scores["v1"][chat_id], scores["v3"][chat_id], penalty
        )
    return optimize_threshold_by_vertical(chats, margins, prices)["thresholds"]


def verify_local_cv(data_dir: Path, artifacts: Path, recorded: dict) -> dict[str, float | int]:
    train_csv = data_dir / "train.csv"
    require_hash(train_csv, recorded["input_sha256"]["train"])
    clean_chats, _ = clean_train(load_csv(train_csv, labeled=True))
    chats = {chat.chat_id: chat for chat in clean_chats}
    with (artifacts / "cv_fold_assignments.csv").open(encoding="utf-8", newline="") as file:
        assignments = {row["chat_id"]: row for row in csv.DictReader(file)}
    if chats.keys() != assignments.keys():
        raise ValueError("Fold assignments do not cover the cleaned training dataset.")

    predictions: dict[str, str] = {}
    for fold_number, settings in recorded["fold_calibration"].items():
        fold = int(fold_number)
        directory = artifacts / "cv" / fold_number
        scores = {
            name: _read_fold_scores(directory / f"{name}.jsonl.gz", fold, name)
            for name in COMPONENTS
        }
        calibration_ids = set(scores["v1"][CALIBRATION])
        external_ids = {chat_id for chat_id, row in assignments.items() if row["outer_fold"] == fold_number}
        if calibration_ids & external_ids:
            raise ValueError(f"Fold {fold}: calibration and external IDs overlap.")
        calibration_groups = {assignments[chat_id]["duplicate_group"] for chat_id in calibration_ids}
        external_groups = {assignments[chat_id]["duplicate_group"] for chat_id in external_ids}
        if calibration_groups & external_groups:
            raise ValueError(f"Fold {fold}: duplicate groups cross the calibration boundary.")
        if any(set(score[CALIBRATION]) != calibration_ids or set(score[EXTERNAL]) != external_ids
               for score in scores.values()):
            raise ValueError(f"Fold {fold}: component score coverage differs.")

        calibration = [chats[chat_id] for chat_id in sorted(calibration_ids)]
        external = [chats[chat_id] for chat_id in sorted(external_ids)]
        penalty = settings["penalty"]
        thresholds = _calibrate(calibration, {name: scores[name][CALIBRATION] for name in COMPONENTS}, penalty)
        if any(not math.isclose(value, settings["thresholds"][vertical], abs_tol=1e-14)
               for vertical, value in thresholds.items()):
            raise ValueError(f"Fold {fold}: could not reproduce the archived thresholds.")
        predictions.update(
            choose_prices(external, scores["v1"][EXTERNAL], scores["v3"][EXTERNAL], thresholds, penalty=penalty)
        )

    with (artifacts / "oof_predictions.csv").open(encoding="utf-8", newline="") as file:
        archived_predictions = {row["chat_id"]: row["prediction"] for row in csv.DictReader(file)}
    if predictions != archived_predictions or predictions.keys() != chats.keys():
        raise ValueError("The reconstructed fold predictions differ from the archived predictions.")

    held_out = [chat for chat in clean_chats if assignments[chat.chat_id]["outer_fold"] != "1"]
    all_folds = evaluation_metrics(clean_chats, predictions)
    held_out_predictions = {chat.chat_id: predictions[chat.chat_id] for chat in held_out}
    folds_2_to_5 = evaluation_metrics(held_out, held_out_predictions)
    for name, result in (("all_folds", all_folds), ("folds_2_to_5", folds_2_to_5)):
        comparable_result = {**result, "services_exact": result["verticals"]["Services"]["C"]}
        if comparable_result != recorded["local_cv"][name]:
            raise ValueError(f"Local metrics differ for {name}.")
    return {
        "oof_rows": len(predictions),
        "all_folds_macro_f1": all_folds["macro_f1"],
        "folds_2_to_5_macro_f1": folds_2_to_5["macro_f1"],
    }
