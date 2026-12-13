"""Reproduce the submitted price predictions from scores or model checkpoints."""

import argparse
import csv
import json
from pathlib import Path

from avito_price import VERTICALS, load_csv
from ensemble import (
    choose_prices,
    publish_answer,
    read_test_scores,
    require_hash,
    sha256,
    validate_submission,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPRODUCTION = ROOT / "reproduction"
RUNS = ROOT / "runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser("replay", help="Recreate the original CSV from saved scores.")
    replay.add_argument("--output", type=Path, default=RUNS / "answer_replayed.csv")

    predict = commands.add_parser("predict", help="Score test.csv with the model checkpoints.")
    predict.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    predict.add_argument("--checkpoints", type=Path, default=MODELS)
    predict.add_argument("--output", type=Path, default=RUNS / "answer_predicted.csv")

    verify = commands.add_parser("verify", help="Check CSV format and buyer price provenance.")
    verify.add_argument("answer", type=Path, nargs="?", default=ROOT / "answer.csv")

    commands.add_parser("cv", help="Recalculate local CV from saved fold scores.")

    prepare = commands.add_parser("prepare-training", help="Build and check the training datasets.")
    prepare.add_argument("--work-dir", type=Path, required=True)

    train = commands.add_parser("train", help="Fine-tune both scorers using the archived inner OOF.")
    train.add_argument("--work-dir", type=Path, required=True)
    train.add_argument("--base-weights", type=Path, default=RUNS / "base_weights")
    train.add_argument("--resume-v3", action="store_true", help="Resume a partial V3 training run.")
    return parser.parse_args()


def main() -> None:
    csv.field_size_limit(20_000_000)
    args = parse_args()
    recorded = json.loads((REPRODUCTION / "results.json").read_text(encoding="utf-8"))
    if args.command == "cv":
        from validation import verify_local_cv

        print(json.dumps(verify_local_cv(DATA, REPRODUCTION, recorded), indent=2))
        return

    if args.command in {"prepare-training", "train"}:
        from training import prepare_training, train_models

        if MODELS == args.work_dir.resolve() or MODELS in args.work_dir.resolve().parents:
            raise ValueError("Choose a work directory outside the submitted models directory.")
        training_data = prepare_training(DATA, REPRODUCTION, args.work_dir, recorded)
        if args.command == "train":
            train_models(training_data, MODELS, args.base_weights, args.work_dir, args.resume_v3)
        return

    test_path = DATA / "test.csv"
    expected_test_hash = recorded["input_sha256"]["test"]
    require_hash(test_path, expected_test_hash)
    chats = load_csv(test_path, labeled=False)
    if args.command == "verify":
        metadata = validate_submission(args.answer, chats)
        answer_hash = sha256(args.answer)
    else:
        if args.command == "replay":
            scores_path = REPRODUCTION / "test_component_scores.jsonl.gz"
            require_hash(scores_path, recorded["test_scores_sha256"])
            scores = read_test_scores(scores_path, chats, expected_test_hash)
        else:
            from inference import score_models

            scores = score_models(chats, MODELS, args.checkpoints, args.device)

        # Recompute the final thresholds from the archived calibration runs.
        from statistics import median

        thresholds = {
            vertical: median(
                fold["thresholds"][vertical] for fold in recorded["fold_calibration"].values()
            )
            for vertical in VERTICALS
        }
        if thresholds != recorded["final_thresholds"]:
            raise ValueError("The fold thresholds do not reproduce the final configuration.")
        predictions = choose_prices(chats, scores["v1"], scores["v3"], thresholds)
        metadata = publish_answer(args.output, chats, predictions)
        answer_hash = sha256(args.output)
        print(f"Answer written to {args.output}")

    matches_submission = answer_hash == recorded["answer_sha256"]
    print(json.dumps({**metadata, "sha256": answer_hash, "matches_submission": matches_submission}, indent=2))
    if args.command == "replay" and not matches_submission:
        raise RuntimeError("The regenerated file differs from the submitted answer.csv.")


if __name__ == "__main__":
    main()
