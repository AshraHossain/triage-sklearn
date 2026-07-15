"""
Cost-Sensitive Triage CLI — scikit-learn Portfolio Version

This is the production Python version of the Weka triage task.
Same problem domain, proper ML stack.

Usage:
    python cli.py --dossier dossier.txt --train train.csv --test test.csv --output results/

    python cli.py \
        --dossier dossier.txt \
        --train train.csv \
        --test test.csv \
        --output results/ \
        --model RandomForest \
        --cv 5 \
        --plot \
        --verbose
"""

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features.dossier_parser import parse_dossier
from features.model_pipeline import TriagePreprocessor, TriageModelTrainer
from features.report_generator import TriageReportGenerator


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cost-Sensitive Triage Trainer (scikit-learn)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dossier",  required=True, help="Path to adjudication dossier .txt")
    parser.add_argument("--train",    required=True, help="Training cases CSV")
    parser.add_argument("--test",     required=True, help="Held-out test cases CSV")
    parser.add_argument("--output",   default="results", help="Output directory")
    parser.add_argument("--model",
        choices=["RandomForest", "GradientBoosting", "LogisticRegression", "NaiveBayes", "best"],
        default="best",
        help="Model to train (best = auto-select by CV)"
    )
    parser.add_argument("--cv",       type=int, default=5, help="Cross-validation folds")
    parser.add_argument("--plot",     action="store_true", help="Generate diagnostic plots")
    parser.add_argument("--verbose",  "-v", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(args.verbose)
    logger = logging.getLogger("main")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ================================================================
    # MILESTONE 1: Parse Dossier Rules
    # ================================================================
    logger.info("=== MILESTONE 1: Parse Dossier Rules ===")

    dossier_text = Path(args.dossier).read_text(encoding="utf-8")
    logger.info(f"Dossier loaded: {len(dossier_text):,} chars")

    rules = parse_dossier(dossier_text)
    logger.info(f"Rules extracted: {rules.rules_extracted}")
    logger.info(f"Labels: {rules.label_precedence}")
    logger.info(f"FN penalty: {rules.fn_penalty}, FP penalty: {rules.fp_penalty}")

    with open(output_dir / "extracted_config.json", "w") as f:
        json.dump(rules.to_dict(), f, indent=2)
    logger.info("Config saved: extracted_config.json")

    # ================================================================
    # MILESTONE 2: Train Models
    # ================================================================
    logger.info("=== MILESTONE 2: Train Models ===")

    train_df = pd.read_csv(args.train)
    logger.info(f"Train records: {len(train_df)}")

    # Preprocess
    preprocessor = TriagePreprocessor(rules)
    X_train, y_train = preprocessor.fit_transform(train_df, label_col="label")
    logger.info(f"Features: {len(preprocessor.feature_names)}: {preprocessor.feature_names[:5]}...")

    # Train
    trainer = TriageModelTrainer(rules)
    trainer.preprocessor = preprocessor

    if args.model == "best":
        model = trainer.train_best(X_train, y_train, cv_folds=args.cv)
    else:
        model = trainer.train(X_train, y_train, model_name=args.model)

    # Cross-validation metrics
    cv_metrics = trainer.cross_validate_model(X_train, y_train, cv_folds=args.cv)
    with open(output_dir / "cv_metrics.json", "w") as f:
        json.dump(cv_metrics, f, indent=2)
    logger.info(f"CV weighted-F1: {cv_metrics['f1_weighted_mean']:.4f} "
                f"± {cv_metrics['f1_weighted_std']:.4f}")

    # Validate against dossier minimum criteria
    if cv_metrics["f1_weighted_mean"] < rules.min_weighted_f1:
        logger.warning(
            f"CV F1 {cv_metrics['f1_weighted_mean']:.4f} below "
            f"dossier minimum {rules.min_weighted_f1}"
        )

    # Save model
    model_path = output_dir / "triage_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "preprocessor": preprocessor, "rules": rules}, f)
    logger.info(f"Model saved: {model_path}")

    # ================================================================
    # MILESTONE 3: Generate Triage Report
    # ================================================================
    logger.info("=== MILESTONE 3: Generate Triage Report ===")

    test_df = pd.read_csv(args.test)
    logger.info(f"Test records: {len(test_df)}")

    X_test, y_test = preprocessor.transform(test_df, label_col="label")

    # Evaluate
    test_metrics = trainer.evaluate(X_test, y_test)
    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    # Validate test accuracy
    if test_metrics["accuracy"] < rules.min_accuracy:
        logger.warning(
            f"Test accuracy {test_metrics['accuracy']:.4f} below "
            f"dossier minimum {rules.min_accuracy}"
        )

    # Generate ranked report
    reporter = TriageReportGenerator(rules, model, preprocessor.feature_names)
    scores = reporter.score(X_test, y_test, df_original=test_df)

    reporter.write_json(scores, test_metrics, str(output_dir / "triage_report.json"))
    reporter.write_csv(scores, str(output_dir / "triage_report.csv"))

    if args.plot:
        reporter.plot_diagnostics(scores, str(output_dir / "plots"))

    # ================================================================
    # Summary
    # ================================================================
    logger.info("=== COMPLETE ===")
    print(f"\n{'='*50}")
    print(f"  Triage Analysis Complete")
    print(f"{'='*50}")
    print(f"  Model:          {trainer.best_model_name}")
    print(f"  CV F1 (wtd):    {cv_metrics['f1_weighted_mean']:.4f} ± {cv_metrics['f1_weighted_std']:.4f}")
    print(f"  Test Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"  Test F1 (wtd):  {test_metrics['f1_weighted']:.4f}")
    print(f"  Total Cost:     {test_metrics['total_cost']:.2f}")
    print(f"  Cases scored:   {len(scores)}")
    print(f"  Top case:       {scores[0].case_id} -> {scores[0].predicted_label} "
          f"(priority={scores[0].triage_priority:.3f})")
    print(f"\n  Outputs -> {output_dir}/")
    print(f"    extracted_config.json")
    print(f"    cv_metrics.json / test_metrics.json")
    print(f"    triage_model.pkl")
    print(f"    triage_report.json / triage_report.csv")

    return 0


if __name__ == "__main__":
    sys.exit(main())
