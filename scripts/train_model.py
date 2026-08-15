"""Train logistic 1X2 on the free match panel and report vs bookmakers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd

from football_prediction.config import PROJECT_ROOT, load_config
from football_prediction.features.panel import build_feature_table
from football_prediction.models.classifier import SUPPORTED_MODELS
from football_prediction.training import (
    TrainResult,
    evaluate_market_slices,
    evaluate_split,
    forward_select,
    save_metrics,
    split_by_season,
    train_classifier,
)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the thesis 1X2 model")
    parser.add_argument("--test-season", type=int, default=2025)
    parser.add_argument("--lookback", type=int, default=7)
    parser.add_argument(
        "--all-features",
        action="store_true",
        help="Skip forward selection and train on every diff_ column",
    )
    parser.add_argument(
        "--refit-all",
        action="store_true",
        help="After hold-out evaluation, refit selected features on train+test for live use",
    )
    parser.add_argument(
        "--model",
        choices=list(SUPPORTED_MODELS),
        default="logistic",
        help="Probability model. CatBoost uses 2023 as early-stopping validation.",
    )
    args = parser.parse_args(argv)

    panel_path: Path = PROJECT_ROOT / "data" / "processed" / "matches.csv"
    if not panel_path.exists():
        print(f"Missing {panel_path}. Run scripts/ingest_free.py first.")
        return 1
    try:
        panel: pd.DataFrame = pd.read_csv(panel_path, parse_dates=["kickoff"])
        features: pd.DataFrame = build_feature_table(panel, lookback_matches=args.lookback)
        train, test = split_by_season(features, test_season=args.test_season)
        config = load_config()
        selection_path: list[dict[str, object]] = []
        selected: list[str] | None = None
        if not args.all_features:
            print(
                f"Forward selection on seasons < {int(train['season'].max())} "
                f"(validate {int(train['season'].max())})",
                flush=True,
            )
            selected, steps = forward_select(train, lookback_matches=args.lookback)
            selection_path = [
                {"feature": step.feature, "val_log_loss": step.val_log_loss} for step in steps
            ]
        fit_frame = train
        validation = None
        if args.model == "catboost":
            val_season: int = int(train["season"].max())
            fit_frame, validation = split_by_season(train, test_season=val_season)
            print(f"CatBoost early stopping on season {val_season}", flush=True)
        classifier = train_classifier(
            fit_frame,
            lookback_matches=args.lookback,
            feature_names=selected,
            model_name=args.model,
            validation=validation,
        )
        model_metrics, bookie_metrics, betting = evaluate_split(config, classifier, test)
        market_slices: dict[str, dict[str, object]] = evaluate_market_slices(
            config, classifier, test
        )
        live_classifier = classifier
        if args.refit_all:
            full = pd.concat([train, test], ignore_index=True)
            print(
                f"Refitting {args.model} on {len(full)} matches through season "
                f"{args.test_season} for live predictions",
                flush=True,
            )
            live_classifier = train_classifier(
                full,
                lookback_matches=args.lookback,
                feature_names=classifier.feature_names,
                model_name=args.model,
            )
    except Exception as exc:
        print(f"Training failed: {exc}")
        return 1

    model_dir: Path = PROJECT_ROOT / "models"
    model_path: Path = model_dir / f"{args.model}_1x2.joblib"
    live_classifier.save(model_path)
    features.to_csv(PROJECT_ROOT / "data" / "processed" / "features.csv", index=False)
    result = TrainResult(
        n_train=len(train),
        n_test=len(test),
        model_log_loss=model_metrics.log_loss,
        bookmaker_log_loss=bookie_metrics.log_loss,
        accuracy=model_metrics.accuracy,
        brier=model_metrics.brier,
        n_bets=betting.n_bets if betting is not None else 0,
        roi=betting.roi if betting is not None else 0.0,
        feature_names=classifier.feature_names,
        selection_path=selection_path,
        market_slices=market_slices,
    )
    save_metrics(result, model_dir / "metrics.json")
    print(
        "train={0} test={1} acc={2:.3f} logloss={3:.3f} (bookies {4:.3f}) "
        "brier={5:.3f} bets={6} roi={7:.1%}".format(
            result.n_train,
            result.n_test,
            result.accuracy,
            result.model_log_loss,
            result.bookmaker_log_loss,
            result.brier,
            result.n_bets,
            result.roi,
        )
    )
    print(f"Saved model to {model_path}")
    if selection_path:
        print("selected: " + ", ".join(str(step["feature"]) for step in selection_path))
    for source, slice_metrics in result.market_slices.items():
        print(
            "  {0}: n={1} logloss={2:.3f} (bookies {3:.3f}) bets={4} roi={5:.1%}".format(
                source,
                slice_metrics["n_test"],
                slice_metrics["model_log_loss"],
                slice_metrics["bookmaker_log_loss"],
                slice_metrics["n_bets"],
                slice_metrics["roi"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
