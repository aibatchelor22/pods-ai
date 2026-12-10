#!/usr/bin/env python3
"""Tune multispecies V2 aggregation with compact-crop 60-second inference.

The neural network runs once and its per-window probabilities are cached.  All
threshold and temporal searches then run on CPU.  To make a small validation
set harder to overfit, the script also performs stratified cross-validation:
each fold selects a configuration using the other folds, and the held-out
predictions are combined into an out-of-fold report.  Recording-bootstrap
confidence intervals are calculated from those out-of-fold predictions.

Use only a validation manifest.  Never pass the reserved test manifest.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import evaluate_orcasound_multispecies_cetacean as evaluation
import grid_search_orcasound_multispecies_cetacean as grid_search
from train_multispecies_cetacean_model import ECOTYPE_LABELS, SOURCE_LABELS, TRIGGER_LABELS


def clean(value: Any) -> str:
    return evaluation.clean(value)


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": digest,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--validation-csv", type=Path, required=True)
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/kaggle/working/multispecies_cetacean_fast_60s_tuning"),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--inference-path",
        choices=("compact-crop", "compact-interpolate", "padded-full-spectrogram"),
        default="compact-crop",
    )
    parser.add_argument("--segment-seconds", type=float, default=3.0)
    parser.add_argument("--hop-seconds", type=float, default=2.0)
    parser.add_argument("--reuse-window-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--cross-validation-folds", type=int, default=5)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--minimum-clips-per-class", type=int, default=10)
    parser.add_argument(
        "--ranking-metric",
        choices=("whale_macro_f1", "all_class_macro_f1", "accuracy"),
        default="whale_macro_f1",
    )
    parser.add_argument("--max-grid-runs", type=int, default=2000)
    parser.add_argument("--checkpoint-every", type=int, default=250)

    parser.add_argument("--trigger-thresholds", type=grid_search.floats, default=grid_search.floats("0.25,0.5,0.75,0.9,0.97"))
    parser.add_argument("--trigger-combinations", type=grid_search.strings({"gate", "product"}), default=["gate", "product"])
    parser.add_argument("--ecotype-modes", type=grid_search.strings({"srkw_tkw_conditional", "raw"}), default=["srkw_tkw_conditional"])
    parser.add_argument("--kw-source-thresholds", type=grid_search.floats, default=grid_search.floats("0,0.25,0.5,0.75"))
    parser.add_argument("--hw-source-thresholds", type=grid_search.floats, default=grid_search.floats("0,0.25,0.5,0.75"))
    parser.add_argument("--resident-ecotype-thresholds", type=grid_search.floats, default=grid_search.floats("0,0.4,0.5,0.7"))
    parser.add_argument("--transient-ecotype-thresholds", type=grid_search.floats, default=grid_search.floats("0,0.4,0.5,0.7"))
    parser.add_argument("--humpback-thresholds", type=grid_search.floats, default=grid_search.floats("0.2,0.3,0.4,0.5,0.6"))
    parser.add_argument("--resident-thresholds", type=grid_search.floats, default=grid_search.floats("0.02,0.05,0.1,0.2,0.4"))
    parser.add_argument("--transient-thresholds", type=grid_search.floats, default=grid_search.floats("0.05,0.1,0.2,0.3,0.5"))
    parser.add_argument("--top-ks", type=grid_search.integers, default=grid_search.integers("1,2,3"))
    parser.add_argument("--humpback-min-windows-values", type=grid_search.integers, default=grid_search.integers("1,2"))
    parser.add_argument("--resident-min-windows-values", type=grid_search.integers, default=grid_search.integers("1,2,3"))
    parser.add_argument("--transient-min-windows-values", type=grid_search.integers, default=grid_search.integers("1,2,3"))
    parser.add_argument("--smoothing-values", type=grid_search.booleans, default=[False])
    # Required by grid_search.configurations, although unused here.
    parser.add_argument("--resident-max-fp-rate", type=float, default=1.0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.segment_seconds <= 0 or args.hop_seconds <= 0:
        parser.error("batch size and window durations must be positive")
    if args.cross_validation_folds < 2:
        parser.error("--cross-validation-folds must be at least 2")
    if args.bootstrap_replicates < 0 or args.max_grid_runs < 1:
        parser.error("bootstrap replicates cannot be negative and max-grid-runs must be positive")
    return args


def load_manifest(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    if "Category" not in frame.columns:
        raise ValueError(f"{path} is missing Category")
    frame["actual_label"] = frame["Category"].map(lambda value: evaluation.normalize_label(clean(value)))
    invalid = ~frame["actual_label"].isin(evaluation.EVALUATION_LABELS)
    if invalid.any():
        raise ValueError(f"Unsupported categories: {sorted(frame.loc[invalid, 'Category'].astype(str).unique())}")
    frame = frame.reset_index(drop=True)
    # Builder-generated manifests already contain a sample_id column. Always
    # regenerate it after filtering/resetting so IDs are unique, contiguous,
    # and safe for cache grouping and cross-validation.
    if "sample_id" in frame.columns:
        frame = frame.drop(columns=["sample_id"])
    frame.insert(0, "sample_id", range(len(frame)))
    if frame.empty:
        raise ValueError("Validation manifest is empty")
    return frame


def predictor_probabilities(result: Any) -> tuple[dict[str, np.ndarray], str]:
    if isinstance(result, tuple) and len(result) == 2:
        probabilities, mode = result
        return probabilities, str(mode)
    return result, "full_spectrogram"


def infer_fast(
    model_name: str,
    manifest: pd.DataFrame,
    wav_dir: Path,
    batch_size: int,
    device: torch.device,
    amp: bool,
    segment_seconds: float,
    hop_seconds: float,
    inference_path: str,
) -> tuple[pd.DataFrame, float, dict[str, Any]]:
    try:
        from multispecies_cetacean_inference_full_spectrogram import (
            FullSpectrogramMultispeciesCetaceanInference,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Place multispecies_cetacean_inference_full_spectrogram.py and "
            "multispecies_cetacean_inference.py beside this script."
        ) from exc
    compact = inference_path != "padded-full-spectrogram"
    position_mode = "interpolate" if inference_path == "compact-interpolate" else "crop"
    predictor = FullSpectrogramMultispeciesCetaceanInference(
        model_name,
        device=str(device),
        inference_batch_size=batch_size,
        compact_ast_frames=compact,
        compact_position_embedding_mode=position_mode,
    )
    predictor.amp = bool(amp) and device.type == "cuda"
    preprocessing = evaluation.checkpoint_preprocessing(model_name)
    for name, value in preprocessing.items():
        if hasattr(predictor, name):
            setattr(predictor, name, value)

    frames: list[pd.DataFrame] = []
    modes: set[str] = set()
    started = time.perf_counter()
    try:
        for row_number, row in manifest.iterrows():
            wav_path = evaluation.resolve_wav(row, wav_dir)
            probabilities, mode = predictor_probabilities(
                predictor.predict_window_probabilities(
                    str(wav_path),
                    segment_duration=segment_seconds,
                    hop_duration=hop_seconds,
                )
            )
            modes.add(mode)
            count = int(probabilities["trigger"].shape[0])
            record = pd.DataFrame(
                {
                    "sample_id": np.full(count, int(row["sample_id"]), dtype=np.int64),
                    "category": np.full(count, clean(row["Category"]), dtype=object),
                    "actual_label": np.full(count, row["actual_label"], dtype=object),
                    "wav_path": np.full(count, str(wav_path), dtype=object),
                    "window_index": np.arange(count, dtype=np.int64),
                    "window_start_sec": np.arange(count, dtype=np.float64) * hop_seconds,
                    "Provider": np.full(count, clean(row.get("Provider")), dtype=object),
                    "Dataset": np.full(count, clean(row.get("Dataset")), dtype=object),
                    "source_recording_id": np.full(count, clean(row.get("source_recording_id")), dtype=object),
                    "feature_extraction_mode": np.full(count, mode, dtype=object),
                }
            )
            for label, index in TRIGGER_LABELS.items():
                record[f"trigger_{label}"] = probabilities["trigger"][:, index]
            for label, index in SOURCE_LABELS.items():
                record[f"source_{label}"] = probabilities["source"][:, index]
            for label, index in ECOTYPE_LABELS.items():
                record[f"ecotype_{label}"] = probabilities["ecotype"][:, index]
            frames.append(record)
            if (row_number + 1) % 25 == 0 or row_number + 1 == len(manifest):
                print(f"  inferred {row_number + 1:,}/{len(manifest):,} recordings")
        elapsed = time.perf_counter() - started
        identity = {
            "model_name": model_name,
            "model_directory": str(getattr(predictor, "model_directory", model_name)),
            "requested_inference_path": inference_path,
            "actual_feature_modes": sorted(modes),
            "preprocessing": preprocessing,
        }
        return pd.concat(frames, ignore_index=True), elapsed, identity
    finally:
        predictor.model.to("cpu")
        del predictor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def stratified_folds(manifest: pd.DataFrame, folds: int, seed: int) -> dict[int, int]:
    if folds > len(manifest):
        raise ValueError("Cross-validation folds cannot exceed recording count")
    assignments: dict[int, int] = {}
    # Round-robin each class/provider stratum, rotating its first fold by a
    # stable hash. This preserves rare providers better than class-only folds.
    for (label, provider), group in manifest.groupby(["actual_label", "Provider"], dropna=False):
        ids = group["sample_id"].astype(int).tolist()
        ids.sort(key=lambda value: hashlib.sha256(f"{seed}|{value}".encode()).hexdigest())
        offset = int(hashlib.sha256(f"{seed}|{label}|{provider}".encode()).hexdigest()[:8], 16) % folds
        for position, sample_id in enumerate(ids):
            assignments[sample_id] = (offset + position) % folds
    return assignments


def score_config(samples: list[evaluation.CachedSample], config: evaluation.AggregationConfig) -> dict[str, Any]:
    return evaluation.evaluate_cached_samples(samples, config)[2]


def best_config(
    samples: list[evaluation.CachedSample],
    configs: list[evaluation.AggregationConfig],
    metric: str,
) -> tuple[int, dict[str, Any]]:
    best_index = -1
    best_metrics: dict[str, Any] = {}
    best_key = (-math.inf, -math.inf, -math.inf)
    for index, config in enumerate(configs):
        metrics = score_config(samples, config)
        key = (float(metrics[metric]), float(metrics["accuracy"]), float(metrics["all_class_macro_f1"]))
        if key > best_key:
            best_index, best_metrics, best_key = index, metrics, key
    return best_index, best_metrics


def bootstrap_intervals(predictions: pd.DataFrame, replicates: int, seed: int) -> dict[str, dict[str, float]]:
    metrics = ("accuracy", "whale_macro_f1", "all_class_macro_f1")
    if replicates == 0:
        return {}
    rng = np.random.default_rng(seed)
    rows: dict[str, list[float]] = {name: [] for name in metrics}
    count = len(predictions)
    for _ in range(replicates):
        indices = rng.integers(0, count, size=count)
        _, values = evaluation.confusion_and_metrics(predictions.iloc[indices].reset_index(drop=True))
        for name in metrics:
            rows[name].append(float(values[name]))
    return {
        name: {
            "low_95": float(np.quantile(values, 0.025)),
            "median": float(np.quantile(values, 0.5)),
            "high_95": float(np.quantile(values, 0.975)),
        }
        for name, values in rows.items()
    }


def main() -> int:
    args = parse_args()
    if not args.validation_csv.is_file():
        raise FileNotFoundError(args.validation_csv)
    if not args.wav_dir.is_dir():
        raise NotADirectoryError(args.wav_dir)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.validation_csv)
    counts = manifest["actual_label"].value_counts().reindex(evaluation.EVALUATION_LABELS, fill_value=0)
    print("Validation recordings by class:")
    print(counts.to_string())
    if (counts < args.minimum_clips_per_class).any():
        weak = counts[counts < args.minimum_clips_per_class].to_dict()
        raise RuntimeError(
            f"Too few recordings for defensible tuning: {weak}. Lower "
            "--minimum-clips-per-class only for a diagnostic run."
        )
    if (counts < 30).any():
        print("WARNING: at least one class has fewer than 30 recordings; confidence intervals may be wide.")

    cache_path = output_dir / "fast_window_predictions.csv"
    cache_metadata_path = output_dir / "fast_window_predictions.json"
    expected = {
        "model_name": args.model_name,
        "validation_manifest": file_identity(args.validation_csv),
        "wav_dir": str(args.wav_dir.resolve()),
        "inference_path": args.inference_path,
        "segment_seconds": args.segment_seconds,
        "hop_seconds": args.hop_seconds,
    }
    reuse = False
    if args.reuse_window_cache and cache_path.is_file() and cache_metadata_path.is_file():
        metadata = json.loads(cache_metadata_path.read_text(encoding="utf-8"))
        reuse = metadata.get("cache_inputs") == expected
    if reuse:
        print(f"Reusing compatible fast-inference cache: {cache_path}")
        cache = pd.read_csv(cache_path, low_memory=False)
        inference_seconds = float(metadata.get("inference_seconds", 0.0))
        identity = metadata.get("model_identity", {})
    else:
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cache, inference_seconds, identity = infer_fast(
            args.model_name, manifest, args.wav_dir.resolve(), args.batch_size,
            device, args.amp, args.segment_seconds, args.hop_seconds,
            args.inference_path,
        )
        cache.to_csv(cache_path, index=False)
        cache_metadata_path.write_text(
            json.dumps(
                {
                    "cache_inputs": expected,
                    "model_identity": identity,
                    "inference_seconds": inference_seconds,
                    "recordings": len(manifest),
                    "windows": len(cache),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved fast-inference cache: {cache_path}")

    samples = evaluation.load_cached_samples(cache)
    sample_by_id = {sample.sample_id: sample for sample in samples}
    iterator, complete_grid, selected_runs = grid_search.configurations(args)
    configs = list(iterator)
    print(f"Grid configurations: {len(configs):,} selected from {complete_grid:,}")

    full_rows: list[dict[str, Any]] = []
    for run_number, config in enumerate(configs, start=1):
        metrics = score_config(samples, config)
        full_rows.append(grid_search.result_row(run_number, config, metrics))
        if run_number % args.checkpoint_every == 0 or run_number == len(configs):
            pd.DataFrame(full_rows).to_csv(output_dir / "full_validation_grid_results.csv", index=False)
            best = max(full_rows, key=lambda row: (row[args.ranking_metric], row["accuracy"]))
            print(f"  full grid {run_number:,}/{len(configs):,}; best {args.ranking_metric}={best[args.ranking_metric]:.4f}")
    full_results = pd.DataFrame(full_rows).sort_values(
        [args.ranking_metric, "accuracy", "all_class_macro_f1"], ascending=False
    )
    full_results.to_csv(output_dir / "full_validation_grid_results.csv", index=False)
    final_row = full_results.iloc[0]
    final_config = grid_search.config_from_result(final_row)
    final_predictions, final_matrix, final_metrics = evaluation.evaluate_cached_samples(samples, final_config)
    final_predictions.to_csv(output_dir / "selected_full_validation_predictions.csv", index=False)
    final_matrix.to_csv(output_dir / "selected_full_validation_confusion_matrix.csv")

    fold_map = stratified_folds(manifest, args.cross_validation_folds, args.seed)
    fold_records: list[dict[str, Any]] = []
    oof_parts: list[pd.DataFrame] = []
    for fold in range(args.cross_validation_folds):
        train_ids = [sample_id for sample_id, assigned in fold_map.items() if assigned != fold]
        held_ids = [sample_id for sample_id, assigned in fold_map.items() if assigned == fold]
        train_samples = [sample_by_id[value] for value in train_ids]
        held_samples = [sample_by_id[value] for value in held_ids]
        index, train_metrics = best_config(train_samples, configs, args.ranking_metric)
        chosen = configs[index]
        held_predictions, _, held_metrics = evaluation.evaluate_cached_samples(held_samples, chosen)
        held_predictions["fold"] = fold
        held_predictions["selected_config_index"] = index
        oof_parts.append(held_predictions)
        fold_records.append(
            {
                "fold": fold,
                "tuning_recordings": len(train_samples),
                "held_out_recordings": len(held_samples),
                "tuning_metric": train_metrics[args.ranking_metric],
                "held_out_whale_macro_f1": held_metrics["whale_macro_f1"],
                "held_out_all_class_macro_f1": held_metrics["all_class_macro_f1"],
                "held_out_accuracy": held_metrics["accuracy"],
                **asdict(chosen),
            }
        )
        print(
            f"  fold {fold + 1}/{args.cross_validation_folds}: "
            f"held-out whale macro F1={held_metrics['whale_macro_f1']:.4f}"
        )
    oof = pd.concat(oof_parts, ignore_index=True).sort_values("sample_id")
    oof_matrix, oof_metrics = evaluation.confusion_and_metrics(oof)
    intervals = bootstrap_intervals(oof, args.bootstrap_replicates, args.seed + 1)
    oof.to_csv(output_dir / "cross_validated_oof_predictions.csv", index=False)
    oof_matrix.to_csv(output_dir / "cross_validated_confusion_matrix.csv")
    pd.DataFrame(fold_records).to_csv(output_dir / "cross_validation_fold_selections.csv", index=False)

    report = {
        "model_name": args.model_name,
        "inference_path_requested": args.inference_path,
        "model_identity": identity,
        "recordings": len(manifest),
        "class_counts": counts.to_dict(),
        "inference_seconds": inference_seconds,
        "average_inference_seconds": inference_seconds / len(manifest),
        "selection_metric": args.ranking_metric,
        "grid": {"complete_size": complete_grid, "evaluated": selected_runs, "seed": args.seed},
        "selected_final_config": asdict(final_config),
        "selected_full_validation_metrics_optimistic": final_metrics,
        "cross_validated_metrics": oof_metrics,
        "cross_validated_bootstrap_95_percent_intervals": intervals,
        "small_set_warning": (
            "The final configuration is selected using all validation recordings. "
            "Use cross-validated metrics and bootstrap intervals to estimate generalization; "
            "use the untouched test set only once for the final report."
        ),
    }
    (output_dir / "selected_fast_tuning_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (output_dir / "selected_aggregation_config.json").write_text(
        json.dumps(asdict(final_config), indent=2), encoding="utf-8"
    )

    print("\n# Selected compact-crop operating point")
    for key, value in asdict(final_config).items():
        print(f"{key:31s}: {value}")
    print("\nFull-validation metrics (optimistic; used for final parameter choice)")
    print(f"Whale macro F1:     {final_metrics['whale_macro_f1']:.6f}")
    print(f"All-class macro F1: {final_metrics['all_class_macro_f1']:.6f}")
    print("\nCross-validated estimate (use this to judge the tuning procedure)")
    print(f"Whale macro F1:     {oof_metrics['whale_macro_f1']:.6f}")
    print(f"All-class macro F1: {oof_metrics['all_class_macro_f1']:.6f}")
    if intervals:
        ci = intervals["whale_macro_f1"]
        print(f"Whale macro F1 bootstrap 95% CI: [{ci['low_95']:.6f}, {ci['high_95']:.6f}]")
    print(f"\nSaved tuning outputs to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
