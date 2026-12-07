#!/usr/bin/env python3
"""Tune multispecies V2 decision thresholds on extracted validation clips.

This script deliberately tunes on the ``validation`` split and only exports an
inventory for the reserved ``test`` split.  Test audio is never inferred on.

The extracted dataset contains independent three-second examples, so this tool
can tune per-window trigger, source, ecotype, and final class thresholds.  It
cannot identify defensible values for temporal settings such as top-k,
minimum-window counts, or smoothing; those require continuous validation audio.

The script expects ``train_multispecies_cetacean_model.py`` and
``compare_multispecies_cetacean_validation_models.py`` beside it.  It uses the
same shard discovery, overlap masking, checkpoint loading, and checkpoint-
specific preprocessing as training and validation comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch

from compare_multispecies_cetacean_validation_models import (
    checkpoint_identity,
    checkpoint_preprocessing,
    dataset_hash,
    infer_model,
    row_is_remote,
)
from train_multispecies_cetacean_model import (
    ECOTYPE_LABELS,
    IGNORE_INDEX,
    SOURCE_ID2LABEL,
    SOURCE_LABELS,
    clean,
    discover_rows,
    load_overlap_audit,
)


OUTPUT_LABELS = ("other", "humpback", "resident", "transient")
OUTPUT_LABEL_TO_ID = {label: index for index, label in enumerate(OUTPUT_LABELS)}


def float_values(text: str) -> tuple[float, ...]:
    """Parse a comma-separated list of unique probabilities."""
    values = tuple(dict.fromkeys(float(value.strip()) for value in text.split(",")))
    if not values or any(not 0.0 <= value <= 1.0 for value in values):
        raise argparse.ArgumentTypeError("thresholds must be comma-separated values in [0, 1]")
    return values


def string_values(text: str) -> tuple[str, ...]:
    values = tuple(dict.fromkeys(value.strip() for value in text.split(",") if value.strip()))
    if not values:
        raise argparse.ArgumentTypeError("provide at least one comma-separated value")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--data-root",
        action="append",
        default=None,
        help="Root searched recursively for shard manifests; repeatable (default: /kaggle/input).",
    )
    parser.add_argument("--manifest-name", default="multispecies_cetacean_manifest.csv")
    parser.add_argument(
        "--output-dir",
        default="/kaggle/working/multispecies_cetacean_threshold_tuning",
    )
    parser.add_argument("--overlap-audit-csv", type=Path)
    parser.add_argument(
        "--overlap-conflict-policy",
        choices=("mask", "exclude", "include"),
        default="mask",
    )
    parser.add_argument(
        "--require-overlap-audit-coverage",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--undbio-trigger-policy",
        choices=("ignore", "positive", "negative"),
        default="ignore",
    )
    parser.add_argument("--domain-columns", nargs="+", default=["Provider", "Dataset"])
    parser.add_argument(
        "--background-source-labels",
        type=string_values,
        default=("Abiotic", "UndBio"),
        help="Source labels treated as collapsed other (default: Abiotic,UndBio).",
    )
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--preprocessing-workers", type=int, default=1)
    parser.add_argument("--device")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--multi-gpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument(
        "--require-validation-remote",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail rather than silently tune without an attached remote validation shard.",
    )
    parser.add_argument(
        "--require-test-remote",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail rather than export a test manifest missing every remote test row.",
    )
    parser.add_argument("--maximum-validation-clips", type=int)
    parser.add_argument("--max-grid-runs", type=int, default=10_000)
    parser.add_argument(
        "--ranking-metric",
        choices=(
            "domain_class_balanced_whale_macro_f1",
            "domain_class_balanced_all_class_macro_f1",
            "whale_macro_f1",
            "all_class_macro_f1",
            "accuracy",
        ),
        default="domain_class_balanced_whale_macro_f1",
    )
    parser.add_argument(
        "--trigger-thresholds",
        type=float_values,
        default=(0.30, 0.50, 0.70, 0.80, 0.90, 0.95),
    )
    parser.add_argument(
        "--trigger-combinations",
        type=string_values,
        default=("gate", "product"),
    )
    parser.add_argument(
        "--kw-source-thresholds",
        type=float_values,
        default=(0.0, 0.25, 0.50, 0.70, 0.85),
    )
    parser.add_argument(
        "--hw-source-thresholds",
        type=float_values,
        default=(0.0, 0.25, 0.50, 0.70, 0.85),
    )
    parser.add_argument(
        "--resident-ecotype-thresholds",
        type=float_values,
        default=(0.0, 0.40, 0.50, 0.60, 0.70, 0.80),
    )
    parser.add_argument(
        "--transient-ecotype-thresholds",
        type=float_values,
        default=(0.0, 0.40, 0.50, 0.60, 0.70, 0.80),
    )
    parser.add_argument(
        "--humpback-thresholds",
        type=float_values,
        default=(0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70),
    )
    parser.add_argument(
        "--resident-thresholds",
        type=float_values,
        default=(0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50),
    )
    parser.add_argument(
        "--transient-thresholds",
        type=float_values,
        default=(0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70),
    )
    parser.add_argument(
        "--reuse-prediction-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    args.data_root = args.data_root or ["/kaggle/input"]
    if args.batch_size < 1 or args.preprocessing_workers < 0:
        parser.error("batch size must be positive and preprocessing workers nonnegative")
    if args.max_grid_runs < 1:
        parser.error("--max-grid-runs must be positive")
    if args.maximum_validation_clips is not None and args.maximum_validation_clips < 1:
        parser.error("--maximum-validation-clips must be positive")
    if not set(args.background_source_labels).issubset(SOURCE_LABELS):
        parser.error(
            "--background-source-labels must be selected from "
            + ", ".join(SOURCE_LABELS)
        )
    if not set(args.trigger_combinations).issubset({"gate", "product"}):
        parser.error("--trigger-combinations supports only gate and product")
    return args


def portable_test_manifest(
    rows: list[dict[str, Any]], manifests: list[Path], output_path: Path
) -> pd.DataFrame:
    """Recreate included raw test rows and append portable Kaggle locators."""
    included = {str(row["clip_id"]): row for row in rows}
    records: list[dict[str, Any]] = []
    for manifest in manifests:
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for raw in reader:
                clip_id = clean(raw.get("clip_id"))
                selected = included.get(clip_id)
                if selected is None:
                    continue
                record = dict(raw)
                dataset_id = clean(selected.get("input_dataset_id"))
                archive_path = clean(raw.get("archive_path"))
                member_path = clean(raw.get("archive_member_path")).replace("\\", "/")
                record.update(
                    {
                        "kaggle_dataset_id": dataset_id,
                        "source_manifest_name": manifest.name,
                        "portable_audio_locator": (
                            f"kaggle://{dataset_id}/{archive_path}#{member_path}"
                        ),
                        "is_remote": row_is_remote(selected),
                    }
                )
                records.append(record)
    if len(records) != len(rows):
        raise RuntimeError(
            f"Portable manifest contains {len(records):,} rows but {len(rows):,} "
            "eligible test rows were discovered"
        )
    frame = pd.DataFrame(records).sort_values("clip_id").reset_index(drop=True)
    frame.to_csv(output_path, index=False)
    return frame


def tuning_truth(
    frame: pd.DataFrame, background_labels: Iterable[str]
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Map native head labels onto the deployment comparison categories."""
    source_true = frame["source_true"].to_numpy(dtype=np.int64)
    source_original = frame["source_original_true"].to_numpy(dtype=np.int64)
    ecotype_true = frame["ecotype_true"].to_numpy(dtype=np.int64)
    truth = np.full(len(frame), -1, dtype=np.int64)
    eligible = source_true != IGNORE_INDEX
    background_ids = {SOURCE_LABELS[label] for label in background_labels}
    truth[eligible & np.isin(source_original, list(background_ids))] = OUTPUT_LABEL_TO_ID[
        "other"
    ]
    truth[eligible & (source_original == SOURCE_LABELS["HW"])] = OUTPUT_LABEL_TO_ID[
        "humpback"
    ]
    kw = eligible & (source_original == SOURCE_LABELS["KW"])
    truth[kw & (ecotype_true == ECOTYPE_LABELS["SRKW"])] = OUTPUT_LABEL_TO_ID[
        "resident"
    ]
    truth[kw & (ecotype_true == ECOTYPE_LABELS["TKW"])] = OUTPUT_LABEL_TO_ID[
        "transient"
    ]
    mask = truth >= 0
    excluded = {
        "total_predictions": int(len(frame)),
        "eligible_for_threshold_tuning": int(mask.sum()),
        "excluded_masked_or_noncomparison_rows": int((~mask).sum()),
    }
    return truth[mask], mask, excluded


def class_balancing_weights(
    truth: np.ndarray, providers: np.ndarray, datasets: np.ndarray
) -> np.ndarray:
    """Give each observed provider/dataset/class cell equal total weight."""
    keys = np.asarray(
        [f"{provider}\x1f{dataset}\x1f{label}" for provider, dataset, label in zip(providers, datasets, truth)],
        dtype=object,
    )
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return weights * (len(weights) / weights.sum())


def confusion(
    truth: np.ndarray, predicted: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    values = truth * len(OUTPUT_LABELS) + predicted
    return np.bincount(
        values,
        weights=weights,
        minlength=len(OUTPUT_LABELS) ** 2,
    ).reshape(len(OUTPUT_LABELS), len(OUTPUT_LABELS))


def f1_values(matrix: np.ndarray) -> np.ndarray:
    tp = np.diag(matrix)
    fp = matrix.sum(axis=0) - tp
    fn = matrix.sum(axis=1) - tp
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)


def metrics(truth: np.ndarray, predicted: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    raw = confusion(truth, predicted)
    balanced = confusion(truth, predicted, weights)
    raw_f1 = f1_values(raw)
    balanced_f1 = f1_values(balanced)
    result = {
        "accuracy": float(np.trace(raw) / max(raw.sum(), 1)),
        "all_class_macro_f1": float(raw_f1.mean()),
        "whale_macro_f1": float(raw_f1[1:].mean()),
        "domain_class_balanced_all_class_macro_f1": float(balanced_f1.mean()),
        "domain_class_balanced_whale_macro_f1": float(balanced_f1[1:].mean()),
    }
    for index, label in enumerate(OUTPUT_LABELS):
        result[f"{label}_f1"] = float(raw_f1[index])
        result[f"domain_class_balanced_{label}_f1"] = float(balanced_f1[index])
        tp = raw[index, index]
        result[f"{label}_recall"] = float(tp / max(raw[index].sum(), 1))
        result[f"{label}_precision"] = float(tp / max(raw[:, index].sum(), 1))
    return result


GRID_NAMES = (
    "trigger_threshold",
    "trigger_combination",
    "kw_source_threshold",
    "hw_source_threshold",
    "resident_ecotype_threshold",
    "transient_ecotype_threshold",
    "humpback_threshold",
    "resident_threshold",
    "transient_threshold",
)


def sampled_grid(args: argparse.Namespace) -> tuple[list[tuple[Any, ...]], int]:
    axes = (
        args.trigger_thresholds,
        args.trigger_combinations,
        args.kw_source_thresholds,
        args.hw_source_thresholds,
        args.resident_ecotype_thresholds,
        args.transient_ecotype_thresholds,
        args.humpback_thresholds,
        args.resident_thresholds,
        args.transient_thresholds,
    )
    total = int(np.prod([len(axis) for axis in axes], dtype=np.int64))
    if total <= args.max_grid_runs:
        return list(itertools.product(*axes)), total
    rng = np.random.default_rng(args.seed)
    selected: set[tuple[Any, ...]] = set()
    defaults = (0.90, "product", 0.50, 0.25, 0.70, 0.50, 0.50, 0.05, 0.50)
    if all(value in axis for value, axis in zip(defaults, axes)):
        selected.add(defaults)
    while len(selected) < args.max_grid_runs:
        selected.add(tuple(axis[int(rng.integers(len(axis)))] for axis in axes))
    return sorted(selected, key=lambda row: tuple(str(value) for value in row)), total


def predict_setting(
    setting: tuple[Any, ...], probabilities: dict[str, np.ndarray]
) -> np.ndarray:
    values = dict(zip(GRID_NAMES, setting))
    trigger = probabilities["trigger"]
    kw = probabilities["kw"]
    hw = probabilities["hw"]
    srkw = probabilities["srkw"]
    tkw = probabilities["tkw"]
    denominator = srkw + tkw + 1e-12
    resident_ecotype = srkw / denominator
    transient_ecotype = tkw / denominator
    multiplier = trigger if values["trigger_combination"] == "product" else 1.0
    scores = np.column_stack(
        (
            multiplier * hw,
            multiplier * kw * resident_ecotype,
            multiplier * kw * transient_ecotype,
        )
    )
    gates = np.column_stack(
        (
            (trigger >= values["trigger_threshold"])
            & (hw >= values["hw_source_threshold"]),
            (trigger >= values["trigger_threshold"])
            & (kw >= values["kw_source_threshold"])
            & (resident_ecotype >= values["resident_ecotype_threshold"]),
            (trigger >= values["trigger_threshold"])
            & (kw >= values["kw_source_threshold"])
            & (transient_ecotype >= values["transient_ecotype_threshold"]),
        )
    )
    final_thresholds = np.asarray(
        [
            values["humpback_threshold"],
            values["resident_threshold"],
            values["transient_threshold"],
        ]
    )
    qualified = gates & (scores >= final_thresholds)
    candidates = np.where(qualified, scores, -np.inf)
    best = candidates.argmax(axis=1) + 1
    best[~qualified.any(axis=1)] = OUTPUT_LABEL_TO_ID["other"]
    return best.astype(np.int64)


def selected_domain_metrics(
    frame: pd.DataFrame, truth: np.ndarray, predicted: np.ndarray
) -> pd.DataFrame:
    working = frame.copy()
    working["truth"] = truth
    working["predicted"] = predicted
    records: list[dict[str, Any]] = []
    for (provider, dataset), group in working.groupby(["provider", "dataset"], sort=True):
        group_truth = group["truth"].to_numpy(dtype=np.int64)
        group_pred = group["predicted"].to_numpy(dtype=np.int64)
        group_weights = np.ones(len(group), dtype=float)
        record = {"provider": provider, "dataset": dataset, "clips": len(group)}
        record.update(metrics(group_truth, group_pred, group_weights))
        records.append(record)
    return pd.DataFrame(records)


def main() -> int:
    args = parse_args()
    roots = [Path(value).expanduser().resolve() for value in args.data_root]
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    overlap = load_overlap_audit(
        args.overlap_audit_csv.expanduser().resolve()
        if args.overlap_audit_csv is not None
        else None
    )

    validation_usage: Counter[str] = Counter()
    validation_rows, validation_manifests, _ = discover_rows(
        roots,
        "validation",
        args.manifest_name,
        args.undbio_trigger_policy,
        args.domain_columns,
        overlap,
        args.overlap_conflict_policy,
        args.require_overlap_audit_coverage,
        validation_usage,
    )
    test_usage: Counter[str] = Counter()
    test_rows, test_manifests, _ = discover_rows(
        roots,
        "test",
        args.manifest_name,
        args.undbio_trigger_policy,
        args.domain_columns,
        overlap,
        args.overlap_conflict_policy,
        args.require_overlap_audit_coverage,
        test_usage,
    )
    validation_remote_full = sum(row_is_remote(row) for row in validation_rows)
    test_remote = sum(row_is_remote(row) for row in test_rows)
    if args.require_validation_remote and validation_remote_full == 0:
        raise RuntimeError(
            "No remote validation rows were discovered. Attach the remote validation "
            "Kaggle shard, or use --no-require-validation-remote only for a local-only test."
        )
    if args.require_test_remote and test_remote == 0:
        raise RuntimeError(
            "No remote test rows were discovered. Attach the remote test Kaggle shard, "
            "or use --no-require-test-remote only when intentionally exporting local data."
        )

    portable = portable_test_manifest(
        test_rows,
        test_manifests,
        output_dir / "multispecies_cetacean_reserved_test_manifest_for_colab.csv",
    )
    dataset_ids = sorted(
        value for value in portable["kaggle_dataset_id"].dropna().unique() if value
    )
    (output_dir / "reserved_test_kaggle_dataset_ids.txt").write_text(
        "\n".join(dataset_ids) + "\n", encoding="utf-8"
    )
    test_summary = (
        portable.groupby(
            ["kaggle_dataset_id", "Provider", "Dataset", "model_source_label"],
            dropna=False,
        )
        .size()
        .rename("clips")
        .reset_index()
    )
    test_summary.to_csv(output_dir / "reserved_test_manifest_summary.csv", index=False)

    if (
        args.maximum_validation_clips is not None
        and args.maximum_validation_clips < len(validation_rows)
    ):
        indices = np.random.default_rng(args.seed).choice(
            len(validation_rows), size=args.maximum_validation_clips, replace=False
        )
        validation_rows = [validation_rows[index] for index in sorted(indices.tolist())]
    validation_remote = sum(row_is_remote(row) for row in validation_rows)

    preprocessing = checkpoint_preprocessing(args.model_name)
    identity = checkpoint_identity(args.model_name)
    signature = dataset_hash(validation_rows, "validation")
    prediction_path = output_dir / "validation_window_predictions.csv"
    cache_path = output_dir / "validation_window_predictions.cache.json"
    expected_cache = {
        "model_name": args.model_name,
        "checkpoint_identity": identity,
        "dataset_hash": signature,
        "preprocessing": preprocessing,
    }
    reuse = False
    if args.reuse_prediction_cache and prediction_path.is_file() and cache_path.is_file():
        reuse = json.loads(cache_path.read_text(encoding="utf-8")).get("inputs") == expected_cache
    if reuse:
        print(f"Reusing validation predictions: {prediction_path}")
        predictions = pd.read_csv(prediction_path)
    else:
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        predictions, seconds, loaded_identity = infer_model(
            args.model_name,
            validation_rows,
            preprocessing,
            args.batch_size,
            args.preprocessing_workers,
            device,
            args.amp,
            args.multi_gpu,
        )
        predictions.to_csv(prediction_path, index=False)
        cache_path.write_text(
            json.dumps(
                {
                    "inputs": expected_cache,
                    "loaded_checkpoint_identity": loaded_identity,
                    "inference_seconds": seconds,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

    truth, tuning_mask, eligibility = tuning_truth(
        predictions, args.background_source_labels
    )
    tuning = predictions.loc[tuning_mask].reset_index(drop=True)
    probabilities = {
        "trigger": tuning["trigger_p_known_whale"].to_numpy(dtype=float),
        "kw": tuning["source_p_KW"].to_numpy(dtype=float),
        "hw": tuning["source_p_HW"].to_numpy(dtype=float),
        "srkw": tuning["ecotype_p_SRKW"].to_numpy(dtype=float),
        "tkw": tuning["ecotype_p_TKW"].to_numpy(dtype=float),
    }
    weights = class_balancing_weights(
        truth,
        tuning["provider"].astype(str).to_numpy(),
        tuning["dataset"].astype(str).to_numpy(),
    )
    grid, total_grid = sampled_grid(args)
    print("\nLeakage-safe threshold tuning")
    print(f"Validation clips discovered: {len(validation_rows):,}")
    print(f"Validation local / remote:    {len(validation_rows) - validation_remote:,} / {validation_remote:,}")
    print(f"Validation clips eligible:   {len(truth):,}")
    print(f"Reserved test clips exported:{len(test_rows):,}")
    print(f"Test local / remote:          {len(test_rows) - test_remote:,} / {test_remote:,}")
    print(f"Full/requested grid size:     {total_grid:,} / {len(grid):,}")
    print(f"Ranking metric:              {args.ranking_metric}")

    records: list[dict[str, Any]] = []
    for index, setting in enumerate(grid, start=1):
        predicted = predict_setting(setting, probabilities)
        record = dict(zip(GRID_NAMES, setting))
        record.update(metrics(truth, predicted, weights))
        records.append(record)
        if index % 1000 == 0 or index == len(grid):
            print(f"  evaluated {index:,}/{len(grid):,} settings")
    results = pd.DataFrame(records).sort_values(
        [args.ranking_metric, "whale_macro_f1", "all_class_macro_f1", "accuracy"],
        ascending=False,
        kind="stable",
    )
    results.insert(0, "rank", np.arange(1, len(results) + 1))
    results.to_csv(output_dir / "threshold_grid_results.csv", index=False)
    best = results.iloc[0].to_dict()
    best_setting = tuple(best[name] for name in GRID_NAMES)
    selected_predictions = predict_setting(best_setting, probabilities)
    matrix = confusion(truth, selected_predictions)
    pd.DataFrame(matrix.astype(int), index=OUTPUT_LABELS, columns=OUTPUT_LABELS).to_csv(
        output_dir / "selected_confusion_matrix.csv"
    )
    selected_domain_metrics(tuning, truth, selected_predictions).to_csv(
        output_dir / "selected_provider_dataset_metrics.csv", index=False
    )

    aggregation = {name: best[name] for name in GRID_NAMES}
    aggregation.update(
        {
            "ecotype_mode": "srkw_tkw_conditional",
            "top_k": 3,
            "humpback_min_windows": 1,
            "resident_min_windows": 2,
            "transient_min_windows": 2,
            "smoothing": False,
        }
    )
    selected_report = {
        "model_name": args.model_name,
        "selection_split": "validation",
        "test_split_evaluated": False,
        "ranking_metric": args.ranking_metric,
        "selected_metrics": {
            key: float(best[key])
            for key in best
            if key not in {"rank", *GRID_NAMES}
        },
        "aggregation_config": aggregation,
        "temporal_parameters_status": {
            "tuned_here": False,
            "reason": "Independent 3-second clips do not preserve continuous-window context.",
            "unchanged_defaults": {
                key: aggregation[key]
                for key in (
                    "top_k",
                    "humpback_min_windows",
                    "resident_min_windows",
                    "transient_min_windows",
                    "smoothing",
                )
            },
        },
        "eligibility": eligibility,
        "validation_overlap_audit_usage": dict(sorted(validation_usage.items())),
        "test_overlap_audit_usage": dict(sorted(test_usage.items())),
        "reserved_test_manifest": "multispecies_cetacean_reserved_test_manifest_for_colab.csv",
        "reserved_test_clips": len(test_rows),
        "reserved_test_remote_clips": test_remote,
        "reserved_test_kaggle_datasets": dataset_ids,
        "preprocessing": preprocessing,
        "grid": {"full_size": total_grid, "evaluated": len(grid), "seed": args.seed},
    }
    (output_dir / "selected_aggregation_config.json").write_text(
        json.dumps(selected_report, indent=2, default=str), encoding="utf-8"
    )
    settings = vars(args).copy()
    settings["data_root"] = args.data_root
    settings["overlap_audit_csv"] = str(args.overlap_audit_csv or "")
    settings["background_source_labels"] = list(args.background_source_labels)
    settings["trigger_combinations"] = list(args.trigger_combinations)
    for name in (
        "trigger_thresholds",
        "kw_source_thresholds",
        "hw_source_thresholds",
        "resident_ecotype_thresholds",
        "transient_ecotype_thresholds",
        "humpback_thresholds",
        "resident_thresholds",
        "transient_thresholds",
    ):
        settings[name] = list(settings[name])
    (output_dir / "run_settings.json").write_text(
        json.dumps(settings, indent=2, default=str), encoding="utf-8"
    )

    print("\nSelected validation operating point")
    for name in GRID_NAMES:
        print(f"{name:32s}: {best[name]}")
    print(f"{args.ranking_metric:32s}: {best[args.ranking_metric]:.6f}")
    print(f"whale_macro_f1{'':18s}: {best['whale_macro_f1']:.6f}")
    print(f"all_class_macro_f1{'':14s}: {best['all_class_macro_f1']:.6f}")
    print(f"\nSaved outputs to: {output_dir}")
    print("The test manifest was exported but the test audio was not evaluated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
