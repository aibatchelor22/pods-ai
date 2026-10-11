#!/usr/bin/env python3
"""Compare cached multispecies V2 predictions for cross-domain generalization.

This is a CPU-only companion to
``compare_multispecies_cetacean_validation_models.py``.  It reads that
script's cached per-clip predictions and avoids letting large providers,
datasets, or classes dominate model selection.

The principal metric is built in two stages for each prediction head:

1. Within every Provider/Dataset x true-class cell, convert predictions into
   a normalized confusion row.  Cells below ``--minimum-cell-clips`` are not
   used for the balanced metric.
2. Average those rows across domains within each true class, then give each
   eligible true class equal weight.

Consequently, 5,000 clips from one deployment cannot outweigh 50 clips from
another.  The report also includes equal-provider and equal-domain summaries,
worst-domain and lower-tail performance, leave-one-domain-out sensitivity,
bootstrap confidence intervals, and pairwise domain wins.  No GPU inference
is performed by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


IGNORE_INDEX = -100

HEADS: dict[str, tuple[str, ...]] = {
    "trigger": ("not_whale", "known_whale"),
    "source": ("Abiotic", "KW", "HW", "UndBio"),
    "ecotype": ("NRKW", "SRKW", "OKW", "SAR", "TKW"),
}

DEFAULT_HEAD_WEIGHTS = {
    "trigger": 0.3,
    "source": 0.4,
    "ecotype": 0.3,
}

REQUIRED_COLUMNS = {
    "clip_id",
    "provider",
    "dataset",
    "is_remote",
    *{f"{head}_true" for head in HEADS},
    *{f"{head}_pred" for head in HEADS},
}


@dataclass(frozen=True)
class Cell:
    group: tuple[str, ...]
    true_class: int
    clips: int
    prediction_fractions: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comparison-dir",
        type=Path,
        required=True,
        help=(
            "Output directory produced by "
            "compare_multispecies_cetacean_validation_models.py."
        ),
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        help="Override the default <comparison-dir>/model_predictions directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Analysis output directory (default: "
            "<comparison-dir>/domain_generalization_analysis)."
        ),
    )
    parser.add_argument(
        "--minimum-cell-clips",
        type=int,
        default=20,
        help="Minimum clips in a group x true-class cell (default: 20).",
    )
    parser.add_argument(
        "--minimum-domain-clips",
        type=int,
        default=50,
        help="Minimum evaluated rows for a domain/head summary (default: 50).",
    )
    parser.add_argument(
        "--minimum-domain-classes",
        type=int,
        default=2,
        help=(
            "Minimum supported true classes for a domain/head metric to enter "
            "lower-tail and combined-domain summaries (default: 2)."
        ),
    )
    parser.add_argument(
        "--lower-tail-quantile",
        type=float,
        default=0.10,
        help="Quantile used for lower-tail domain performance (default: 0.10).",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=2000,
        help="Stratified domain bootstrap replicates; 0 disables (default: 2000).",
    )
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--trigger-weight", type=float, default=0.3)
    parser.add_argument("--source-weight", type=float, default=0.4)
    parser.add_argument("--ecotype-weight", type=float, default=0.3)
    parser.add_argument(
        "--ranking-metric",
        choices=(
            "domain_class_balanced_combined_f1",
            "domain_class_balanced_source_f1",
            "domain_class_balanced_ecotype_f1",
            "provider_macro_combined_f1",
            "domain_macro_combined_f1",
            "domain_p10_combined_f1",
            "domain_worst_combined_f1",
        ),
        default="domain_class_balanced_combined_f1",
    )
    parser.add_argument(
        "--fail-on-dataset-mismatch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require every model cache to contain the same clips and labels.",
    )
    args = parser.parse_args()
    if args.minimum_cell_clips < 1 or args.minimum_domain_clips < 1:
        parser.error("Minimum clip counts must be positive")
    if args.minimum_domain_classes < 1:
        parser.error("--minimum-domain-classes must be positive")
    if not 0.0 < args.lower_tail_quantile < 1.0:
        parser.error("--lower-tail-quantile must be between 0 and 1")
    if not 0.0 < args.confidence_level < 1.0:
        parser.error("--confidence-level must be between 0 and 1")
    if args.bootstrap_replicates < 0:
        parser.error("--bootstrap-replicates cannot be negative")
    weights = [args.trigger_weight, args.source_weight, args.ecotype_weight]
    if any(value < 0 for value in weights) or sum(weights) <= 0:
        parser.error("Head weights must be nonnegative with a positive sum")
    return args


def clean(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    truthy = {"1", "true", "yes", "y", "t"}
    return series.map(lambda value: clean(value).casefold() in truthy).astype(bool)


def safe_slug(value: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")[-72:]
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]
    return f"{readable}_{digest}"


def model_name_for_cache(csv_path: Path) -> str:
    metadata_path = csv_path.with_suffix(".json")
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        cache_inputs = metadata.get("cache_inputs", {})
        model_name = clean(cache_inputs.get("model_name"))
        if model_name:
            return model_name
    return csv_path.stem


def load_prediction_caches(predictions_dir: Path) -> list[tuple[str, Path, pd.DataFrame]]:
    paths = sorted(predictions_dir.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No cached prediction CSV files found in {predictions_dir}")
    result: list[tuple[str, Path, pd.DataFrame]] = []
    names: set[str] = set()
    for path in paths:
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} missing required columns: {sorted(missing)}")
        model_name = model_name_for_cache(path)
        if model_name in names:
            raise ValueError(f"Duplicate model name in prediction caches: {model_name}")
        names.add(model_name)
        frame = frame.copy()
        frame["provider"] = frame["provider"].fillna("<missing>").astype(str)
        frame["dataset"] = frame["dataset"].fillna("<missing>").astype(str)
        frame["is_remote"] = bool_series(frame["is_remote"])
        for head in HEADS:
            frame[f"{head}_true"] = pd.to_numeric(
                frame[f"{head}_true"], errors="raise"
            ).astype(np.int64)
            frame[f"{head}_pred"] = pd.to_numeric(
                frame[f"{head}_pred"], errors="raise"
            ).astype(np.int64)
        result.append((model_name, path, frame))
    return result


def truth_signature(frame: pd.DataFrame) -> str:
    columns = [
        "clip_id",
        "provider",
        "dataset",
        "is_remote",
        *[f"{head}_true" for head in HEADS],
    ]
    ordered = frame[columns].sort_values("clip_id").reset_index(drop=True)
    hashed = pd.util.hash_pandas_object(ordered, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def validate_prediction_sets(
    caches: Sequence[tuple[str, Path, pd.DataFrame]], fail: bool
) -> None:
    signatures: dict[str, list[str]] = {}
    for model_name, _, frame in caches:
        signatures.setdefault(truth_signature(frame), []).append(model_name)
    if len(signatures) == 1:
        return
    message = "Cached models do not contain identical clips/labels: " + "; ".join(
        f"{signature[:10]}={models}" for signature, models in signatures.items()
    )
    if fail:
        raise ValueError(message)
    print(f"WARNING: {message}")


def build_cells(
    frame: pd.DataFrame,
    head: str,
    group_columns: Sequence[str],
    minimum_cell_clips: int,
) -> tuple[list[Cell], pd.DataFrame]:
    true_column = f"{head}_true"
    pred_column = f"{head}_pred"
    classes = HEADS[head]
    eligible = frame.loc[frame[true_column] != IGNORE_INDEX].copy()
    records: list[dict[str, Any]] = []
    cells: list[Cell] = []
    grouper = [*group_columns, true_column]
    for keys, group in eligible.groupby(grouper, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        group_values = tuple(clean(value) for value in keys[:-1])
        true_class = int(keys[-1])
        if not 0 <= true_class < len(classes):
            raise ValueError(f"Invalid {head} true class {true_class}")
        predicted = group[pred_column].to_numpy(dtype=np.int64)
        if np.any((predicted < 0) | (predicted >= len(classes))):
            raise ValueError(f"Invalid {head} predictions in {group_values}")
        counts = np.bincount(predicted, minlength=len(classes)).astype(np.float64)
        clips = int(len(group))
        fractions = counts / max(clips, 1)
        supported = clips >= minimum_cell_clips
        record: dict[str, Any] = dict(zip(group_columns, group_values))
        record.update(
            {
                "head": head,
                "true_class_id": true_class,
                "true_class": classes[true_class],
                "clips": clips,
                "eligible": supported,
                "recall": float(fractions[true_class]),
            }
        )
        for class_id, class_name in enumerate(classes):
            record[f"predicted_fraction_{class_name}"] = float(fractions[class_id])
        records.append(record)
        if supported:
            cells.append(Cell(group_values, true_class, clips, fractions))
    return cells, pd.DataFrame(records)


def balanced_confusion_from_cells(
    cells: Sequence[Cell], number_classes: int
) -> tuple[np.ndarray, list[int], dict[int, int]]:
    by_class: dict[int, list[np.ndarray]] = {}
    for cell in cells:
        by_class.setdefault(cell.true_class, []).append(cell.prediction_fractions)
    matrix = np.zeros((number_classes, number_classes), dtype=np.float64)
    for true_class, rows in by_class.items():
        matrix[true_class] = np.mean(np.stack(rows), axis=0)
    eligible_classes = sorted(by_class)
    domains_per_class = {class_id: len(rows) for class_id, rows in by_class.items()}
    return matrix, eligible_classes, domains_per_class


def metrics_from_confusion(
    matrix: np.ndarray, eligible_classes: Sequence[int]
) -> dict[str, float]:
    if not eligible_classes:
        return {
            "accuracy": float("nan"),
            "macro_precision": float("nan"),
            "macro_recall": float("nan"),
            "macro_f1": float("nan"),
        }
    indices = np.asarray(eligible_classes, dtype=np.int64)
    tp = np.diag(matrix)[indices]
    actual = matrix.sum(axis=1)[indices]
    predicted = matrix.sum(axis=0)[indices]
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    f1_values = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )
    return {
        "accuracy": float(tp.sum() / max(actual.sum(), 1e-12)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1_values)),
    }


def balanced_head_metrics(
    cells: Sequence[Cell], head: str
) -> tuple[dict[str, float], np.ndarray, list[int], dict[int, int]]:
    matrix, eligible_classes, domains_per_class = balanced_confusion_from_cells(
        cells, len(HEADS[head])
    )
    metrics = metrics_from_confusion(matrix, eligible_classes)
    metrics.update(
        {
            "eligible_classes": float(len(eligible_classes)),
            "eligible_cells": float(len(cells)),
            "minimum_domains_per_class": float(min(domains_per_class.values(), default=0)),
            "maximum_domains_per_class": float(max(domains_per_class.values(), default=0)),
        }
    )
    return metrics, matrix, eligible_classes, domains_per_class


def bootstrap_head_f1(
    cells: Sequence[Cell],
    head: str,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if replicates <= 0 or not cells:
        return np.asarray([], dtype=np.float64)
    by_class: dict[int, np.ndarray] = {}
    for true_class in sorted({cell.true_class for cell in cells}):
        by_class[true_class] = np.stack(
            [cell.prediction_fractions for cell in cells if cell.true_class == true_class]
        )
    values = np.empty(replicates, dtype=np.float64)
    eligible_classes = sorted(by_class)
    for index in range(replicates):
        matrix = np.zeros((len(HEADS[head]), len(HEADS[head])), dtype=np.float64)
        for true_class, rows in by_class.items():
            sampled = rng.integers(0, len(rows), size=len(rows))
            matrix[true_class] = rows[sampled].mean(axis=0)
        values[index] = metrics_from_confusion(matrix, eligible_classes)["macro_f1"]
    return values


def confidence_interval(
    values: np.ndarray, confidence_level: float
) -> tuple[float, float]:
    if not len(values):
        return float("nan"), float("nan")
    alpha = (1.0 - confidence_level) / 2.0
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1.0 - alpha))


def group_head_metrics(
    frame: pd.DataFrame,
    head: str,
    group_columns: Sequence[str],
    minimum_cell_clips: int,
    minimum_group_clips: int,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    grouper: str | list[str]
    grouper = group_columns[0] if len(group_columns) == 1 else list(group_columns)
    for keys, group in frame.groupby(grouper, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        cells, _ = build_cells(group, head, [], minimum_cell_clips)
        metrics, _, eligible_classes, _ = balanced_head_metrics(cells, head)
        evaluated = int(np.sum(group[f"{head}_true"].to_numpy() != IGNORE_INDEX))
        record: dict[str, Any] = dict(zip(group_columns, map(clean, keys)))
        record.update(
            {
                "head": head,
                "clips": len(group),
                "evaluated_clips": evaluated,
                "eligible_class_count": len(eligible_classes),
                "eligible_classes": "|".join(HEADS[head][index] for index in eligible_classes),
                "balanced_accuracy": metrics["accuracy"],
                "balanced_macro_precision": metrics["macro_precision"],
                "balanced_macro_recall": metrics["macro_recall"],
                "balanced_macro_f1": metrics["macro_f1"],
                "eligible_for_tail": evaluated >= minimum_group_clips,
            }
        )
        records.append(record)
    return pd.DataFrame(records)


def combine_group_heads(
    head_frames: Sequence[pd.DataFrame],
    group_columns: Sequence[str],
    head_weights: dict[str, float],
    minimum_classes: int,
) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for head_frame in head_frames:
        head = clean(head_frame["head"].iloc[0]) if len(head_frame) else ""
        selected = head_frame[
            [
                *group_columns,
                "eligible_class_count",
                "balanced_macro_f1",
                "eligible_for_tail",
            ]
        ].rename(
            columns={
                "eligible_class_count": f"{head}_eligible_classes",
                "balanced_macro_f1": f"{head}_f1",
                "eligible_for_tail": f"{head}_enough_clips",
            }
        )
        merged = selected if merged is None else merged.merge(selected, on=list(group_columns), how="outer")
    if merged is None:
        return pd.DataFrame()
    combined_scores: list[float] = []
    available_heads: list[str] = []
    for _, row in merged.iterrows():
        numerator = 0.0
        denominator = 0.0
        names: list[str] = []
        for head, weight in head_weights.items():
            classes = row.get(f"{head}_eligible_classes", np.nan)
            score = row.get(f"{head}_f1", np.nan)
            enough = row.get(f"{head}_enough_clips", False)
            if (
                pd.notna(classes)
                and int(classes) >= minimum_classes
                and pd.notna(score)
                and bool(enough)
            ):
                numerator += weight * float(score)
                denominator += weight
                names.append(head)
        combined_scores.append(numerator / denominator if denominator > 0 else float("nan"))
        available_heads.append("|".join(names))
    merged["available_heads"] = available_heads
    merged["combined_f1"] = combined_scores
    return merged


def summarize_group_scores(
    combined: pd.DataFrame, quantile: float, prefix: str
) -> dict[str, float]:
    if combined.empty:
        values = pd.Series(dtype=float)
    else:
        values = combined["combined_f1"].dropna()
    return {
        f"{prefix}_eligible_groups": float(len(values)),
        f"{prefix}_macro_combined_f1": float(values.mean()) if len(values) else float("nan"),
        f"{prefix}_median_combined_f1": float(values.median()) if len(values) else float("nan"),
        f"{prefix}_p10_combined_f1": float(values.quantile(quantile)) if len(values) else float("nan"),
        f"{prefix}_worst_combined_f1": float(values.min()) if len(values) else float("nan"),
    }


def leave_one_domain_out(
    all_cells: dict[str, list[Cell]], head_weights: dict[str, float]
) -> pd.DataFrame:
    domains = sorted({cell.group for cells in all_cells.values() for cell in cells})
    records: list[dict[str, Any]] = []
    for domain in domains:
        record: dict[str, Any] = {"provider": domain[0], "dataset": domain[1]}
        numerator = 0.0
        denominator = 0.0
        for head, cells in all_cells.items():
            remaining = [cell for cell in cells if cell.group != domain]
            metrics, _, _, _ = balanced_head_metrics(remaining, head)
            value = metrics["macro_f1"]
            record[f"without_domain_{head}_f1"] = value
            if np.isfinite(value):
                numerator += head_weights[head] * value
                denominator += head_weights[head]
        record["without_domain_combined_f1"] = (
            numerator / denominator if denominator > 0 else float("nan")
        )
        records.append(record)
    return pd.DataFrame(records)


def weighted_combined(values: dict[str, float], weights: dict[str, float]) -> float:
    numerator = sum(weights[head] * values[head] for head in weights if np.isfinite(values[head]))
    denominator = sum(weights[head] for head in weights if np.isfinite(values[head]))
    return numerator / denominator if denominator > 0 else float("nan")


def pairwise_domain_comparisons(domain_scores: pd.DataFrame) -> pd.DataFrame:
    if domain_scores.empty:
        return pd.DataFrame()
    wide = domain_scores.pivot_table(
        index=["provider", "dataset"],
        columns="model_name",
        values="combined_f1",
        aggfunc="first",
    )
    records: list[dict[str, Any]] = []
    models = list(wide.columns)
    for model_a in models:
        for model_b in models:
            if model_a >= model_b:
                continue
            pair = wide[[model_a, model_b]].dropna()
            differences = pair[model_a] - pair[model_b]
            records.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "shared_domains": len(pair),
                    "model_a_wins": int(np.sum(differences > 0)),
                    "ties": int(np.sum(np.isclose(differences, 0.0))),
                    "model_b_wins": int(np.sum(differences < 0)),
                    "mean_a_minus_b": float(differences.mean()) if len(pair) else float("nan"),
                    "median_a_minus_b": float(differences.median()) if len(pair) else float("nan"),
                }
            )
    return pd.DataFrame(records)


def save_balanced_confusion(
    matrix: np.ndarray, head: str, path: Path
) -> None:
    labels = list(HEADS[head])
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(path)


def finite_mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if len(array) else float("nan")


def main() -> int:
    args = parse_args()
    comparison_dir = args.comparison_dir.expanduser().resolve()
    predictions_dir = (
        args.predictions_dir.expanduser().resolve()
        if args.predictions_dir is not None
        else comparison_dir / "model_predictions"
    )
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else comparison_dir / "domain_generalization_analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if not predictions_dir.is_dir():
        raise NotADirectoryError(predictions_dir)

    head_weights = {
        "trigger": args.trigger_weight,
        "source": args.source_weight,
        "ecotype": args.ecotype_weight,
    }
    weight_total = sum(head_weights.values())
    head_weights = {head: value / weight_total for head, value in head_weights.items()}

    caches = load_prediction_caches(predictions_dir)
    validate_prediction_sets(caches, args.fail_on_dataset_mismatch)
    print("\nDomain-balanced multispecies model comparison")
    print(f"Models:                    {len(caches):,}")
    print(f"Prediction directory:      {predictions_dir}")
    print(f"Minimum domain/class cell: {args.minimum_cell_clips:,} clips")
    print(f"Minimum domain total:      {args.minimum_domain_clips:,} clips")
    print(f"Bootstrap replicates:      {args.bootstrap_replicates:,}")

    rng = np.random.default_rng(args.seed)
    ranking_records: list[dict[str, Any]] = []
    head_summary_records: list[dict[str, Any]] = []
    cell_frames: list[pd.DataFrame] = []
    domain_head_frames: list[pd.DataFrame] = []
    provider_head_frames: list[pd.DataFrame] = []
    domain_combined_frames: list[pd.DataFrame] = []
    provider_combined_frames: list[pd.DataFrame] = []
    loo_frames: list[pd.DataFrame] = []

    for model_index, (model_name, cache_path, frame) in enumerate(caches, start=1):
        print(f"\n[{model_index}/{len(caches)}] {model_name}")
        model_dir = output_dir / "model_reports" / safe_slug(model_name)
        model_dir.mkdir(parents=True, exist_ok=True)
        all_cells: dict[str, list[Cell]] = {}
        head_f1: dict[str, float] = {}
        head_bootstrap: dict[str, np.ndarray] = {}
        model_domain_heads: list[pd.DataFrame] = []
        model_provider_heads: list[pd.DataFrame] = []

        for head in HEADS:
            cells, cell_frame = build_cells(
                frame,
                head,
                ["provider", "dataset"],
                args.minimum_cell_clips,
            )
            all_cells[head] = cells
            cell_frame.insert(0, "model_name", model_name)
            cell_frames.append(cell_frame)
            metrics, matrix, eligible_classes, domains_per_class = balanced_head_metrics(
                cells, head
            )
            save_balanced_confusion(
                matrix, head, model_dir / f"domain_class_balanced_{head}_confusion.csv"
            )
            bootstrap = bootstrap_head_f1(
                cells, head, args.bootstrap_replicates, rng
            )
            head_bootstrap[head] = bootstrap
            ci_low, ci_high = confidence_interval(bootstrap, args.confidence_level)
            head_f1[head] = metrics["macro_f1"]
            head_summary_records.append(
                {
                    "model_name": model_name,
                    "head": head,
                    "domain_class_balanced_accuracy": metrics["accuracy"],
                    "domain_class_balanced_macro_precision": metrics["macro_precision"],
                    "domain_class_balanced_macro_recall": metrics["macro_recall"],
                    "domain_class_balanced_macro_f1": metrics["macro_f1"],
                    "macro_f1_ci_low": ci_low,
                    "macro_f1_ci_high": ci_high,
                    "eligible_classes": "|".join(
                        HEADS[head][class_id] for class_id in eligible_classes
                    ),
                    "eligible_cells": len(cells),
                    "domains_per_class_min": min(domains_per_class.values(), default=0),
                    "domains_per_class_max": max(domains_per_class.values(), default=0),
                }
            )

            domain_head = group_head_metrics(
                frame,
                head,
                ["provider", "dataset"],
                args.minimum_cell_clips,
                args.minimum_domain_clips,
            )
            domain_head.insert(0, "model_name", model_name)
            domain_head_frames.append(domain_head)
            model_domain_heads.append(domain_head)
            provider_head = group_head_metrics(
                frame,
                head,
                ["provider"],
                args.minimum_cell_clips,
                args.minimum_domain_clips,
            )
            provider_head.insert(0, "model_name", model_name)
            provider_head_frames.append(provider_head)
            model_provider_heads.append(provider_head)

        combined_point = weighted_combined(head_f1, head_weights)
        combined_bootstrap = np.asarray([], dtype=np.float64)
        if args.bootstrap_replicates > 0 and all(
            len(head_bootstrap[head]) == args.bootstrap_replicates for head in HEADS
        ):
            combined_bootstrap = sum(
                head_weights[head] * head_bootstrap[head] for head in HEADS
            )
        combined_ci_low, combined_ci_high = confidence_interval(
            combined_bootstrap, args.confidence_level
        )

        domain_combined = combine_group_heads(
            model_domain_heads,
            ["provider", "dataset"],
            head_weights,
            args.minimum_domain_classes,
        )
        domain_combined.insert(0, "model_name", model_name)
        domain_combined_frames.append(domain_combined)
        provider_combined = combine_group_heads(
            model_provider_heads,
            ["provider"],
            head_weights,
            args.minimum_domain_classes,
        )
        provider_combined.insert(0, "model_name", model_name)
        provider_combined_frames.append(provider_combined)
        domain_summary = summarize_group_scores(
            domain_combined, args.lower_tail_quantile, "domain"
        )
        provider_summary = summarize_group_scores(
            provider_combined, args.lower_tail_quantile, "provider"
        )

        loo = leave_one_domain_out(all_cells, head_weights)
        loo.insert(0, "model_name", model_name)
        loo["full_combined_f1"] = combined_point
        loo["combined_change_when_removed"] = (
            loo["without_domain_combined_f1"] - combined_point
        )
        loo_frames.append(loo)
        influence = loo["combined_change_when_removed"].abs().max() if len(loo) else np.nan

        local_f1: dict[str, float] = {}
        remote_f1: dict[str, float] = {}
        for subset_name, mask, destination in (
            ("local", ~frame["is_remote"], local_f1),
            ("remote", frame["is_remote"], remote_f1),
        ):
            subset = frame.loc[mask]
            for head in HEADS:
                cells, _ = build_cells(
                    subset,
                    head,
                    ["provider", "dataset"],
                    args.minimum_cell_clips,
                )
                metrics, _, _, _ = balanced_head_metrics(cells, head)
                eligible_class_count = int(metrics["eligible_classes"])
                destination[head] = (
                    metrics["macro_f1"]
                    if eligible_class_count >= args.minimum_domain_classes
                    else float("nan")
                )

        ranking_record: dict[str, Any] = {
            "model_name": model_name,
            "prediction_cache": str(cache_path),
            "clips": len(frame),
            "domain_class_balanced_trigger_f1": head_f1["trigger"],
            "domain_class_balanced_source_f1": head_f1["source"],
            "domain_class_balanced_ecotype_f1": head_f1["ecotype"],
            "domain_class_balanced_combined_f1": combined_point,
            "domain_class_balanced_combined_ci_low": combined_ci_low,
            "domain_class_balanced_combined_ci_high": combined_ci_high,
            "local_domain_class_balanced_combined_f1": weighted_combined(
                local_f1, head_weights
            ),
            "remote_domain_class_balanced_combined_f1": weighted_combined(
                remote_f1, head_weights
            ),
            "maximum_leave_one_domain_out_change": float(influence),
        }
        ranking_record.update(domain_summary)
        ranking_record.update(provider_summary)
        # Friendly aliases accepted by --ranking-metric.
        ranking_record["provider_macro_combined_f1"] = provider_summary[
            "provider_macro_combined_f1"
        ]
        ranking_record["domain_macro_combined_f1"] = domain_summary[
            "domain_macro_combined_f1"
        ]
        ranking_record["domain_p10_combined_f1"] = domain_summary[
            "domain_p10_combined_f1"
        ]
        ranking_record["domain_worst_combined_f1"] = domain_summary[
            "domain_worst_combined_f1"
        ]
        ranking_records.append(ranking_record)
        print(
            f"  balanced trigger/source/ecotype: "
            f"{head_f1['trigger']:.4f} / {head_f1['source']:.4f} / "
            f"{head_f1['ecotype']:.4f}; combined={combined_point:.4f}"
        )

    ranking = pd.DataFrame(ranking_records).sort_values(
        [args.ranking_metric, "domain_class_balanced_combined_f1"],
        ascending=False,
        na_position="last",
    )
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    head_summary = pd.DataFrame(head_summary_records)
    cells_output = pd.concat(cell_frames, ignore_index=True) if cell_frames else pd.DataFrame()
    domain_heads = (
        pd.concat(domain_head_frames, ignore_index=True) if domain_head_frames else pd.DataFrame()
    )
    provider_heads = (
        pd.concat(provider_head_frames, ignore_index=True) if provider_head_frames else pd.DataFrame()
    )
    domain_combined_output = (
        pd.concat(domain_combined_frames, ignore_index=True)
        if domain_combined_frames
        else pd.DataFrame()
    )
    provider_combined_output = (
        pd.concat(provider_combined_frames, ignore_index=True)
        if provider_combined_frames
        else pd.DataFrame()
    )
    loo_output = pd.concat(loo_frames, ignore_index=True) if loo_frames else pd.DataFrame()
    pairwise = pairwise_domain_comparisons(domain_combined_output)

    ranking.to_csv(output_dir / "domain_generalization_rankings.csv", index=False)
    head_summary.to_csv(output_dir / "domain_class_balanced_head_metrics.csv", index=False)
    cells_output.to_csv(output_dir / "domain_class_cells.csv", index=False)
    domain_heads.to_csv(output_dir / "domain_head_metrics.csv", index=False)
    provider_heads.to_csv(output_dir / "provider_head_metrics.csv", index=False)
    domain_combined_output.to_csv(output_dir / "domain_combined_metrics.csv", index=False)
    provider_combined_output.to_csv(output_dir / "provider_combined_metrics.csv", index=False)
    loo_output.to_csv(output_dir / "leave_one_domain_out_sensitivity.csv", index=False)
    pairwise.to_csv(output_dir / "pairwise_domain_comparisons.csv", index=False)

    settings = {
        "comparison_dir": str(comparison_dir),
        "predictions_dir": str(predictions_dir),
        "minimum_cell_clips": args.minimum_cell_clips,
        "minimum_domain_clips": args.minimum_domain_clips,
        "minimum_domain_classes": args.minimum_domain_classes,
        "lower_tail_quantile": args.lower_tail_quantile,
        "bootstrap_replicates": args.bootstrap_replicates,
        "confidence_level": args.confidence_level,
        "seed": args.seed,
        "head_weights": head_weights,
        "ranking_metric": args.ranking_metric,
    }
    (output_dir / "analysis_settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )

    display_columns = [
        "rank",
        "model_name",
        "domain_class_balanced_combined_f1",
        "domain_class_balanced_combined_ci_low",
        "domain_class_balanced_combined_ci_high",
        "domain_class_balanced_source_f1",
        "domain_class_balanced_ecotype_f1",
        "provider_macro_combined_f1",
        "domain_macro_combined_f1",
        "domain_p10_combined_f1",
        "domain_worst_combined_f1",
    ]
    print(f"\n# Ranked models by {args.ranking_metric}\n")
    print(ranking[display_columns].to_string(index=False))
    print(f"\nSaved analysis to: {output_dir}")
    print(
        "Interpret lower-tail and worst-domain columns only for domains meeting "
        "the configured clip and class-support requirements."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
