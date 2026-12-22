#!/usr/bin/env python3
"""Dry-run the final curated Multispecies Cetacean Detector V3 rebuild.

This planner does not copy, decode, or modify audio.  It combines three already
completed pieces of work:

1. the physical V3 manifests currently attached to the notebook;
2. the four-detector audit of the background clips already in V3; and
3. the four-detector audit of the proposed supplemental background clips.

Only ``provisional_clean`` background clips are retained/added.  Existing
background clips in any other risk tier are quarantined from the replacement
shards.  Clean supplemental backgrounds are assigned, by complete parent
recording, to new ``train_05`` and ``train_06`` shards.

The Orcasound split already present in the V3 manifests is retained by default.
An updated source-assignment CSV from the leakage-safe Orcasound rebalance plan
may be supplied to apply and audit that redistribution explicitly.  Optional
60-second validation/test manifests are summarized so the threshold-tuning
inventory remains visible in the same report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


MANIFEST_NAME = "multispecies_cetacean_manifest.csv"
CORE_SHARDS = {
    "train_00",
    "train_01",
    "train_02",
    "train_03",
    "train_04",
    "validation_00",
    "test_00",
}
SPLIT_SHARD = {"validation": "validation_00", "test": "test_00"}
EXPECTED_DETECTORS = ("google_whale", "orcahello", "google_humpback", "cook_inlet")
SCORE_COLUMNS = {
    "google_whale": "google_whale_any_score",
    "orcahello": "orcahello_global_score",
    "google_humpback": "google_humpback_score",
    "cook_inlet": "cook_inlet_whale_score",
}


def clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def bool_value(value: Any) -> bool:
    return clean(value).casefold() in {"1", "true", "yes", "y", "t"}


def float_value(value: Any, default: float = 0.0) -> float:
    try:
        result = float(clean(value))
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def int_value(value: Any, default: int = 0) -> int:
    try:
        return int(float(clean(value)))
    except (TypeError, ValueError):
        return default


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fields: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
        fieldnames = fields
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def require_columns(rows: Sequence[Mapping[str, Any]], columns: Iterable[str], label: str) -> None:
    if not rows:
        raise RuntimeError(f"{label} is empty")
    missing = sorted(set(columns).difference(rows[0]))
    if missing:
        raise RuntimeError(f"{label} is missing columns: {missing}")


def stable_hash(seed: int, *parts: str) -> int:
    text = "|".join((str(seed), *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def dataset_id_from_path(path: Path) -> str:
    for parent in path.parents:
        name = parent.name
        if name.startswith("multispecies-cetacean-v3-"):
            return name
    return ""


def discover_v3_manifests(roots: Sequence[Path]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = defaultdict(list)
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(root)
        for path in root.rglob(MANIFEST_NAME):
            dataset_id = dataset_id_from_path(path)
            match = re.fullmatch(
                r"multispecies-cetacean-v3-(train-0[0-4]|validation-00|test-00)",
                dataset_id,
            )
            if not match:
                continue
            shard_id = match.group(1).replace("-", "_")
            if shard_id in found and found[shard_id].resolve() != path.resolve():
                duplicates[shard_id].extend((found[shard_id], path))
            else:
                found[shard_id] = path.resolve()
    if duplicates:
        detail = {key: sorted({str(path) for path in paths}) for key, paths in duplicates.items()}
        raise RuntimeError(f"Duplicate attached V3 manifests: {detail}")
    missing = sorted(CORE_SHARDS.difference(found))
    if missing:
        raise RuntimeError(f"Missing V3 physical shard manifests: {missing}")
    return found


def load_physical_rows(manifests: Mapping[str, Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    clip_locations: dict[str, str] = {}
    for shard_id, path in sorted(manifests.items()):
        manifest_rows = read_csv(path)
        require_columns(
            manifest_rows,
            {"clip_id", "split", "Provider", "source_recording_id", "model_source_label"},
            str(path),
        )
        for raw in manifest_rows:
            clip_id = clean(raw.get("clip_id"))
            if not clip_id:
                raise RuntimeError(f"Missing clip_id in {path}")
            if clip_id in clip_locations:
                raise RuntimeError(
                    f"Duplicate physical clip_id {clip_id!r} in {clip_locations[clip_id]} and {path}"
                )
            clip_locations[clip_id] = str(path)
            row: dict[str, Any] = dict(raw)
            row["current_shard_id"] = shard_id
            row["current_manifest"] = str(path)
            rows.append(row)
    return rows


@dataclass(frozen=True)
class Thresholds:
    google_whale: float
    orcahello: float
    google_humpback: float
    cook_inlet: float

    def as_dict(self) -> dict[str, float]:
        return {
            "google_whale": self.google_whale,
            "orcahello": self.orcahello,
            "google_humpback": self.google_humpback,
            "cook_inlet": self.cook_inlet,
        }


def expected_risk_tier(row: Mapping[str, Any], thresholds: Thresholds) -> str:
    if bool_value(row.get("annotation_exact_overlap")):
        return "red"
    score_count = 0
    flag_count = 0
    for detector, threshold in thresholds.as_dict().items():
        score_text = clean(row.get(SCORE_COLUMNS[detector]))
        if not score_text:
            continue
        score_count += 1
        if float_value(score_text, -math.inf) >= threshold:
            flag_count += 1
    if score_count < len(EXPECTED_DETECTORS):
        return "incomplete"
    if flag_count >= 2:
        return "red"
    if flag_count == 1:
        return "orange"
    if bool_value(row.get("annotation_within_collar")):
        return "yellow"
    return "provisional_clean"


def validate_audit(
    rows: Sequence[Mapping[str, Any]],
    label: str,
    thresholds: Thresholds,
) -> dict[str, Any]:
    require_columns(
        rows,
        {
            "clip_id",
            "risk_tier",
            "Provider",
            "Dataset",
            "source_recording_id",
            "split",
            *SCORE_COLUMNS.values(),
        },
        label,
    )
    seen: set[str] = set()
    duplicate_ids: list[str] = []
    tier_mismatches: list[dict[str, str]] = []
    flag_mismatches = 0
    nonfinite_humpback = 0
    for row in rows:
        clip_id = clean(row.get("clip_id"))
        if not clip_id:
            raise RuntimeError(f"{label} contains a row without clip_id")
        if clip_id in seen:
            duplicate_ids.append(clip_id)
        seen.add(clip_id)
        expected = expected_risk_tier(row, thresholds)
        observed = clean(row.get("risk_tier"))
        if expected != observed:
            tier_mismatches.append(
                {"clip_id": clip_id, "observed_risk_tier": observed, "expected_risk_tier": expected}
            )
        for detector, threshold in thresholds.as_dict().items():
            score_text = clean(row.get(SCORE_COLUMNS[detector]))
            if not score_text:
                continue
            expected_flag = float_value(score_text, -math.inf) >= threshold
            flag_text = clean(row.get(f"{detector}_flag"))
            if flag_text and bool_value(flag_text) != expected_flag:
                flag_mismatches += 1
        if not clean(row.get("google_humpback_score")):
            nonfinite_humpback += 1
    if duplicate_ids:
        raise RuntimeError(f"{label} contains duplicate clip IDs; examples: {duplicate_ids[:10]}")
    if tier_mismatches:
        raise RuntimeError(
            f"{label} does not match the requested detector thresholds for "
            f"{len(tier_mismatches):,} rows; examples: {tier_mismatches[:5]}"
        )
    if flag_mismatches:
        raise RuntimeError(f"{label} has {flag_mismatches:,} detector flag/score mismatches")
    if nonfinite_humpback:
        raise RuntimeError(f"{label} has {nonfinite_humpback:,} missing Google Humpback scores")
    return {
        "rows": len(rows),
        "risk_tiers": dict(sorted(Counter(clean(row.get("risk_tier")) for row in rows).items())),
        "providers": len({clean(row.get("Provider")) for row in rows}),
        "datasets": len({(clean(row.get("Provider")), clean(row.get("Dataset"))) for row in rows}),
    }


def load_source_assignments(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    rows = read_csv(path)
    require_columns(rows, {"source_recording_id", "proposed_split"}, str(path))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        source_id = clean(row.get("source_recording_id"))
        if not source_id:
            continue
        if source_id in result:
            raise RuntimeError(f"Duplicate source_recording_id in {path}: {source_id}")
        result[source_id] = dict(row)
    return result


def load_clip_assignments(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    rows = read_csv(path)
    require_columns(rows, {"clip_id", "proposed_split"}, str(path))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        clip_id = clean(row.get("clip_id"))
        if not clip_id:
            continue
        if clip_id in result:
            raise RuntimeError(f"Duplicate clip_id in {path}: {clip_id}")
        result[clip_id] = dict(row)
    return result


def proposed_shard_for(row: Mapping[str, Any], proposed_split: str, assignment: Mapping[str, Any]) -> str:
    explicit = clean(assignment.get("planned_shard_id"))
    if explicit:
        return explicit
    current = clean(row.get("current_shard_id"))
    if proposed_split == clean(row.get("split")):
        return current
    if proposed_split in SPLIT_SHARD:
        return SPLIT_SHARD[proposed_split]
    return "train_00"


def apply_existing_plan(
    physical_rows: Sequence[Mapping[str, Any]],
    audit_by_id: Mapping[str, Mapping[str, Any]],
    source_assignments: Mapping[str, Mapping[str, Any]],
    clip_assignments: Mapping[str, Mapping[str, Any]],
    accepted_tier: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    plan: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    orcasound_changes: list[dict[str, Any]] = []
    seen_background_ids: set[str] = set()
    source_splits: dict[str, set[str]] = defaultdict(set)

    for raw in physical_rows:
        row = dict(raw)
        clip_id = clean(row.get("clip_id"))
        source_id = clean(row.get("source_recording_id"))
        assignment = clip_assignments.get(clip_id) or source_assignments.get(source_id, {})
        current_split = clean(row.get("split"))
        proposed_split = clean(assignment.get("proposed_split")) or current_split
        proposed_shard = proposed_shard_for(row, proposed_split, assignment)
        is_background = clean(row.get("clip_kind")).casefold() == "background"
        action = "retain"
        risk_tier = "not_background"
        reason = "annotated_or_other_existing_clip"
        audit = audit_by_id.get(clip_id)
        if is_background:
            if audit is None:
                raise RuntimeError(f"Existing background clip is absent from audit: {clip_id}")
            seen_background_ids.add(clip_id)
            risk_tier = clean(audit.get("risk_tier"))
            if risk_tier != accepted_tier:
                action = "quarantine"
                reason = f"background_risk_tier_{risk_tier}"
            else:
                reason = "background_provisional_clean"
        source_splits[source_id].add(proposed_split)
        planned = dict(row)
        planned.update(
            {
                "proposed_split": proposed_split,
                "proposed_shard_id": proposed_shard,
                "curation_action": action,
                "curation_reason": reason,
                "background_risk_tier": risk_tier,
            }
        )
        plan.append(planned)
        if action == "quarantine":
            exclusions.append(planned)
        if clean(row.get("Provider")).casefold() == "orcasound" and (
            proposed_split != current_split or proposed_shard != clean(row.get("current_shard_id"))
        ):
            orcasound_changes.append(
                {
                    "clip_id": clip_id,
                    "source_recording_id": source_id,
                    "model_source_label": clean(row.get("model_source_label")),
                    "clean_ecotype": clean(row.get("clean_ecotype")),
                    "clip_kind": clean(row.get("clip_kind")),
                    "current_split": current_split,
                    "proposed_split": proposed_split,
                    "current_shard_id": clean(row.get("current_shard_id")),
                    "proposed_shard_id": proposed_shard,
                    "curation_action": action,
                }
            )

    extra_audit_ids = sorted(set(audit_by_id).difference(seen_background_ids))
    if extra_audit_ids:
        raise RuntimeError(
            f"Existing audit contains {len(extra_audit_ids):,} clip IDs not found among physical "
            f"V3 backgrounds; examples: {extra_audit_ids[:10]}"
        )
    crossed = {source: splits for source, splits in source_splits.items() if len(splits) > 1}
    if crossed:
        examples = list(crossed.items())[:10]
        raise RuntimeError(f"Proposed source recordings cross splits: {examples}")
    return plan, exclusions, orcasound_changes


def supplemental_group_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        clean(row.get("Provider")),
        clean(row.get("Dataset")),
        clean(row.get("source_recording_id")) or clean(row.get("parent_source_id")) or clean(row.get("clip_id")),
    )


def assign_supplemental_shards(
    clean_rows: Sequence[Mapping[str, Any]],
    shard_ids: Sequence[str],
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not shard_ids:
        raise ValueError("At least one supplemental shard is required")
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in clean_rows:
        groups[supplemental_group_key(row)].append(row)

    assigned_bytes: Counter[str] = Counter()
    assigned_clips: Counter[str] = Counter()
    provider_bytes: dict[str, Counter[str]] = {shard: Counter() for shard in shard_ids}
    assignments: dict[tuple[str, str, str], str] = {}
    ordered = sorted(
        groups.items(),
        key=lambda item: (
            -sum(max(1, int_value(row.get("output_bytes"), 96078)) for row in item[1]),
            stable_hash(seed, *item[0]),
        ),
    )
    for key, rows in ordered:
        provider = key[0]
        group_bytes = sum(max(1, int_value(row.get("output_bytes"), 96078)) for row in rows)
        target = min(
            shard_ids,
            key=lambda shard: (
                provider_bytes[shard][provider],
                assigned_bytes[shard],
                assigned_clips[shard],
                stable_hash(seed, shard, *key),
            ),
        )
        assignments[key] = target
        assigned_bytes[target] += group_bytes
        assigned_clips[target] += len(rows)
        provider_bytes[target][provider] += group_bytes

    manifest: list[dict[str, Any]] = []
    for raw in clean_rows:
        row = dict(raw)
        shard = assignments[supplemental_group_key(row)]
        row.update(
            {
                "proposed_split": "train",
                "proposed_shard_id": shard,
                "is_remote": str(
                    bool_value(row.get("is_remote"))
                    or clean(row.get("extraction_mode")).casefold() == "remote_seek"
                ),
                "curation_action": "add_supplemental_background",
                "curation_reason": "four_detector_provisional_clean",
                "background_risk_tier": clean(row.get("risk_tier")),
            }
        )
        manifest.append(row)

    summary: list[dict[str, Any]] = []
    for shard in shard_ids:
        rows = [row for row in manifest if row["proposed_shard_id"] == shard]
        summary.append(
            {
                "shard_id": shard,
                "split": "train",
                "clips": len(rows),
                "source_recordings": len({supplemental_group_key(row) for row in rows}),
                "estimated_bytes": assigned_bytes[shard],
                "estimated_gib": round(assigned_bytes[shard] / (1024**3), 4),
                "providers": len({clean(row.get("Provider")) for row in rows}),
                "datasets": len({(clean(row.get("Provider")), clean(row.get("Dataset"))) for row in rows}),
            }
        )
    return manifest, summary


def validate_combined_source_splits(rows: Sequence[Mapping[str, Any]]) -> None:
    source_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        source_id = clean(row.get("source_recording_id"))
        if not source_id:
            raise RuntimeError(f"Planned clip lacks source_recording_id: {row.get('clip_id')}")
        source_splits[source_id].add(clean(row.get("proposed_split")))
    crossed = {source: splits for source, splits in source_splits.items() if len(splits) > 1}
    if crossed:
        raise RuntimeError(
            "Supplemental selection would make source recordings cross splits; examples: "
            f"{list(crossed.items())[:10]}"
        )


def summarize_counts(rows: Sequence[Mapping[str, Any]], group_columns: Sequence[str]) -> list[dict[str, Any]]:
    grouped: Counter[tuple[str, ...]] = Counter()
    for row in rows:
        if clean(row.get("curation_action")) == "quarantine":
            continue
        key = tuple(clean(row.get(column)) for column in group_columns)
        grouped[key] += 1
    output: list[dict[str, Any]] = []
    for key, count in sorted(grouped.items()):
        item = {column: value for column, value in zip(group_columns, key)}
        item["clips"] = count
        output.append(item)
    return output


def load_optional_60s(path: Path | None, split: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    if path is None:
        return [], {"split": split, "manifest": "", "clips": 0, "status": "not_supplied"}
    rows = read_csv(path)
    counts = Counter(clean(row.get("Category") or row.get("category")) for row in rows)
    return rows, {
        "split": split,
        "manifest": str(path),
        "clips": len(rows),
        "resident": counts.get("resident", 0),
        "transient": counts.get("transient", 0),
        "humpback": counts.get("humpback", 0),
        "other_background": counts.get("other/background", 0) + counts.get("background", 0),
        "status": "loaded",
    }


def find_unique_below(root: Path, filename: str, optional: bool = False) -> Path | None:
    matches = sorted({path.resolve() for path in root.rglob(filename)})
    if not matches and optional:
        return None
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} below {root}")
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {filename} below {root}; found: {matches}")
    return matches[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        action="append",
        required=True,
        help="Root containing attached physical V3 Kaggle datasets; repeatable.",
    )
    parser.add_argument("--existing-background-audit-csv", type=Path, required=True)
    parser.add_argument("--candidate-background-audit-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--orcasound-source-assignments-csv",
        type=Path,
        help=(
            "Optional leakage-safe v3_source_split_assignments.csv. When omitted, the "
            "Orcasound redistribution already embodied in the physical V3 shards is retained."
        ),
    )
    parser.add_argument(
        "--orcasound-supplemental-assignments-csv",
        type=Path,
        help="Optional leakage-safe v3_orcasound_training_clip_assignments.csv.",
    )
    parser.add_argument(
        "--orcasound-plan-dir",
        type=Path,
        help=(
            "Optional root containing the leakage-safe Orcasound rebalance outputs. "
            "The source assignments and validation/test 60-second manifests are "
            "auto-discovered below it unless their explicit arguments are supplied."
        ),
    )
    parser.add_argument("--orcasound-validation-60s-csv", type=Path)
    parser.add_argument("--orcasound-test-60s-csv", type=Path)
    parser.add_argument("--accepted-risk-tier", default="provisional_clean")
    parser.add_argument(
        "--supplemental-shards",
        nargs="+",
        default=["train_05", "train_06"],
    )
    parser.add_argument("--google-whale-threshold", type=float, default=0.50)
    parser.add_argument("--orcahello-threshold", type=float, default=0.30)
    parser.add_argument("--google-humpback-threshold", type=float, default=0.30)
    parser.add_argument("--cook-inlet-threshold", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=401)
    args = parser.parse_args()

    thresholds = Thresholds(
        google_whale=args.google_whale_threshold,
        orcahello=args.orcahello_threshold,
        google_humpback=args.google_humpback_threshold,
        cook_inlet=args.cook_inlet_threshold,
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_assignments_path = (
        args.orcasound_source_assignments_csv.expanduser().resolve()
        if args.orcasound_source_assignments_csv
        else None
    )
    supplemental_assignments_path = (
        args.orcasound_supplemental_assignments_csv.expanduser().resolve()
        if args.orcasound_supplemental_assignments_csv
        else None
    )
    validation_60s_path = (
        args.orcasound_validation_60s_csv.expanduser().resolve()
        if args.orcasound_validation_60s_csv
        else None
    )
    test_60s_path = (
        args.orcasound_test_60s_csv.expanduser().resolve()
        if args.orcasound_test_60s_csv
        else None
    )
    if args.orcasound_plan_dir:
        plan_dir = args.orcasound_plan_dir.expanduser().resolve()
        source_assignments_path = source_assignments_path or find_unique_below(
            plan_dir, "v3_source_split_assignments.csv", optional=True
        )
        supplemental_assignments_path = supplemental_assignments_path or find_unique_below(
            plan_dir, "v3_orcasound_training_clip_assignments.csv", optional=True
        )
        validation_60s_path = validation_60s_path or find_unique_below(
            plan_dir, "v3_orcasound_60s_validation_manifest.csv", optional=True
        )
        test_60s_path = test_60s_path or find_unique_below(
            plan_dir, "v3_orcasound_60s_test_manifest.csv", optional=True
        )

    manifests = discover_v3_manifests([path.expanduser().resolve() for path in args.data_root])
    physical_rows = load_physical_rows(manifests)
    existing_audit = read_csv(args.existing_background_audit_csv.expanduser().resolve())
    candidate_audit = read_csv(args.candidate_background_audit_csv.expanduser().resolve())
    existing_validation = validate_audit(existing_audit, "existing V3 background audit", thresholds)
    candidate_validation = validate_audit(candidate_audit, "supplemental candidate audit", thresholds)

    audit_by_id = {clean(row.get("clip_id")): row for row in existing_audit}
    source_assignments = load_source_assignments(source_assignments_path)
    clip_assignments = load_clip_assignments(supplemental_assignments_path)
    existing_plan, exclusions, orcasound_changes = apply_existing_plan(
        physical_rows,
        audit_by_id,
        source_assignments,
        clip_assignments,
        args.accepted_risk_tier,
    )
    clean_candidates = [
        row for row in candidate_audit if clean(row.get("risk_tier")) == args.accepted_risk_tier
    ]
    nontraining_candidates = [
        clean(row.get("clip_id"))
        for row in clean_candidates
        if clean(row.get("split")).casefold() != "train"
    ]
    if nontraining_candidates:
        raise RuntimeError(
            "Supplemental candidates must come only from training sources; non-training "
            f"examples: {nontraining_candidates[:10]}"
        )
    physical_ids = {clean(row.get("clip_id")) for row in physical_rows}
    candidate_ids = {clean(row.get("clip_id")) for row in candidate_audit}
    overlapping_ids = sorted(physical_ids.intersection(candidate_ids))
    if overlapping_ids:
        raise RuntimeError(
            "Supplemental candidates duplicate physical V3 clip IDs; examples: "
            f"{overlapping_ids[:10]}"
        )
    supplemental_manifest, supplemental_shards = assign_supplemental_shards(
        clean_candidates,
        args.supplemental_shards,
        args.seed,
    )

    retained_existing = [row for row in existing_plan if row["curation_action"] != "quarantine"]
    combined_plan = [*retained_existing, *supplemental_manifest]
    validate_combined_source_splits(combined_plan)
    split_summary = summarize_counts(combined_plan, ["proposed_split"])
    provider_summary = summarize_counts(combined_plan, ["proposed_split", "Provider"])
    shard_summary = summarize_counts(combined_plan, ["proposed_shard_id"])
    source_label_summary = summarize_counts(combined_plan, ["proposed_split", "model_source_label"])
    remote_summary = summarize_counts(
        combined_plan,
        ["proposed_split", "is_remote", "clip_kind", "model_source_label"],
    )

    orcasound_rows = [
        row for row in combined_plan if clean(row.get("Provider")).casefold() == "orcasound"
    ]
    orcasound_summary = summarize_counts(
        orcasound_rows,
        ["proposed_split", "clip_kind", "model_source_label", "clean_ecotype"],
    )
    _, validation_60s = load_optional_60s(validation_60s_path, "validation")
    _, test_60s = load_optional_60s(test_60s_path, "test")

    background_sidecar: list[dict[str, Any]] = []
    for row in existing_audit:
        clip_id = clean(row.get("clip_id"))
        background_sidecar.append(
            {
                **dict(row),
                "background_origin": "existing_v3",
                "curation_action": (
                    "retain" if clean(row.get("risk_tier")) == args.accepted_risk_tier else "quarantine"
                ),
            }
        )
    for row in candidate_audit:
        background_sidecar.append(
            {
                **dict(row),
                "background_origin": "supplemental_candidate",
                "curation_action": (
                    "add_supplemental_background"
                    if clean(row.get("risk_tier")) == args.accepted_risk_tier
                    else "reject_candidate"
                ),
            }
        )

    checks = [
        {
            "check": "physical_core_manifests",
            "status": "pass",
            "value": len(manifests),
            "detail": ", ".join(sorted(manifests)),
        },
        {
            "check": "existing_background_audit_coverage",
            "status": "pass",
            "value": len(existing_audit),
            "detail": "Every physical V3 background clip is represented exactly once.",
        },
        {
            "check": "source_split_crossings",
            "status": "pass",
            "value": 0,
            "detail": "No source_recording_id spans proposed splits.",
        },
        {
            "check": "supplemental_candidate_risk_policy",
            "status": "pass",
            "value": len(clean_candidates),
            "detail": f"Only {args.accepted_risk_tier} candidates are selected.",
        },
        {
            "check": "audio_mutation",
            "status": "pass",
            "value": 0,
            "detail": "Dry run only: no audio was copied, decoded, resampled, or re-encoded.",
        },
    ]

    write_csv(output_dir / "v3_curated_existing_clip_plan.csv", existing_plan)
    write_csv(output_dir / "v3_existing_background_exclusions.csv", exclusions)
    write_csv(output_dir / "v3_supplemental_background_manifest.csv", supplemental_manifest)
    write_csv(output_dir / "v3_background_quality_sidecar.csv", background_sidecar)
    write_csv(output_dir / "v3_orcasound_split_changes.csv", orcasound_changes)
    write_csv(output_dir / "v3_orcasound_split_summary.csv", orcasound_summary)
    write_csv(output_dir / "v3_orcasound_60s_summary.csv", [validation_60s, test_60s])
    write_csv(output_dir / "v3_curated_split_summary.csv", split_summary)
    write_csv(output_dir / "v3_curated_provider_split_summary.csv", provider_summary)
    write_csv(output_dir / "v3_curated_source_label_summary.csv", source_label_summary)
    write_csv(output_dir / "v3_curated_remote_summary.csv", remote_summary)
    write_csv(output_dir / "v3_curated_shard_summary.csv", shard_summary)
    write_csv(output_dir / "v3_supplemental_shard_summary.csv", supplemental_shards)
    write_csv(output_dir / "v3_curated_rebuild_checks.csv", checks)

    summary = {
        "dry_run": True,
        "audio_files_copied": 0,
        "detector_thresholds": thresholds.as_dict(),
        "accepted_risk_tier": args.accepted_risk_tier,
        "physical_core_shards": sorted(manifests),
        "physical_v3_clips": len(physical_rows),
        "existing_background_audit": existing_validation,
        "existing_background_retained": len(existing_audit) - len(exclusions),
        "existing_background_quarantined": len(exclusions),
        "supplemental_candidate_audit": candidate_validation,
        "supplemental_background_selected": len(clean_candidates),
        "supplemental_background_rejected": len(candidate_audit) - len(clean_candidates),
        "planned_total_clips": len(combined_plan),
        "orcasound_assignment_mode": (
            "explicit_leakage_safe_source_assignments"
            if source_assignments or clip_assignments
            else "retain_current_v3_rebalanced_assignments"
        ),
        "orcasound_split_changes": len(orcasound_changes),
        "orcasound_60s": [validation_60s, test_60s],
        "supplemental_shards": supplemental_shards,
        "checks": checks,
    }
    (output_dir / "v3_curated_rebuild_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "Multispecies Cetacean V3 curated rebuild dry run",
        "",
        f"Physical V3 clips:                 {len(physical_rows):,}",
        f"Existing backgrounds retained:     {len(existing_audit) - len(exclusions):,}",
        f"Existing backgrounds quarantined:  {len(exclusions):,}",
        f"Supplemental backgrounds selected: {len(clean_candidates):,}",
        f"Supplemental candidates rejected:  {len(candidate_audit) - len(clean_candidates):,}",
        f"Planned final clips:                {len(combined_plan):,}",
        f"Orcasound split changes:            {len(orcasound_changes):,}",
        "Audio copied/decoded/re-encoded:    none (dry run)",
        "",
        "Supplemental shards:",
    ]
    for row in supplemental_shards:
        lines.append(
            f"  {row['shard_id']}: clips={row['clips']:,}; "
            f"sources={row['source_recordings']:,}; estimated={row['estimated_gib']:.3f} GiB"
        )
    lines.extend(("", f"Reports: {output_dir}"))
    report = "\n".join(lines) + "\n"
    (output_dir / "v3_curated_rebuild_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
