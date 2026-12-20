#!/usr/bin/env python3
"""Plan provider-balanced background candidates for MCD V3.

This is a metadata-only planner. It does not download, decode, or write audio.
It discovers the physical V3 manifests, derives the actual training sources,
and proposes non-overlapping 3-second windows outside conservative annotation
collars. Existing extracted background windows are also blocked.

Provider deficits come from ``audit_multispecies_cetacean_v3_background_balance.py``.
The planner requests a reserve pool larger than each deficit so a later
independent-detector ensemble can reject suspected whale-containing windows.
Provider/dataset domains and source recordings are traversed round-robin to
avoid concentrating candidates in a few deployments or files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


MANIFEST_NAME = "multispecies_cetacean_manifest.csv"
DEFAULT_DATASET_REGEX = (
    r"^[^/]+/multispecies-cetacean-v3-"
    r"(?:train|validation|test)-[0-9]+$"
)


def clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.casefold() in {"", "nan", "none", "null", "na", "n/a"}:
        return ""
    return text


def bool_value(value: Any) -> bool:
    return clean(value).casefold() in {"1", "true", "yes", "y", "on"}


def float_value(value: Any, default: float | None = None) -> float | None:
    text = clean(value)
    if not text:
        return default
    try:
        result = float(text)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def int_value(value: Any, default: int = 0) -> int:
    number = float_value(value)
    return default if number is None else int(number)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    fields: Sequence[str] | None = None,
) -> None:
    values = [dict(row) for row in rows]
    if fields is None:
        fields = []
        seen: set[str] = set()
        for row in values:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)


def stable_hex(*parts: Any, length: int = 20) -> str:
    payload = "|".join(clean(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


def is_remote(row: Mapping[str, str]) -> bool:
    if bool_value(row.get("is_remote")):
        return True
    for field in (
        "extraction_mode",
        "original_extraction_mode",
        "foreground_extraction_mode",
        "background_extraction_mode",
    ):
        if clean(row.get(field)).casefold() == "remote_seek":
            return True
    return False


def manifest_dataset_id(rows: Sequence[Mapping[str, str]], manifest: Path) -> str:
    values = {
        clean(row.get("kaggle_dataset_id"))
        for row in rows
        if clean(row.get("kaggle_dataset_id"))
    }
    if len(values) == 1:
        return next(iter(values))
    raise ValueError(
        f"Expected exactly one kaggle_dataset_id in {manifest}; found {sorted(values)}"
    )


def merge_intervals(
    intervals: Iterable[tuple[float, float]],
    duration: float,
) -> list[tuple[float, float]]:
    normalized = sorted(
        (max(0.0, begin), min(duration, end))
        for begin, end in intervals
        if end > begin and end > 0 and begin < duration
    )
    merged: list[list[float]] = []
    for begin, end in normalized:
        if not merged or begin > merged[-1][1]:
            merged.append([begin, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(begin, end) for begin, end in merged]


def allowed_start_intervals(
    duration: float,
    clip_seconds: float,
    blocked: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    maximum_start = duration - clip_seconds
    if maximum_start < 0:
        return []
    allowed: list[tuple[float, float]] = []
    cursor = 0.0
    for begin, end in blocked:
        latest_start = min(maximum_start, begin - clip_seconds)
        if latest_start >= cursor:
            allowed.append((cursor, latest_start))
        cursor = max(cursor, end)
        if cursor > maximum_start:
            break
    if cursor <= maximum_start:
        allowed.append((cursor, maximum_start))
    return allowed


def interval_capacity(
    allowed: Sequence[tuple[float, float]], spacing: float
) -> int:
    return sum(
        max(0, int(math.floor((end - begin) / spacing + 1e-9)) + 1)
        for begin, end in allowed
    )


def source_candidate_starts(
    allowed: Sequence[tuple[float, float]],
    spacing: float,
    maximum: int,
    source_id: str,
) -> list[float]:
    """Return a deterministic, temporally dispersed subset of valid starts."""
    all_starts: list[float] = []
    for begin, end in allowed:
        count = max(0, int(math.floor((end - begin) / spacing + 1e-9)) + 1)
        all_starts.extend(begin + index * spacing for index in range(count))
    if len(all_starts) <= maximum:
        return [round(value, 6) for value in all_starts]

    # Evenly cover the recording instead of taking only its beginning. A stable
    # source-specific phase avoids identical positions in every recording.
    phase = int(stable_hex(source_id, length=8), 16) % len(all_starts)
    ordered = all_starts[phase:] + all_starts[:phase]
    stride = len(ordered) / maximum
    chosen = [ordered[min(len(ordered) - 1, int(index * stride))] for index in range(maximum)]
    return sorted(round(value, 6) for value in chosen)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        action="append",
        default=None,
        help="Root searched recursively for physical V3 manifests; repeatable.",
    )
    parser.add_argument("--manifest-name", default=MANIFEST_NAME)
    parser.add_argument("--input-dataset-id-regex", default=DEFAULT_DATASET_REGEX)
    parser.add_argument("--source-plan-csv", type=Path, required=True)
    parser.add_argument("--annotations-csv", type=Path, required=True)
    parser.add_argument(
        "--provider-deficits-csv",
        type=Path,
        default=None,
        help=(
            "Optional provider audit table. By default deficits are recomputed "
            "directly from the discovered physical V3 manifests."
        ),
    )
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--exclude-remote-data",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--clip-seconds", type=float, default=3.0)
    parser.add_argument(
        "--annotation-safety-margin-seconds",
        type=float,
        default=60.0,
        help="Blocked time before and after every known annotation.",
    )
    parser.add_argument(
        "--minimum-candidate-spacing-seconds",
        type=float,
        default=6.0,
        help="Minimum start-time spacing between newly planned windows.",
    )
    parser.add_argument(
        "--candidate-reserve-multiplier",
        type=float,
        default=2.0,
        help="Candidate pool size relative to the accepted-background deficit.",
    )
    parser.add_argument(
        "--max-candidates-per-source",
        type=int,
        default=64,
    )
    parser.add_argument("--require-dataset-count", type=int, default=7)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/kaggle/working/multispecies_cetacean_v3_background_candidate_plan"
        ),
    )
    args = parser.parse_args()
    if args.clip_seconds <= 0:
        parser.error("--clip-seconds must be positive")
    if args.annotation_safety_margin_seconds < 0:
        parser.error("--annotation-safety-margin-seconds must be nonnegative")
    if args.minimum_candidate_spacing_seconds < args.clip_seconds:
        parser.error("--minimum-candidate-spacing-seconds must be >= --clip-seconds")
    if args.candidate_reserve_multiplier < 1:
        parser.error("--candidate-reserve-multiplier must be at least 1")
    if args.max_candidates_per_source <= 0:
        parser.error("--max-candidates-per-source must be positive")
    return args


def main() -> int:
    args = parse_args()
    roots = [
        path.expanduser().resolve()
        for path in (args.data_root or [Path("/kaggle/input")])
    ]
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)

    pattern = re.compile(args.input_dataset_id_regex, re.IGNORECASE)
    manifests = sorted(
        {
            path.resolve()
            for root in roots
            for path in root.rglob(args.manifest_name)
        }
    )
    accepted: list[tuple[Path, str, list[dict[str, str]]]] = []
    skipped = Counter()
    for manifest in manifests:
        rows = read_csv(manifest)
        if not rows:
            skipped["empty_manifest"] += 1
            continue
        try:
            dataset_id = manifest_dataset_id(rows, manifest)
        except ValueError:
            skipped["ambiguous_or_missing_dataset_id"] += 1
            continue
        if not pattern.fullmatch(dataset_id):
            skipped["dataset_filter"] += 1
            continue
        accepted.append((manifest, dataset_id, rows))

    dataset_ids = {dataset_id for _, dataset_id, _ in accepted}
    if args.require_dataset_count and len(dataset_ids) != args.require_dataset_count:
        raise RuntimeError(
            f"Expected {args.require_dataset_count} V3 datasets, found "
            f"{len(dataset_ids)}: {sorted(dataset_ids)}"
        )
    if not accepted:
        raise RuntimeError("No physical V3 manifests matched the dataset filter")

    provenance: list[dict[str, Any]] = []
    train_rows: list[dict[str, str]] = []
    clip_ids: set[str] = set()
    remote_rows_excluded = 0
    for manifest, dataset_id, rows in accepted:
        selected = 0
        remote = 0
        for row in rows:
            if clean(row.get("split")).casefold() != args.split.casefold():
                continue
            clip_id = clean(row.get("clip_id"))
            if not clip_id:
                raise ValueError(f"Missing clip_id in {manifest}")
            if clip_id in clip_ids:
                raise RuntimeError(f"Duplicate V3 clip_id: {clip_id}")
            clip_ids.add(clip_id)
            if args.exclude_remote_data and is_remote(row):
                remote += 1
                remote_rows_excluded += 1
                continue
            enriched = dict(row)
            enriched["planner_manifest_path"] = str(manifest)
            enriched["planner_dataset_id"] = dataset_id
            train_rows.append(enriched)
            selected += 1
        provenance.append(
            {
                "kaggle_dataset_id": dataset_id,
                "manifest_path": str(manifest),
                "manifest_rows": len(rows),
                "selected_train_rows": selected,
                "remote_rows_excluded": remote,
            }
        )

    actual_train_sources = {
        clean(row.get("source_recording_id"))
        for row in train_rows
        if clean(row.get("source_recording_id"))
    }
    existing_backgrounds: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in train_rows:
        if clean(row.get("clip_kind")).casefold() != "background":
            continue
        source_id = clean(row.get("source_recording_id"))
        start = float_value(
            row.get("actual_clip_start_sec"),
            float_value(row.get("requested_clip_start_sec")),
        )
        duration = float_value(row.get("clip_duration_sec"), args.clip_seconds)
        if source_id and start is not None and duration is not None and duration > 0:
            existing_backgrounds[source_id].append((start, start + duration))

    source_plan_rows = read_csv(args.source_plan_csv.expanduser().resolve())
    source_plan: dict[str, dict[str, str]] = {}
    duplicate_source_plan_ids: list[str] = []
    for row in source_plan_rows:
        source_id = clean(row.get("source_recording_id"))
        if not source_id:
            continue
        if source_id in source_plan:
            duplicate_source_plan_ids.append(source_id)
        source_plan[source_id] = row
    if duplicate_source_plan_ids:
        raise RuntimeError(
            "Duplicate source IDs in source plan; examples="
            f"{duplicate_source_plan_ids[:10]}"
        )

    annotation_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    invalid_annotations = 0
    for row in read_csv(args.annotations_csv.expanduser().resolve()):
        source_id = clean(row.get("source_recording_id"))
        if source_id not in actual_train_sources:
            continue
        begin = float_value(row.get("FileBeginSec"))
        end = float_value(row.get("FileEndSec"))
        if begin is None or end is None:
            invalid_annotations += 1
            continue
        if end < begin:
            begin, end = end, begin
        margin = args.annotation_safety_margin_seconds
        annotation_intervals[source_id].append((begin - margin, end + margin))

    current_provider_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in train_rows:
        provider = clean(row.get("Provider")) or "unknown"
        kind = clean(row.get("clip_kind")).casefold()
        label = clean(row.get("model_source_label"))
        if kind == "annotated" and label in {"KW", "HW"}:
            current_provider_counts[provider]["whale"] += 1
        elif kind == "background":
            current_provider_counts[provider]["background"] += 1

    deficit_source = "recomputed_from_physical_v3_manifests"
    provider_deficits = {
        provider: max(0, counts["whale"] - counts["background"])
        for provider, counts in current_provider_counts.items()
    }
    if args.provider_deficits_csv is not None:
        deficit_rows = read_csv(args.provider_deficits_csv.expanduser().resolve())
        provider_deficits = {
            clean(row.get("Provider")): int_value(
                row.get("additional_background_clips_needed")
            )
            for row in deficit_rows
            if clean(row.get("Provider"))
        }
        deficit_source = str(args.provider_deficits_csv.expanduser().resolve())
    if not provider_deficits:
        raise RuntimeError("Provider deficit table contained no usable rows")

    missing_source_metadata: list[dict[str, str]] = []
    source_rows: list[dict[str, Any]] = []
    source_queues: dict[str, deque[dict[str, Any]]] = {}
    provider_domains: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    domain_unlimited_capacity = Counter()
    domain_capped_capacity = Counter()

    ordered_source_ids = sorted(
        actual_train_sources,
        key=lambda value: stable_hex(args.seed, value),
    )
    for source_id in ordered_source_ids:
        row = source_plan.get(source_id)
        if row is None:
            missing_source_metadata.append(
                {"source_recording_id": source_id, "reason": "missing_source_plan_row"}
            )
            continue
        duration = float_value(row.get("actual_duration_sec"))
        if duration is None or duration < args.clip_seconds:
            missing_source_metadata.append(
                {
                    "source_recording_id": source_id,
                    "reason": "missing_or_short_duration",
                }
            )
            continue
        provider = clean(row.get("Provider")) or "unknown"
        dataset = clean(row.get("Dataset")) or "unknown"
        blocked = merge_intervals(
            [
                *annotation_intervals.get(source_id, []),
                *existing_backgrounds.get(source_id, []),
            ],
            duration,
        )
        allowed = allowed_start_intervals(duration, args.clip_seconds, blocked)
        unlimited_capacity = interval_capacity(
            allowed, args.minimum_candidate_spacing_seconds
        )
        starts = source_candidate_starts(
            allowed,
            args.minimum_candidate_spacing_seconds,
            args.max_candidates_per_source,
            source_id,
        )
        domain_key = f"{provider}|{dataset}"
        domain_unlimited_capacity[domain_key] += unlimited_capacity
        domain_capped_capacity[domain_key] += len(starts)
        queue: deque[dict[str, Any]] = deque()
        for start in starts:
            queue.append(
                {
                    "source_recording_id": source_id,
                    "Provider": provider,
                    "Dataset": dataset,
                    "Soundfile": clean(row.get("Soundfile")),
                    "gcs_path": clean(row.get("gcs_path")),
                    "extraction_mode": clean(row.get("extraction_mode")),
                    "source_duration_sec": f"{duration:.6f}",
                    "candidate_start_sec": f"{start:.6f}",
                    "clip_duration_sec": f"{args.clip_seconds:.6f}",
                    "annotation_safety_margin_sec": (
                        f"{args.annotation_safety_margin_seconds:.6f}"
                    ),
                    "minimum_candidate_spacing_sec": (
                        f"{args.minimum_candidate_spacing_seconds:.6f}"
                    ),
                }
            )
        source_queues[source_id] = queue
        if starts:
            provider_domains[provider][dataset].append(source_id)
        source_rows.append(
            {
                "source_recording_id": source_id,
                "Provider": provider,
                "Dataset": dataset,
                "Soundfile": clean(row.get("Soundfile")),
                "actual_duration_sec": f"{duration:.6f}",
                "known_annotation_count": len(annotation_intervals.get(source_id, [])),
                "existing_background_count": len(existing_backgrounds.get(source_id, [])),
                "merged_blocked_interval_count": len(blocked),
                "allowed_interval_count": len(allowed),
                "unlimited_candidate_capacity": unlimited_capacity,
                "capped_candidate_capacity": len(starts),
                "gcs_path": clean(row.get("gcs_path")),
                "extraction_mode": clean(row.get("extraction_mode")),
            }
        )

    selected_candidates: list[dict[str, Any]] = []
    provider_summary: list[dict[str, Any]] = []
    domain_selected = Counter()

    # Each provider cycles through domains, and each domain cycles through its
    # recordings. This prevents large deployments from monopolizing the plan.
    for provider in sorted(provider_deficits):
        deficit = provider_deficits[provider]
        requested = int(math.ceil(deficit * args.candidate_reserve_multiplier))
        domains = provider_domains.get(provider, {})
        domain_names = sorted(
            domains,
            key=lambda value: stable_hex(args.seed, provider, value),
        )
        source_positions = {domain: 0 for domain in domain_names}
        selected_for_provider = 0
        exhausted = False
        while selected_for_provider < requested and domain_names and not exhausted:
            made_progress = False
            for domain in list(domain_names):
                source_ids = domains[domain]
                if not source_ids:
                    domain_names.remove(domain)
                    continue
                checked = 0
                candidate: dict[str, Any] | None = None
                while checked < len(source_ids):
                    index = source_positions[domain] % len(source_ids)
                    source_positions[domain] += 1
                    checked += 1
                    source_id = source_ids[index]
                    if source_queues[source_id]:
                        candidate = source_queues[source_id].popleft()
                        break
                if candidate is None:
                    domain_names.remove(domain)
                    continue
                rank = selected_for_provider + 1
                candidate_id = "bkgcand_" + stable_hex(
                    args.seed,
                    candidate["source_recording_id"],
                    candidate["candidate_start_sec"],
                )
                candidate.update(
                    {
                        "candidate_id": candidate_id,
                        "provider_candidate_rank": rank,
                        "provider_accepted_background_deficit": deficit,
                        "provider_screening_candidate_target": requested,
                        "relative_clip_path": f"staged_wavs/{candidate_id}.wav",
                        "screening_status": "pending_four_detector_ensemble",
                    }
                )
                selected_candidates.append(candidate)
                domain_selected[f"{provider}|{domain}"] += 1
                selected_for_provider += 1
                made_progress = True
                if selected_for_provider >= requested:
                    break
            if not made_progress:
                exhausted = True

        available = sum(
            int(row["capped_candidate_capacity"])
            for row in source_rows
            if row["Provider"] == provider
        )
        provider_summary.append(
            {
                "Provider": provider,
                "current_annotated_whale_clips": current_provider_counts[provider][
                    "whale"
                ],
                "current_true_background_clips": current_provider_counts[provider][
                    "background"
                ],
                "accepted_background_deficit": deficit,
                "candidate_reserve_multiplier": args.candidate_reserve_multiplier,
                "screening_candidate_target": requested,
                "capped_candidate_capacity": available,
                "selected_screening_candidates": selected_for_provider,
                "candidate_target_shortfall": max(0, requested - selected_for_provider),
                "minimum_acceptance_rate_needed": (
                    f"{deficit / selected_for_provider:.6f}"
                    if selected_for_provider
                    else ""
                ),
                "provider_can_reach_1_to_1_if_all_selected_are_clean": str(
                    selected_for_provider >= deficit
                ),
            }
        )

    domain_summary: list[dict[str, Any]] = []
    domain_source_counts = Counter(
        f"{row['Provider']}|{row['Dataset']}" for row in source_rows
    )
    for domain_key in sorted(domain_source_counts):
        provider, dataset = domain_key.split("|", 1)
        domain_summary.append(
            {
                "Provider": provider,
                "Dataset": dataset,
                "training_sources": domain_source_counts[domain_key],
                "unlimited_candidate_capacity": domain_unlimited_capacity[domain_key],
                "capped_candidate_capacity": domain_capped_capacity[domain_key],
                "selected_screening_candidates": domain_selected[domain_key],
            }
        )

    selected_candidates.sort(
        key=lambda row: (
            clean(row.get("Provider")),
            int_value(row.get("provider_candidate_rank")),
        )
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "v3_background_candidate_plan.csv", selected_candidates)
    write_csv(output_dir / "v3_background_candidate_sources.csv", source_rows)
    write_csv(output_dir / "v3_background_candidate_by_provider.csv", provider_summary)
    write_csv(output_dir / "v3_background_candidate_by_domain.csv", domain_summary)
    write_csv(output_dir / "v3_background_candidate_manifest_provenance.csv", provenance)
    write_csv(
        output_dir / "v3_background_candidate_missing_source_metadata.csv",
        missing_source_metadata,
        fields=("source_recording_id", "reason"),
    )

    total_deficit = sum(row["accepted_background_deficit"] for row in provider_summary)
    total_requested = sum(row["screening_candidate_target"] for row in provider_summary)
    total_shortfall = sum(row["candidate_target_shortfall"] for row in provider_summary)
    estimated_pcm_bytes = len(selected_candidates) * int(
        args.clip_seconds * 16000 * 2
    )
    summary = {
        "split": args.split,
        "exclude_remote_data": args.exclude_remote_data,
        "accepted_dataset_ids": sorted(dataset_ids),
        "accepted_dataset_count": len(dataset_ids),
        "selected_manifest_rows": len(train_rows),
        "actual_training_source_ids": len(actual_train_sources),
        "sources_with_candidate_metadata": len(source_rows),
        "missing_source_metadata_rows": len(missing_source_metadata),
        "invalid_annotation_rows_ignored": invalid_annotations,
        "remote_rows_excluded": remote_rows_excluded,
        "annotation_safety_margin_seconds": args.annotation_safety_margin_seconds,
        "minimum_candidate_spacing_seconds": args.minimum_candidate_spacing_seconds,
        "candidate_reserve_multiplier": args.candidate_reserve_multiplier,
        "max_candidates_per_source": args.max_candidates_per_source,
        "provider_deficit_source": deficit_source,
        "accepted_background_deficit": total_deficit,
        "screening_candidate_target": total_requested,
        "selected_screening_candidates": len(selected_candidates),
        "screening_candidate_shortfall": total_shortfall,
        "estimated_16khz_mono_pcm_gib": estimated_pcm_bytes / (1024**3),
        "skipped_manifest_counts": dict(sorted(skipped.items())),
    }
    (output_dir / "v3_background_candidate_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report = [
        "MCD V3 provider-balanced background candidate plan",
        "",
        "Metadata only: no audio was downloaded, decoded, or written.",
        f"Accepted physical V3 datasets: {len(dataset_ids):,}",
        f"Training manifest rows: {len(train_rows):,}",
        f"Actual training sources: {len(actual_train_sources):,}",
        f"Sources with usable duration/path metadata: {len(source_rows):,}",
        f"Remote rows excluded: {remote_rows_excluded:,}",
        f"Annotation safety collar: {args.annotation_safety_margin_seconds:g} seconds",
        f"Candidate start spacing: {args.minimum_candidate_spacing_seconds:g} seconds",
        f"Provider deficits: {deficit_source}",
        f"Accepted-background deficit: {total_deficit:,}",
        f"Requested detector-screening pool: {total_requested:,}",
        f"Planned detector-screening candidates: {len(selected_candidates):,}",
        f"Candidate-pool shortfall: {total_shortfall:,}",
        f"Estimated staged PCM audio if all are extracted: "
        f"{estimated_pcm_bytes / (1024**3):.3f} GiB",
        "",
        "Provider plan:",
    ]
    for row in sorted(
        provider_summary,
        key=lambda value: value["accepted_background_deficit"],
        reverse=True,
    ):
        report.append(
            f"  {row['Provider']}: deficit={row['accepted_background_deficit']:,}; "
            f"target={row['screening_candidate_target']:,}; "
            f"planned={row['selected_screening_candidates']:,}; "
            f"minimum_clean_rate={row['minimum_acceptance_rate_needed'] or 'n/a'}"
        )
    if missing_source_metadata:
        report.extend(
            [
                "",
                f"Warning: {len(missing_source_metadata):,} current training sources lack "
                "usable source-plan metadata and were not candidate sources.",
            ]
        )
    (output_dir / "v3_background_candidate_report.txt").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )
    print("\n".join(report))
    print(f"\nOutputs: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
