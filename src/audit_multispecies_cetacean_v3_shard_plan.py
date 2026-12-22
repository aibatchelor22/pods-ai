#!/usr/bin/env python3
"""Dry-run a leakage-safe Multispecies Cetacean V3 split and shard plan.

This script does not read, copy, decode, or upload audio.  It combines the
existing V2 planning tables with the audited Orcasound training corpus and
answers the questions that should be settled before a new dataset is built:

* Which source recordings belong to the same acoustic session?
* Does any session cross train, validation, and test?
* How well are providers, datasets, source labels, and KW ecotypes represented?
* How many Orcasound recordings and clips land in each split?
* What would fixed-count, workload-balanced Kaggle shards look like?
* How sensitive is the Orcasound training contribution to 10/30/60-minute
  held-out guards?

The preferred Orcasound-corpus input is
``podsai_multispecies_overlap_audit.csv`` from
``audit_podsai_multispecies_overlap.py``.  It contains all clips and permits
the guard margin to be recomputed.  A previously filtered
``podsai_training_candidates.csv`` can be supplied as a fallback, but then the
guard margin cannot be varied at clip/class/site level.

If every fatal acceptance check passes, the output directory also receives a
builder-compatible V3 plan bundle.  That bundle includes the leak-screened
Orcasound clips as a supplemental plan consumed by the updated dataset builder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence


SPLITS = ("train", "validation", "test")
SOURCE_LABELS = ("Abiotic", "KW", "HW", "UndBio")
ECOTYPES = ("NRKW", "OKW", "SAR", "SRKW", "TKW")
VALID_ORCASOUND_PROVENANCE = {"manifest_matched", "signals_humpback_matched"}


def clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.casefold() in {"nan", "none", "null", "na"} else text


def as_int(value: Any, default: int = 0) -> int:
    text = clean(value)
    if not text:
        return default
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float | None = None) -> float | None:
    text = clean(value)
    if not text:
        return default
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def is_true(value: Any) -> bool:
    return clean(value).casefold() in {"1", "true", "yes", "y"}


def stable_id(prefix: str, *parts: Any) -> str:
    payload = "|".join(clean(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}_{digest}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Sequence[str] | None = None) -> None:
    rows = [dict(row) for row in rows]
    if fields is None:
        fields = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_datetime(value: Any) -> datetime | None:
    text = clean(value)
    if not text:
        return None
    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
        return parsed.replace(tzinfo=parsed.tzinfo or timezone.utc).astimezone(timezone.utc)
    except ValueError:
        pass
    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def format_datetime(value: datetime | None) -> str:
    if value is None:
        return ""
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_filename_start(soundfile: str) -> datetime | None:
    """Parse timestamp families used by Orcasound and SIO source filenames."""
    name = Path(clean(soundfile)).name
    epoch_match = re.match(r"^(\d{10})_[^.]+", name)
    if epoch_match:
        return datetime.fromtimestamp(int(epoch_match.group(1)), tz=timezone.utc)
    rpi_match = re.search(
        r"_(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})(?:\D|$)", name
    )
    if rpi_match:
        return datetime(*(int(part) for part in rpi_match.groups()), tzinfo=timezone.utc)
    os_match = re.match(
        r"^OS_(\d{1,2})_(\d{1,2})_(\d{4})_(\d{1,2})_(\d{1,2})_(\d{1,2})_", name
    )
    if os_match:
        month, day, year, hour, minute, second = (int(part) for part in os_match.groups())
        return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    # SIO encounter WAVs use YYMMDD_HHMMSS.  The provider-specific Raven
    # tables confirm that this is the WAV start: filename time plus
    # Beg File Samp / 200 kHz equals Begin Date Time.  Raven's separate
    # "Begin Time (s)" is cumulative view time and must not be subtracted
    # from the combined CSV's UTC value.
    sio_match = re.search(r"_(\d{6})_(\d{6})(?:_|\.)", name)
    if sio_match:
        try:
            return datetime.strptime(
                "".join(sio_match.groups()), "%y%m%d%H%M%S"
            ).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return None


@dataclass
class SourceRecord:
    source_recording_id: str
    provider: str
    dataset: str
    soundfile: str
    old_split: str
    gcs_path: str
    source_size_bytes: int
    extraction_mode: str
    audio_match_status: str = ""
    annotation_count: int = 0
    background_count: int = 0
    label_counts: Counter[str] = field(default_factory=Counter)
    ecotype_counts: Counter[str] = field(default_factory=Counter)
    annotation_start_candidates: list[datetime] = field(default_factory=list)
    maximum_file_end_sec: float = 0.0
    filename_start: datetime | None = None
    annotation_start: datetime | None = None
    canonical_start: datetime | None = None
    canonical_end: datetime | None = None
    timestamp_source: str = "missing"
    annotation_start_spread_sec: float | None = None
    filename_annotation_delta_sec: float | None = None
    duration_basis: str = "unknown"
    actual_duration_sec: float | None = None
    leakage_group_id: str = ""
    proposed_split: str = ""
    planned_shard_id: str = ""

    @property
    def planned_clip_count(self) -> int:
        return self.annotation_count + self.background_count

    @property
    def estimated_output_bytes(self) -> int:
        return self.planned_clip_count * 100_000


@dataclass
class LeakageGroup:
    group_id: str
    provider: str
    dataset: str
    source_ids: list[str]
    start: datetime | None
    end: datetime | None
    annotation_count: int
    background_count: int
    label_counts: Counter[str]
    ecotype_counts: Counter[str]
    source_size_bytes: int
    remote_source_count: int
    old_splits: set[str]
    proposed_split: str = ""
    planned_shard_id: str = ""

    @property
    def planned_clip_count(self) -> int:
        return self.annotation_count + self.background_count

    @property
    def estimated_output_bytes(self) -> int:
        return self.planned_clip_count * 100_000


def load_base_plan(
    plan_dir: Path,
) -> tuple[
    dict[str, SourceRecord],
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    source_path = plan_dir / "multispecies_cetacean_source_recording_plan.csv"
    extraction_path = plan_dir / "multispecies_cetacean_extraction_plan.csv"
    background_path = plan_dir / "multispecies_cetacean_background_plan.csv"
    source_rows = read_csv(source_path)
    extraction_rows = read_csv(extraction_path)
    background_rows = read_csv(background_path)

    sources: dict[str, SourceRecord] = {}
    for row in source_rows:
        source_id = clean(row.get("source_recording_id"))
        if not source_id:
            continue
        if source_id in sources:
            raise ValueError(f"Duplicate source_recording_id in source plan: {source_id}")
        sources[source_id] = SourceRecord(
            source_recording_id=source_id,
            provider=clean(row.get("Provider")) or "UNKNOWN",
            dataset=clean(row.get("Dataset")) or "UNKNOWN",
            soundfile=clean(row.get("Soundfile")),
            old_split=clean(row.get("split")),
            gcs_path=clean(row.get("gcs_path")),
            source_size_bytes=as_int(row.get("source_size_bytes")),
            extraction_mode=clean(row.get("extraction_mode")) or "unknown",
            audio_match_status=clean(row.get("audio_match_status")),
        )

    missing_sources: Counter[str] = Counter()
    for row in extraction_rows:
        source_id = clean(row.get("source_recording_id"))
        source = sources.get(source_id)
        if source is None:
            missing_sources["extraction"] += 1
            continue
        source.annotation_count += 1
        label = clean(row.get("model_source_label"))
        if label:
            source.label_counts[label] += 1
        ecotype = clean(row.get("clean_ecotype"))
        if ecotype:
            source.ecotype_counts[ecotype] += 1
        utc = parse_datetime(row.get("UTC"))
        begin = as_float(row.get("FileBeginSec"))
        end = as_float(row.get("FileEndSec"))
        if utc is not None:
            if source.provider.casefold() == "sio":
                # In the delivered SIO rows UTC is the WAV start, despite the
                # general data-dictionary description of UTC as annotation
                # start.  FileBeginSec is already the correct per-file offset.
                source.annotation_start_candidates.append(utc)
            elif begin is not None:
                source.annotation_start_candidates.append(
                    utc - timedelta(seconds=begin)
                )
        if end is not None:
            source.maximum_file_end_sec = max(source.maximum_file_end_sec, end)

    for row in background_rows:
        source_id = clean(row.get("source_recording_id"))
        source = sources.get(source_id)
        if source is None:
            missing_sources["background"] += 1
            continue
        count = as_int(row.get("requested_window_count"))
        source.background_count += count
        source.label_counts["Abiotic"] += count

    if missing_sources:
        raise ValueError(f"Plan rows referenced unknown sources: {dict(missing_sources)}")

    for source in sources.values():
        source.filename_start = parse_filename_start(source.soundfile)
        if source.annotation_start_candidates:
            seconds = sorted(item.timestamp() for item in source.annotation_start_candidates)
            source.annotation_start = datetime.fromtimestamp(median(seconds), tz=timezone.utc)
            source.annotation_start_spread_sec = max(seconds) - min(seconds)
        if source.filename_start and source.annotation_start:
            source.filename_annotation_delta_sec = (
                source.annotation_start - source.filename_start
            ).total_seconds()

        if source.provider.casefold() == "sio" and source.filename_start:
            source.canonical_start = source.filename_start
            source.timestamp_source = (
                "sio_filename_and_utc"
                if source.annotation_start is not None
                and source.filename_annotation_delta_sec is not None
                and abs(source.filename_annotation_delta_sec) <= 1.0
                else "sio_filename"
            )
        elif source.provider.casefold() == "orcasound" and source.filename_start:
            source.canonical_start = source.filename_start
            source.timestamp_source = "orcasound_filename"
        elif source.annotation_start:
            source.canonical_start = source.annotation_start
            source.timestamp_source = "annotation_utc_minus_file_begin"
        elif source.filename_start:
            source.canonical_start = source.filename_start
            source.timestamp_source = "filename"

        if source.canonical_start is not None:
            if source.provider.casefold() == "orcasound":
                duration = max(source.maximum_file_end_sec, 60.0)
                source.duration_basis = "orcasound_60s_minimum_or_annotation_extent"
            else:
                duration = source.maximum_file_end_sec
                source.duration_basis = (
                    "annotation_max_file_end" if duration > 0 else "unknown"
                )
            source.canonical_end = source.canonical_start + timedelta(seconds=duration)

    return sources, source_rows, extraction_rows, background_rows


def apply_duration_inventory(
    sources: Mapping[str, SourceRecord],
    inventory_csv: Path | None,
    *,
    require_complete: bool,
) -> dict[str, int]:
    counts = {
        "source_count": len(sources),
        "inventory_rows": 0,
        "successful_durations": 0,
        "failed_or_missing_durations": 0,
    }
    if inventory_csv is None:
        counts["failed_or_missing_durations"] = len(sources)
        if require_complete:
            raise ValueError(
                "--require-duration-coverage requires --duration-inventory-csv"
            )
        return counts

    rows = read_csv(inventory_csv)
    counts["inventory_rows"] = len(rows)
    by_source = {
        clean(row.get("source_recording_id")): row
        for row in rows
        if clean(row.get("source_recording_id"))
    }
    failed: list[str] = []
    for source_id, source in sources.items():
        row = by_source.get(source_id)
        duration = as_float(row.get("duration_sec")) if row else None
        if (
            row is None
            or clean(row.get("status")) != "ok"
            or duration is None
            or duration <= 0
        ):
            failed.append(source_id)
            continue
        source.actual_duration_sec = duration
        source.duration_basis = "ffprobe_" + (
            clean(row.get("duration_method")) or "container_metadata"
        )
        if source.canonical_start is not None:
            source.canonical_end = source.canonical_start + timedelta(seconds=duration)
        counts["successful_durations"] += 1

    counts["failed_or_missing_durations"] = len(failed)
    if require_complete and failed:
        examples = ", ".join(failed[:5])
        raise RuntimeError(
            f"Duration inventory is incomplete: {len(failed):,}/{len(sources):,} "
            f"sources lack successful durations. Examples: {examples}"
        )
    return counts


def assign_leakage_groups(
    sources: dict[str, SourceRecord],
    session_gap_seconds: float,
    *,
    mutate_sources: bool = True,
    group_across_datasets: bool = True,
) -> list[LeakageGroup]:
    grouped_sources: dict[tuple[str, ...], list[SourceRecord]] = defaultdict(list)
    undated: list[SourceRecord] = []
    for source in sources.values():
        if source.canonical_start is None:
            undated.append(source)
        else:
            key = (
                (source.provider,)
                if group_across_datasets
                else (source.provider, source.dataset)
            )
            grouped_sources[key].append(source)

    groups: list[LeakageGroup] = []

    def append_group(records: list[SourceRecord]) -> None:
        first = records[0]
        datasets = sorted({row.dataset for row in records})
        dataset_label = "|".join(datasets)
        starts = [row.canonical_start for row in records if row.canonical_start]
        ends = [row.canonical_end for row in records if row.canonical_end]
        group_id = stable_id(
            "v3session",
            first.provider,
            dataset_label,
            format_datetime(min(starts) if starts else None),
            format_datetime(max(ends) if ends else None),
            *sorted(row.source_recording_id for row in records),
        )
        label_counts: Counter[str] = Counter()
        ecotype_counts: Counter[str] = Counter()
        for row in records:
            if mutate_sources:
                row.leakage_group_id = group_id
            label_counts.update(row.label_counts)
            ecotype_counts.update(row.ecotype_counts)
        groups.append(
            LeakageGroup(
                group_id=group_id,
                provider=first.provider,
                dataset=dataset_label,
                source_ids=[row.source_recording_id for row in records],
                start=min(starts) if starts else None,
                end=max(ends) if ends else None,
                annotation_count=sum(row.annotation_count for row in records),
                background_count=sum(row.background_count for row in records),
                label_counts=label_counts,
                ecotype_counts=ecotype_counts,
                source_size_bytes=sum(row.source_size_bytes for row in records),
                remote_source_count=sum(row.extraction_mode == "remote_seek" for row in records),
                old_splits={row.old_split for row in records if row.old_split},
            )
        )

    gap = timedelta(seconds=session_gap_seconds)
    for _, records in sorted(grouped_sources.items()):
        records.sort(key=lambda row: (row.canonical_start, row.source_recording_id))
        current: list[SourceRecord] = []
        current_end: datetime | None = None
        for source in records:
            if not current or (
                current_end is not None
                and source.canonical_start is not None
                and source.canonical_start <= current_end + gap
            ):
                current.append(source)
                if source.canonical_end is not None:
                    current_end = max(current_end or source.canonical_end, source.canonical_end)
            else:
                append_group(current)
                current = [source]
                current_end = source.canonical_end
        if current:
            append_group(current)

    for source in sorted(undated, key=lambda row: row.source_recording_id):
        append_group([source])

    return groups


def group_features(group: LeakageGroup) -> dict[str, float]:
    features: dict[str, float] = {
        "groups": 1.0,
        "sources": float(len(group.source_ids)),
        "annotations": float(group.annotation_count),
        "background": float(group.background_count),
        "planned_clips": float(group.planned_clip_count),
    }
    for label in SOURCE_LABELS:
        features[f"label:{label}"] = float(group.label_counts[label])
    for ecotype in ECOTYPES:
        features[f"ecotype:{ecotype}"] = float(group.ecotype_counts[ecotype])
    return features


def split_score(
    groups: Sequence[LeakageGroup], assignments: Mapping[str, str], fractions: Mapping[str, float]
) -> float:
    totals: Counter[str] = Counter()
    observed = {split: Counter() for split in SPLITS}
    for group in groups:
        features = group_features(group)
        totals.update(features)
        observed[assignments[group.group_id]].update(features)

    weights = {
        "groups": 0.05,
        "sources": 0.05,
        "annotations": 0.08,
        "background": 0.07,
        "planned_clips": 0.10,
        "label": 0.35,
        "ecotype": 0.30,
    }
    errors: dict[str, list[float]] = defaultdict(list)
    for feature, total in totals.items():
        if total <= 0:
            continue
        family = feature.split(":", 1)[0]
        for split, fraction in fractions.items():
            if fraction <= 0:
                continue
            expected = total * fraction
            error = (observed[split][feature] - expected) / max(1.0, expected)
            errors[family].append(error * error)

    score = sum(
        weights.get(family, 0.05) * sum(values) / len(values)
        for family, values in errors.items()
        if values
    )
    positive_splits = [split for split, fraction in fractions.items() if fraction > 0]
    if len(groups) >= len(positive_splits):
        for split in positive_splits:
            if not any(assignments[group.group_id] == split for group in groups):
                score += 1000.0
    return score


def assign_group_splits(
    groups: Sequence[LeakageGroup],
    *,
    seed: int,
    trials: int,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    orcasound_policy: str,
) -> dict[str, str]:
    by_provider: dict[str, list[LeakageGroup]] = defaultdict(list)
    for group in groups:
        by_provider[group.provider].append(group)
    assignments: dict[str, str] = {}

    for provider, provider_groups in sorted(by_provider.items()):
        provider_groups.sort(key=lambda item: item.group_id)
        if provider.casefold() == "orcasound" and orcasound_policy == "heldout":
            heldout_total = validation_fraction + test_fraction
            fractions = {
                "train": 0.0,
                "validation": validation_fraction / heldout_total,
                "test": test_fraction / heldout_total,
            }
        else:
            fractions = {
                "train": train_fraction,
                "validation": validation_fraction,
                "test": test_fraction,
            }

        choices = [split for split, fraction in fractions.items() if fraction > 0]
        cumulative: list[tuple[float, str]] = []
        running = 0.0
        for split in choices:
            running += fractions[split]
            cumulative.append((running, split))

        best_score = math.inf
        best: dict[str, str] | None = None
        for trial in range(trials):
            rng = random.Random(f"{seed}|v3-split|{orcasound_policy}|{provider}|{trial}")
            trial_assignments: dict[str, str] = {}
            for group in provider_groups:
                value = rng.random()
                split = cumulative[-1][1]
                for threshold, candidate in cumulative:
                    if value < threshold:
                        split = candidate
                        break
                trial_assignments[group.group_id] = split
            score = split_score(provider_groups, trial_assignments, fractions)
            if score < best_score:
                best_score = score
                best = trial_assignments
        if best is None:
            raise RuntimeError(f"Could not assign provider {provider}")
        assignments.update(best)

    return assignments


def ensure_remote_split_coverage(
    groups: Sequence[LeakageGroup],
    assignments: dict[str, str],
    *,
    minimum_validation_sources: int,
    minimum_test_sources: int,
) -> list[dict[str, Any]]:
    """Move whole leakage groups so remote audio is represented in held-out splits.

    The global split optimizer balances providers, labels, and ecotypes, but remote
    sources are sparse enough that they can still land entirely in train/validation.
    This deterministic repair swaps a remote-containing group with a non-remote
    group from the same provider whenever possible, preserving split size while
    keeping every acoustic session intact.
    """
    required = {
        "train": 1 if any(group.remote_source_count for group in groups) else 0,
        "validation": minimum_validation_sources,
        "test": minimum_test_sources,
    }
    by_id = {group.group_id: group for group in groups}
    repairs: list[dict[str, Any]] = []

    def counts() -> Counter[str]:
        result: Counter[str] = Counter()
        for group in groups:
            result[assignments[group.group_id]] += group.remote_source_count
        return result

    for target in ("validation", "test"):
        while counts()[target] < required[target]:
            remote_counts = counts()
            donors = [
                split
                for split in SPLITS
                if split != target and remote_counts[split] > required[split]
            ]
            candidates = [
                group
                for group in groups
                if group.remote_source_count > 0
                and assignments[group.group_id] in donors
                and remote_counts[assignments[group.group_id]]
                - group.remote_source_count
                >= required[assignments[group.group_id]]
            ]
            if not candidates:
                raise RuntimeError(
                    f"Cannot allocate {required[target]} remote sources to {target}; "
                    f"current counts are {dict(remote_counts)}"
                )

            swap_options: list[tuple[tuple[float, ...], LeakageGroup, LeakageGroup | None]] = []
            for remote_group in candidates:
                replacements = [
                    group
                    for group in groups
                    if assignments[group.group_id] == target
                    and group.remote_source_count == 0
                    and group.provider == remote_group.provider
                ]
                if not replacements:
                    replacements = [None]
                for replacement in replacements:
                    replacement_clips = replacement.planned_clip_count if replacement else 0
                    replacement_sources = len(replacement.source_ids) if replacement else 0
                    score = (
                        0.0 if replacement is not None else 1.0,
                        abs(remote_group.planned_clip_count - replacement_clips),
                        abs(len(remote_group.source_ids) - replacement_sources),
                        float(remote_group.source_size_bytes),
                    )
                    swap_options.append((score, remote_group, replacement))

            _, remote_group, replacement = min(
                swap_options,
                key=lambda item: (item[0], item[1].group_id, item[2].group_id if item[2] else ""),
            )
            donor = assignments[remote_group.group_id]
            assignments[remote_group.group_id] = target
            if replacement is not None:
                assignments[replacement.group_id] = donor
            repairs.append(
                {
                    "target_split": target,
                    "donor_split": donor,
                    "remote_group_id": remote_group.group_id,
                    "remote_provider": remote_group.provider,
                    "remote_dataset": remote_group.dataset,
                    "remote_source_count": remote_group.remote_source_count,
                    "remote_group_planned_clips": remote_group.planned_clip_count,
                    "swapped_group_id": replacement.group_id if replacement else "",
                    "swapped_group_planned_clips": (
                        replacement.planned_clip_count if replacement else 0
                    ),
                }
            )

    return repairs


def orcasound_quality_exclusion(row: Mapping[str, str]) -> bool:
    if clean(row.get("audio_status")) and clean(row.get("audio_status")) != "ok":
        return True
    if clean(row.get("provenance_status")) not in VALID_ORCASOUND_PROVENANCE:
        return True
    if not clean(row.get("canonical_pcm_sha256")):
        return True
    if as_int(row.get("existing_multispecies_match_count")) > 0:
        return True
    return False


def orcasound_rows_for_guard(
    audit_rows: Sequence[dict[str, str]], guard_seconds: float
) -> list[dict[str, str]]:
    affected_sessions = {
        clean(row.get("session_group_id"))
        for row in audit_rows
        if as_float(row.get("nearest_heldout_distance_sec")) is not None
        and float(clean(row.get("nearest_heldout_distance_sec"))) <= guard_seconds
    }
    return [
        row
        for row in audit_rows
        if not orcasound_quality_exclusion(row)
        and clean(row.get("session_group_id")) not in affected_sessions
    ]


def load_orcasound_training_corpus(
    *,
    overlap_audit_csv: Path | None,
    candidates_csv: Path | None,
    selected_guard_seconds: float,
    sensitivity_guards: Sequence[float],
) -> tuple[list[dict[str, str]], list[dict[str, Any]], str]:
    if overlap_audit_csv:
        audit_rows = read_csv(overlap_audit_csv)
        selected = orcasound_rows_for_guard(audit_rows, selected_guard_seconds)
        sensitivity: list[dict[str, Any]] = []
        for guard in sorted(set([selected_guard_seconds, *sensitivity_guards])):
            eligible = orcasound_rows_for_guard(audit_rows, guard)
            labels = Counter(clean(row.get("model_source_label")) for row in eligible)
            ecotypes = Counter(clean(row.get("clean_ecotype")) for row in eligible)
            sites = Counter(clean(row.get("Dataset")) for row in eligible)
            sensitivity.append(
                {
                    "guard_seconds": guard,
                    "eligible_clips": len(eligible),
                    "eligible_sessions": len({clean(row.get("session_group_id")) for row in eligible}),
                    **{f"count_{label}": labels[label] for label in SOURCE_LABELS},
                    **{f"count_ecotype_{ecotype}": ecotypes[ecotype] for ecotype in ECOTYPES},
                    "site_count": len([site for site in sites if site]),
                    "site_counts_json": json.dumps(dict(sorted(sites.items())), sort_keys=True),
                }
            )
        return selected, sensitivity, "full_overlap_audit"

    if candidates_csv:
        selected = read_csv(candidates_csv)
        labels = Counter(clean(row.get("model_source_label")) for row in selected)
        ecotypes = Counter(clean(row.get("clean_ecotype")) for row in selected)
        sensitivity = [
            {
                "guard_seconds": "already_filtered_unknown_or_external",
                "eligible_clips": len(selected),
                "eligible_sessions": len({clean(row.get("source_recording_id")) for row in selected}),
                **{f"count_{label}": labels[label] for label in SOURCE_LABELS},
                **{f"count_ecotype_{ecotype}": ecotypes[ecotype] for ecotype in ECOTYPES},
                "site_count": len({clean(row.get("Dataset")) for row in selected}),
                "site_counts_json": "",
            }
        ]
        return selected, sensitivity, "filtered_candidates"

    return [], [], "none"


def candidate_value(row: Mapping[str, str], audit_name: str, candidate_name: str) -> str:
    return clean(row.get(audit_name)) or clean(row.get(candidate_name))


def make_orcasound_training_groups(
    rows: Sequence[dict[str, str]],
) -> list[LeakageGroup]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        session_id = candidate_value(row, "session_group_id", "source_recording_id")
        if not session_id:
            session_id = stable_id("podsaisession", row.get("clip_id"))
        grouped[session_id].append(row)

    results: list[LeakageGroup] = []
    for session_id, values in sorted(grouped.items()):
        labels = Counter(clean(row.get("model_source_label")) for row in values)
        ecotypes = Counter(clean(row.get("clean_ecotype")) for row in values)
        starts = [parse_datetime(row.get("start_utc")) for row in values]
        ends = [parse_datetime(row.get("end_utc")) for row in values]
        starts = [item for item in starts if item]
        ends = [item for item in ends if item]
        dataset_counts = Counter(clean(row.get("Dataset")) for row in values)
        dataset = dataset_counts.most_common(1)[0][0] if dataset_counts else "unknown"
        results.append(
            LeakageGroup(
                group_id=session_id,
                provider="OrcaSound",
                dataset=dataset,
                source_ids=[clean(row.get("clip_id")) for row in values],
                start=min(starts) if starts else None,
                end=max(ends) if ends else None,
                annotation_count=len(values),
                background_count=0,
                label_counts=labels,
                ecotype_counts=ecotypes,
                source_size_bytes=0,
                remote_source_count=0,
                old_splits=set(),
                proposed_split="train",
            )
        )
    return results


def pack_fixed_shards(
    dclde_groups: Sequence[LeakageGroup],
    orcasound_training_groups: Sequence[LeakageGroup],
    shard_counts: Mapping[str, int],
    estimated_clip_bytes: int,
    dataset_prefix: str,
    kaggle_owner: str,
    remote_seek_penalty_bytes: int,
) -> list[dict[str, Any]]:
    all_groups = list(dclde_groups) + list(orcasound_training_groups)
    shard_rows: list[dict[str, Any]] = []
    for split in SPLITS:
        count = shard_counts[split]
        if count < 1:
            raise ValueError(f"Shard count for {split} must be positive")
        bins = [
            {
                "shard_id": f"{split}_{index:02d}",
                "split": split,
                "groups": [],
                "planned_clips": 0,
                "estimated_output_bytes": 0,
                "source_size_bytes": 0,
                "remote_source_count": 0,
                "estimated_input_workload_bytes": 0,
            }
            for index in range(count)
        ]
        candidates = [group for group in all_groups if group.proposed_split == split]
        total_clips = sum(group.planned_clip_count for group in candidates)
        total_workload = sum(
            group.source_size_bytes
            + group.remote_source_count * remote_seek_penalty_bytes
            for group in candidates
        )
        total_remote = sum(group.remote_source_count for group in candidates)
        target_clips = max(1.0, total_clips / count)
        target_workload = max(1.0, total_workload / count)
        target_remote = max(1.0, total_remote / count)
        candidates.sort(
            key=lambda group: (
                group.source_size_bytes
                + group.remote_source_count * remote_seek_penalty_bytes,
                group.planned_clip_count,
            ),
            reverse=True,
        )
        for group in candidates:
            group_workload = (
                group.source_size_bytes
                + group.remote_source_count * remote_seek_penalty_bytes
            )

            def projected_load(item: Mapping[str, Any]) -> tuple[float, ...]:
                clip_ratio = (item["planned_clips"] + group.planned_clip_count) / target_clips
                workload_ratio = (
                    item["estimated_input_workload_bytes"] + group_workload
                ) / target_workload
                remote_ratio = (
                    item["remote_source_count"] + group.remote_source_count
                ) / target_remote
                return (
                    max(clip_ratio, workload_ratio, remote_ratio),
                    clip_ratio + workload_ratio + remote_ratio,
                    workload_ratio,
                    clip_ratio,
                    item["shard_id"],
                )

            selected = min(
                bins,
                key=projected_load,
            )
            group.planned_shard_id = selected["shard_id"]
            selected["groups"].append(group)
            selected["planned_clips"] += group.planned_clip_count
            selected["estimated_output_bytes"] += group.planned_clip_count * estimated_clip_bytes
            selected["source_size_bytes"] += group.source_size_bytes
            selected["remote_source_count"] += group.remote_source_count
            selected["estimated_input_workload_bytes"] += group_workload

        for item in bins:
            slug = f"{dataset_prefix}-{item['shard_id'].replace('_', '-')}"
            dataset_id = f"{kaggle_owner}/{slug}" if kaggle_owner else slug
            groups_in_shard: list[LeakageGroup] = item.pop("groups")
            labels: Counter[str] = Counter()
            ecotypes: Counter[str] = Counter()
            providers: Counter[str] = Counter()
            datasets: Counter[str] = Counter()
            source_count = 0
            for group in groups_in_shard:
                labels.update(group.label_counts)
                ecotypes.update(group.ecotype_counts)
                providers[group.provider] += group.planned_clip_count
                datasets[f"{group.provider}/{group.dataset}"] += group.planned_clip_count
                source_count += len(group.source_ids)
            shard_rows.append(
                {
                    **item,
                    "storage_key": item["shard_id"],
                    "dataset_title": f"Multispecies Cetacean V3 {split.title()} {item['shard_id'][-2:]}",
                    "kaggle_dataset_id": dataset_id,
                    "group_count": len(groups_in_shard),
                    "source_or_clip_count": source_count,
                    "estimated_output_gb": round(item["estimated_output_bytes"] / 1024**3, 6),
                    "source_size_gib": round(item["source_size_bytes"] / 1024**3, 6),
                    "estimated_input_workload_gib": round(
                        item["estimated_input_workload_bytes"] / 1024**3, 6
                    ),
                    **{f"count_{label}": labels[label] for label in SOURCE_LABELS},
                    **{f"count_ecotype_{ecotype}": ecotypes[ecotype] for ecotype in ECOTYPES},
                    "provider_clip_counts_json": json.dumps(dict(sorted(providers.items())), sort_keys=True),
                    "domain_clip_counts_json": json.dumps(dict(sorted(datasets.items())), sort_keys=True),
                }
            )
    return shard_rows


def summarize_groups(
    groups: Sequence[LeakageGroup], dimensions: Sequence[str]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[LeakageGroup]] = defaultdict(list)
    for group in groups:
        values = {
            "split": group.proposed_split,
            "provider": group.provider,
            "dataset": group.dataset,
            "shard_id": group.planned_shard_id,
        }
        grouped[tuple(values[name] for name in dimensions)].append(group)
    output: list[dict[str, Any]] = []
    for key, values in sorted(grouped.items()):
        labels: Counter[str] = Counter()
        ecotypes: Counter[str] = Counter()
        starts = [group.start for group in values if group.start]
        ends = [group.end for group in values if group.end]
        for group in values:
            labels.update(group.label_counts)
            ecotypes.update(group.ecotype_counts)
        output.append(
            {
                **dict(zip(dimensions, key)),
                "leakage_groups": len(values),
                "sources_or_clips": sum(len(group.source_ids) for group in values),
                "annotations": sum(group.annotation_count for group in values),
                "ambient_background": sum(group.background_count for group in values),
                "planned_clips": sum(group.planned_clip_count for group in values),
                "source_size_bytes": sum(group.source_size_bytes for group in values),
                "remote_source_count": sum(group.remote_source_count for group in values),
                "start_utc": format_datetime(min(starts) if starts else None),
                "end_utc": format_datetime(max(ends) if ends else None),
                **{f"count_{label}": labels[label] for label in SOURCE_LABELS},
                **{f"count_ecotype_{ecotype}": ecotypes[ecotype] for ecotype in ECOTYPES},
            }
        )
    return output


def summarize_source_records(
    sources: Mapping[str, SourceRecord],
    orcasound_training_groups: Sequence[LeakageGroup],
    dimensions: Sequence[str],
) -> list[dict[str, Any]]:
    """Summarize original domains without inventing cross-dataset group labels."""
    records: list[dict[str, Any]] = []
    for source in sources.values():
        records.append(
            {
                "split": source.proposed_split,
                "provider": source.provider,
                "dataset": source.dataset,
                "shard_id": source.planned_shard_id,
                "group_id": source.leakage_group_id,
                "source_or_clip_count": 1,
                "annotation_count": source.annotation_count,
                "background_count": source.background_count,
                "planned_clip_count": source.planned_clip_count,
                "source_size_bytes": source.source_size_bytes,
                "remote_source_count": int(source.extraction_mode == "remote_seek"),
                "start": source.canonical_start,
                "end": source.canonical_end,
                "label_counts": source.label_counts,
                "ecotype_counts": source.ecotype_counts,
            }
        )
    for group in orcasound_training_groups:
        records.append(
            {
                "split": group.proposed_split,
                "provider": group.provider,
                "dataset": group.dataset,
                "shard_id": group.planned_shard_id,
                "group_id": group.group_id,
                "source_or_clip_count": len(group.source_ids),
                "annotation_count": group.annotation_count,
                "background_count": group.background_count,
                "planned_clip_count": group.planned_clip_count,
                "source_size_bytes": group.source_size_bytes,
                "remote_source_count": group.remote_source_count,
                "start": group.start,
                "end": group.end,
                "label_counts": group.label_counts,
                "ecotype_counts": group.ecotype_counts,
            }
        )

    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[tuple(clean(record[name]) for name in dimensions)].append(record)

    output: list[dict[str, Any]] = []
    for key, values in sorted(grouped.items()):
        labels: Counter[str] = Counter()
        ecotypes: Counter[str] = Counter()
        starts = [record["start"] for record in values if record["start"]]
        ends = [record["end"] for record in values if record["end"]]
        for record in values:
            labels.update(record["label_counts"])
            ecotypes.update(record["ecotype_counts"])
        output.append(
            {
                **dict(zip(dimensions, key)),
                "leakage_groups": len({record["group_id"] for record in values}),
                "sources_or_clips": sum(record["source_or_clip_count"] for record in values),
                "annotations": sum(record["annotation_count"] for record in values),
                "ambient_background": sum(record["background_count"] for record in values),
                "planned_clips": sum(record["planned_clip_count"] for record in values),
                "source_size_bytes": sum(record["source_size_bytes"] for record in values),
                "remote_source_count": sum(record["remote_source_count"] for record in values),
                "start_utc": format_datetime(min(starts) if starts else None),
                "end_utc": format_datetime(max(ends) if ends else None),
                **{f"count_{label}": labels[label] for label in SOURCE_LABELS},
                **{f"count_ecotype_{ecotype}": ecotypes[ecotype] for ecotype in ECOTYPES},
            }
        )
    return output


def policy_comparison_rows(
    groups: Sequence[LeakageGroup], assignments_by_policy: Mapping[str, Mapping[str, str]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for policy, assignments in assignments_by_policy.items():
        by_split: dict[str, list[LeakageGroup]] = defaultdict(list)
        for group in groups:
            by_split[assignments[group.group_id]].append(group)
        for split in SPLITS:
            values = by_split[split]
            orca = [group for group in values if group.provider.casefold() == "orcasound"]
            rows.append(
                {
                    "orcasound_policy": policy,
                    "split": split,
                    "dclde_groups": len(values),
                    "dclde_sources": sum(len(group.source_ids) for group in values),
                    "dclde_planned_clips": sum(group.planned_clip_count for group in values),
                    "orcasound_groups": len(orca),
                    "orcasound_sources": sum(len(group.source_ids) for group in orca),
                    "orcasound_planned_clips": sum(group.planned_clip_count for group in orca),
                    **{
                        f"orcasound_count_{label}": sum(group.label_counts[label] for group in orca)
                        for label in SOURCE_LABELS
                    },
                    **{
                        f"orcasound_count_ecotype_{ecotype}": sum(
                            group.ecotype_counts[ecotype] for group in orca
                        )
                        for ecotype in ECOTYPES
                    },
                }
            )
    return rows


def interval_distance(
    first_start: datetime,
    first_end: datetime,
    second_start: datetime,
    second_end: datetime,
) -> tuple[float, float, str]:
    overlap = (min(first_end, second_end) - max(first_start, second_start)).total_seconds()
    if overlap > 0:
        return 0.0, overlap, "overlap"
    if math.isclose(overlap, 0.0, abs_tol=1e-9):
        return 0.0, 0.0, "boundary_touch"
    distance = max(
        (second_start - first_end).total_seconds(),
        (first_start - second_end).total_seconds(),
        0.0,
    )
    return distance, 0.0, "nearby"


def audit_provider_time_proximity(
    sources: Mapping[str, SourceRecord], margin_seconds: float
) -> list[dict[str, Any]]:
    """Report overlapping/nearby recordings across every dataset of a provider.

    Split grouping is deliberately performed within provider/dataset because two
    sites can record simultaneously.  This provider-wide report makes those
    cross-dataset cases visible rather than silently treating them as duplicates.
    """
    by_provider: dict[str, list[SourceRecord]] = defaultdict(list)
    for source in sources.values():
        if source.canonical_start is not None and source.canonical_end is not None:
            by_provider[source.provider].append(source)

    output: list[dict[str, Any]] = []
    margin = timedelta(seconds=margin_seconds)
    for provider, values in sorted(by_provider.items()):
        values.sort(key=lambda row: (row.canonical_start, row.source_recording_id))
        active: list[SourceRecord] = []
        for current in values:
            assert current.canonical_start is not None
            assert current.canonical_end is not None
            active = [
                prior
                for prior in active
                if prior.canonical_end is not None
                and prior.canonical_end + margin >= current.canonical_start
            ]
            for prior in active:
                assert prior.canonical_start is not None
                assert prior.canonical_end is not None
                distance, overlap, relation = interval_distance(
                    prior.canonical_start,
                    prior.canonical_end,
                    current.canonical_start,
                    current.canonical_end,
                )
                if distance > margin_seconds:
                    continue
                output.append(
                    {
                        "Provider": provider,
                        "first_dataset": prior.dataset,
                        "second_dataset": current.dataset,
                        "same_dataset": prior.dataset == current.dataset,
                        "first_source_recording_id": prior.source_recording_id,
                        "second_source_recording_id": current.source_recording_id,
                        "first_soundfile": prior.soundfile,
                        "second_soundfile": current.soundfile,
                        "first_start_utc": format_datetime(prior.canonical_start),
                        "first_end_utc": format_datetime(prior.canonical_end),
                        "second_start_utc": format_datetime(current.canonical_start),
                        "second_end_utc": format_datetime(current.canonical_end),
                        "start_difference_sec": (
                            current.canonical_start - prior.canonical_start
                        ).total_seconds(),
                        "interval_distance_sec": distance,
                        "overlap_seconds": overlap,
                        "relation": relation,
                        "identical_start": math.isclose(
                            (
                                current.canonical_start - prior.canonical_start
                            ).total_seconds(),
                            0.0,
                            abs_tol=1.0,
                        ),
                        "same_gcs_path": bool(prior.gcs_path)
                        and prior.gcs_path == current.gcs_path,
                        "same_soundfile_name": bool(prior.soundfile)
                        and Path(prior.soundfile).name.casefold()
                        == Path(current.soundfile).name.casefold(),
                        "same_leakage_group": prior.leakage_group_id
                        == current.leakage_group_id,
                        "first_old_split": prior.old_split,
                        "second_old_split": current.old_split,
                        "old_split_conflict": bool(prior.old_split)
                        and bool(current.old_split)
                        and prior.old_split != current.old_split,
                        "first_proposed_split": prior.proposed_split,
                        "second_proposed_split": current.proposed_split,
                        "proposed_split_conflict": prior.proposed_split
                        != current.proposed_split,
                    }
                )
            active.append(current)
    return output


def write_builder_compatible_plan(
    output_dir: Path,
    original_source_rows: Sequence[dict[str, str]],
    extraction_rows: Sequence[dict[str, str]],
    background_rows: Sequence[dict[str, str]],
    sources: Mapping[str, SourceRecord],
    shard_rows: Sequence[dict[str, Any]],
    supplemental_rows: Sequence[dict[str, Any]],
) -> None:
    """Emit a self-consistent plan bundle consumed by the V3 dataset builder."""
    shard_lookup = {clean(row["shard_id"]): row for row in shard_rows}

    def decorate(row: Mapping[str, Any], source: SourceRecord) -> dict[str, Any]:
        shard = shard_lookup[source.planned_shard_id]
        result = dict(row)
        result.update(
            {
                "split": source.proposed_split,
                "shard_id": source.planned_shard_id,
                "storage_key": source.planned_shard_id,
                "kaggle_dataset_id": shard["kaggle_dataset_id"],
            }
        )
        return result

    source_plan = []
    for row in original_source_rows:
        source = sources.get(clean(row.get("source_recording_id")))
        if source is not None:
            source_plan.append(decorate(row, source))

    extraction_plan = []
    for row in extraction_rows:
        source = sources.get(clean(row.get("source_recording_id")))
        if source is not None:
            extraction_plan.append(decorate(row, source))

    background_plan = []
    for row in background_rows:
        source = sources.get(clean(row.get("source_recording_id")))
        if source is not None:
            background_plan.append(decorate(row, source))

    supplemental_counts = Counter(clean(row.get("shard_id")) for row in supplemental_rows)
    builder_shards = []
    for row in shard_rows:
        shard_id = clean(row["shard_id"])
        builder_shards.append(
            {
                **row,
                "clip_count": int(row["planned_clips"]),
                "dclde_clip_count": int(row["planned_clips"])
                - supplemental_counts[shard_id],
                "supplemental_clip_count": supplemental_counts[shard_id],
            }
        )

    write_csv(
        output_dir / "multispecies_cetacean_source_recording_plan.csv",
        source_plan,
    )
    write_csv(
        output_dir / "multispecies_cetacean_extraction_plan.csv",
        extraction_plan,
    )
    write_csv(
        output_dir / "multispecies_cetacean_background_plan.csv",
        background_plan,
    )
    write_csv(
        output_dir / "multispecies_cetacean_supplemental_clip_plan.csv",
        supplemental_rows,
    )
    write_csv(
        output_dir / "multispecies_cetacean_shard_summary.csv",
        builder_shards,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", type=Path, required=True)
    orcasound = parser.add_mutually_exclusive_group()
    orcasound.add_argument("--orcasound-overlap-audit-csv", type=Path)
    orcasound.add_argument("--orcasound-training-candidates-csv", type=Path)
    parser.add_argument("--duration-inventory-csv", type=Path)
    parser.add_argument(
        "--require-duration-coverage",
        action="store_true",
        help="Refuse to approve a plan unless every source has a successful duration probe.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--split-search-trials", type=int, default=2000)
    parser.add_argument("--train-fraction", type=float, default=0.80)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--session-gap-seconds", type=float, default=600.0)
    parser.add_argument(
        "--group-sessions-across-datasets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Group nearby recordings provider-wide even when Dataset differs. "
            "Enabled by default to prevent parallel/renamed deployments crossing splits."
        ),
    )
    parser.add_argument(
        "--session-gap-sensitivity-seconds",
        type=float,
        action="append",
        default=[],
        help="Repeat for alternate DCLDE acoustic-session gaps; defaults to 0, 60, 600, and 1800.",
    )
    parser.add_argument("--orcasound-guard-seconds", type=float, default=1800.0)
    parser.add_argument(
        "--guard-sensitivity-seconds",
        type=float,
        action="append",
        default=[],
        help="Repeat for each alternative; defaults to 600, 1800, and 3600.",
    )
    parser.add_argument(
        "--dclde-orcasound-policy",
        choices=("heldout", "balanced"),
        default="heldout",
        help=(
            "heldout keeps DCLDE Orcasound out of training and divides its sessions "
            "between validation/test; balanced applies the global fractions."
        ),
    )
    parser.add_argument("--train-shards", type=int, default=5)
    parser.add_argument("--validation-shards", type=int, default=1)
    parser.add_argument("--test-shards", type=int, default=1)
    parser.add_argument("--minimum-remote-validation-sources", type=int, default=2)
    parser.add_argument("--minimum-remote-test-sources", type=int, default=2)
    parser.add_argument(
        "--remote-seek-penalty-gib",
        type=float,
        default=50.0,
        help="Extra workload charged per remote-seek source during shard packing.",
    )
    parser.add_argument(
        "--maximum-train-shard-workload-ratio",
        type=float,
        default=1.50,
        help="Maximum allowed train-shard workload divided by mean workload.",
    )
    parser.add_argument("--estimated-clip-bytes", type=int, default=100_000)
    parser.add_argument("--dataset-prefix", default="multispecies-cetacean-v3")
    parser.add_argument("--kaggle-owner", default="leonisviridis")
    args = parser.parse_args()
    fractions = args.train_fraction + args.validation_fraction + args.test_fraction
    if not math.isclose(fractions, 1.0, abs_tol=1e-9):
        parser.error("train/validation/test fractions must sum to 1")
    if args.validation_fraction + args.test_fraction <= 0:
        parser.error("validation plus test fraction must be positive")
    if args.session_gap_seconds < 0 or args.orcasound_guard_seconds < 0:
        parser.error("session and guard margins cannot be negative")
    if args.split_search_trials < 1:
        parser.error("--split-search-trials must be positive")
    if min(args.minimum_remote_validation_sources, args.minimum_remote_test_sources) < 0:
        parser.error("minimum remote-source counts cannot be negative")
    if args.remote_seek_penalty_gib < 0:
        parser.error("--remote-seek-penalty-gib cannot be negative")
    if args.maximum_train_shard_workload_ratio < 1:
        parser.error("--maximum-train-shard-workload-ratio must be at least 1")
    if not args.guard_sensitivity_seconds:
        args.guard_sensitivity_seconds = [600.0, 1800.0, 3600.0]
    if not args.session_gap_sensitivity_seconds:
        args.session_gap_sensitivity_seconds = [0.0, 60.0, 600.0, 1800.0]
    return args


def main() -> int:
    args = parse_args()
    plan_dir = args.plan_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        all_sources,
        source_plan_rows,
        extraction_plan_rows,
        background_plan_rows,
    ) = load_base_plan(plan_dir)
    unbuildable_planned_sources = [
        source
        for source in all_sources.values()
        if source.planned_clip_count > 0 and not source.gcs_path
    ]
    if unbuildable_planned_sources:
        examples = ", ".join(
            source.source_recording_id for source in unbuildable_planned_sources[:5]
        )
        raise RuntimeError(
            f"{len(unbuildable_planned_sources):,} sources have planned clips but no "
            f"resolvable gcs_path. Examples: {examples}"
        )
    omitted_sources = [
        source
        for source in all_sources.values()
        if source.planned_clip_count <= 0 or not source.gcs_path
    ]
    sources = {
        source_id: source
        for source_id, source in all_sources.items()
        if source.planned_clip_count > 0 and source.gcs_path
    }
    duration_inventory_path = (
        args.duration_inventory_csv.expanduser().resolve()
        if args.duration_inventory_csv
        else None
    )
    duration_coverage = apply_duration_inventory(
        sources,
        duration_inventory_path,
        require_complete=args.require_duration_coverage,
    )
    dclde_groups = assign_leakage_groups(
        sources,
        args.session_gap_seconds,
        group_across_datasets=args.group_sessions_across_datasets,
    )
    session_gap_sensitivity: list[dict[str, Any]] = []
    for gap_seconds in sorted(
        set([args.session_gap_seconds, *args.session_gap_sensitivity_seconds])
    ):
        scenario_groups = assign_leakage_groups(
            sources,
            gap_seconds,
            mutate_sources=False,
            group_across_datasets=args.group_sessions_across_datasets,
        )
        for scope in ("all", "orcasound"):
            scoped = [
                group
                for group in scenario_groups
                if scope == "all" or group.provider.casefold() == "orcasound"
            ]
            session_gap_sensitivity.append(
                {
                    "session_gap_seconds": gap_seconds,
                    "scope": scope,
                    "leakage_groups": len(scoped),
                    "source_recordings": sum(len(group.source_ids) for group in scoped),
                    "old_cross_split_groups": sum(len(group.old_splits) > 1 for group in scoped),
                    "sources_in_old_cross_split_groups": sum(
                        len(group.source_ids) for group in scoped if len(group.old_splits) > 1
                    ),
                    "maximum_sources_per_group": max(
                        (len(group.source_ids) for group in scoped), default=0
                    ),
                    "maximum_planned_clips_per_group": max(
                        (group.planned_clip_count for group in scoped), default=0
                    ),
                }
            )

    assignments_by_policy = {
        policy: assign_group_splits(
            dclde_groups,
            seed=args.seed,
            trials=args.split_search_trials,
            train_fraction=args.train_fraction,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
            orcasound_policy=policy,
        )
        for policy in ("balanced", "heldout")
    }
    selected_assignments = assignments_by_policy[args.dclde_orcasound_policy]
    remote_split_repairs = ensure_remote_split_coverage(
        dclde_groups,
        selected_assignments,
        minimum_validation_sources=args.minimum_remote_validation_sources,
        minimum_test_sources=args.minimum_remote_test_sources,
    )
    for group in dclde_groups:
        group.proposed_split = selected_assignments[group.group_id]
        for source_id in group.source_ids:
            sources[source_id].proposed_split = group.proposed_split

    orcasound_training_rows, guard_sensitivity, orcasound_training_mode = (
        load_orcasound_training_corpus(
            overlap_audit_csv=(
                args.orcasound_overlap_audit_csv.expanduser().resolve()
                if args.orcasound_overlap_audit_csv
                else None
            ),
            candidates_csv=(
                args.orcasound_training_candidates_csv.expanduser().resolve()
                if args.orcasound_training_candidates_csv
                else None
            ),
            selected_guard_seconds=args.orcasound_guard_seconds,
            sensitivity_guards=args.guard_sensitivity_seconds,
        )
    )
    orcasound_training_groups = make_orcasound_training_groups(
        orcasound_training_rows
    )

    shard_counts = {
        "train": args.train_shards,
        "validation": args.validation_shards,
        "test": args.test_shards,
    }
    shard_rows = pack_fixed_shards(
        dclde_groups,
        orcasound_training_groups,
        shard_counts,
        args.estimated_clip_bytes,
        args.dataset_prefix,
        args.kaggle_owner,
        int(args.remote_seek_penalty_gib * 1024**3),
    )
    shard_by_leakage_group = {
        group.group_id: group.planned_shard_id for group in dclde_groups
    }
    for source in sources.values():
        source.planned_shard_id = shard_by_leakage_group[source.leakage_group_id]

    combined_groups = list(dclde_groups) + list(orcasound_training_groups)
    split_summary = summarize_source_records(sources, orcasound_training_groups, ["split"])
    provider_summary = summarize_source_records(
        sources, orcasound_training_groups, ["provider", "split"]
    )
    domain_summary = summarize_source_records(
        sources, orcasound_training_groups, ["provider", "dataset", "split"]
    )
    shard_provider_summary = summarize_source_records(
        sources, orcasound_training_groups, ["shard_id", "provider"]
    )
    orcasound_summary = [
        row for row in domain_summary if clean(row.get("provider")).casefold() == "orcasound"
    ]

    # Replace the packer's group-level provider/domain JSON with summaries of
    # the original source records.  This matters when a provider-wide leakage
    # group legitimately spans two Dataset names.
    provider_by_shard: dict[str, Counter[str]] = defaultdict(Counter)
    domain_by_shard: dict[str, Counter[str]] = defaultdict(Counter)
    for source in sources.values():
        provider_by_shard[source.planned_shard_id][source.provider] += source.planned_clip_count
        domain_by_shard[source.planned_shard_id][
            f"{source.provider}/{source.dataset}"
        ] += source.planned_clip_count
    for group in orcasound_training_groups:
        provider_by_shard[group.planned_shard_id][group.provider] += group.planned_clip_count
        domain_by_shard[group.planned_shard_id][
            f"{group.provider}/{group.dataset}"
        ] += group.planned_clip_count
    for row in shard_rows:
        shard_id = clean(row.get("shard_id"))
        row["provider_clip_counts_json"] = json.dumps(
            dict(sorted(provider_by_shard[shard_id].items())), sort_keys=True
        )
        row["domain_clip_counts_json"] = json.dumps(
            dict(sorted(domain_by_shard[shard_id].items())), sort_keys=True
        )

    remote_sources_by_split: Counter[str] = Counter()
    for source in sources.values():
        if source.extraction_mode == "remote_seek":
            remote_sources_by_split[source.proposed_split] += 1
    train_shards = [row for row in shard_rows if row["split"] == "train"]
    mean_train_workload = (
        sum(float(row["estimated_input_workload_gib"]) for row in train_shards)
        / len(train_shards)
        if train_shards
        else 0.0
    )
    maximum_train_workload_ratio = (
        max(float(row["estimated_input_workload_gib"]) for row in train_shards)
        / mean_train_workload
        if mean_train_workload > 0
        else 0.0
    )

    old_cross_split = [group for group in dclde_groups if len(group.old_splits) > 1]
    new_cross_split = [
        group
        for group in dclde_groups
        if len({sources[source_id].proposed_split for source_id in group.source_ids}) > 1
    ]
    provider_time_proximity = audit_provider_time_proximity(
        sources, args.session_gap_seconds
    )
    timestamp_issues: list[dict[str, Any]] = []
    for source in sources.values():
        delta = source.filename_annotation_delta_sec
        spread = source.annotation_start_spread_sec
        reasons: list[str] = []
        if source.canonical_start is None:
            reasons.append("missing_canonical_start")
        if spread is not None and spread > 1.0:
            reasons.append(
                "inconsistent_sio_source_utc"
                if source.provider.casefold() == "sio"
                else "inconsistent_utc_minus_file_begin"
            )
        if (
            source.provider.casefold() == "sio"
            and delta is not None
            and abs(delta) > 1.0
        ):
            reasons.append("sio_filename_utc_disagreement")
        if (
            source.provider.casefold() == "orcasound"
            and delta is not None
            and abs(delta) > 1.0
        ):
            reasons.append("orcasound_filename_annotation_disagreement")
        if reasons:
            timestamp_issues.append(
                {
                    "source_recording_id": source.source_recording_id,
                    "Provider": source.provider,
                    "Dataset": source.dataset,
                    "Soundfile": source.soundfile,
                    "timestamp_source": source.timestamp_source,
                    "filename_start_utc": format_datetime(source.filename_start),
                    "annotation_start_utc": format_datetime(source.annotation_start),
                    "canonical_start_utc": format_datetime(source.canonical_start),
                    "annotation_start_spread_sec": source.annotation_start_spread_sec,
                    "filename_annotation_delta_sec": source.filename_annotation_delta_sec,
                    "issues": "|".join(reasons),
                }
            )

    source_assignments = []
    for source in sorted(sources.values(), key=lambda row: row.source_recording_id):
        source_assignments.append(
            {
                "source_recording_id": source.source_recording_id,
                "Provider": source.provider,
                "Dataset": source.dataset,
                "Soundfile": source.soundfile,
                "old_split": source.old_split,
                "proposed_split": source.proposed_split,
                "leakage_group_id": source.leakage_group_id,
                "planned_shard_id": source.planned_shard_id,
                "annotation_count": source.annotation_count,
                "background_count": source.background_count,
                "planned_clip_count": source.planned_clip_count,
                **{f"count_{label}": source.label_counts[label] for label in SOURCE_LABELS},
                **{f"count_ecotype_{ecotype}": source.ecotype_counts[ecotype] for ecotype in ECOTYPES},
                "canonical_start_utc": format_datetime(source.canonical_start),
                "canonical_end_utc": format_datetime(source.canonical_end),
                "timestamp_source": source.timestamp_source,
                "duration_basis": source.duration_basis,
                "actual_duration_sec": source.actual_duration_sec,
                "source_size_bytes": source.source_size_bytes,
                "extraction_mode": source.extraction_mode,
                "audio_match_status": source.audio_match_status,
                "gcs_path": source.gcs_path,
            }
        )

    omitted_source_rows = [
        {
            "source_recording_id": source.source_recording_id,
            "Provider": source.provider,
            "Dataset": source.dataset,
            "Soundfile": source.soundfile,
            "audio_match_status": source.audio_match_status,
            "gcs_path": source.gcs_path,
            "source_size_bytes": source.source_size_bytes,
            "annotation_count_in_buildable_extraction_plan": source.annotation_count,
            "background_count_in_buildable_background_plan": source.background_count,
            "planned_clip_count": source.planned_clip_count,
            "omission_reason": (
                "missing_gcs_path"
                if not source.gcs_path
                else "no_planned_extractable_clips"
            ),
        }
        for source in sorted(
            omitted_sources, key=lambda item: item.source_recording_id
        )
    ]

    group_rows = []
    for group in dclde_groups:
        group_rows.append(
            {
                "leakage_group_id": group.group_id,
                "Provider": group.provider,
                "Dataset": group.dataset,
                "start_utc": format_datetime(group.start),
                "end_utc": format_datetime(group.end),
                "source_count": len(group.source_ids),
                "annotation_count": group.annotation_count,
                "background_count": group.background_count,
                "planned_clip_count": group.planned_clip_count,
                "old_splits": "|".join(sorted(group.old_splits)),
                "old_split_count": len(group.old_splits),
                "proposed_split": group.proposed_split,
                "planned_shard_id": group.planned_shard_id,
                "remote_source_count": group.remote_source_count,
                **{f"count_{label}": group.label_counts[label] for label in SOURCE_LABELS},
                **{f"count_ecotype_{ecotype}": group.ecotype_counts[ecotype] for ecotype in ECOTYPES},
                "source_recording_ids": "|".join(sorted(group.source_ids)),
            }
        )

    orcasound_training_assignments = []
    shard_by_session = {
        group.group_id: group.planned_shard_id
        for group in orcasound_training_groups
    }
    for row in orcasound_training_rows:
        session_id = candidate_value(row, "session_group_id", "source_recording_id")
        clip_id = clean(row.get("clip_id"))
        shard_id = shard_by_session.get(session_id, "")
        shard = next(
            (item for item in shard_rows if item["shard_id"] == shard_id), None
        )
        model_label = clean(row.get("model_source_label"))
        orcasound_training_assignments.append(
            {
                **row,
                "clip_id": clip_id,
                "clip_kind": "annotated",
                "negative_subtype": "",
                "Provider": "OrcaSound",
                "Dataset": clean(row.get("Dataset")),
                "Soundfile": Path(
                    candidate_value(row, "resolved_audio_path", "source_audio_path")
                ).name,
                "model_source_label": model_label,
                "clean_class_species": clean(row.get("clean_class_species")) or model_label,
                "clean_ecotype": clean(row.get("clean_ecotype")),
                "source_head_eligible": "True",
                "ecotype_head_eligible": str(bool(clean(row.get("clean_ecotype")))),
                "source_recording_id": session_id,
                "session_group_id": session_id,
                "proposed_split": "train",
                "split": "train",
                "planned_shard_id": shard_id,
                "shard_id": shard_id,
                "storage_key": shard_id,
                "kaggle_dataset_id": shard["kaggle_dataset_id"] if shard else "",
                "start_utc": clean(row.get("start_utc")),
                "end_utc": clean(row.get("end_utc")),
                "source_audio_path": candidate_value(row, "resolved_audio_path", "source_audio_path"),
                "canonical_pcm_sha256": clean(row.get("canonical_pcm_sha256")),
                "relative_clip_path": f"clips/{model_label}/{clip_id}.flac",
            }
        )

    heldout_orcasound_sources = [
        row
        for row in source_assignments
        if clean(row["Provider"]).casefold() == "orcasound"
        and row["proposed_split"] in {"validation", "test"}
    ]

    warnings: list[dict[str, str]] = []
    if omitted_sources:
        warnings.append(
            {
                "severity": "info",
                "check": "omitted_unbuildable_or_inactive_sources",
                "message": f"{len(omitted_sources):,} source-plan rows have no buildable planned clips and are omitted; see v3_omitted_source_audit.csv.",
            }
        )
    if old_cross_split:
        warnings.append(
            {
                "severity": "high",
                "check": "old_split_session_leakage",
                "message": f"{len(old_cross_split)} reconstructed acoustic sessions span old splits; the proposed split repairs them.",
            }
        )
    if new_cross_split:
        warnings.append(
            {
                "severity": "fatal",
                "check": "proposed_split_session_leakage",
                "message": f"{len(new_cross_split)} proposed acoustic sessions cross splits.",
            }
        )
    if timestamp_issues:
        warnings.append(
            {
                "severity": "review",
                "check": "timestamp_disagreements",
                "message": f"{len(timestamp_issues)} source recordings have timestamp issues; Orcasound filename time is preferred where available.",
            }
        )
    if duration_coverage["failed_or_missing_durations"]:
        warnings.append(
            {
                "severity": "high" if args.require_duration_coverage else "review",
                "check": "incomplete_duration_inventory",
                "message": f"{duration_coverage['failed_or_missing_durations']:,} source recordings lack successful metadata duration probes.",
            }
        )
    same_dataset_time_conflicts = [
        row
        for row in provider_time_proximity
        if row["same_dataset"] and row["proposed_split_conflict"]
    ]
    cross_dataset_time_conflicts = [
        row
        for row in provider_time_proximity
        if not row["same_dataset"] and row["proposed_split_conflict"]
    ]
    identical_start_pairs = [
        row for row in provider_time_proximity if row["identical_start"]
    ]
    if same_dataset_time_conflicts:
        warnings.append(
            {
                "severity": "fatal",
                "check": "same_deployment_time_overlap_crosses_split",
                "message": f"{len(same_dataset_time_conflicts)} same-provider/same-dataset nearby or overlapping recording pairs cross proposed splits.",
            }
        )
    if cross_dataset_time_conflicts:
        warnings.append(
            {
                "severity": "fatal" if args.group_sessions_across_datasets else "review",
                "check": "cross_dataset_time_overlap_crosses_split",
                "message": f"{len(cross_dataset_time_conflicts)} same-provider but cross-dataset simultaneous/nearby pairs cross proposed splits.",
            }
        )
    if identical_start_pairs:
        warnings.append(
            {
                "severity": "review",
                "check": "identical_recording_start_times",
                "message": f"{len(identical_start_pairs)} within-provider recording pairs have starts equal within one second; inspect the provider-wide proximity audit for duplicate objects or parallel sites.",
            }
        )
    if orcasound_training_mode == "filtered_candidates":
        warnings.append(
            {
                "severity": "review",
                "check": "guard_sensitivity_unavailable",
                "message": "Only a filtered Orcasound training candidate table was supplied; rerun with the full overlap audit for 10/30/60-minute class/site sensitivity.",
            }
        )
    if not orcasound_training_rows:
        warnings.append(
            {
                "severity": "review",
                "check": "orcasound_training_not_included",
                "message": "No Orcasound training clips were supplied; train counts do not include the new Orcasound corpus.",
            }
        )
    remote_requirements = {
        "validation": args.minimum_remote_validation_sources,
        "test": args.minimum_remote_test_sources,
    }
    for split, minimum in remote_requirements.items():
        if remote_sources_by_split[split] < minimum:
            warnings.append(
                {
                    "severity": "fatal",
                    "check": "remote_split_coverage",
                    "message": (
                        f"{split} has {remote_sources_by_split[split]} remote sources; "
                        f"at least {minimum} are required."
                    ),
                }
            )
    if maximum_train_workload_ratio > args.maximum_train_shard_workload_ratio:
        warnings.append(
            {
                "severity": "fatal",
                "check": "train_shard_workload_imbalance",
                "message": (
                    "Maximum train-shard input workload is "
                    f"{maximum_train_workload_ratio:.3f}x the mean; limit is "
                    f"{args.maximum_train_shard_workload_ratio:.3f}x."
                ),
            }
        )

    coverage_checks: list[dict[str, Any]] = []
    for split in SPLITS:
        minimum = remote_requirements.get(split, 1)
        count = remote_sources_by_split[split]
        coverage_checks.append(
            {
                "check_type": "remote_source_split_presence",
                "name": "remote_seek",
                "split": split,
                "status": "ok" if count >= minimum else "missing",
                "count": count,
                "minimum_required": minimum,
            }
        )
    groups_by_provider: dict[str, list[LeakageGroup]] = defaultdict(list)
    for group in combined_groups:
        groups_by_provider[group.provider].append(group)
    for provider, values in sorted(groups_by_provider.items()):
        present = {group.proposed_split for group in values}
        for split in SPLITS:
            expected = not (
                provider.casefold() == "orcasound"
                and args.dclde_orcasound_policy == "heldout"
                and split == "train"
                and not any(group.proposed_split == "train" for group in values)
            )
            status = "ok" if split in present else ("not_required" if not expected else "missing")
            coverage_checks.append(
                {
                    "check_type": "provider_split_presence",
                    "name": provider,
                    "split": split,
                    "status": status,
                    "count": sum(group.planned_clip_count for group in values if group.proposed_split == split),
                }
            )
            if status == "missing" and len(values) >= 3:
                warnings.append(
                    {
                        "severity": "review",
                        "check": "provider_missing_from_split",
                        "message": f"Provider {provider} has {len(values)} groups but no {split} representation.",
                    }
                )

    for family, labels in (("source_label", SOURCE_LABELS), ("ecotype", ECOTYPES)):
        for label in labels:
            total = sum(
                (group.label_counts[label] if family == "source_label" else group.ecotype_counts[label])
                for group in combined_groups
            )
            for split in ("validation", "test"):
                count = sum(
                    (group.label_counts[label] if family == "source_label" else group.ecotype_counts[label])
                    for group in combined_groups
                    if group.proposed_split == split
                )
                status = "ok" if count > 0 else ("not_applicable" if total == 0 else "missing")
                coverage_checks.append(
                    {
                        "check_type": f"{family}_split_presence",
                        "name": label,
                        "split": split,
                        "status": status,
                        "count": count,
                        "total": total,
                    }
                )
                if status == "missing" and total >= 20:
                    warnings.append(
                        {
                            "severity": "high",
                            "check": f"{family}_missing_from_split",
                            "message": f"{family.replace('_', ' ').title()} {label} has {total} examples overall but none in {split}.",
                        }
                    )

    fatal_findings = [row for row in warnings if row["severity"] == "fatal"]
    if not fatal_findings:
        write_builder_compatible_plan(
            output_dir,
            source_plan_rows,
            extraction_plan_rows,
            background_plan_rows,
            sources,
            shard_rows,
            orcasound_training_assignments,
        )
    write_csv(output_dir / "v3_source_split_assignments.csv", source_assignments)
    write_csv(
        output_dir / "v3_omitted_source_audit.csv",
        omitted_source_rows,
    )
    write_csv(output_dir / "v3_leakage_groups.csv", group_rows)
    write_csv(
        output_dir / "v3_orcasound_training_clip_assignments.csv",
        orcasound_training_assignments,
    )
    write_csv(output_dir / "v3_split_summary.csv", split_summary)
    write_csv(output_dir / "v3_provider_split_summary.csv", provider_summary)
    write_csv(output_dir / "v3_domain_split_summary.csv", domain_summary)
    write_csv(output_dir / "v3_orcasound_split_summary.csv", orcasound_summary)
    write_csv(output_dir / "v3_shard_summary.csv", shard_rows)
    write_csv(output_dir / "v3_shard_provider_summary.csv", shard_provider_summary)
    write_csv(output_dir / "v3_orcasound_guard_sensitivity.csv", guard_sensitivity)
    write_csv(output_dir / "v3_session_gap_sensitivity.csv", session_gap_sensitivity)
    write_csv(output_dir / "v3_remote_split_repairs.csv", remote_split_repairs)
    write_csv(output_dir / "v3_coverage_checks.csv", coverage_checks)
    write_csv(output_dir / "v3_orcasound_heldout_sources.csv", heldout_orcasound_sources)
    write_csv(output_dir / "v3_timestamp_audit.csv", timestamp_issues)
    write_csv(
        output_dir / "v3_provider_time_proximity_audit.csv",
        provider_time_proximity,
    )
    write_csv(output_dir / "v3_orcasound_policy_sensitivity.csv", policy_comparison_rows(dclde_groups, assignments_by_policy))
    write_csv(output_dir / "v3_warnings.csv", warnings, ["severity", "check", "message"])

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "inputs": {
            "plan_dir": str(plan_dir),
            "source_plan_sha256": file_sha256(plan_dir / "multispecies_cetacean_source_recording_plan.csv"),
            "extraction_plan_sha256": file_sha256(plan_dir / "multispecies_cetacean_extraction_plan.csv"),
            "background_plan_sha256": file_sha256(plan_dir / "multispecies_cetacean_background_plan.csv"),
            "duration_inventory_csv": str(duration_inventory_path or ""),
            "duration_inventory_sha256": (
                file_sha256(duration_inventory_path) if duration_inventory_path else ""
            ),
            "orcasound_training_mode": orcasound_training_mode,
            "orcasound_training_input": str(
                args.orcasound_overlap_audit_csv
                or args.orcasound_training_candidates_csv
                or ""
            ),
        },
        "settings": {
            "seed": args.seed,
            "split_search_trials": args.split_search_trials,
            "fractions": {
                "train": args.train_fraction,
                "validation": args.validation_fraction,
                "test": args.test_fraction,
            },
            "session_gap_seconds": args.session_gap_seconds,
            "group_sessions_across_datasets": args.group_sessions_across_datasets,
            "session_gap_sensitivity_seconds": args.session_gap_sensitivity_seconds,
            "orcasound_guard_seconds": args.orcasound_guard_seconds,
            "guard_sensitivity_seconds": args.guard_sensitivity_seconds,
            "dclde_orcasound_policy": args.dclde_orcasound_policy,
            "shard_counts": shard_counts,
            "estimated_clip_bytes": args.estimated_clip_bytes,
            "minimum_remote_validation_sources": args.minimum_remote_validation_sources,
            "minimum_remote_test_sources": args.minimum_remote_test_sources,
            "remote_seek_penalty_gib": args.remote_seek_penalty_gib,
            "maximum_train_shard_workload_ratio_limit": args.maximum_train_shard_workload_ratio,
            "require_duration_coverage": args.require_duration_coverage,
        },
        "duration_coverage": duration_coverage,
        "counts": {
            "source_plan_rows": len(all_sources),
            "buildable_dclde_sources": len(sources),
            "omitted_unbuildable_or_inactive_sources": len(omitted_sources),
            "dclde_leakage_groups": len(dclde_groups),
            "old_cross_split_groups": len(old_cross_split),
            "proposed_cross_split_groups": len(new_cross_split),
            "orcasound_training_clips": len(orcasound_training_rows),
            "orcasound_training_sessions": len(orcasound_training_groups),
            "planned_shards": len(shard_rows),
            "orcasound_heldout_sources": len(heldout_orcasound_sources),
            "timestamp_issue_sources": len(timestamp_issues),
            "provider_time_proximity_pairs": len(provider_time_proximity),
            "identical_start_pairs": len(identical_start_pairs),
            "same_dataset_time_pairs_crossing_proposed_splits": len(
                same_dataset_time_conflicts
            ),
            "cross_dataset_time_pairs_crossing_proposed_splits": len(
                cross_dataset_time_conflicts
            ),
            "remote_sources_by_split": dict(remote_sources_by_split),
            "remote_split_repairs": len(remote_split_repairs),
            "maximum_train_shard_workload_ratio": maximum_train_workload_ratio,
        },
    }
    (output_dir / "v3_shard_audit_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "Multispecies Cetacean V3 dry-run shard audit",
        "",
        f"Source-plan rows: {len(all_sources):,}",
        f"Buildable DCLDE source recordings: {len(sources):,}",
        f"Omitted unresolved/inactive source rows: {len(omitted_sources):,}",
        f"Successful source-duration probes: {duration_coverage['successful_durations']:,}/{len(sources):,}",
        f"Reconstructed leakage groups: {len(dclde_groups):,}",
        f"Old leakage groups spanning splits: {len(old_cross_split):,}",
        f"Proposed leakage groups spanning splits: {len(new_cross_split):,}",
        f"Orcasound training clips included: {len(orcasound_training_rows):,} "
        f"({len(orcasound_training_groups):,} sessions)",
        f"Orcasound selected guard: {args.orcasound_guard_seconds / 60:g} minutes",
        f"DCLDE Orcasound policy: {args.dclde_orcasound_policy}",
        "Remote sources by split: "
        + ", ".join(f"{split}={remote_sources_by_split[split]}" for split in SPLITS),
        f"Remote split repairs: {len(remote_split_repairs):,}",
        f"Maximum/mean train-shard workload: {maximum_train_workload_ratio:.3f}x",
        f"Planned Kaggle shards: {len(shard_rows):,}",
        f"Builder-compatible plan emitted: {'no' if fatal_findings else 'yes'}",
        "",
        "Split summary:",
    ]
    for row in split_summary:
        lines.append(
            f"  {row['split']:<10} clips={int(row['planned_clips']):,} "
            f"groups={int(row['leakage_groups']):,} "
            f"sources/clips={int(row['sources_or_clips']):,} "
            + " ".join(f"{label}={int(row[f'count_{label}']):,}" for label in SOURCE_LABELS)
        )
    lines.extend(["", "Orcasound by split:"])
    for row in summarize_groups(
        [group for group in combined_groups if group.provider.casefold() == "orcasound"],
        ["split"],
    ):
        lines.append(
            f"  {row['split']:<10} clips={int(row['planned_clips']):,} "
            f"groups={int(row['leakage_groups']):,} "
            f"sources/clips={int(row['sources_or_clips']):,}"
        )
    lines.extend(["", "Shard estimates:"])
    for row in shard_rows:
        lines.append(
            f"  {row['shard_id']:<14} clips={int(row['planned_clips']):,} "
            f"estimated={float(row['estimated_output_gb']):.3f} GiB "
            f"input_workload={float(row['estimated_input_workload_gib']):.3f} GiB "
            f"remote_sources={int(row['remote_source_count']):,}"
        )
    if warnings:
        lines.extend(["", "Warnings:"])
        lines.extend(f"  [{row['severity']}] {row['message']}" for row in warnings)
    (output_dir / "v3_shard_audit_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nAudit written to: {output_dir}")
    return 2 if fatal_findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
