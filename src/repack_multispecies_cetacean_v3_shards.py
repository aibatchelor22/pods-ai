#!/usr/bin/env python3
"""Repack existing Multispecies Cetacean V2 clips into physical V3 shards.

The script never decodes or transforms audio.  It streams the existing WAV or
FLAC bytes from original V2 ``clips.zip`` archives (or Kaggle-expanded clips
directories) into new shard archives according to the approved V3 source split
plan.  New supplemental files may also be copied byte-for-byte.

Required plan files, all discovered automatically below ``--plan-dir``:

* ``v3_source_split_assignments.csv``
* ``v3_shard_summary.csv``
* optional ``v3_orcasound_training_clip_assignments.csv``

The default source-dataset filter accepts only the original physical V2 shards
named ``multispecies-cetacean-v2-{split}-{local|remote|original}-NN``.  PCA,
controlled-background, synthetic, and V3 datasets are therefore excluded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterable, Mapping, Sequence


MANIFEST_NAME = "multispecies_cetacean_manifest.csv"
REMOTE_INVENTORY_NAME = "multispecies_cetacean_v3_remote_inventory.csv"
QC_SUMMARY_NAME = "multispecies_cetacean_qc_summary.json"
PROVENANCE_NAME = "repacking_provenance.json"
DEFAULT_SOURCE_DATASET_REGEX = (
    r"^[^/]+/multispecies-cetacean-v2-"
    r"(?:train|validation|test)-(?:local|remote|original)-\d+$"
)


def clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.casefold() in {"", "nan", "none", "null", "na", "n/a"} else text


def bool_value(value: Any) -> bool:
    return clean(value).casefold() in {"1", "true", "yes", "y", "on"}


def as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(clean(value)))
    except (TypeError, ValueError):
        return default


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    materialized = [dict(row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    preferred = [
        "clip_id",
        "clip_kind",
        "model_source_label",
        "clean_class_species",
        "clean_ecotype",
        "source_head_eligible",
        "ecotype_head_eligible",
        "split",
        "shard_id",
        "storage_key",
        "kaggle_dataset_id",
        "archive_path",
        "archive_member_path",
        "relative_clip_path",
        "clip_path",
        "Provider",
        "Dataset",
        "Soundfile",
        "source_recording_id",
        "is_remote",
        "extraction_mode",
        "original_extraction_mode",
        "original_kaggle_dataset_id",
        "original_shard_id",
        "audio_sha256",
        "audio_bytes",
    ]
    for field in preferred:
        if any(field in row for row in materialized):
            fields.append(field)
            seen.add(field)
    for row in materialized:
        for field in row:
            if field not in seen:
                seen.add(field)
                fields.append(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)


def require_columns(rows: Sequence[Mapping[str, Any]], columns: set[str], name: str) -> None:
    if not rows:
        raise ValueError(f"{name} is empty")
    missing = columns.difference(rows[0])
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def find_unique(plan_dir: Path, name: str, *, optional: bool = False) -> Path | None:
    matches = sorted(plan_dir.rglob(name))
    if not matches and optional:
        return None
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one {name} below {plan_dir}; found {len(matches)}: "
            f"{[str(path) for path in matches[:10]]}"
        )
    return matches[0]


def dataset_id_from_path(path: Path) -> str:
    parts = path.resolve().parts
    for index, part in enumerate(parts[:-2]):
        if part.casefold() == "datasets" and index + 2 < len(parts):
            return f"{parts[index + 1]}/{parts[index + 2]}"
    return ""


def safe_member(value: str) -> str:
    normalized = clean(value).replace("\\", "/").lstrip("/")
    parts = PurePosixPath(normalized).parts
    if not parts or ".." in parts:
        raise ValueError(f"Unsafe or empty archive member path: {value!r}")
    return str(PurePosixPath(*parts))


@dataclass
class ClipLocator:
    clip_id: str
    target_shard: str
    target_member: str
    manifest_row: dict[str, Any]
    source_kind: str
    source_path: Path
    source_member: str
    source_manifest: str
    source_dataset_id: str


def locate_existing_audio(manifest: Path, row: Mapping[str, Any]) -> tuple[str, Path, str]:
    archive_value = clean(row.get("archive_path")) or "clips.zip"
    member = safe_member(
        clean(row.get("archive_member_path"))
        or str(PurePosixPath(clean(row.get("relative_clip_path"))).relative_to("clips"))
    )
    archive = (manifest.parent / archive_value).resolve()
    if archive.is_file():
        return "zip", archive, member
    for directory in (archive, archive.with_suffix("")):
        candidate = directory.joinpath(*PurePosixPath(member).parts)
        if candidate.is_file():
            return "file", candidate.resolve(), ""
    direct = manifest.parent.joinpath(*PurePosixPath(clean(row.get("relative_clip_path"))).parts)
    if direct.is_file():
        return "file", direct.resolve(), ""
    raise FileNotFoundError(
        f"Audio for clip {row.get('clip_id')} was not found beside {manifest}: "
        f"{archive} / {member}"
    )


def resolve_supplemental_path(
    row: Mapping[str, Any], basename_index: Mapping[str, list[Path]]
) -> Path:
    planned = Path(
        clean(row.get("source_audio_path"))
        or clean(row.get("audio_path"))
        or clean(row.get("staged_wav"))
        or clean(row.get("relative_clip_path"))
    )
    if planned.is_file():
        return planned.resolve()
    matches = basename_index.get(planned.name.casefold(), [])
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            f"Supplemental file was not found: {planned}. Pass the directory "
            "containing it with --supplemental-audio-root."
        )
    raise RuntimeError(
        f"Supplemental basename {planned.name!r} is ambiguous: "
        f"{[str(path) for path in matches[:10]]}"
    )


def load_plan(plan_dir: Path) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], Path | None]:
    source_path = find_unique(plan_dir, "v3_source_split_assignments.csv")
    shard_path = find_unique(plan_dir, "v3_shard_summary.csv")
    supplemental_path = find_unique(
        plan_dir, "v3_orcasound_training_clip_assignments.csv", optional=True
    )
    assert source_path is not None and shard_path is not None
    sources = read_csv(source_path)
    shards = read_csv(shard_path)
    require_columns(
        sources,
        {
            "source_recording_id",
            "proposed_split",
            "planned_shard_id",
            "extraction_mode",
        },
        "V3 source assignments",
    )
    require_columns(
        shards,
        {"shard_id", "kaggle_dataset_id", "dataset_title"},
        "V3 shard summary",
    )
    source_by_id: dict[str, dict[str, str]] = {}
    for row in sources:
        source_id = clean(row.get("source_recording_id"))
        if not source_id or source_id in source_by_id:
            raise ValueError(f"Missing or duplicate source_recording_id: {source_id!r}")
        source_by_id[source_id] = row
    shard_by_id: dict[str, dict[str, str]] = {}
    for row in shards:
        shard_id = clean(row.get("shard_id"))
        if not shard_id or shard_id in shard_by_id:
            raise ValueError(f"Missing or duplicate shard_id: {shard_id!r}")
        shard_by_id[shard_id] = row
    unknown = sorted(
        {
            clean(row.get("planned_shard_id"))
            for row in sources
            if clean(row.get("planned_shard_id")) not in shard_by_id
        }
    )
    if unknown:
        raise ValueError(f"Source assignments reference unknown V3 shards: {unknown}")
    return source_by_id, shard_by_id, supplemental_path


def load_curated_rebuild_plan(
    curated_dir: Path,
    shard_by_id: dict[str, dict[str, str]],
    *,
    kaggle_owner: str,
) -> tuple[dict[str, dict[str, str]], Path, dict[str, dict[str, str]]]:
    existing_path = find_unique(curated_dir, "v3_curated_existing_clip_plan.csv")
    supplemental_path = find_unique(
        curated_dir, "v3_supplemental_background_manifest.csv"
    )
    shard_path = find_unique(curated_dir, "v3_curated_shard_summary.csv")
    assert existing_path is not None and supplemental_path is not None and shard_path is not None

    existing_rows = read_csv(existing_path)
    require_columns(
        existing_rows,
        {
            "clip_id",
            "source_recording_id",
            "proposed_split",
            "proposed_shard_id",
            "curation_action",
        },
        "curated existing clip plan",
    )
    curated_by_clip_id: dict[str, dict[str, str]] = {}
    for row in existing_rows:
        clip_id = clean(row.get("clip_id"))
        if not clip_id or clip_id in curated_by_clip_id:
            raise ValueError(f"Missing or duplicate curated clip_id: {clip_id!r}")
        curated_by_clip_id[clip_id] = row

    existing_dataset_ids = [
        clean(row.get("kaggle_dataset_id"))
        for row in shard_by_id.values()
        if clean(row.get("kaggle_dataset_id"))
    ]
    owner = (
        existing_dataset_ids[0].split("/", 1)[0]
        if existing_dataset_ids
        else clean(kaggle_owner)
    )
    if not owner:
        raise RuntimeError(
            "Could not infer the Kaggle owner; supply --kaggle-owner"
        )
    for row in read_csv(shard_path):
        shard_id = clean(row.get("proposed_shard_id")) or clean(row.get("shard_id"))
        if not shard_id:
            continue
        split_name = shard_id.replace("_", "-")
        shard_by_id.setdefault(
            shard_id,
            {
                "shard_id": shard_id,
                "kaggle_dataset_id": f"{owner}/multispecies-cetacean-v3-{split_name}",
                "dataset_title": f"Multispecies Cetacean V3 {shard_id}",
            },
        )
    unknown = sorted(
        {
            clean(row.get("proposed_shard_id"))
            for row in curated_by_clip_id.values()
            if clean(row.get("curation_action")).casefold() != "quarantine"
            and clean(row.get("proposed_shard_id")) not in shard_by_id
        }
    )
    if unknown:
        raise RuntimeError(f"Curated plan references unknown shards: {unknown}")
    curated_sources: dict[str, dict[str, str]] = {}
    retained_counts: Counter[str] = Counter()
    representative: dict[str, dict[str, str]] = {}
    for row in curated_by_clip_id.values():
        source_id = clean(row.get("source_recording_id"))
        if not source_id:
            raise RuntimeError(
                f"Curated clip lacks source_recording_id: {row.get('clip_id')}"
            )
        representative.setdefault(source_id, row)
        if clean(row.get("curation_action")).casefold() != "quarantine":
            retained_counts[source_id] += 1
    for source_id, count in retained_counts.items():
        row = representative[source_id]
        curated_sources[source_id] = {
            "source_recording_id": source_id,
            "proposed_split": clean(row.get("proposed_split")),
            "planned_shard_id": clean(row.get("proposed_shard_id")),
            "planned_clip_count": str(count),
            "extraction_mode": clean(row.get("extraction_mode")),
            "source_size_bytes": clean(row.get("source_size_bytes")),
        }
    return curated_by_clip_id, supplemental_path, curated_sources


def discover_v2_locators(
    roots: Sequence[Path],
    source_by_id: Mapping[str, dict[str, str]],
    supplemental_by_clip_id: Mapping[str, dict[str, str]],
    shard_by_id: Mapping[str, dict[str, str]],
    dataset_pattern: re.Pattern[str],
    curated_by_clip_id: Mapping[str, dict[str, str]] | None = None,
) -> tuple[list[ClipLocator], list[dict[str, Any]], Counter[str]]:
    manifests = sorted(
        {path.resolve() for root in roots for path in root.rglob(MANIFEST_NAME)}
    )
    locators: list[ClipLocator] = []
    provenance: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    clip_ids: set[str] = set()
    members_by_shard: dict[str, set[str]] = defaultdict(set)

    for manifest in manifests:
        rows = read_csv(manifest)
        if not rows:
            skipped["empty_manifest"] += 1
            continue
        row_dataset_ids = {
            clean(row.get("kaggle_dataset_id")) for row in rows if clean(row.get("kaggle_dataset_id"))
        }
        inferred = dataset_id_from_path(manifest)
        if len(row_dataset_ids) == 1:
            dataset_id = next(iter(row_dataset_ids))
        elif not row_dataset_ids and inferred:
            dataset_id = inferred
        else:
            skipped["ambiguous_dataset_id"] += 1
            continue
        if not dataset_pattern.fullmatch(dataset_id):
            skipped["dataset_filter"] += 1
            continue

        selected = 0
        for raw in rows:
            clip_id = clean(raw.get("clip_id"))
            if not clip_id:
                raise ValueError(f"Missing clip_id in {manifest}")
            source_id = clean(raw.get("source_recording_id"))
            curated_plan = (curated_by_clip_id or {}).get(clip_id)
            if curated_by_clip_id is not None and curated_plan is None:
                raise RuntimeError(
                    f"Physical V3 clip is absent from curated plan: {clip_id}"
                )
            if curated_plan is not None and clean(
                curated_plan.get("curation_action")
            ).casefold() == "quarantine":
                skipped["curated_quarantine"] += 1
                continue
            source_plan = curated_plan or source_by_id.get(source_id)
            supplemental_plan = supplemental_by_clip_id.get(clip_id)
            if source_plan is None:
                if supplemental_plan is None:
                    skipped["unplanned_clip_row"] += 1
                    continue
                source_plan = supplemental_plan
            if clip_id in clip_ids:
                raise ValueError(
                    f"Duplicate clip_id {clip_id!r} across accepted V2 manifests; "
                    f"latest occurrence: {manifest}"
                )
            target_shard = clean(source_plan.get("proposed_shard_id")) or clean(
                source_plan.get("planned_shard_id")
            )
            shard = shard_by_id[target_shard]
            source_kind, source_path, source_member = locate_existing_audio(manifest, raw)
            target_member = safe_member(
                clean(raw.get("archive_member_path"))
                or str(PurePosixPath(clean(raw.get("relative_clip_path"))).relative_to("clips"))
            )
            if target_member in members_by_shard[target_shard]:
                raise ValueError(
                    f"Duplicate target archive member in {target_shard}: {target_member}"
                )
            members_by_shard[target_shard].add(target_member)
            planned_extraction_mode = (
                clean(source_plan.get("extraction_mode"))
                or clean(raw.get("extraction_mode"))
            )
            remote = (
                bool_value(raw.get("is_remote"))
                or planned_extraction_mode.casefold() == "remote_seek"
            )
            enriched: dict[str, Any] = dict(raw)
            enriched.update(
                {
                    "split": clean(source_plan.get("proposed_split")) or clean(raw.get("split")),
                    "shard_id": target_shard,
                    "storage_key": target_shard,
                    "kaggle_dataset_id": clean(shard.get("kaggle_dataset_id")),
                    "archive_path": "clips.zip",
                    "archive_member_path": target_member,
                    "relative_clip_path": f"clips/{target_member}",
                    "clip_path": f"clips/{target_member}",
                    "is_remote": str(remote),
                    "extraction_mode": planned_extraction_mode,
                    "original_extraction_mode": clean(raw.get("extraction_mode")),
                    "source_size_bytes": clean(source_plan.get("source_size_bytes")),
                    "original_kaggle_dataset_id": (
                        clean(raw.get("original_kaggle_dataset_id")) or dataset_id
                    ),
                    "original_shard_id": clean(raw.get("shard_id"))
                    or clean(raw.get("storage_key")),
                    "repacking_source_manifest": str(manifest),
                }
            )
            locators.append(
                ClipLocator(
                    clip_id=clip_id,
                    target_shard=target_shard,
                    target_member=target_member,
                    manifest_row=enriched,
                    source_kind=source_kind,
                    source_path=source_path,
                    source_member=source_member,
                    source_manifest=str(manifest),
                    source_dataset_id=dataset_id,
                )
            )
            clip_ids.add(clip_id)
            selected += 1
        provenance.append(
            {
                "kaggle_dataset_id": dataset_id,
                "manifest_path": str(manifest),
                "manifest_sha256": sha256_file(manifest),
                "manifest_rows": len(rows),
                "selected_rows": selected,
            }
        )

    if not provenance:
        raise RuntimeError(
            "No original V2 shard manifests matched the source-dataset filter. "
            f"Discovered {len(manifests)} total manifests below {roots}."
        )
    return locators, provenance, skipped


def build_supplemental_index(roots: Sequence[Path]) -> dict[str, list[Path]]:
    result: dict[str, list[Path]] = defaultdict(list)
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)
        for path in root.rglob("*"):
            if path.is_file():
                result[path.name.casefold()].append(path.resolve())
    return result


def add_supplemental_locators(
    locators: list[ClipLocator],
    supplemental_paths: Sequence[Path],
    basename_index: Mapping[str, list[Path]],
    source_by_id: Mapping[str, dict[str, str]],
    shard_by_id: Mapping[str, dict[str, str]],
    *,
    skip_missing: bool,
) -> list[dict[str, Any]]:
    clip_ids = {locator.clip_id for locator in locators}
    omissions: list[dict[str, Any]] = []
    members_by_shard: dict[str, set[str]] = defaultdict(set)
    for locator in locators:
        members_by_shard[locator.target_shard].add(locator.target_member)
    for manifest in supplemental_paths:
        for raw in read_csv(manifest):
            clip_id = clean(raw.get("clip_id"))
            if not clip_id:
                raise ValueError(f"Missing supplemental clip_id in {manifest}")
            # A V3-to-V3 rebalance discovers supplemental audio directly from
            # the attached source shards. Do not add a second locator from the
            # original local supplemental manifest in that case.
            if clip_id in clip_ids:
                continue
            source_id = clean(raw.get("source_recording_id"))
            source_plan = source_by_id.get(source_id)
            target_shard = clean(raw.get("shard_id")) or clean(raw.get("planned_shard_id"))
            target_shard = clean(raw.get("proposed_shard_id")) or target_shard
            split = clean(raw.get("split")) or clean(raw.get("proposed_split"))
            explicit_assignment = bool(target_shard and split)
            if source_plan is not None and not explicit_assignment:
                target_shard = clean(source_plan.get("planned_shard_id"))
                split = clean(source_plan.get("proposed_split"))
            if target_shard not in shard_by_id:
                raise ValueError(
                    f"Supplemental clip {clip_id} lacks a valid target shard: {target_shard!r}"
                )
            try:
                source_path = resolve_supplemental_path(raw, basename_index)
            except FileNotFoundError as exc:
                if not skip_missing:
                    raise
                omissions.append(
                    {
                        "clip_id": clip_id,
                        "source_recording_id": source_id,
                        "model_source_label": clean(raw.get("model_source_label")),
                        "planned_source_audio_path": clean(raw.get("source_audio_path"))
                        or clean(raw.get("audio_path")),
                        "supplemental_manifest": str(manifest),
                        "omission_reason": "supplemental_file_not_found",
                        "error": str(exc),
                    }
                )
                continue
            extension = source_path.suffix.casefold() or ".audio"
            label = clean(raw.get("model_source_label")) or "Unknown"
            target_member = safe_member(f"{label}/{clip_id}{extension}")
            if target_member in members_by_shard[target_shard]:
                raise ValueError(
                    f"Duplicate supplemental target member in {target_shard}: {target_member}"
                )
            remote = bool_value(raw.get("is_remote")) or clean(
                raw.get("extraction_mode")
            ).casefold() == "remote_seek"
            shard = shard_by_id[target_shard]
            enriched: dict[str, Any] = dict(raw)
            enriched.update(
                {
                    "clip_id": clip_id,
                    "clip_kind": clean(raw.get("clip_kind")) or "annotated",
                    "split": split,
                    "shard_id": target_shard,
                    "storage_key": target_shard,
                    "kaggle_dataset_id": clean(shard.get("kaggle_dataset_id")),
                    "archive_path": "clips.zip",
                    "archive_member_path": target_member,
                    "relative_clip_path": f"clips/{target_member}",
                    "clip_path": f"clips/{target_member}",
                    "is_remote": str(remote),
                    "extraction_mode": clean(raw.get("extraction_mode"))
                    or "supplemental_copy",
                    "original_extraction_mode": clean(raw.get("extraction_mode")),
                    "original_kaggle_dataset_id": clean(
                        raw.get("original_kaggle_dataset_id")
                    )
                    or "supplemental",
                    "original_shard_id": clean(raw.get("original_shard_id")),
                    "repacking_source_manifest": str(manifest),
                }
            )
            locators.append(
                ClipLocator(
                    clip_id=clip_id,
                    target_shard=target_shard,
                    target_member=target_member,
                    manifest_row=enriched,
                    source_kind="file",
                    source_path=source_path,
                    source_member="",
                    source_manifest=str(manifest),
                    source_dataset_id="supplemental",
                )
            )
            clip_ids.add(clip_id)
            members_by_shard[target_shard].add(target_member)
    return omissions


def remote_inventory(locators: Sequence[ClipLocator]) -> list[dict[str, Any]]:
    grouped: Counter[tuple[str, ...]] = Counter()
    for locator in locators:
        row = locator.manifest_row
        key = (
            clean(row.get("split")),
            locator.target_shard,
            clean(row.get("Provider")),
            clean(row.get("Dataset")),
            clean(row.get("source_recording_id")),
            clean(row.get("model_source_label")),
            clean(row.get("clean_ecotype")),
            clean(row.get("clip_kind")),
            str(bool_value(row.get("is_remote"))),
            clean(row.get("extraction_mode")),
        )
        grouped[key] += 1
    fields = (
        "split",
        "shard_id",
        "Provider",
        "Dataset",
        "source_recording_id",
        "model_source_label",
        "clean_ecotype",
        "clip_kind",
        "is_remote",
        "extraction_mode",
    )
    return [
        {**dict(zip(fields, key)), "clip_count": count}
        for key, count in sorted(grouped.items())
    ]


def preflight(
    locators: Sequence[ClipLocator],
    source_by_id: Mapping[str, dict[str, str]],
    shard_by_id: Mapping[str, dict[str, str]],
    *,
    skip_missing_planned_sources: bool,
) -> tuple[dict[str, Any], list[str]]:
    by_shard = Counter(locator.target_shard for locator in locators)
    by_split = Counter(clean(locator.manifest_row.get("split")) for locator in locators)
    remote_by_split = Counter(
        clean(locator.manifest_row.get("split"))
        for locator in locators
        if bool_value(locator.manifest_row.get("is_remote"))
    )
    remote_kinds = Counter(
        clean(locator.manifest_row.get("clip_kind")) or "unknown"
        for locator in locators
        if bool_value(locator.manifest_row.get("is_remote"))
    )
    observed_sources = {
        clean(locator.manifest_row.get("source_recording_id"))
        for locator in locators
        if clean(locator.manifest_row.get("source_recording_id")) in source_by_id
    }
    expected_sources = {
        source_id
        for source_id, row in source_by_id.items()
        if as_int(row.get("planned_clip_count")) > 0
    }
    missing_sources = sorted(expected_sources - observed_sources)
    if missing_sources and not skip_missing_planned_sources:
        raise RuntimeError(
            f"{len(missing_sources):,} planned source recordings have no clips in "
            f"the attached original V2 shards. Examples: {missing_sources[:10]}. "
            "If these are known omissions from the original V2 build, rerun with "
            "--skip-missing-planned-sources to record and omit them."
        )
    for shard_id in shard_by_id:
        if by_shard[shard_id] == 0:
            raise RuntimeError(f"Approved V3 shard {shard_id} would be empty")
    split_by_source: dict[str, set[str]] = defaultdict(set)
    for locator in locators:
        source_id = clean(locator.manifest_row.get("source_recording_id"))
        if source_id:
            split_by_source[source_id].add(clean(locator.manifest_row.get("split")))
    crossings = [source_id for source_id, splits in split_by_source.items() if len(splits) > 1]
    if crossings:
        raise RuntimeError(
            f"{len(crossings)} source recordings cross splits after repacking: {crossings[:10]}"
        )
    return {
        "total_clips": len(locators),
        "clips_by_split": dict(sorted(by_split.items())),
        "clips_by_shard": dict(sorted(by_shard.items())),
        "remote_clips_by_split": dict(sorted(remote_by_split.items())),
        "remote_clips_by_kind": dict(sorted(remote_kinds.items())),
        "planned_sources": len(expected_sources),
        "observed_planned_sources": len(observed_sources),
        "missing_planned_sources": len(missing_sources),
        "source_split_crossings": 0,
    }, missing_sources


def open_locator(locator: ClipLocator, zip_handles: Mapping[Path, zipfile.ZipFile]) -> BinaryIO:
    if locator.source_kind == "file":
        return locator.source_path.open("rb")
    return zip_handles[locator.source_path].open(locator.source_member, "r")


def copy_stream(source: BinaryIO, destination: BinaryIO) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    while True:
        block = source.read(4 * 1024 * 1024)
        if not block:
            break
        destination.write(block)
        digest.update(block)
        total += len(block)
    return digest.hexdigest(), total


def build_one_shard(
    shard_id: str,
    shard: Mapping[str, str],
    locators: Sequence[ClipLocator],
    shard_dir: Path,
    *,
    verify_sha256: bool,
    progress_every: int,
    plan_hashes: Mapping[str, str],
) -> dict[str, Any]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    archive_path = shard_dir / "clips.zip"
    temporary_archive = shard_dir / "clips.partial.zip"
    manifest_rows: list[dict[str, Any]] = []
    expected_hashes: dict[str, str] = {}
    started = time.monotonic()
    source_archives = sorted(
        {locator.source_path for locator in locators if locator.source_kind == "zip"}
    )
    with ExitStack() as stack:
        zip_handles = {
            path: stack.enter_context(zipfile.ZipFile(path, "r"))
            for path in source_archives
        }
        target = stack.enter_context(
            zipfile.ZipFile(temporary_archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True)
        )
        for index, locator in enumerate(
            sorted(locators, key=lambda item: (item.target_member, item.clip_id)), start=1
        ):
            info = zipfile.ZipInfo(locator.target_member, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            with open_locator(locator, zip_handles) as source, target.open(
                info, "w", force_zip64=True
            ) as destination:
                digest, byte_count = copy_stream(source, destination)
            row = dict(locator.manifest_row)
            row["audio_sha256"] = digest
            row["audio_bytes"] = byte_count
            manifest_rows.append(row)
            expected_hashes[locator.target_member] = digest
            if index == 1 or index % progress_every == 0 or index == len(locators):
                elapsed = max(time.monotonic() - started, 1e-9)
                rate = index / elapsed
                eta = (len(locators) - index) / rate if rate > 0 else 0
                print(
                    f"  {shard_id}: {index:,}/{len(locators):,} clips; "
                    f"rate={rate:.1f} clip/s; ETA={eta / 60:.1f} min"
                )
    os.replace(temporary_archive, archive_path)

    if verify_sha256:
        print(f"  Verifying copied bytes for {shard_id}...")
        with zipfile.ZipFile(archive_path, "r") as target:
            names = target.namelist()
            if len(names) != len(expected_hashes) or set(names) != set(expected_hashes):
                raise RuntimeError(f"Archive member inventory mismatch for {shard_id}")
            for index, member in enumerate(names, start=1):
                digest = hashlib.sha256()
                with target.open(member, "r") as handle:
                    for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != expected_hashes[member]:
                    raise RuntimeError(f"SHA-256 mismatch after copying {member}")
                if index % progress_every == 0 or index == len(names):
                    print(f"    verified {index:,}/{len(names):,}")

    write_csv(shard_dir / MANIFEST_NAME, manifest_rows)
    shard_remote_inventory = remote_inventory(
        [locator for locator in locators if locator.target_shard == shard_id]
    )
    write_csv(shard_dir / REMOTE_INVENTORY_NAME, shard_remote_inventory)
    labels = Counter(clean(row.get("model_source_label")) for row in manifest_rows)
    kinds = Counter(clean(row.get("clip_kind")) for row in manifest_rows)
    remote_count = sum(bool_value(row.get("is_remote")) for row in manifest_rows)
    qc = {
        "shard_id": shard_id,
        "kaggle_dataset_id": clean(shard.get("kaggle_dataset_id")),
        "manifest_rows": len(manifest_rows),
        "archive_members": len(expected_hashes),
        "archive_bytes": archive_path.stat().st_size,
        "label_counts": dict(sorted(labels.items())),
        "clip_kind_counts": dict(sorted(kinds.items())),
        "remote_clip_count": remote_count,
        "nonremote_clip_count": len(manifest_rows) - remote_count,
        "audio_transformed": False,
        "byte_hash_verified": verify_sha256,
    }
    atomic_json(shard_dir / QC_SUMMARY_NAME, qc)
    atomic_json(
        shard_dir / PROVENANCE_NAME,
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "method": "byte_for_byte_repack_without_audio_decode_or_transformation",
            "shard_id": shard_id,
            "target_dataset_id": clean(shard.get("kaggle_dataset_id")),
            "plan_hashes": dict(plan_hashes),
            "source_dataset_ids": sorted({locator.source_dataset_id for locator in locators}),
            "source_manifest_paths": sorted({locator.source_manifest for locator in locators}),
            **qc,
        },
    )
    atomic_json(
        shard_dir / "dataset-metadata.json",
        {
            "title": clean(shard.get("dataset_title"))
            or f"Multispecies Cetacean V3 {shard_id}",
            "id": clean(shard.get("kaggle_dataset_id")),
            "licenses": [{"name": "CC-BY-4.0"}],
            "subtitle": "Leakage-safe repack of existing cetacean audio clips",
            "description": (
                "A physical Multispecies Cetacean V3 shard created by copying "
                "existing processed audio bytes into the approved leakage-safe "
                "split. Audio was not decoded, resampled, normalized, or re-encoded."
            ),
        },
    )
    return qc


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result


def kaggle_dataset_exists(kaggle: str, dataset_id: str) -> bool:
    result = subprocess.run(
        [kaggle, "datasets", "files", dataset_id, "--page-size", "20"],
        text=True,
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def verify_kaggle_dataset(kaggle: str, dataset_id: str) -> None:
    result = run_command([kaggle, "datasets", "files", dataset_id, "--page-size", "200"])
    listing = (result.stdout + result.stderr).casefold().replace("\\", "/")
    expanded = "clips/" in listing
    required = [MANIFEST_NAME.casefold(), QC_SUMMARY_NAME.casefold()]
    if not expanded:
        missing = [name for name in required if name not in listing]
        if "clips.zip" not in listing:
            missing.append("clips.zip or clips/")
        if missing:
            raise RuntimeError(f"Kaggle dataset {dataset_id} is missing: {missing}")


def upload_dataset(
    kaggle: str,
    shard_dir: Path,
    dataset_id: str,
    *,
    public: bool,
    adopt_existing: bool,
    version_existing: bool,
    timeout_seconds: int,
) -> None:
    if kaggle_dataset_exists(kaggle, dataset_id):
        if version_existing:
            run_command(
                [
                    kaggle,
                    "datasets",
                    "version",
                    "-p",
                    str(shard_dir),
                    "-m",
                    "Rebalance leakage-safe Orcasound sessions across V3 splits",
                    "-q",
                    "-t",
                    "-r",
                    "zip",
                ]
            )
            print(f"Submitted new Kaggle dataset version: {dataset_id}")
        elif not adopt_existing:
            raise RuntimeError(
                f"Dataset already exists: {dataset_id}. Use --version-existing-dataset "
                "to replace its physical contents, or --adopt-existing-dataset to skip it."
            )
        else:
            verify_kaggle_dataset(kaggle, dataset_id)
            print(f"Adopted existing dataset: {dataset_id}")
            return
    else:
        command = [
            kaggle,
            "datasets",
            "create",
            "-p",
            str(shard_dir),
            "-q",
            "-t",
            "-r",
            "zip",
        ]
        if public:
            command.append("--public")
        run_command(command)
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            verify_kaggle_dataset(kaggle, dataset_id)
            print(f"Kaggle dataset ready: {dataset_id}")
            return
        except Exception:
            time.sleep(15)
    raise TimeoutError(f"Timed out waiting for Kaggle dataset: {dataset_id}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan-dir",
        type=Path,
        help="Legacy/base V3 split plan. Optional when --curated-plan-dir is supplied.",
    )
    parser.add_argument(
        "--curated-plan-dir",
        type=Path,
        help=(
            "Optional curated rebuild plan containing per-clip retention, "
            "Orcasound reassignment, and supplemental background manifests."
        ),
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        action="append",
        default=None,
        help="Root containing attached original V2 Kaggle shards; repeatable.",
    )
    parser.add_argument(
        "--source-dataset-id-regex", default=DEFAULT_SOURCE_DATASET_REGEX
    )
    parser.add_argument(
        "--supplemental-audio-root", type=Path, action="append", default=[]
    )
    parser.add_argument(
        "--supplemental-manifest",
        type=Path,
        action="append",
        default=[],
        help="Additional manifest of existing local files to copy; repeatable.",
    )
    parser.add_argument(
        "--include-plan-supplemental",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Automatically include v3_orcasound_training_clip_assignments.csv "
            "when present in the plan directory (default: enabled)."
        ),
    )
    parser.add_argument(
        "--skip-missing-supplemental",
        action="store_true",
        help=(
            "Omit supplemental rows whose source file cannot be found and write "
            "an audit CSV. Missing audio from original V2 shards remains fatal."
        ),
    )
    parser.add_argument(
        "--skip-missing-planned-sources",
        action="store_true",
        help=(
            "Permit source recordings with planned clips but no rows in any "
            "attached original V2 manifest. Each omission is written to an audit "
            "CSV. Missing audio for an existing manifest row remains fatal."
        ),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/kaggle/working/multispecies_cetacean_v3_repack"),
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-all", action="store_true")
    selection.add_argument("--shard-id", action="append")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--delete-after-upload", action="store_true")
    parser.add_argument("--adopt-existing-dataset", action="store_true")
    parser.add_argument(
        "--version-existing-dataset",
        action="store_true",
        help="Upload rebuilt shards as new versions of the existing V3 datasets.",
    )
    parser.add_argument("--continue-on-shard-failure", action="store_true")
    parser.add_argument(
        "--verify-copied-sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--kaggle", default="kaggle")
    parser.add_argument("--kaggle-owner", default="leonisviridis")
    parser.add_argument("--status-timeout-seconds", type=int, default=1800)
    args = parser.parse_args()
    if not args.plan_dir and not args.curated_plan_dir:
        parser.error("At least one of --plan-dir or --curated-plan-dir is required")
    if args.public and not args.upload:
        parser.error("--public requires --upload")
    if args.delete_after_upload and not args.upload:
        parser.error("--delete-after-upload requires --upload")
    if args.preflight_only and args.upload:
        parser.error("--preflight-only cannot be combined with --upload")
    if args.adopt_existing_dataset and args.version_existing_dataset:
        parser.error(
            "--adopt-existing-dataset and --version-existing-dataset are mutually exclusive"
        )
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    return args


def main() -> int:
    args = parse_args()
    plan_dir = args.plan_dir.expanduser().resolve() if args.plan_dir else None
    work_dir = args.work_dir.expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    source_roots = [
        path.expanduser().resolve()
        for path in (args.source_root or [Path("/kaggle/input")])
    ]
    for root in source_roots:
        if not root.is_dir():
            raise NotADirectoryError(root)

    if plan_dir is not None:
        source_by_id, shard_by_id, default_supplemental = load_plan(plan_dir)
    else:
        source_by_id = {}
        shard_by_id = {}
        default_supplemental = None
    curated_by_clip_id: dict[str, dict[str, str]] | None = None
    curated_supplemental: Path | None = None
    if args.curated_plan_dir:
        curated_by_clip_id, curated_supplemental, curated_sources = load_curated_rebuild_plan(
            args.curated_plan_dir.expanduser().resolve(),
            shard_by_id,
            kaggle_owner=args.kaggle_owner,
        )
        if source_by_id:
            for source_id, row in source_by_id.items():
                row["planned_clip_count"] = str(
                    as_int(curated_sources.get(source_id, {}).get("planned_clip_count"))
                )
        else:
            source_by_id = curated_sources
    supplemental_by_clip_id: dict[str, dict[str, str]] = {}
    if default_supplemental is not None:
        for row in read_csv(default_supplemental):
            clip_id = clean(row.get("clip_id"))
            if not clip_id or clip_id in supplemental_by_clip_id:
                raise ValueError(
                    f"Missing or duplicate supplemental clip_id in plan: {clip_id!r}"
                )
            supplemental_by_clip_id[clip_id] = row
    dataset_pattern = re.compile(args.source_dataset_id_regex, re.IGNORECASE)
    locators, source_provenance, skipped = discover_v2_locators(
        source_roots,
        source_by_id,
        supplemental_by_clip_id,
        shard_by_id,
        dataset_pattern,
        curated_by_clip_id,
    )
    supplemental_manifests = [path.expanduser().resolve() for path in args.supplemental_manifest]
    if default_supplemental is not None and args.include_plan_supplemental:
        supplemental_manifests.insert(0, default_supplemental)
    if curated_supplemental is not None:
        supplemental_manifests.append(curated_supplemental)
    supplemental_roots = [path.expanduser().resolve() for path in args.supplemental_audio_root]
    supplemental_index = build_supplemental_index(supplemental_roots)
    supplemental_omissions: list[dict[str, Any]] = []
    if supplemental_manifests:
        supplemental_omissions = add_supplemental_locators(
            locators,
            supplemental_manifests,
            supplemental_index,
            source_by_id,
            shard_by_id,
            skip_missing=args.skip_missing_supplemental,
        )

    summary, missing_planned_sources = preflight(
        locators,
        source_by_id,
        shard_by_id,
        skip_missing_planned_sources=args.skip_missing_planned_sources,
    )
    summary.update(
        {
            "source_dataset_filter": args.source_dataset_id_regex,
            "accepted_source_datasets": len(source_provenance),
            "supplemental_manifests": [str(path) for path in supplemental_manifests],
            "supplemental_omissions": len(supplemental_omissions),
            "skipped_manifest_or_row_counts": dict(sorted(skipped.items())),
            "audio_transformed": False,
            "curated_plan_dir": (
                str(args.curated_plan_dir.expanduser().resolve())
                if args.curated_plan_dir
                else ""
            ),
        }
    )
    write_csv(work_dir / "repack_source_datasets.csv", source_provenance)
    if supplemental_omissions:
        write_csv(
            work_dir / "repack_supplemental_omissions.csv",
            supplemental_omissions,
        )
    if missing_planned_sources:
        write_csv(
            work_dir / "repack_missing_planned_sources.csv",
            [
                {
                    **source_by_id[source_id],
                    "omission_reason": "no_clip_rows_in_attached_original_v2_manifests",
                }
                for source_id in missing_planned_sources
            ],
        )
    write_csv(work_dir / REMOTE_INVENTORY_NAME, remote_inventory(locators))
    atomic_json(work_dir / "repack_preflight_summary.json", summary)
    report_lines = [
        "Multispecies Cetacean V3 byte-copy repack preflight",
        "",
        f"Accepted original V2 datasets: {len(source_provenance):,}",
        f"Clips selected: {len(locators):,}",
        f"Planned source recordings represented: {summary['observed_planned_sources']:,}",
        f"Planned source recordings omitted: {len(missing_planned_sources):,}",
        f"Source split crossings: {summary['source_split_crossings']}",
        f"Clips by split: {summary['clips_by_split']}",
        f"Remote clips by split: {summary['remote_clips_by_split']}",
        f"Remote clips by kind: {summary['remote_clips_by_kind']}",
        f"Missing supplemental clips omitted: {len(supplemental_omissions):,}",
        "Audio decoding/resampling/re-encoding: none",
        "",
        "Clips by new physical shard:",
        *[
            f"  {shard_id}: {summary['clips_by_shard'].get(shard_id, 0):,}"
            for shard_id in shard_by_id
        ],
    ]
    (work_dir / "repack_preflight_report.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print("\n".join(report_lines))
    if args.preflight_only:
        print(f"\nPreflight outputs: {work_dir}")
        return 0

    selected = list(shard_by_id) if args.run_all else list(args.shard_id or [])
    unknown = sorted(set(selected).difference(shard_by_id))
    if unknown:
        raise ValueError(f"Unknown shard IDs: {unknown}")
    locators_by_shard: dict[str, list[ClipLocator]] = defaultdict(list)
    for locator in locators:
        locators_by_shard[locator.target_shard].append(locator)
    plan_files = [
        path
        for path in (
            find_unique(plan_dir, "v3_source_split_assignments.csv")
            if plan_dir is not None
            else None,
            find_unique(plan_dir, "v3_shard_summary.csv")
            if plan_dir is not None
            else None,
            default_supplemental if args.include_plan_supplemental else None,
            find_unique(
                args.curated_plan_dir.expanduser().resolve(),
                "v3_curated_existing_clip_plan.csv",
                optional=True,
            )
            if args.curated_plan_dir
            else None,
            curated_supplemental,
        )
        if path is not None
    ]
    plan_hashes = {path.name: sha256_file(path) for path in plan_files}
    state_path = work_dir / "repack_state.json"
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {"shards": {}}
    )
    failures: list[dict[str, str]] = []

    for position, shard_id in enumerate(selected, start=1):
        shard = shard_by_id[shard_id]
        dataset_id = clean(shard.get("kaggle_dataset_id"))
        print(
            f"\n[{position}/{len(selected)}] {shard_id}: "
            f"{len(locators_by_shard[shard_id]):,} clips -> {dataset_id}"
        )
        try:
            if args.upload and kaggle_dataset_exists(args.kaggle, dataset_id):
                if args.version_existing_dataset:
                    pass
                elif not args.adopt_existing_dataset:
                    raise RuntimeError(
                        f"Dataset already exists: {dataset_id}; use "
                        "--version-existing-dataset to replace it or "
                        "--adopt-existing-dataset to verify and skip it."
                    )
                else:
                    verify_kaggle_dataset(args.kaggle, dataset_id)
                    state["shards"][shard_id] = {
                        "status": "uploaded",
                        "dataset_id": dataset_id,
                        "adopted_at": time.time(),
                    }
                    atomic_json(state_path, state)
                    print("  Existing completed shard verified and adopted.")
                    continue
            shard_dir = work_dir / "shards" / shard_id
            if shard_dir.exists():
                shutil.rmtree(shard_dir)
            qc = build_one_shard(
                shard_id,
                shard,
                locators_by_shard[shard_id],
                shard_dir,
                verify_sha256=args.verify_copied_sha256,
                progress_every=args.progress_every,
                plan_hashes=plan_hashes,
            )
            state["shards"][shard_id] = {
                "status": "validated",
                "dataset_id": dataset_id,
                "qc": qc,
                "validated_at": time.time(),
            }
            atomic_json(state_path, state)
            if args.upload:
                upload_dataset(
                    args.kaggle,
                    shard_dir,
                    dataset_id,
                    public=args.public,
                    adopt_existing=args.adopt_existing_dataset,
                    version_existing=args.version_existing_dataset,
                    timeout_seconds=args.status_timeout_seconds,
                )
                state["shards"][shard_id]["status"] = "uploaded"
                state["shards"][shard_id]["uploaded_at"] = time.time()
                atomic_json(state_path, state)
                if args.delete_after_upload:
                    resolved = shard_dir.resolve()
                    expected_parent = (work_dir / "shards").resolve()
                    if expected_parent not in resolved.parents:
                        raise RuntimeError(f"Refusing unsafe shard deletion: {resolved}")
                    shutil.rmtree(resolved)
                    print("  Uploaded shard removed from working storage.")
        except Exception as exc:
            failures.append({"shard_id": shard_id, "error": repr(exc)})
            state["shards"][shard_id] = {
                "status": "failed",
                "dataset_id": dataset_id,
                "error": repr(exc),
                "failed_at": time.time(),
            }
            atomic_json(state_path, state)
            print(f"ERROR: {shard_id}: {exc}", file=sys.stderr)
            if not args.continue_on_shard_failure:
                raise

    if failures:
        write_csv(work_dir / "repack_failures.csv", failures)
        return 2
    print(f"\nCompleted V3 repack. State and provenance: {work_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
