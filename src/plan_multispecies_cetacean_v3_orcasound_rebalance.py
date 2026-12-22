#!/usr/bin/env python3
"""Create a localized, four-shard Orcasound rebalance for V3.

The existing V3 plan remains authoritative for every non-Orcasound source and
for the three untouched training shards. DCLDE Orcasound leakage groups are
redistributed 80/10/10 across train/validation/test. Session-disjoint
supplemental HW/TKW groups already stored in train_00 are divided across all
three splits, with a small configurable training share. Only train_00,
train_02, validation_00, and test_00 are permitted to change physical
membership.
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.parse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
from zoneinfo import ZoneInfo

from audit_multispecies_cetacean_v3_shard_plan import (
    ECOTYPES,
    SOURCE_LABELS,
    LeakageGroup,
    assign_group_splits,
    clean,
    make_orcasound_training_groups,
    read_csv,
    write_csv,
)


AFFECTED_SHARDS = {"train_00", "train_02", "validation_00", "test_00"}
SPLIT_SHARD = {
    "train": "train_02",
    "validation": "validation_00",
    "test": "test_00",
}
KNOWN_MISSING_SUPPLEMENTAL_CLIP_IDS = {
    "podsai_3e19854f54b3eb11e7e623f4",  # signals-humpback_Creak_0000s.wav
    "podsai_89a13204ce0dab7ef7c1e300",  # signals-humpback_DescMoan_0000s.wav
}
PACIFIC = ZoneInfo("America/Los_Angeles")


def integer(row: Mapping[str, Any], name: str) -> int:
    value = clean(row.get(name))
    return int(float(value)) if value else 0


def parse_utc(value: Any) -> datetime | None:
    text = clean(value)
    if not text:
        return None
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def timestamp_pacific(value: datetime) -> str:
    local = value.astimezone(PACIFIC)
    return local.strftime("%Y_%m_%d_%H_%M_%S_") + local.tzname()


def orcasite_uri(dataset: str, start: datetime) -> str:
    slug = dataset.strip().replace("_", "-")
    stamp = start.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )
    return (
        f"https://live.orcasound.net/bouts/new/{slug}?time="
        + urllib.parse.quote(stamp, safe="")
    )


def node_name(candidate: Mapping[str, Any]) -> str:
    parent = clean(candidate.get("original_parent_source_id"))
    parts = parent.split("|")
    if len(parts) >= 2 and parts[1]:
        return parts[1]
    source_name = Path(clean(candidate.get("source_audio_path"))).stem
    if source_name.startswith("rpi-"):
        timestamp_marker = source_name.find("_20")
        if timestamp_marker > 0:
            source_name = source_name[:timestamp_marker]
        return source_name.replace("-", "_")
    return "rpi_" + clean(candidate.get("Dataset")).replace("-", "_")


def overlaps(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return left["window_start"] < right["window_end"] and right["window_start"] < left["window_end"]


def reject_cross_split_overlaps(windows: list[dict[str, Any]]) -> None:
    by_node: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for window in windows:
        by_node[window["node_key"]].append(window)
    conflicts: list[str] = []
    for node, values in by_node.items():
        values.sort(key=lambda row: (row["window_start"], row["window_end"], row["identifier"]))
        for index, left in enumerate(values):
            for right in values[index + 1 :]:
                if right["window_start"] >= left["window_end"]:
                    break
                if left["split"] != right["split"] and overlaps(left, right):
                    conflicts.append(
                        f"{node}: {left['identifier']} ({left['split']}) overlaps "
                        f"{right['identifier']} ({right['split']})"
                    )
    if conflicts:
        raise RuntimeError(
            "Validation/test 60-second windows overlap across splits. Examples: "
            + "; ".join(conflicts[:10])
        )


def select_nonoverlapping_windows(
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select non-overlapping intervals independently within node and split.

    Cross-split conflicts are rejected separately rather than silently choosing
    one split over the other.
    """
    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        groups[(candidate["node_key"], candidate["split"])].append(candidate)
    for _, values in sorted(groups.items()):
        values.sort(key=lambda row: (row["window_end"], row["window_start"], row["identifier"]))
        last_end: datetime | None = None
        for value in values:
            if last_end is None or value["window_start"] >= last_end:
                selected.append(value)
                last_end = value["window_end"]
            else:
                rejected.append(
                    {
                        "identifier": value["identifier"],
                        "split": value["split"],
                        "node_key": value["node_key"],
                        "window_start_utc": iso_utc(value["window_start"]),
                        "window_end_utc": iso_utc(value["window_end"]),
                        "reason": "overlaps_previously_selected_60s_window",
                    }
                )
    return selected, rejected


def build_60s_manifests(
    source_rows: list[dict[str, str]],
    supplemental_rows: list[dict[str, str]],
    candidate_rows: list[dict[str, str]],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    candidate_by_id = {clean(row.get("clip_id")): row for row in candidate_rows}
    windows: list[dict[str, Any]] = []

    # DCLDE Orcasound recordings are already approximately 60 seconds long.
    for row in source_rows:
        split = clean(row.get("proposed_split"))
        if clean(row.get("Provider")).casefold() != "orcasound" or split not in {"validation", "test"}:
            continue
        start = parse_utc(row.get("canonical_start_utc"))
        if start is None:
            raise RuntimeError(
                f"Held-out DCLDE Orcasound source lacks a timestamp: {row.get('source_recording_id')}"
            )
        source_id = clean(row.get("source_recording_id"))
        dataset = clean(row.get("Dataset"))
        label = "resident" if integer(row, "count_KW") else "other/background"
        windows.append(
            {
                "identifier": source_id,
                "split": split,
                "node_key": "dclde|" + dataset,
                "window_start": start,
                "window_end": start + timedelta(seconds=60),
                "category": label,
                "node_name": "dclde_" + dataset + "_" + Path(clean(row.get("Soundfile"))).stem,
                "uri": "https://storage.googleapis.com/" + clean(row.get("gcs_path")),
                "description": (
                    "DCLDE Orcasound full recording; source=" + clean(row.get("Soundfile"))
                ),
                "notes": "dclde_orcasound_full_recording",
                "confidence": "100",
                "source_kind": "dclde_full_recording",
                "session_group_id": clean(row.get("leakage_group_id")),
                "event_clip_id": "",
            }
        )

    # Supplemental clips mark events. Center a 60-second window on each event,
    # then select a non-overlapping subset within each Orcasound node.
    for row in supplemental_rows:
        split = clean(row.get("proposed_split"))
        if split not in {"validation", "test"}:
            continue
        source_label = clean(row.get("model_source_label"))
        ecotype = clean(row.get("clean_ecotype"))
        if source_label != "HW" and ecotype != "TKW":
            continue
        clip_id = clean(row.get("clip_id"))
        # The full overlap-audit candidate CSV enriches descriptions and the
        # original node identifier, but it is not required. The V3 assignment
        # itself contains enough metadata to construct a leakage-safe window.
        candidate = candidate_by_id.get(clip_id, row)
        start = parse_utc(candidate.get("start_utc") or row.get("start_utc"))
        end = parse_utc(candidate.get("end_utc") or row.get("end_utc"))
        if start is None or end is None or end <= start:
            raise RuntimeError(f"Invalid held-out Orcasound event times for {clip_id}")
        event_center = start + (end - start) / 2
        window_start = event_center - timedelta(seconds=30)
        dataset = clean(candidate.get("Dataset") or row.get("Dataset"))
        windows.append(
            {
                "identifier": clip_id,
                "split": split,
                "node_key": "live|" + node_name(candidate),
                "window_start": window_start,
                "window_end": window_start + timedelta(seconds=60),
                "category": "humpback" if source_label == "HW" else "transient",
                "node_name": node_name(candidate),
                "uri": orcasite_uri(dataset, window_start),
                "description": clean(candidate.get("description")) or "Held-out Orcasound event",
                "notes": "v3_session_disjoint_nonoverlapping_60s",
                "confidence": clean(candidate.get("confidence")) or "100",
                "source_kind": "orcasound_event_centered",
                "session_group_id": clean(row.get("session_group_id")),
                "event_clip_id": clip_id,
            }
        )

    reject_cross_split_overlaps(windows)
    selected, rejected = select_nonoverlapping_windows(windows)
    manifests: dict[str, list[dict[str, Any]]] = {"validation": [], "test": []}
    rich_rows: list[dict[str, Any]] = []
    for value in sorted(selected, key=lambda row: (row["split"], row["node_key"], row["window_start"])):
        manifest_row = {
            "Category": value["category"],
            "NodeName": value["node_name"],
            "Timestamp": timestamp_pacific(value["window_start"]),
            "URI": value["uri"],
            "Description": value["description"],
            "Notes": value["notes"],
            "Confidence": value["confidence"],
        }
        manifests[value["split"]].append(manifest_row)
        rich_rows.append(
            {
                **manifest_row,
                "split": value["split"],
                "window_start_utc": iso_utc(value["window_start"]),
                "window_end_utc": iso_utc(value["window_end"]),
                "source_kind": value["source_kind"],
                "session_group_id": value["session_group_id"],
                "event_clip_id": value["event_clip_id"],
                "selection_id": value["identifier"],
            }
        )
    return manifests, rich_rows, rejected


def dclde_orcasound_groups(rows: list[dict[str, str]]) -> list[LeakageGroup]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if clean(row.get("Provider")).casefold() == "orcasound":
            grouped[clean(row.get("leakage_group_id"))].append(row)
    result: list[LeakageGroup] = []
    for group_id, values in sorted(grouped.items()):
        if not group_id:
            raise ValueError("DCLDE Orcasound row lacks leakage_group_id")
        result.append(
            LeakageGroup(
                group_id=group_id,
                provider="OrcaSound",
                dataset=Counter(clean(row.get("Dataset")) for row in values).most_common(1)[0][0],
                source_ids=[clean(row.get("source_recording_id")) for row in values],
                start=None,
                end=None,
                annotation_count=sum(integer(row, "annotation_count") for row in values),
                background_count=sum(integer(row, "background_count") for row in values),
                label_counts=Counter(
                    {
                        label: sum(integer(row, f"count_{label}") for row in values)
                        for label in SOURCE_LABELS
                    }
                ),
                ecotype_counts=Counter(
                    {
                        ecotype: sum(integer(row, f"count_ecotype_{ecotype}") for row in values)
                        for ecotype in ECOTYPES
                    }
                ),
                source_size_bytes=sum(integer(row, "source_size_bytes") for row in values),
                remote_source_count=sum(
                    clean(row.get("extraction_mode")).casefold() == "remote_seek"
                    for row in values
                ),
                old_splits={clean(row.get("proposed_split")) for row in values},
            )
        )
    return result


def supplemental_class_stats(
    groups: list[LeakageGroup], assignments: Mapping[str, str]
) -> dict[str, dict[str, int]]:
    """Count Orcasound HW/TKW clips and session groups in each split."""
    stats = {
        split: {
            "hw_clips": 0,
            "hw_sessions": 0,
            "tkw_clips": 0,
            "tkw_sessions": 0,
        }
        for split in ("train", "validation", "test")
    }
    for group in groups:
        split = assignments[group.group_id]
        hw_clips = int(group.label_counts.get("HW", 0))
        tkw_clips = int(group.ecotype_counts.get("TKW", 0))
        stats[split]["hw_clips"] += hw_clips
        stats[split]["tkw_clips"] += tkw_clips
        stats[split]["hw_sessions"] += int(hw_clips > 0)
        stats[split]["tkw_sessions"] += int(tkw_clips > 0)
    return stats


def reserve_supplemental_training_groups(
    groups: list[LeakageGroup],
    assignments: dict[str, str],
    *,
    minimum_train_hw_clips: int,
    minimum_train_tkw_clips: int,
    minimum_train_hw_sessions: int,
    minimum_train_tkw_sessions: int,
    minimum_heldout_hw_clips: int,
    minimum_heldout_tkw_clips: int,
    minimum_heldout_hw_sessions: int,
    minimum_heldout_tkw_sessions: int,
) -> list[dict[str, Any]]:
    """Reserve whole HW/TKW sessions for train without weakening held-out floors."""
    requirements = {
        "HW": {
            "train_clips": minimum_train_hw_clips,
            "train_sessions": minimum_train_hw_sessions,
            "heldout_clips": minimum_heldout_hw_clips,
            "heldout_sessions": minimum_heldout_hw_sessions,
            "clip_key": "hw_clips",
            "session_key": "hw_sessions",
        },
        "TKW": {
            "train_clips": minimum_train_tkw_clips,
            "train_sessions": minimum_train_tkw_sessions,
            "heldout_clips": minimum_heldout_tkw_clips,
            "heldout_sessions": minimum_heldout_tkw_sessions,
            "clip_key": "tkw_clips",
            "session_key": "tkw_sessions",
        },
    }
    repairs: list[dict[str, Any]] = []
    for class_name, requirement in requirements.items():
        while True:
            stats = supplemental_class_stats(groups, assignments)
            if (
                stats["train"][requirement["clip_key"]] >= requirement["train_clips"]
                and stats["train"][requirement["session_key"]]
                >= requirement["train_sessions"]
            ):
                break

            candidates: list[tuple[tuple[int, int, int, str], LeakageGroup, str]] = []
            for group in groups:
                donor = assignments[group.group_id]
                if donor not in {"validation", "test"}:
                    continue
                class_clips = (
                    int(group.label_counts.get("HW", 0))
                    if class_name == "HW"
                    else int(group.ecotype_counts.get("TKW", 0))
                )
                if class_clips <= 0:
                    continue
                if (
                    stats[donor][requirement["clip_key"]] - class_clips
                    < requirement["heldout_clips"]
                ):
                    continue
                if (
                    stats[donor][requirement["session_key"]] - 1
                    < requirement["heldout_sessions"]
                ):
                    continue
                deficit = max(
                    0,
                    requirement["train_clips"]
                    - stats["train"][requirement["clip_key"]],
                )
                score = (
                    0 if class_clips >= deficit else 1,
                    abs(class_clips - deficit),
                    group.planned_clip_count,
                    group.group_id,
                )
                candidates.append((score, group, donor))

            if not candidates:
                raise RuntimeError(
                    f"Cannot reserve requested Orcasound {class_name} training coverage "
                    f"without violating held-out minimums. Current stats: {stats}"
                )
            _, selected, donor = min(candidates, key=lambda item: item[0])
            assignments[selected.group_id] = "train"
            repairs.append(
                {
                    "leakage_group_id": selected.group_id,
                    "class_requirement": class_name,
                    "old_split": donor,
                    "new_split": "train",
                    "planned_clips": selected.planned_clip_count,
                    "hw_clips": int(selected.label_counts.get("HW", 0)),
                    "tkw_clips": int(selected.ecotype_counts.get("TKW", 0)),
                }
            )
    return repairs


def summarize_shards(
    source_rows: list[dict[str, str]],
    supplemental_rows: list[dict[str, str]],
    old_summary: list[dict[str, str]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in source_rows:
        records.append(
            {
                "shard": clean(row.get("planned_shard_id")),
                "group": clean(row.get("leakage_group_id")),
                "provider": clean(row.get("Provider")),
                "dataset": clean(row.get("Dataset")),
                "clips": integer(row, "planned_clip_count"),
                "source_bytes": integer(row, "source_size_bytes"),
                "remote": int(clean(row.get("extraction_mode")).casefold() == "remote_seek"),
                "labels": Counter({label: integer(row, f"count_{label}") for label in SOURCE_LABELS}),
                "ecotypes": Counter(
                    {ecotype: integer(row, f"count_ecotype_{ecotype}") for ecotype in ECOTYPES}
                ),
            }
        )
    for row in supplemental_rows:
        label = clean(row.get("model_source_label"))
        ecotype = clean(row.get("clean_ecotype"))
        records.append(
            {
                "shard": clean(row.get("planned_shard_id")),
                "group": clean(row.get("session_group_id")),
                "provider": "OrcaSound",
                "dataset": clean(row.get("Dataset")),
                "clips": 1,
                "source_bytes": 0,
                "remote": 0,
                "labels": Counter({label: 1}),
                "ecotypes": Counter({ecotype: 1}) if ecotype else Counter(),
            }
        )

    result: list[dict[str, Any]] = []
    for original in old_summary:
        shard_id = clean(original.get("shard_id"))
        values = [record for record in records if record["shard"] == shard_id]
        labels: Counter[str] = Counter()
        ecotypes: Counter[str] = Counter()
        providers: Counter[str] = Counter()
        domains: Counter[str] = Counter()
        for record in values:
            labels.update(record["labels"])
            ecotypes.update(record["ecotypes"])
            providers[record["provider"]] += record["clips"]
            domains[f"{record['provider']}/{record['dataset']}"] += record["clips"]
        clips = sum(record["clips"] for record in values)
        row: dict[str, Any] = dict(original)
        row.update(
            {
                "planned_clips": clips,
                "estimated_output_bytes": clips * 100_000,
                "estimated_output_gb": f"{clips * 100_000 / 1024**3:.6f}",
                "source_size_bytes": sum(record["source_bytes"] for record in values),
                "remote_source_count": sum(record["remote"] for record in values),
                "group_count": len({record["group"] for record in values}),
                "source_or_clip_count": len(values),
                "provider_clip_counts_json": json.dumps(dict(sorted(providers.items()))),
                "domain_clip_counts_json": json.dumps(dict(sorted(domains.items()))),
            }
        )
        for label in SOURCE_LABELS:
            row[f"count_{label}"] = labels[label]
        for ecotype in ECOTYPES:
            row[f"count_ecotype_{ecotype}"] = ecotypes[ecotype]
        result.append(row)
    return result


def changed_row(
    kind: str, identifier: str, old_split: str, new_split: str, old_shard: str, new_shard: str
) -> dict[str, str]:
    return {
        "kind": kind,
        "identifier": identifier,
        "old_split": old_split,
        "new_split": new_split,
        "old_shard_id": old_shard,
        "new_shard_id": new_shard,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-plan-dir", type=Path, required=True)
    parser.add_argument("--output-plan-dir", type=Path, required=True)
    parser.add_argument(
        "--orcasound-candidates-csv",
        type=Path,
        help=(
            "Optional podsai_training_candidates.csv used only to enrich the "
            "60-second manifests with descriptions and original node metadata."
        ),
    )
    parser.add_argument(
        "--supplemental-omissions-csv",
        type=Path,
        help="Optional repack_supplemental_omissions.csv from the first V3 build.",
    )
    parser.add_argument(
        "--exclude-supplemental-clip-id",
        action="append",
        default=[],
        help="Additional physically missing supplemental clip_id; may be repeated.",
    )
    parser.add_argument("--seed", type=int, default=401)
    # Match the audited balanced-policy search so the expected DCLDE
    # Orcasound source counts remain reproducible (82 validation / 74 test).
    parser.add_argument("--split-search-trials", type=int, default=1_000)
    parser.add_argument("--minimum-hw-clips-per-heldout-split", type=int, default=4)
    parser.add_argument("--minimum-tkw-clips-per-heldout-split", type=int, default=4)
    parser.add_argument("--minimum-hw-sessions-per-heldout-split", type=int, default=2)
    parser.add_argument("--minimum-tkw-sessions-per-heldout-split", type=int, default=2)
    parser.add_argument("--minimum-hw-clips-train", type=int, default=8)
    parser.add_argument("--minimum-tkw-clips-train", type=int, default=8)
    parser.add_argument("--minimum-hw-sessions-train", type=int, default=2)
    parser.add_argument("--minimum-tkw-sessions-train", type=int, default=2)
    parser.add_argument(
        "--supplemental-train-fraction",
        type=float,
        default=0.20,
        help="Session-group fraction of supplemental Orcasound HW/TKW assigned to train.",
    )
    parser.add_argument(
        "--supplemental-validation-fraction",
        type=float,
        default=0.50,
        help="Session-group fraction of supplemental Orcasound HW/TKW assigned to validation.",
    )
    parser.add_argument(
        "--supplemental-test-fraction",
        type=float,
        default=0.30,
        help="Session-group fraction of supplemental Orcasound HW/TKW assigned to test.",
    )
    parser.add_argument(
        "--prefer-larger-validation-60s",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "If the non-overlapping Orcasound test inventory is larger than "
            "validation, swap all Orcasound validation/test group assignments."
        ),
    )
    args = parser.parse_args()
    supplemental_fractions = (
        args.supplemental_train_fraction,
        args.supplemental_validation_fraction,
        args.supplemental_test_fraction,
    )
    if any(value < 0 for value in supplemental_fractions):
        parser.error("Supplemental split fractions must be nonnegative")
    if not math.isclose(sum(supplemental_fractions), 1.0, abs_tol=1e-9):
        parser.error("Supplemental train/validation/test fractions must sum to 1")

    input_dir = args.input_plan_dir.expanduser().resolve()
    output_dir = args.output_plan_dir.expanduser().resolve()
    source_path = input_dir / "v3_source_split_assignments.csv"
    supplemental_path = input_dir / "v3_orcasound_training_clip_assignments.csv"
    shard_path = input_dir / "v3_shard_summary.csv"
    source_rows = read_csv(source_path)
    supplemental_rows = read_csv(supplemental_path)
    shard_rows = read_csv(shard_path)
    candidate_rows = (
        read_csv(args.orcasound_candidates_csv.expanduser().resolve())
        if args.orcasound_candidates_csv
        else []
    )
    excluded_clip_ids = set(KNOWN_MISSING_SUPPLEMENTAL_CLIP_IDS)
    excluded_clip_ids.update(clean(value) for value in args.exclude_supplemental_clip_id)
    if args.supplemental_omissions_csv:
        for row in read_csv(args.supplemental_omissions_csv.expanduser().resolve()):
            clip_id = clean(row.get("clip_id"))
            if clip_id:
                excluded_clip_ids.add(clip_id)
    omitted_supplemental = [
        row for row in supplemental_rows if clean(row.get("clip_id")) in excluded_clip_ids
    ]
    supplemental_rows = [
        row for row in supplemental_rows if clean(row.get("clip_id")) not in excluded_clip_ids
    ]
    old_source = {clean(row.get("source_recording_id")): dict(row) for row in source_rows}
    old_supplemental = {clean(row.get("clip_id")): dict(row) for row in supplemental_rows}

    dclde_groups = dclde_orcasound_groups(source_rows)
    dclde_assignments = assign_group_splits(
        dclde_groups,
        seed=args.seed,
        trials=args.split_search_trials,
        train_fraction=0.8,
        validation_fraction=0.1,
        test_fraction=0.1,
        orcasound_policy="balanced",
    )
    for row in source_rows:
        if clean(row.get("Provider")).casefold() != "orcasound":
            continue
        split = dclde_assignments[clean(row.get("leakage_group_id"))]
        row["proposed_split"] = split
        row["planned_shard_id"] = SPLIT_SHARD[split]

    eligible_session_ids = {
        clean(row.get("session_group_id"))
        for row in supplemental_rows
        if clean(row.get("planned_shard_id")) == "train_00"
        and (
            clean(row.get("model_source_label")) == "HW"
            or clean(row.get("clean_ecotype")) == "TKW"
        )
    }
    selected_supplemental = [
        row for row in supplemental_rows
        if clean(row.get("session_group_id")) in eligible_session_ids
    ]
    supplemental_groups = make_orcasound_training_groups(selected_supplemental)
    supplemental_assignments = assign_group_splits(
        supplemental_groups,
        seed=args.seed + 1,
        trials=args.split_search_trials,
        train_fraction=args.supplemental_train_fraction,
        validation_fraction=args.supplemental_validation_fraction,
        test_fraction=args.supplemental_test_fraction,
        orcasound_policy="balanced",
    )
    training_reservations = reserve_supplemental_training_groups(
        supplemental_groups,
        supplemental_assignments,
        minimum_train_hw_clips=args.minimum_hw_clips_train,
        minimum_train_tkw_clips=args.minimum_tkw_clips_train,
        minimum_train_hw_sessions=args.minimum_hw_sessions_train,
        minimum_train_tkw_sessions=args.minimum_tkw_sessions_train,
        minimum_heldout_hw_clips=args.minimum_hw_clips_per_heldout_split,
        minimum_heldout_tkw_clips=args.minimum_tkw_clips_per_heldout_split,
        minimum_heldout_hw_sessions=args.minimum_hw_sessions_per_heldout_split,
        minimum_heldout_tkw_sessions=args.minimum_tkw_sessions_per_heldout_split,
    )
    for row in supplemental_rows:
        session_id = clean(row.get("session_group_id"))
        if session_id not in supplemental_assignments:
            continue
        split = supplemental_assignments[session_id]
        row["proposed_split"] = split
        row["planned_shard_id"] = SPLIT_SHARD[split]

    heldout_swapped = False
    if args.prefer_larger_validation_60s:
        provisional_manifests, _, _ = build_60s_manifests(
            source_rows, supplemental_rows, candidate_rows
        )
        if len(provisional_manifests["validation"]) < len(provisional_manifests["test"]):
            swap = {"validation": "test", "test": "validation"}
            for row in source_rows:
                if clean(row.get("Provider")).casefold() != "orcasound":
                    continue
                split = clean(row.get("proposed_split"))
                if split in swap:
                    row["proposed_split"] = swap[split]
                    row["planned_shard_id"] = SPLIT_SHARD[swap[split]]
            for row in supplemental_rows:
                split = clean(row.get("proposed_split"))
                if split in swap:
                    row["proposed_split"] = swap[split]
                    row["planned_shard_id"] = SPLIT_SHARD[swap[split]]
            heldout_swapped = True

    changes: list[dict[str, str]] = []
    for row in source_rows:
        identifier = clean(row.get("source_recording_id"))
        old = old_source[identifier]
        if clean(old.get("planned_shard_id")) != clean(row.get("planned_shard_id")):
            changes.append(
                changed_row(
                    "dclde_source",
                    identifier,
                    clean(old.get("proposed_split")),
                    clean(row.get("proposed_split")),
                    clean(old.get("planned_shard_id")),
                    clean(row.get("planned_shard_id")),
                )
            )
    for row in supplemental_rows:
        identifier = clean(row.get("clip_id"))
        old = old_supplemental[identifier]
        if clean(old.get("planned_shard_id")) != clean(row.get("planned_shard_id")):
            changes.append(
                changed_row(
                    "supplemental_clip",
                    identifier,
                    clean(old.get("proposed_split")),
                    clean(row.get("proposed_split")),
                    clean(old.get("planned_shard_id")),
                    clean(row.get("planned_shard_id")),
                )
            )
    touched = {
        shard
        for row in changes
        for shard in (row["old_shard_id"], row["new_shard_id"])
    }
    unexpected = touched.difference(AFFECTED_SHARDS)
    if unexpected:
        raise RuntimeError(f"Localized plan touched forbidden shards: {sorted(unexpected)}")

    physical_heldout_checks: list[dict[str, Any]] = []
    for split in ("validation", "test"):
        rows = [row for row in supplemental_rows if clean(row.get("proposed_split")) == split]
        hw = [row for row in rows if clean(row.get("model_source_label")) == "HW"]
        tkw = [row for row in rows if clean(row.get("clean_ecotype")) == "TKW"]
        check = {
            "split": split,
            "hw_clips": len(hw),
            "hw_sessions": len({clean(row.get("session_group_id")) for row in hw}),
            "tkw_clips": len(tkw),
            "tkw_sessions": len({clean(row.get("session_group_id")) for row in tkw}),
        }
        physical_heldout_checks.append(check)

    training_stats = supplemental_class_stats(
        supplemental_groups, supplemental_assignments
    )["train"]
    physical_training_check = {
        "split": "train",
        **training_stats,
        "minimum_hw_clips": args.minimum_hw_clips_train,
        "minimum_hw_sessions": args.minimum_hw_sessions_train,
        "minimum_tkw_clips": args.minimum_tkw_clips_train,
        "minimum_tkw_sessions": args.minimum_tkw_sessions_train,
    }
    if (
        training_stats["hw_clips"] < args.minimum_hw_clips_train
        or training_stats["hw_sessions"] < args.minimum_hw_sessions_train
        or training_stats["tkw_clips"] < args.minimum_tkw_clips_train
        or training_stats["tkw_sessions"] < args.minimum_tkw_sessions_train
    ):
        raise RuntimeError(
            "Insufficient physical Orcasound HW/TKW training coverage: "
            f"{physical_training_check}"
        )

    manifests, eval_rows, overlap_rejections = build_60s_manifests(
        source_rows, supplemental_rows, candidate_rows
    )
    heldout_checks: list[dict[str, Any]] = []
    for split in ("validation", "test"):
        rows = [row for row in eval_rows if row["split"] == split]
        hw = [row for row in rows if row["Category"] == "humpback"]
        tkw = [row for row in rows if row["Category"] == "transient"]
        check = {
            "split": split,
            "total_60s_windows": len(rows),
            "dclde_60s_windows": sum(row["source_kind"] == "dclde_full_recording" for row in rows),
            "supplemental_60s_windows": sum(
                row["source_kind"] == "orcasound_event_centered" for row in rows
            ),
            "resident_60s_windows": sum(row["Category"] == "resident" for row in rows),
            "background_60s_windows": sum(
                row["Category"] == "other/background" for row in rows
            ),
            "hw_60s_windows": len(hw),
            "hw_sessions": len({row["session_group_id"] for row in hw}),
            "tkw_60s_windows": len(tkw),
            "tkw_sessions": len({row["session_group_id"] for row in tkw}),
        }
        heldout_checks.append(check)
        if (
            check["hw_60s_windows"] < args.minimum_hw_clips_per_heldout_split
            or check["tkw_60s_windows"] < args.minimum_tkw_clips_per_heldout_split
            or check["hw_sessions"] < args.minimum_hw_sessions_per_heldout_split
            or check["tkw_sessions"] < args.minimum_tkw_sessions_per_heldout_split
        ):
            raise RuntimeError(f"Insufficient non-overlapping Orcasound 60s coverage: {check}")

    updated_shards = summarize_shards(source_rows, supplemental_rows, shard_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / source_path.name, source_rows)
    write_csv(output_dir / supplemental_path.name, supplemental_rows)
    write_csv(output_dir / shard_path.name, updated_shards)
    write_csv(output_dir / "v3_orcasound_rebalance_changes.csv", changes)
    write_csv(
        output_dir / "v3_orcasound_training_reservations.csv",
        training_reservations,
    )
    write_csv(output_dir / "v3_orcasound_rebalance_omitted_supplemental.csv", omitted_supplemental)
    write_csv(output_dir / "v3_orcasound_60s_validation_manifest.csv", manifests["validation"])
    write_csv(output_dir / "v3_orcasound_60s_test_manifest.csv", manifests["test"])
    write_csv(output_dir / "v3_orcasound_60s_selection_audit.csv", eval_rows)
    write_csv(output_dir / "v3_orcasound_60s_overlap_rejections.csv", overlap_rejections)
    write_csv(
        output_dir / "v3_orcasound_rebalance_physical_heldout_checks.csv",
        physical_heldout_checks,
    )
    write_csv(
        output_dir / "v3_orcasound_rebalance_physical_training_check.csv",
        [physical_training_check],
    )
    write_csv(output_dir / "v3_orcasound_rebalance_heldout_checks.csv", heldout_checks)
    summary = {
        "affected_shards": sorted(AFFECTED_SHARDS),
        "touched_shards": sorted(touched),
        "changed_dclde_sources": sum(row["kind"] == "dclde_source" for row in changes),
        "changed_supplemental_clips": sum(row["kind"] == "supplemental_clip" for row in changes),
        "dclde_orcasound_groups": len(dclde_groups),
        "supplemental_hw_tkw_groups": len(supplemental_groups),
        "supplemental_split_fractions": {
            "train": args.supplemental_train_fraction,
            "validation": args.supplemental_validation_fraction,
            "test": args.supplemental_test_fraction,
        },
        "supplemental_hw_tkw_groups_by_split": dict(
            sorted(Counter(supplemental_assignments.values()).items())
        ),
        "supplemental_training_reservations": training_reservations,
        "physical_training_check": physical_training_check,
        "omitted_supplemental_clip_ids": sorted(
            clean(row.get("clip_id")) for row in omitted_supplemental
        ),
        "overlapping_60s_candidates_rejected": len(overlap_rejections),
        "validation_test_assignments_swapped": heldout_swapped,
        "physical_heldout_checks": physical_heldout_checks,
        "heldout_checks": heldout_checks,
    }
    (output_dir / "v3_orcasound_rebalance_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("Localized Multispecies Cetacean V3 Orcasound rebalance")
    print(f"  Changed DCLDE sources:       {summary['changed_dclde_sources']:,}")
    print(f"  Changed supplemental clips: {summary['changed_supplemental_clips']:,}")
    print(f"  Touched shards:             {', '.join(sorted(touched))}")
    print(
        "  train supplemental coverage: "
        f"HW={training_stats['hw_clips']}/{training_stats['hw_sessions']} sessions; "
        f"TKW={training_stats['tkw_clips']}/{training_stats['tkw_sessions']} sessions"
    )
    for check in heldout_checks:
        print(
            f"  {check['split']} 60s: total={check['total_60s_windows']}; "
            f"DCLDE={check['dclde_60s_windows']}; supplemental={check['supplemental_60s_windows']}; "
            f"resident={check['resident_60s_windows']}; background={check['background_60s_windows']}; "
            f"HW={check['hw_60s_windows']}/{check['hw_sessions']} sessions; "
            f"TKW={check['tkw_60s_windows']}/{check['tkw_sessions']} sessions"
        )
    print(f"  Overlap candidates rejected: {len(overlap_rejections):,}")
    print(f"  Validation/test groups swapped: {heldout_swapped}")
    print(f"  Output plan:                {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
