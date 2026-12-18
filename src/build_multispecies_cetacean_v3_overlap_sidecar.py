#!/usr/bin/env python3
"""Create an exact-coverage overlap sidecar for physical V3 shards.

Overlap and masking decisions for byte-identical V2 clips are inherited from
the V2 sidecar, while split/provider/domain fields are refreshed from the V3
manifests.  New leak-screened Orcasound supplemental clips receive conservative
``keep`` actions and event groups based on their audited session identifier.
The script recomputes event-group sizes and refuses unknown uncovered clips.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


MANIFEST_NAME = "multispecies_cetacean_manifest.csv"
DEFAULT_V3_REGEX = (
    r"^[^/]+/multispecies-cetacean-v3-(?:train|validation|test)-\d+$"
)
BOOLEAN_AUDIT_FIELDS = (
    "direct_different_label_overlap",
    "near_identical_opposing_label",
    "mixed_label_context",
    "same_label_dense_context",
    "different_label_window_overlap",
    "trigger_target_conflict",
    "direct_different_ecotype_overlap",
    "near_identical_opposing_ecotype",
    "mixed_ecotype_context",
    "long_annotation_over_3s",
    "long_annotation_over_5s",
    "long_annotation_over_10s",
    "long_annotation_over_30s",
    "long_annotation_over_60s",
)


def clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.casefold() in {"", "nan", "none", "null", "na", "n/a"} else text


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(fields), extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_identity(path: Path) -> str:
    parts = path.resolve().parts
    lowered = [part.casefold() for part in parts]
    for index, part in enumerate(lowered[:-3]):
        if part == "input" and lowered[index + 1] == "datasets":
            return f"{parts[index + 2]}/{parts[index + 3]}"
    return ""


def load_old_sidecar(path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        required = {
            "annotation_id",
            "source_recording_id",
            "model_source_label",
            "event_group_id",
            "event_group_size",
            "recommended_source_action",
            "recommended_trigger_action",
            "recommended_ecotype_action",
        }
        missing = required.difference(fields)
        if missing:
            raise ValueError(f"V2 overlap sidecar is missing: {sorted(missing)}")
        result: dict[str, dict[str, str]] = {}
        for row_number, row in enumerate(reader, start=2):
            clip_id = clean(row.get("annotation_id"))
            if not clip_id or clip_id in result:
                raise ValueError(
                    f"Missing or duplicate annotation_id in V2 sidecar row {row_number}"
                )
            result[clip_id] = row
    return result, fields


def discover_v3_annotations(
    roots: Sequence[Path], pattern: re.Pattern[str], manifest_name: str
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    annotations: list[dict[str, str]] = []
    provenance: list[dict[str, Any]] = []
    clip_ids: set[str] = set()
    for manifest in sorted(
        {path.resolve() for root in roots for path in root.rglob(manifest_name)}
    ):
        rows = read_csv(manifest)
        if not rows:
            continue
        row_ids = {
            clean(row.get("kaggle_dataset_id"))
            for row in rows
            if clean(row.get("kaggle_dataset_id"))
        }
        dataset_id = next(iter(row_ids)) if len(row_ids) == 1 else dataset_identity(manifest)
        if not pattern.fullmatch(dataset_id):
            continue
        selected = 0
        for row in rows:
            clip_id = clean(row.get("clip_id"))
            annotated = clean(row.get("clip_kind")).casefold() == "annotated" or clip_id.startswith(
                "ann_"
            )
            if not annotated:
                continue
            if not clip_id or clip_id in clip_ids:
                raise ValueError(f"Missing or duplicate V3 annotated clip_id: {clip_id!r}")
            annotations.append(row)
            clip_ids.add(clip_id)
            selected += 1
        provenance.append(
            {
                "kaggle_dataset_id": dataset_id,
                "manifest_path": str(manifest),
                "manifest_sha256": sha256_file(manifest),
                "manifest_rows": len(rows),
                "annotated_rows": selected,
            }
        )
    if not provenance:
        raise RuntimeError("No physical V3 shard manifests matched the dataset filter")
    return annotations, provenance


def is_supplemental(row: Mapping[str, Any]) -> bool:
    return (
        clean(row.get("original_kaggle_dataset_id")).casefold() == "supplemental"
        or clean(row.get("extraction_mode")).casefold().startswith("supplemental")
        or clean(row.get("clip_id")).startswith("podsai_")
    )


def inherited_row(old: Mapping[str, str], manifest: Mapping[str, str]) -> dict[str, str]:
    clip_id = clean(manifest.get("clip_id"))
    source_id = clean(manifest.get("source_recording_id"))
    source_label = clean(manifest.get("model_source_label"))
    if clean(old.get("source_recording_id")) != source_id:
        raise ValueError(f"Source recording changed for inherited clip {clip_id}")
    if clean(old.get("model_source_label")) != source_label:
        raise ValueError(f"Source label changed for inherited clip {clip_id}")
    result = dict(old)
    result.update(
        {
            "annotation_id": clip_id,
            "source_recording_id": source_id,
            "Provider": clean(manifest.get("Provider")),
            "Dataset": clean(manifest.get("Dataset")),
            "split": clean(manifest.get("split")),
            "model_source_label": source_label,
            "clean_ecotype": clean(manifest.get("clean_ecotype")),
        }
    )
    return result


def supplemental_row(manifest: Mapping[str, str]) -> dict[str, str]:
    clip_id = clean(manifest.get("clip_id"))
    group_id = (
        clean(manifest.get("session_group_id"))
        or clean(manifest.get("source_recording_id"))
        or f"v3supplemental_{clip_id}"
    )
    result = {
        "annotation_id": clip_id,
        "source_recording_id": clean(manifest.get("source_recording_id")) or group_id,
        "Provider": clean(manifest.get("Provider")),
        "Dataset": clean(manifest.get("Dataset")),
        "split": clean(manifest.get("split")),
        "model_source_label": clean(manifest.get("model_source_label")),
        "clean_ecotype": clean(manifest.get("clean_ecotype")),
        "annotation_duration_sec": clean(manifest.get("clip_duration_sec")) or "3.0",
        "event_group_id": group_id,
        "event_group_size": "1",
        "conflicting_source_labels": "",
        "conflicting_ecotypes": "",
        "recommended_source_action": "keep",
        "recommended_trigger_action": "keep",
        "recommended_ecotype_action": "keep",
        "clean_source_evaluation_eligible": "TRUE",
    }
    result.update({field: "FALSE" for field in BOOLEAN_AUDIT_FIELDS})
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, action="append", default=None
    )
    parser.add_argument("--v2-overlap-sidecar", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--manifest-name", default=MANIFEST_NAME)
    parser.add_argument("--input-dataset-id-regex", default=DEFAULT_V3_REGEX)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    roots = [
        path.expanduser().resolve()
        for path in (args.data_root or [Path("/kaggle/input")])
    ]
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)
    old_path = args.v2_overlap_sidecar.expanduser().resolve()
    output_path = args.output_csv.expanduser().resolve()
    old_rows, fields = load_old_sidecar(old_path)
    annotations, provenance = discover_v3_annotations(
        roots,
        re.compile(args.input_dataset_id_regex, re.IGNORECASE),
        args.manifest_name,
    )

    output: list[dict[str, str]] = []
    inherited = 0
    generated = 0
    unknown: list[str] = []
    for manifest_row in annotations:
        clip_id = clean(manifest_row.get("clip_id"))
        if clip_id in old_rows:
            output.append(inherited_row(old_rows[clip_id], manifest_row))
            inherited += 1
        elif is_supplemental(manifest_row):
            output.append(supplemental_row(manifest_row))
            generated += 1
        else:
            unknown.append(clip_id)
    if unknown:
        raise RuntimeError(
            f"{len(unknown)} non-supplemental V3 annotated clips are absent from "
            f"the V2 sidecar. Examples: {unknown[:10]}"
        )

    group_sizes = Counter(clean(row.get("event_group_id")) for row in output)
    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in output:
        group_id = clean(row.get("event_group_id"))
        if not group_id:
            raise ValueError(f"Missing event_group_id for {row.get('annotation_id')}")
        row["event_group_size"] = str(group_sizes[group_id])
        group_splits[group_id].add(clean(row.get("split")))
    crossings = {
        group_id: splits for group_id, splits in group_splits.items() if len(splits) > 1
    }
    if crossings:
        examples = list(crossings.items())[:10]
        raise RuntimeError(f"Event groups cross V3 splits: {examples}")

    required_fields = [
        "annotation_id",
        "source_recording_id",
        "Provider",
        "Dataset",
        "split",
        "model_source_label",
        "clean_ecotype",
        "annotation_duration_sec",
        "event_group_id",
        "event_group_size",
        *BOOLEAN_AUDIT_FIELDS,
        "conflicting_source_labels",
        "conflicting_ecotypes",
        "recommended_source_action",
        "recommended_trigger_action",
        "recommended_ecotype_action",
        "clean_source_evaluation_eligible",
    ]
    output_fields = list(dict.fromkeys([*fields, *required_fields]))
    output.sort(key=lambda row: (clean(row.get("split")), clean(row.get("annotation_id"))))
    write_csv(output_path, output, output_fields)
    summary = {
        "v3_annotated_clips": len(annotations),
        "sidecar_rows": len(output),
        "inherited_v2_overlap_rows": inherited,
        "generated_supplemental_keep_rows": generated,
        "old_sidecar_rows_not_present_in_v3": len(old_rows) - inherited,
        "event_groups": len(group_sizes),
        "event_group_split_crossings": 0,
        "v2_sidecar": str(old_path),
        "v2_sidecar_sha256": sha256_file(old_path),
        "input_dataset_id_regex": args.input_dataset_id_regex,
        "input_manifests": provenance,
        "output_csv": str(output_path),
        "output_sha256": sha256_file(output_path),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("Multispecies Cetacean V3 overlap sidecar")
    print(f"  V3 annotated clips:       {len(annotations):,}")
    print(f"  Inherited V2 rows:        {inherited:,}")
    print(f"  New supplemental rows:    {generated:,}")
    print(f"  Exact sidecar coverage:   {len(output):,}/{len(annotations):,}")
    print(f"  Event groups crossing:    0")
    print(f"  Output:                    {output_path}")
    print(f"  Summary:                   {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
