#!/usr/bin/env python3
"""Create a download_wavs-compatible DCLDE manifest for the reserved test split.

The script filters an existing DCLDE download manifest rather than rebuilding
timestamps, labels, or URIs.  Test recording identities can come from one or
more explicit CSV files and/or from builder-created shard manifests discovered
below a data root.  Repeated three-second clips are collapsed to their source
recording before the download manifest is filtered.

By default only Orcasound rows in the test inventory are considered because the
PODS-AI DCLDE download manifest contains complete Orcasound recordings.  The
result can be passed directly to ``download_wavs.py --dclde-manifest``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from urllib.parse import unquote, urlparse


RECORDING_FIELDS = (
    "source_recording_id",
    "Soundfile",
    "soundfile",
    "source_soundfile",
    "source_file",
    "source_audio_path",
    "source_uri",
    "URI",
    "uri",
)
PROVIDER_FIELDS = ("Provider", "provider")
SPLIT_FIELDS = ("split", "Split")
SOURCE_PATTERN = re.compile(r"(?:^|;)\s*source=([^;]+)", re.IGNORECASE)


def clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def canonical_recording(value: Any) -> str:
    """Normalize a URI, path, or compound recording ID to a comparable stem."""
    text = unquote(clean(value)).replace("\\", "/")
    if not text:
        return ""
    if "://" in text:
        text = urlparse(text).path
    if "|" in text:
        text = text.rsplit("|", 1)[-1]
    name = PurePosixPath(text).name
    stem = Path(name).stem
    return re.sub(r"[^a-z0-9]+", "", stem.casefold())


def first_value(row: dict[str, str], names: Iterable[str]) -> str:
    return next((clean(row.get(name)) for name in names if clean(row.get(name))), "")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dclde-manifest",
        type=Path,
        default=Path("output/csv/dclde_60s_samples.csv"),
        help="Existing download_wavs-compatible DCLDE manifest to filter.",
    )
    parser.add_argument(
        "--test-split-manifest",
        type=Path,
        action="append",
        default=[],
        help=(
            "CSV containing reserved test rows; repeatable. Accepts the Colab "
            "manifest exported by the tuner, a shard manifest, or a source plan."
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        action="append",
        default=[],
        help="Root recursively searched for --shard-manifest-name; repeatable.",
    )
    parser.add_argument(
        "--shard-manifest-name",
        default="multispecies_cetacean_manifest.csv",
    )
    parser.add_argument(
        "--provider",
        default="OrcaSound",
        help="Provider selected from the test inventory (default: OrcaSound).",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("output/csv/dclde_test_60s_samples.csv"),
    )
    parser.add_argument(
        "--audit-csv",
        type=Path,
        help="Optional output path for the source-recording matching audit.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        help="Optional output path for a machine-readable summary.",
    )
    parser.add_argument(
        "--require-all-selected-recordings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail if any selected provider/test recording is absent from the base manifest.",
    )
    args = parser.parse_args()
    if not args.test_split_manifest and not args.data_root:
        parser.error("Provide --test-split-manifest and/or --data-root")
    return args


def discover_inventory_manifests(args: argparse.Namespace) -> list[Path]:
    paths = {path.expanduser().resolve() for path in args.test_split_manifest}
    for root_value in args.data_root:
        root = root_value.expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        paths.update(path.resolve() for path in root.rglob(args.shard_manifest_name))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Test inventory files not found: {missing}")
    return sorted(paths)


def is_selected_test_row(row: dict[str, str], provider: str) -> bool:
    split = first_value(row, SPLIT_FIELDS)
    if split and split.casefold() != "test":
        return False
    observed_provider = first_value(row, PROVIDER_FIELDS)
    if provider and observed_provider and observed_provider.casefold() != provider.casefold():
        return False
    return True


def recording_value(row: dict[str, str]) -> str:
    return first_value(row, RECORDING_FIELDS)


def load_test_recordings(
    manifests: list[Path], provider: str
) -> tuple[dict[str, dict[str, str]], int]:
    """Return unique canonical test recordings and representative source data."""
    recordings: dict[str, dict[str, str]] = {}
    selected_rows = 0
    for manifest in manifests:
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"Manifest has no header: {manifest}")
            for row_number, row in enumerate(reader, start=2):
                if not is_selected_test_row(row, provider):
                    continue
                selected_rows += 1
                raw_recording = recording_value(row)
                key = canonical_recording(raw_recording)
                if not key:
                    raise ValueError(
                        f"Could not identify source recording in {manifest}:{row_number}; "
                        f"expected one of {RECORDING_FIELDS}"
                    )
                candidate = {
                    "recording_key": key,
                    "source_recording": raw_recording,
                    "provider": first_value(row, PROVIDER_FIELDS),
                    "dataset": clean(row.get("Dataset") or row.get("dataset")),
                    "inventory_manifest": str(manifest),
                }
                previous = recordings.setdefault(key, candidate)
                if canonical_recording(previous["source_recording"]) != key:
                    raise RuntimeError(f"Internal recording-key collision for {key}")
    if not recordings:
        raise ValueError(
            f"No test recordings for provider {provider!r} were found in: {manifests}"
        )
    return recordings, selected_rows


def base_row_recording(row: dict[str, str]) -> tuple[str, str]:
    uri = clean(row.get("URI") or row.get("uri"))
    description = clean(row.get("Description") or row.get("description"))
    match = SOURCE_PATTERN.search(description)
    source = clean(match.group(1)) if match else ""
    raw = source or uri or clean(row.get("NodeName"))
    return canonical_recording(raw), raw


def load_base_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    with resolved.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    required = {"Category", "NodeName", "URI"}
    missing = required.difference(fieldnames)
    if missing:
        raise ValueError(
            f"{resolved} is not a download_wavs DCLDE manifest; missing {sorted(missing)}"
        )
    if "StartTimestamp" not in fieldnames and "Timestamp" not in fieldnames:
        raise ValueError(f"{resolved} lacks StartTimestamp/Timestamp")
    return fieldnames, rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    inventory_manifests = discover_inventory_manifests(args)
    test_recordings, selected_clip_rows = load_test_recordings(
        inventory_manifests, args.provider
    )
    fieldnames, base_rows = load_base_manifest(args.base_dclde_manifest)

    base_by_key: dict[str, list[tuple[int, dict[str, str], str]]] = {}
    for index, row in enumerate(base_rows, start=2):
        key, raw = base_row_recording(row)
        if not key:
            raise ValueError(
                f"Could not identify recording in base manifest row {index}: {row}"
            )
        base_by_key.setdefault(key, []).append((index, row, raw))

    duplicate_base_keys = {
        key: values for key, values in base_by_key.items() if len(values) > 1
    }
    if duplicate_base_keys:
        examples = list(duplicate_base_keys)[:10]
        raise ValueError(
            "The base manifest contains duplicate source recordings after normalization: "
            f"{examples}"
        )

    output_rows: list[dict[str, str]] = []
    audit_rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for key, inventory in sorted(test_recordings.items()):
        match = base_by_key.get(key)
        if not match:
            missing.append(inventory["source_recording"])
            audit_rows.append({**inventory, "matched": False, "base_manifest_row": ""})
            continue
        row_number, row, base_recording = match[0]
        output_rows.append(row)
        audit_rows.append(
            {
                **inventory,
                "matched": True,
                "base_manifest_row": row_number,
                "base_recording": base_recording,
                "category": clean(row.get("Category")),
                "uri": clean(row.get("URI")),
            }
        )

    if missing and args.require_all_selected_recordings:
        preview = "\n  ".join(missing[:20])
        raise RuntimeError(
            f"{len(missing):,} selected test recordings are absent from the base "
            f"DCLDE manifest. First unmatched values:\n  {preview}\n"
            "Use --no-require-all-selected-recordings only after reviewing the audit."
        )
    if not output_rows:
        raise RuntimeError("No base DCLDE rows matched the reserved test inventory")

    output_path = args.output_manifest.expanduser().resolve()
    write_csv(output_path, fieldnames, output_rows)
    audit_path = (
        args.audit_csv.expanduser().resolve()
        if args.audit_csv is not None
        else output_path.with_name(output_path.stem + "_audit.csv")
    )
    audit_fields = list(
        dict.fromkeys(
            key for row in audit_rows for key in row
        )
    )
    write_csv(audit_path, audit_fields, audit_rows)

    categories: dict[str, int] = {}
    for row in output_rows:
        category = clean(row.get("Category"))
        categories[category] = categories.get(category, 0) + 1
    summary = {
        "base_dclde_manifest": str(args.base_dclde_manifest.expanduser().resolve()),
        "inventory_manifests": [str(path) for path in inventory_manifests],
        "selected_provider": args.provider,
        "selected_test_clip_rows": selected_clip_rows,
        "unique_selected_test_recordings": len(test_recordings),
        "matched_download_recordings": len(output_rows),
        "unmatched_selected_recordings": len(missing),
        "category_counts": dict(sorted(categories.items())),
        "output_manifest": str(output_path),
        "audit_csv": str(audit_path),
    }
    summary_path = (
        args.summary_json.expanduser().resolve()
        if args.summary_json is not None
        else output_path.with_name(output_path.stem + "_summary.json")
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nReserved DCLDE test download manifest")
    print(f"Inventory CSVs:                 {len(inventory_manifests):,}")
    print(f"Selected test clip rows:        {selected_clip_rows:,}")
    print(f"Unique selected recordings:     {len(test_recordings):,}")
    print(f"Matched download recordings:    {len(output_rows):,}")
    print(f"Unmatched selected recordings:  {len(missing):,}")
    print(f"Categories:                     {dict(sorted(categories.items()))}")
    print(f"Output manifest:                {output_path}")
    print(f"Matching audit:                 {audit_path}")
    print(f"Summary:                        {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
