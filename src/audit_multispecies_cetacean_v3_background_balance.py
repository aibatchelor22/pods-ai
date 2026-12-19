#!/usr/bin/env python3
"""Audit V3 training background coverage by provider and provider/dataset.

The audit is read-only. It discovers physical Multispecies Cetacean V3 shard
manifests, selects one split, and compares true extracted background windows
(``clip_kind=background``) with annotated whale windows (KW or HW). Annotated
Abiotic confounders and UndBio examples are reported separately and never
counted as ambient background.

The provider-level deficit is authoritative: by default every provider should
have at least one true background clip per annotated whale clip. Domain-level
rows are diagnostic so that later candidate selection can distribute new
background across deployments without requiring every individual deployment
to reach 1:1 independently.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


MANIFEST_NAME = "multispecies_cetacean_manifest.csv"
DEFAULT_DATASET_REGEX = (
    r"^[^/]+/multispecies-cetacean-v3-"
    r"(?:train|validation|test)-[0-9]+$"
)
WHALE_LABELS = frozenset({"KW", "HW"})


def clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.casefold() in {"", "nan", "none", "null", "na", "n/a"} else text


def bool_value(value: Any) -> bool:
    return clean(value).casefold() in {"1", "true", "yes", "y", "on"}


def read_csv(path: Path) -> list[dict[str, str]]:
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


def manifest_dataset_id(rows: Sequence[Mapping[str, str]], manifest: Path) -> str:
    identifiers = {
        clean(row.get("kaggle_dataset_id"))
        for row in rows
        if clean(row.get("kaggle_dataset_id"))
    }
    if len(identifiers) == 1:
        return next(iter(identifiers))
    if not identifiers:
        raise ValueError(f"Manifest has no kaggle_dataset_id values: {manifest}")
    raise ValueError(
        f"Manifest contains multiple kaggle_dataset_id values: {manifest}: "
        f"{sorted(identifiers)}"
    )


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


def normalized_clip_kind(row: Mapping[str, str]) -> str:
    value = clean(row.get("clip_kind")).casefold()
    if value:
        return value
    clip_id = clean(row.get("clip_id")).casefold()
    if clip_id.startswith("ann_") or clip_id.startswith("podsai_"):
        return "annotated"
    return "unknown"


def row_category(row: Mapping[str, str]) -> str:
    kind = normalized_clip_kind(row)
    label = clean(row.get("model_source_label"))
    if kind == "background":
        return "background"
    if kind == "annotated" and label == "KW":
        return "annotated_kw"
    if kind == "annotated" and label == "HW":
        return "annotated_hw"
    if kind == "annotated" and label == "Abiotic":
        return "annotated_abiotic"
    if kind == "annotated" and label == "UndBio":
        return "annotated_undbio"
    return "other"


def summarize_group(
    key_values: Mapping[str, str],
    rows: Sequence[Mapping[str, str]],
    *,
    minimum_ratio: float,
    clip_seconds: float,
    authoritative: bool,
) -> dict[str, Any]:
    categories = Counter(row_category(row) for row in rows)
    ecotypes = Counter(clean(row.get("clean_ecotype")) for row in rows)
    whale = categories["annotated_kw"] + categories["annotated_hw"]
    background = categories["background"]
    target = int(math.ceil(whale * minimum_ratio))
    deficit = max(0, target - background)
    ratio = background / whale if whale else None
    source_recordings = {
        clean(row.get("source_recording_id"))
        for row in rows
        if clean(row.get("source_recording_id"))
    }
    result: dict[str, Any] = dict(key_values)
    result.update(
        {
            "target_is_authoritative": str(authoritative),
            "total_clips": len(rows),
            "source_recordings": len(source_recordings),
            "annotated_whale_clips": whale,
            "annotated_kw_clips": categories["annotated_kw"],
            "annotated_hw_clips": categories["annotated_hw"],
            "background_clips": background,
            "annotated_abiotic_clips": categories["annotated_abiotic"],
            "annotated_undbio_clips": categories["annotated_undbio"],
            "other_clips": categories["other"],
            "ecotype_NRKW": ecotypes["NRKW"],
            "ecotype_SRKW": ecotypes["SRKW"],
            "ecotype_OKW": ecotypes["OKW"],
            "ecotype_SAR": ecotypes["SAR"],
            "ecotype_TKW": ecotypes["TKW"],
            "minimum_background_to_whale_ratio": minimum_ratio,
            "observed_background_to_whale_ratio": (
                f"{ratio:.6f}" if ratio is not None else ""
            ),
            "target_background_clips": target,
            "additional_background_clips_needed": deficit,
            "background_surplus_clips": max(0, background - target),
            "whale_hours": f"{whale * clip_seconds / 3600.0:.6f}",
            "background_hours": f"{background * clip_seconds / 3600.0:.6f}",
            "additional_background_hours_needed": (
                f"{deficit * clip_seconds / 3600.0:.6f}"
            ),
        }
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        action="append",
        default=None,
        help="Root searched recursively for V3 manifests; repeatable.",
    )
    parser.add_argument("--manifest-name", default=MANIFEST_NAME)
    parser.add_argument("--input-dataset-id-regex", default=DEFAULT_DATASET_REGEX)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--exclude-remote-data",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Exclude rows marked remote_seek, matching the no-remote baseline.",
    )
    parser.add_argument(
        "--minimum-background-to-whale-ratio",
        type=float,
        default=1.0,
    )
    parser.add_argument("--clip-seconds", type=float, default=3.0)
    parser.add_argument("--require-dataset-count", type=int, default=7)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/kaggle/working/multispecies_cetacean_v3_background_balance_audit"),
    )
    args = parser.parse_args()
    if args.minimum_background_to_whale_ratio < 0:
        parser.error("--minimum-background-to-whale-ratio must be nonnegative")
    if args.clip_seconds <= 0:
        parser.error("--clip-seconds must be positive")
    if args.require_dataset_count < 0:
        parser.error("--require-dataset-count must be nonnegative")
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
            f"Expected {args.require_dataset_count} V3 datasets, discovered "
            f"{len(dataset_ids)}: {sorted(dataset_ids)}"
        )
    if not accepted:
        raise RuntimeError("No V3 manifests matched the dataset filter")

    selected_rows: list[dict[str, str]] = []
    clip_ids: set[str] = set()
    duplicate_ids: list[str] = []
    remote_excluded = 0
    provenance: list[dict[str, Any]] = []
    for manifest, dataset_id, rows in accepted:
        selected_from_manifest = 0
        remote_from_manifest = 0
        for row in rows:
            if clean(row.get("split")).casefold() != args.split.casefold():
                continue
            clip_id = clean(row.get("clip_id"))
            if not clip_id:
                raise ValueError(f"Missing clip_id in {manifest}")
            if clip_id in clip_ids:
                duplicate_ids.append(clip_id)
                continue
            clip_ids.add(clip_id)
            if args.exclude_remote_data and is_remote(row):
                remote_excluded += 1
                remote_from_manifest += 1
                continue
            enriched = dict(row)
            enriched["audit_dataset_id"] = dataset_id
            enriched["audit_manifest_path"] = str(manifest)
            selected_rows.append(enriched)
            selected_from_manifest += 1
        provenance.append(
            {
                "kaggle_dataset_id": dataset_id,
                "manifest_path": str(manifest),
                "manifest_rows": len(rows),
                "selected_split_rows": selected_from_manifest,
                "remote_rows_excluded": remote_from_manifest,
            }
        )
    if duplicate_ids:
        raise RuntimeError(
            f"Duplicate clip IDs across accepted V3 manifests: "
            f"{len(duplicate_ids):,}; examples={duplicate_ids[:10]}"
        )
    if not selected_rows:
        raise RuntimeError(f"No rows remained for split {args.split!r}")

    by_provider: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_domain: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    by_shard: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in selected_rows:
        provider = clean(row.get("Provider")) or "unknown"
        dataset = clean(row.get("Dataset")) or "unknown"
        shard = clean(row.get("shard_id") or row.get("storage_key")) or "unknown"
        by_provider[provider].append(row)
        by_domain[(provider, dataset)].append(row)
        by_shard[shard].append(row)

    provider_rows = [
        summarize_group(
            {"Provider": provider},
            rows,
            minimum_ratio=args.minimum_background_to_whale_ratio,
            clip_seconds=args.clip_seconds,
            authoritative=True,
        )
        for provider, rows in sorted(by_provider.items())
    ]
    domain_rows = [
        summarize_group(
            {"Provider": provider, "Dataset": dataset},
            rows,
            minimum_ratio=args.minimum_background_to_whale_ratio,
            clip_seconds=args.clip_seconds,
            authoritative=False,
        )
        for (provider, dataset), rows in sorted(by_domain.items())
    ]
    shard_rows = [
        summarize_group(
            {"shard_id": shard},
            rows,
            minimum_ratio=args.minimum_background_to_whale_ratio,
            clip_seconds=args.clip_seconds,
            authoritative=False,
        )
        for shard, rows in sorted(by_shard.items())
    ]
    overall = summarize_group(
        {"scope": "all_providers"},
        selected_rows,
        minimum_ratio=args.minimum_background_to_whale_ratio,
        clip_seconds=args.clip_seconds,
        authoritative=False,
    )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "v3_background_balance_by_provider.csv", provider_rows)
    write_csv(output_dir / "v3_background_balance_by_domain.csv", domain_rows)
    write_csv(output_dir / "v3_background_balance_by_shard.csv", shard_rows)
    write_csv(output_dir / "v3_background_balance_manifest_provenance.csv", provenance)
    write_csv(
        output_dir / "v3_background_balance_integrity_issues.csv",
        [
            {
                "clip_id": clean(row.get("clip_id")),
                "Provider": clean(row.get("Provider")),
                "Dataset": clean(row.get("Dataset")),
                "clip_kind": normalized_clip_kind(row),
                "model_source_label": clean(row.get("model_source_label")),
                "issue": "background_row_has_whale_label",
            }
            for row in selected_rows
            if normalized_clip_kind(row) == "background"
            and clean(row.get("model_source_label")) in WHALE_LABELS
        ],
        fields=(
            "clip_id",
            "Provider",
            "Dataset",
            "clip_kind",
            "model_source_label",
            "issue",
        ),
    )

    provider_deficit = sum(
        int(row["additional_background_clips_needed"])
        for row in provider_rows
    )
    providers_with_deficit = sum(
        int(row["additional_background_clips_needed"]) > 0
        for row in provider_rows
    )
    summary = {
        "split": args.split,
        "exclude_remote_data": args.exclude_remote_data,
        "minimum_background_to_whale_ratio": args.minimum_background_to_whale_ratio,
        "accepted_dataset_ids": sorted(dataset_ids),
        "accepted_dataset_count": len(dataset_ids),
        "selected_rows": len(selected_rows),
        "remote_rows_excluded": remote_excluded,
        "provider_count": len(provider_rows),
        "domain_count": len(domain_rows),
        "providers_with_background_deficit": providers_with_deficit,
        "provider_level_additional_background_clips_needed": provider_deficit,
        "provider_level_additional_background_hours_needed": (
            provider_deficit * args.clip_seconds / 3600.0
        ),
        "overall_counts": overall,
        "skipped_manifest_counts": dict(sorted(skipped.items())),
    }
    (output_dir / "v3_background_balance_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report = [
        "Multispecies Cetacean V3 background-balance audit",
        "",
        f"Split: {args.split}",
        f"Remote data excluded: {args.exclude_remote_data}",
        f"Accepted V3 datasets: {len(dataset_ids)}",
        f"Training clips audited: {len(selected_rows):,}",
        f"Providers: {len(provider_rows):,}",
        f"Provider/dataset domains: {len(domain_rows):,}",
        f"Annotated whale clips: {overall['annotated_whale_clips']:,}",
        f"True background clips: {overall['background_clips']:,}",
        f"Annotated Abiotic clips: {overall['annotated_abiotic_clips']:,}",
        f"Annotated UndBio clips: {overall['annotated_undbio_clips']:,}",
        f"Providers below {args.minimum_background_to_whale_ratio:g}:1: "
        f"{providers_with_deficit:,}/{len(provider_rows):,}",
        f"Additional provider-balanced backgrounds needed: {provider_deficit:,}",
        f"Additional background hours: "
        f"{provider_deficit * args.clip_seconds / 3600.0:.3f}",
        "",
        "Provider deficits:",
    ]
    for row in sorted(
        provider_rows,
        key=lambda value: int(value["additional_background_clips_needed"]),
        reverse=True,
    ):
        report.append(
            f"  {row['Provider']}: whales={int(row['annotated_whale_clips']):,}; "
            f"background={int(row['background_clips']):,}; "
            f"needed={int(row['additional_background_clips_needed']):,}; "
            f"ratio={row['observed_background_to_whale_ratio'] or 'n/a'}"
        )
    (output_dir / "v3_background_balance_report.txt").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )
    print("\n".join(report))
    print(f"\nAudit outputs: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
