#!/usr/bin/env python3
"""Build a leakage-safe, balanced 60-second validation set.

The input annotations, extraction plan, and background plan must come from the
already-created multispecies dataset plan. Only rows assigned to ``validation``
are eligible.
Real continuous audio is extracted from the original public GCS recordings;
independent three-second examples are never concatenated.

The four output categories are compatible with the Orcasound multispecies V2
evaluation scripts:

* ``humpback``: HW annotations
* ``resident``: KW annotations with SRKW ecotype
* ``transient``: KW annotations with TKW ecotype
* ``other/background``: Abiotic or UndBio annotations with no overlapping
  whale annotation in the selected 60-second interval

By default, every eligible Orcasound validation recording is included once for
resident and background. Other providers are sampled only to supply humpback
and transient examples. Candidate whale intervals containing a different whale
category are rejected. Multiple annotations of the same category in one
interval are allowed, but cannot create duplicate full-recording clips.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


OUTPUT_LABELS = ("humpback", "resident", "transient", "other/background")
WHALE_LABELS = frozenset(OUTPUT_LABELS[:3])


def clean(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.casefold() in {"", "nan", "none", "null", "na", "n/a"} else text


def number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def truth_label(row: pd.Series) -> str | None:
    source = clean(row.get("model_source_label")).casefold()
    ecotype = clean(row.get("clean_ecotype")).casefold()
    if source == "hw":
        return "humpback"
    if source == "kw" and ecotype == "srkw":
        return "resident"
    if source == "kw" and ecotype == "tkw":
        return "transient"
    if source in {"abiotic", "undbio"}:
        return "other/background"
    return None


def whale_kind(row: pd.Series) -> str | None:
    """Return a strict whale kind, including untargeted KW as a conflict."""
    source = clean(row.get("model_source_label")).casefold()
    ecotype = clean(row.get("clean_ecotype")).casefold()
    if source == "hw":
        return "humpback"
    if source == "kw":
        if ecotype == "srkw":
            return "resident"
        if ecotype == "tkw":
            return "transient"
        return "other_kw"
    return None


def stable_fraction(seed: int, key: str) -> float:
    digest = hashlib.sha256(f"{seed}|{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64 - 1)


def public_gcs_url(path: str) -> str:
    return "https://storage.googleapis.com/" + urllib.parse.quote(path, safe="/")


def run(command: list[str], retries: int = 1) -> subprocess.CompletedProcess[str]:
    last: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, retries + 1):
        last = subprocess.run(command, text=True, capture_output=True, check=False)
        if last.returncode == 0:
            return last
        if attempt < retries:
            time.sleep(3.0 * attempt)
    assert last is not None
    raise RuntimeError(
        f"Command failed ({last.returncode}): {' '.join(command)}\n"
        f"stdout: {last.stdout[-1500:]}\nstderr: {last.stderr[-4000:]}"
    )


def executable(name: str) -> str:
    resolved = shutil.which(name)
    if resolved:
        return resolved
    raise FileNotFoundError(f"Required executable not found: {name}")


def probe_duration(ffprobe: str, source: str, retries: int) -> float:
    result = run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=duration:format=duration",
            "-of", "json",
            source,
        ],
        retries,
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams") or []
    value = streams[0].get("duration") if streams else None
    if not value:
        value = (payload.get("format") or {}).get("duration")
    duration = number(value)
    if duration is None or duration <= 0:
        raise RuntimeError(f"Could not determine duration for {source}")
    return duration


def extract_wav(
    ffmpeg: str,
    source: str,
    start: float,
    seconds: float,
    sample_rate: int,
    destination: Path,
    retries: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial.wav")
    samples = int(round(seconds * sample_rate))
    command = [
        ffmpeg,
        "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-rw_timeout", "120000000",
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", "5",
        "-ss", f"{start:.6f}",
        "-i", source,
        "-t", f"{seconds:.6f}",
        "-map", "0:a:0",
        "-af", (
            "pan=mono|c0=c0,"
            f"aresample={sample_rate}:resampler=soxr:precision=28,"
            f"apad=whole_len={samples},atrim=end_sample={samples}"
        ),
        "-c:a", "pcm_s16le",
        str(partial),
    ]
    try:
        run(command, retries)
        if not partial.is_file() or partial.stat().st_size <= 44:
            raise RuntimeError(f"FFmpeg did not create valid audio: {partial}")
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def validate_wav(path: Path, sample_rate: int, seconds: float) -> dict[str, Any]:
    try:
        import numpy as np
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Install soundfile before extraction: pip install -q soundfile") from exc
    info = sf.info(str(path))
    expected = int(round(sample_rate * seconds))
    if info.samplerate != sample_rate or info.channels != 1 or info.frames != expected:
        raise RuntimeError(
            f"{path}: expected mono {sample_rate} Hz/{expected} frames, got "
            f"{info.channels} channel(s), {info.samplerate} Hz/{info.frames} frames"
        )
    audio, _ = sf.read(str(path), dtype="float32", always_2d=False)
    rms = float(np.sqrt(np.mean(np.square(audio), dtype=np.float64)))
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    return {
        "output_bytes": int(path.stat().st_size),
        "rms_dbfs": 20.0 * math.log10(max(rms, 1e-12)),
        "peak_dbfs": 20.0 * math.log10(max(peak, 1e-12)),
        "silence_percent": float(np.mean(np.abs(audio) < 1e-5) * 100.0),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-csv", type=Path, required=True)
    parser.add_argument("--extraction-plan-csv", type=Path, required=True)
    parser.add_argument(
        "--background-plan-csv",
        type=Path,
        help=(
            "Background plan from the same dataset plan. If omitted, the script "
            "looks beside --extraction-plan-csv."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/kaggle/working/multispecies_cetacean_60s_validation"),
    )
    parser.add_argument("--split", default="validation")
    parser.add_argument("--clips-per-class", type=int, default=100)
    parser.add_argument("--clip-seconds", type=float, default=60.0)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--minimum-event-offset-sec", type=float, default=10.0)
    parser.add_argument("--maximum-event-offset-sec", type=float, default=50.0)
    parser.add_argument("--minimum-start-spacing-sec", type=float, default=60.0)
    parser.add_argument("--max-clips-per-recording", type=int, default=2)
    parser.add_argument("--max-clips-per-provider-class", type=int, default=0)
    parser.add_argument("--primary-provider", default="OrcaSound")
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--plan-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()
    if args.clips_per_class < 1 or args.clip_seconds <= 0 or args.sample_rate < 1:
        parser.error("clip counts, duration, and sample rate must be positive")
    if not 0 <= args.minimum_event_offset_sec < args.maximum_event_offset_sec <= args.clip_seconds:
        parser.error("event offsets must satisfy 0 <= minimum < maximum <= clip duration")
    if args.max_clips_per_recording < 1:
        parser.error("--max-clips-per-recording must be positive")
    return args


def add_source_metadata(annotations: pd.DataFrame, extraction: pd.DataFrame) -> pd.DataFrame:
    required = {"source_recording_id", "split", "gcs_path"}
    missing = required - set(extraction.columns)
    if missing:
        raise ValueError(f"Extraction plan is missing columns: {sorted(missing)}")
    columns = [
        column for column in (
            "source_recording_id", "split", "gcs_path", "source_size_bytes",
            "extraction_mode", "Provider", "Dataset", "Soundfile",
        ) if column in extraction.columns
    ]
    source = extraction[columns].drop_duplicates("source_recording_id", keep="first")
    duplicate_columns = [column for column in source.columns if column in annotations.columns and column != "source_recording_id"]
    source = source.drop(columns=duplicate_columns)
    return annotations.merge(source, on="source_recording_id", how="left", validate="many_to_one")


def proposed_candidates(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    intervals: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, row in frame.iterrows():
        begin = number(row.get("FileBeginSec"))
        end = number(row.get("FileEndSec"))
        if begin is None or end is None or end <= begin:
            continue
        intervals[clean(row.get("source_recording_id"))].append(
            {"begin": begin, "end": end, "whale_kind": whale_kind(row)}
        )

    for index, row in frame.iterrows():
        label = truth_label(row)
        begin = number(row.get("FileBeginSec"))
        end = number(row.get("FileEndSec"))
        recording = clean(row.get("source_recording_id"))
        gcs_path = clean(row.get("gcs_path"))
        if label is None or begin is None or end is None or end <= begin or not recording or not gcs_path:
            continue
        annotation_id = clean(row.get("annotation_id")) or f"row_{index}"
        fraction = stable_fraction(args.seed, annotation_id)
        event_offset = args.minimum_event_offset_sec + fraction * (
            args.maximum_event_offset_sec - args.minimum_event_offset_sec
        )
        anchor = (begin + end) / 2.0
        start = max(0.0, anchor - event_offset)
        stop = start + args.clip_seconds
        overlapping_whales = {
            item["whale_kind"]
            for item in intervals[recording]
            if item["whale_kind"] is not None
            and item["begin"] < stop
            and item["end"] > start
        }
        if label in WHALE_LABELS:
            if any(kind != label for kind in overlapping_whales):
                continue
        elif overlapping_whales:
            continue
        rows.append(
            {
                "candidate_id": hashlib.sha256(
                    f"{recording}|{start:.6f}|{label}".encode("utf-8")
                ).hexdigest()[:20],
                "Category": label,
                "Provider": clean(row.get("Provider")),
                "Dataset": clean(row.get("Dataset")),
                "Soundfile": clean(row.get("Soundfile")),
                "source_recording_id": recording,
                "annotation_id": annotation_id,
                "annotation_begin_sec": begin,
                "annotation_end_sec": end,
                "event_anchor_sec": anchor,
                "event_offset_requested_sec": event_offset,
                "clip_start_requested_sec": start,
                "clip_duration_sec": args.clip_seconds,
                "gcs_path": gcs_path,
                "source_size_bytes": row.get("source_size_bytes", ""),
                "extraction_mode": clean(row.get("extraction_mode")),
                "source_label": clean(row.get("model_source_label")),
                "ecotype": clean(row.get("clean_ecotype")),
                "candidate_kind": "annotated",
            }
        )
    return pd.DataFrame(rows)


def background_candidates(
    background_plan: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    required = {
        "source_recording_id", "Provider", "Dataset", "Soundfile", "split",
        "gcs_path",
    }
    missing = required - set(background_plan.columns)
    if missing:
        raise ValueError(f"Background plan is missing columns: {sorted(missing)}")
    selected = background_plan.loc[
        background_plan["split"].fillna("").astype(str).str.casefold().eq(args.split.casefold())
        & background_plan["Provider"].fillna("").astype(str).str.casefold().eq(args.primary_provider.casefold())
    ].drop_duplicates("source_recording_id", keep="first")
    rows: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        recording = clean(row.get("source_recording_id"))
        gcs_path = clean(row.get("gcs_path"))
        if not recording or not gcs_path:
            continue
        candidate_id = "bkg_" + hashlib.sha256(recording.encode("utf-8")).hexdigest()[:16]
        rows.append(
            {
                "candidate_id": candidate_id,
                "Category": "other/background",
                "Provider": clean(row.get("Provider")),
                "Dataset": clean(row.get("Dataset")),
                "Soundfile": clean(row.get("Soundfile")),
                "source_recording_id": recording,
                "annotation_id": "",
                "annotation_begin_sec": "",
                "annotation_end_sec": "",
                "event_anchor_sec": args.clip_seconds / 2.0,
                "event_offset_requested_sec": args.clip_seconds / 2.0,
                "clip_start_requested_sec": 0.0,
                "clip_duration_sec": args.clip_seconds,
                "gcs_path": gcs_path,
                "source_size_bytes": row.get("source_size_bytes", ""),
                "extraction_mode": clean(row.get("extraction_mode")),
                "source_label": "Abiotic",
                "ecotype": "",
                "candidate_kind": "background_plan",
                "background_policy": clean(row.get("background_policy")),
                "negative_subtype": clean(row.get("negative_subtype")),
            }
        )
    return pd.DataFrame(rows)


def balanced_select(candidates: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rng = random.Random(args.seed)
    selected_rows: list[dict[str, Any]] = []
    recording_counts: Counter[str] = Counter()
    starts: dict[str, list[float]] = defaultdict(list)

    # The deployment domain is the priority. Include each eligible primary-
    # provider source recording exactly once, regardless of the class target.
    primary = candidates.loc[
        candidates["Provider"].fillna("").astype(str).str.casefold().eq(
            args.primary_provider.casefold()
        )
    ].copy()
    for (label, recording), group in primary.groupby(
        ["Category", "source_recording_id"], sort=True
    ):
        records = group.to_dict("records")
        records.sort(
            key=lambda row: hashlib.sha256(
                f"{args.seed}|{row['candidate_id']}".encode("utf-8")
            ).hexdigest()
        )
        row = records[0]
        selected_rows.append(row)
        recording_counts[recording] += 1
        starts[recording].append(float(row["clip_start_requested_sec"]))

    # Other providers are used only for classes absent from Orcasound. They
    # fill humpback/transient up to --clips-per-class with provider balancing.
    for label in ("humpback", "transient"):
        already = sum(row["Category"] == label for row in selected_rows)
        target = max(0, args.clips_per_class - already)
        available = candidates.loc[
            candidates["Category"].eq(label)
            & ~candidates["Provider"].fillna("").astype(str).str.casefold().eq(
                args.primary_provider.casefold()
            )
        ].to_dict("records")
        rng.shuffle(available)
        provider_counts: Counter[str] = Counter()
        dataset_counts: Counter[tuple[str, str]] = Counter()
        chosen = 0
        while available and chosen < target:
            eligible: list[dict[str, Any]] = []
            for row in available:
                recording = row["source_recording_id"]
                provider = row["Provider"] or "unknown"
                start = float(row["clip_start_requested_sec"])
                if recording_counts[recording] >= args.max_clips_per_recording:
                    continue
                if args.max_clips_per_provider_class and provider_counts[provider] >= args.max_clips_per_provider_class:
                    continue
                if any(abs(start - old) < args.minimum_start_spacing_sec for old in starts[recording]):
                    continue
                eligible.append(row)
            if not eligible:
                break
            minimum_provider = min(provider_counts[row["Provider"] or "unknown"] for row in eligible)
            eligible = [row for row in eligible if provider_counts[row["Provider"] or "unknown"] == minimum_provider]
            minimum_dataset = min(dataset_counts[(row["Provider"], row["Dataset"])] for row in eligible)
            eligible = [row for row in eligible if dataset_counts[(row["Provider"], row["Dataset"])] == minimum_dataset]
            row = min(eligible, key=lambda item: recording_counts[item["source_recording_id"]])
            available.remove(row)
            selected_rows.append(row)
            recording = row["source_recording_id"]
            provider = row["Provider"] or "unknown"
            recording_counts[recording] += 1
            provider_counts[provider] += 1
            dataset_counts[(row["Provider"], row["Dataset"])] += 1
            starts[recording].append(float(row["clip_start_requested_sec"]))
            chosen += 1
    result = pd.DataFrame(selected_rows)
    if result.empty:
        raise RuntimeError("No eligible validation intervals were selected")
    result.insert(0, "sample_id", range(len(result)))
    return result


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.background_plan_csv is None:
        args.background_plan_csv = (
            args.extraction_plan_csv.parent
            / "multispecies_cetacean_background_plan.csv"
        )
    for path in (
        args.annotations_csv,
        args.extraction_plan_csv,
        args.background_plan_csv,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    annotations = pd.read_csv(args.annotations_csv, low_memory=False)
    extraction = pd.read_csv(args.extraction_plan_csv, low_memory=False)
    background_plan = pd.read_csv(args.background_plan_csv, low_memory=False)
    frame = add_source_metadata(annotations, extraction)
    frame = frame.loc[frame["split"].fillna("").astype(str).str.casefold().eq(args.split.casefold())].copy()
    if frame.empty:
        raise RuntimeError(f"No annotations were assigned to split={args.split!r}")

    candidates = proposed_candidates(frame, args)
    planned_background = background_candidates(background_plan, args)
    if not planned_background.empty:
        candidates = pd.concat((candidates, planned_background), ignore_index=True, sort=False)
    candidates.to_csv(output_dir / "candidate_intervals_audit.csv", index=False)
    selected = balanced_select(candidates, args)
    selected.to_csv(output_dir / "selected_intervals_plan.csv", index=False)
    print(f"Validation annotations considered: {len(frame):,}")
    print(f"Pure 60-second candidates:       {len(candidates):,}")
    print("Selected by category:")
    print(selected["Category"].value_counts().reindex(OUTPUT_LABELS, fill_value=0).to_string())
    print("Selected by provider/category:")
    print(pd.crosstab(selected["Provider"], selected["Category"]).to_string())
    if args.plan_only:
        print(f"\nPlan only; files saved to {output_dir}")
        return 0

    ffmpeg = executable(args.ffmpeg)
    ffprobe = executable(args.ffprobe)
    manifest_path = output_dir / "multispecies_cetacean_60s_validation_manifest.csv"
    failure_path = output_dir / "extraction_failures.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if args.resume and manifest_path.is_file():
        prior = pd.read_csv(manifest_path, low_memory=False)
        existing = {clean(row.get("candidate_id")): row for row in prior.to_dict("records")}

    completed: list[dict[str, Any]] = list(existing.values())
    duration_cache: dict[str, float] = {}
    for position, row in enumerate(selected.to_dict("records"), start=1):
        candidate_id = row["candidate_id"]
        label = row["Category"]
        relative = Path("wavs") / label.replace("/", "_") / f"{candidate_id}.wav"
        destination = output_dir / relative
        if candidate_id in existing and destination.is_file():
            print(f"[{position}/{len(selected)}] resumed {candidate_id}")
            continue
        source = public_gcs_url(row["gcs_path"])
        try:
            recording = row["source_recording_id"]
            duration = duration_cache.get(recording)
            if duration is None:
                duration = probe_duration(ffprobe, source, args.retries)
                duration_cache[recording] = duration
            # Some nominal 60-second Orcasound files probe a fraction of a
            # second short because of container/sample rounding. FFmpeg pads
            # that small difference below; reject only materially short files.
            if duration + 0.25 < args.clip_seconds:
                raise RuntimeError(f"source duration {duration:.3f}s is shorter than requested clip")
            requested = float(row["clip_start_requested_sec"])
            actual_start = min(
                max(0.0, requested),
                max(0.0, duration - args.clip_seconds),
            )
            anchor = float(row["event_anchor_sec"])
            if not actual_start <= anchor <= actual_start + args.clip_seconds:
                raise RuntimeError("duration-boundary adjustment would exclude the target annotation")
            extract_wav(
                ffmpeg, source, actual_start, args.clip_seconds, args.sample_rate,
                destination, args.retries,
            )
            qc = validate_wav(destination, args.sample_rate, args.clip_seconds)
            record = {
                **row,
                "wav_path": relative.as_posix(),
                "clip_start_sec": actual_start,
                "clip_end_sec": actual_start + args.clip_seconds,
                "event_offset_sec": anchor - actual_start,
                "source_duration_sec": duration,
                "sample_rate": args.sample_rate,
                **qc,
            }
            completed = [item for item in completed if clean(item.get("candidate_id")) != candidate_id]
            completed.append(record)
            write_csv(manifest_path, completed)
            print(f"[{position}/{len(selected)}] created {relative.as_posix()}")
        except Exception as exc:
            with failure_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"candidate_id": candidate_id, "error": repr(exc), **row}, default=str) + "\n")
            print(f"[{position}/{len(selected)}] FAILED {candidate_id}: {exc}")

    manifest = pd.DataFrame(completed)
    if manifest.empty:
        raise RuntimeError("No clips were successfully extracted")
    summary = {
        "split": args.split,
        "clip_seconds": args.clip_seconds,
        "sample_rate": args.sample_rate,
        "seed": args.seed,
        "requested_per_class": args.clips_per_class,
        "primary_provider": args.primary_provider,
        "primary_provider_policy": (
            "all eligible source recordings once; other providers only fill "
            "humpback and transient"
        ),
        "completed": len(manifest),
        "class_counts": manifest["Category"].value_counts().to_dict(),
        "provider_counts": manifest["Provider"].value_counts().to_dict(),
        "unique_source_recordings": int(manifest["source_recording_id"].nunique()),
        "selection_safeguards": {
            "validation_only": True,
            "different_whale_label_overlap_rejected": True,
            "background_whale_overlap_rejected": True,
            "max_clips_per_recording": args.max_clips_per_recording,
            "minimum_start_spacing_sec": args.minimum_start_spacing_sec,
        },
    }
    (output_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest.groupby(["Provider", "Dataset", "Category"], dropna=False).size().rename("clips").reset_index().to_csv(
        output_dir / "validation_set_summary.csv", index=False
    )
    print(f"\nCompleted clips: {len(manifest):,}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
