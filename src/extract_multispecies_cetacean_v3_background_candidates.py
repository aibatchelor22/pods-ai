#!/usr/bin/env python3
"""Extract planned MCD V3 background candidates for ensemble screening.

The input is produced by
``plan_multispecies_cetacean_v3_background_candidates.py``. Source recordings
are downloaded once, all selected windows from that source are converted to
16-kHz mono PCM WAV, and the source file is removed immediately. The resulting
``background_inventory.csv`` and ``staged_wavs`` directory can be consumed by
``audit_multispecies_background_ensemble.py --reuse-inventory``.

Extraction is resumable through an append-only JSONL journal. This script does
not decide which candidates are clean and does not create training shards.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

try:
    import soundfile as sf
except ImportError:
    sf = None  # type: ignore[assignment]

from build_multispecies_cetacean_dataset import download_source, require_executable


def clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.casefold() in {"", "nan", "none", "null", "na", "n/a"} else text


def number(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    values = [dict(row) for row in rows]
    fields: list[str] = []
    seen: set[str] = set()
    for row in values:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)
    os.replace(temporary, path)


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), sort_keys=True) + "\n")


def read_latest_jsonl(path: Path, key: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return result
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {path}:{line_number}") from exc
            identifier = clean(row.get(key))
            if identifier:
                result[identifier] = row
    return result


def stable_source_path(cache: Path, source_id: str, gcs_path: str) -> Path:
    digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:24]
    suffix = PurePosixPath(gcs_path).suffix or ".audio"
    return cache / f"source_{digest}{suffix}"


def extract_wav(
    ffmpeg: str,
    source: Path,
    start_seconds: float,
    duration_seconds: float,
    sample_rate: int,
    output: Path,
) -> None:
    sample_count = int(round(duration_seconds * sample_rate))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.wav")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-ss",
        f"{start_seconds:.9f}",
        "-i",
        str(source),
        "-t",
        f"{duration_seconds:.9f}",
        "-map",
        "0:a:0",
        "-af",
        (
            "pan=mono|c0=c0,"
            f"aresample={sample_rate}:resampler=soxr:precision=28,"
            f"apad=whole_len={sample_count},atrim=end_sample={sample_count}"
        ),
        "-c:a",
        "pcm_s16le",
        str(temporary),
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        if temporary.exists():
            temporary.unlink()
        raise RuntimeError(result.stderr[-4000:])
    if not temporary.is_file() or temporary.stat().st_size <= 44:
        raise RuntimeError(f"FFmpeg did not create a valid WAV: {temporary}")
    os.replace(temporary, output)


def extract_wav_batch(
    ffmpeg: str,
    source: Path,
    requests: Sequence[tuple[float, float, Path]],
    sample_rate: int,
) -> None:
    """Extract several independently seekable windows in one FFmpeg process."""
    if not requests:
        return
    if len(requests) == 1:
        start, duration, output = requests[0]
        extract_wav(ffmpeg, source, start, duration, sample_rate, output)
        return
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    temporary_paths: list[Path] = []
    for start, _, _ in requests:
        command.extend(["-ss", f"{start:.9f}", "-i", str(source)])
    for input_index, (_, duration, output) in enumerate(requests):
        sample_count = int(round(duration * sample_rate))
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".partial.wav")
        temporary_paths.append(temporary)
        command.extend(
            [
                "-map",
                f"{input_index}:a:0",
                "-t",
                f"{duration:.9f}",
                "-af",
                (
                    "pan=mono|c0=c0,"
                    f"aresample={sample_rate}:resampler=soxr:precision=28,"
                    f"apad=whole_len={sample_count},atrim=end_sample={sample_count}"
                ),
                "-c:a",
                "pcm_s16le",
                str(temporary),
            ]
        )
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        for temporary in temporary_paths:
            if temporary.exists():
                temporary.unlink()
        raise RuntimeError(result.stderr[-4000:])
    for (_, _, output), temporary in zip(requests, temporary_paths):
        if not temporary.is_file() or temporary.stat().st_size <= 44:
            raise RuntimeError(f"FFmpeg did not create a valid WAV: {temporary}")
        os.replace(temporary, output)


def validate_wav(path: Path, sample_rate: int, duration_seconds: float) -> dict[str, Any]:
    if sf is None:
        raise RuntimeError("soundfile is required: pip install -q soundfile")
    info = sf.info(path)
    expected_frames = int(round(sample_rate * duration_seconds))
    if info.samplerate != sample_rate or info.channels != 1 or info.frames != expected_frames:
        raise RuntimeError(
            f"Unexpected WAV geometry for {path}: rate={info.samplerate}, "
            f"channels={info.channels}, frames={info.frames}, expected={expected_frames}"
        )
    return {
        "sample_rate": int(info.samplerate),
        "duration_seconds": float(info.duration),
        "channels": int(info.channels),
        "output_frames": int(info.frames),
        "output_bytes": int(path.stat().st_size),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-plan-csv", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Persistent staging directory used later by the ensemble audit.",
    )
    parser.add_argument("--provider", action="append", default=[])
    parser.add_argument("--candidate-offset", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=0)
    parser.add_argument(
        "--max-candidates-per-provider",
        type=int,
        default=0,
        help=(
            "Optional provider-balanced cap applied before the global offset/count. "
            "The candidate plan is already domain-balanced within each provider."
        ),
    )
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument(
        "--ffmpeg-batch-size",
        type=int,
        default=16,
        help="Maximum windows from one source extracted per FFmpeg invocation.",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--download-retries", type=int, default=3)
    parser.add_argument("--http-timeout-seconds", type=int, default=180)
    parser.add_argument("--download-chunk-mb", type=int, default=8)
    parser.add_argument("--compact-inventory-every", type=int, default=5000)
    parser.add_argument("--progress-every", type=int, default=250)
    args = parser.parse_args()
    if (
        args.candidate_offset < 0
        or args.max_candidates < 0
        or args.max_candidates_per_provider < 0
    ):
        parser.error("candidate offset/count must be nonnegative")
    if args.sample_rate <= 0 or args.progress_every <= 0 or args.ffmpeg_batch_size <= 0:
        parser.error("sample rate and progress interval must be positive")
    return args


def main() -> int:
    args = parse_args()
    args.ffmpeg = require_executable(args.ffmpeg)
    plan_path = args.candidate_plan_csv.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    stage_dir = output_dir / "staged_wavs"
    cache_dir = output_dir / "temporary_sources"
    stage_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    journal_path = output_dir / "background_inventory.jsonl"
    inventory_path = output_dir / "background_inventory.csv"
    failure_path = output_dir / "candidate_extraction_failures.jsonl"

    rows = read_csv(plan_path)
    providers = {clean(value) for value in args.provider if clean(value)}
    if providers:
        rows = [row for row in rows if clean(row.get("Provider")) in providers]
    if args.max_candidates_per_provider:
        provider_counts: dict[str, int] = defaultdict(int)
        balanced_rows: list[dict[str, str]] = []
        for row in rows:
            provider = clean(row.get("Provider")) or "unknown"
            if provider_counts[provider] >= args.max_candidates_per_provider:
                continue
            provider_counts[provider] += 1
            balanced_rows.append(row)
        rows = balanced_rows
    rows = rows[args.candidate_offset :]
    if args.max_candidates:
        rows = rows[: args.max_candidates]
    if not rows:
        raise RuntimeError("No candidates remained after selection")

    completed = read_latest_jsonl(journal_path, "clip_id")
    failures = read_latest_jsonl(failure_path, "clip_id")
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        candidate_id = clean(row.get("candidate_id"))
        source_id = clean(row.get("source_recording_id"))
        if not candidate_id or not source_id:
            raise ValueError("Every candidate needs candidate_id and source_recording_id")
        expected = stage_dir / f"{candidate_id}.wav"
        if candidate_id in completed and expected.is_file():
            continue
        by_source[source_id].append(row)

    total_selected = len(rows)
    already_complete = total_selected - sum(len(value) for value in by_source.values())
    newly_complete = 0
    print(f"Selected candidates: {total_selected:,}")
    print(f"Already complete:    {already_complete:,}")
    print(f"Pending sources:     {len(by_source):,}")

    for source_number, (source_id, source_rows) in enumerate(by_source.items(), 1):
        representative = source_rows[0]
        gcs_path = clean(representative.get("gcs_path"))
        if not gcs_path:
            for row in source_rows:
                append_jsonl(
                    failure_path,
                    {
                        "clip_id": clean(row.get("candidate_id")),
                        "source_recording_id": source_id,
                        "error": "missing_gcs_path",
                    },
                )
            continue
        source_path = stable_source_path(cache_dir, source_id, gcs_path)
        try:
            if not source_path.is_file():
                download_source(
                    gcs_path,
                    source_path,
                    int(number(representative.get("source_size_bytes"), 0.0)),
                    args.http_timeout_seconds,
                    args.download_retries,
                    args.download_chunk_mb * 1024 * 1024,
                )
            pending_extractions: list[tuple[dict[str, str], float, float, Path]] = []
            for row in source_rows:
                candidate_id = clean(row.get("candidate_id"))
                staged = stage_dir / f"{candidate_id}.wav"
                if staged.is_file():
                    continue
                start = number(row.get("candidate_start_sec"))
                duration = number(row.get("clip_duration_sec"), 3.0)
                if not math.isfinite(start) or start < 0 or duration <= 0:
                    failure = {
                        "clip_id": candidate_id,
                        "source_recording_id": source_id,
                        "error": "invalid candidate start or duration",
                    }
                    append_jsonl(failure_path, failure)
                    failures[candidate_id] = failure
                    continue
                pending_extractions.append((row, start, duration, staged))
            for batch_offset in range(0, len(pending_extractions), args.ffmpeg_batch_size):
                batch = pending_extractions[
                    batch_offset : batch_offset + args.ffmpeg_batch_size
                ]
                requests = [(start, duration, staged) for _, start, duration, staged in batch]
                try:
                    extract_wav_batch(args.ffmpeg, source_path, requests, args.sample_rate)
                except Exception as batch_exc:
                    print(
                        f"WARNING: batched FFmpeg extraction failed for {source_id}; "
                        f"retrying {len(batch)} windows individually: {batch_exc}"
                    )
                    for row, start, duration, staged in batch:
                        candidate_id = clean(row.get("candidate_id"))
                        try:
                            extract_wav(
                                args.ffmpeg,
                                source_path,
                                start,
                                duration,
                                args.sample_rate,
                                staged,
                            )
                        except Exception as exc:
                            failure = {
                                "clip_id": candidate_id,
                                "source_recording_id": source_id,
                                "error": repr(exc),
                            }
                            append_jsonl(failure_path, failure)
                            failures[candidate_id] = failure
            for row in source_rows:
                candidate_id = clean(row.get("candidate_id"))
                staged = stage_dir / f"{candidate_id}.wav"
                try:
                    start = number(row.get("candidate_start_sec"))
                    duration = number(row.get("clip_duration_sec"), 3.0)
                    if not math.isfinite(start) or start < 0 or duration <= 0:
                        raise ValueError("invalid candidate start or duration")
                    if not staged.is_file():
                        raise FileNotFoundError(
                            f"Candidate WAV was not created during source extraction: {staged}"
                        )
                    qc = validate_wav(staged, args.sample_rate, duration)
                    inventory = dict(row)
                    inventory.update(
                        {
                            "clip_id": candidate_id,
                            "clip_kind": "background",
                            "negative_subtype": "ensemble_screened_candidate",
                            "model_source_label": "Abiotic",
                            "clean_class_species": "AB",
                            "clean_ecotype": "",
                            "ClassSpecies": "AB",
                            "Ecotype": "",
                            "source_head_eligible": "TRUE",
                            "ecotype_head_eligible": "FALSE",
                            "split": clean(row.get("split")) or args.split,
                            "requested_clip_start_sec": f"{start:.6f}",
                            "actual_clip_start_sec": f"{start:.6f}",
                            "boundary_adjustment_sec": "0",
                            "staged_wav": str(staged.resolve()),
                            **qc,
                        }
                    )
                    append_jsonl(journal_path, inventory)
                    completed[candidate_id] = inventory
                    failures.pop(candidate_id, None)
                    newly_complete += 1
                    overall = already_complete + newly_complete
                    if overall % args.progress_every == 0 or overall == total_selected:
                        print(
                            f"Extracted {overall:,}/{total_selected:,}; "
                            f"source {source_number:,}/{len(by_source):,}"
                        )
                    if newly_complete % args.compact_inventory_every == 0:
                        write_csv(inventory_path, completed.values())
                except Exception as exc:
                    failure = {
                        "clip_id": candidate_id,
                        "source_recording_id": source_id,
                        "error": repr(exc),
                    }
                    append_jsonl(failure_path, failure)
                    failures[candidate_id] = failure
        except Exception as exc:
            for row in source_rows:
                candidate_id = clean(row.get("candidate_id"))
                failure = {
                    "clip_id": candidate_id,
                    "source_recording_id": source_id,
                    "error": f"source_failure: {exc!r}",
                }
                append_jsonl(failure_path, failure)
                failures[candidate_id] = failure
        finally:
            if source_path.is_file():
                source_path.unlink()

    write_csv(inventory_path, completed.values())
    write_csv(output_dir / "candidate_extraction_failures.csv", failures.values())
    try:
        cache_dir.rmdir()
    except OSError:
        pass
    print(f"Completed inventory rows: {len(completed):,}")
    print(f"Unresolved failures:      {len(failures):,}")
    print(f"Inventory: {inventory_path}")
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
