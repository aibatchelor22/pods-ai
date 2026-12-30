#!/usr/bin/env python3
"""Tune multiple MCD checkpoints on the Orcasound windows in the V3 split audit."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import lru_cache
from importlib import import_module
import json
from math import isfinite, prod
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlparse
from urllib.request import urlopen


WHALES = ('humpback', 'resident', 'transient')
BACKGROUND = 'other/background'
LABELS = (*WHALES, BACKGROUND)
HEADS = ('trigger', 'source', 'ecotype')
AGGREGATION_MODES = ('current', 'shared-cutoff', 'event-voting')
HLS_BUCKET = 'audio-orcasound-net'
HLS_HOST = 's3-us-west-2.amazonaws.com'
HLS_TOLERANCE = 0.001001

GRID = {
    'trigger_threshold': (0.15, 0.20, 0.25, 0.40, 0.50, 0.65, 0.80, 0.90, 0.95),
    'trigger_combination': ('gate', 'product'),
    'ecotype_mode': ('srkw_tkw_conditional', 'raw'),
    'kw_source_threshold': (0.0, 0.15, 0.25, 0.40, 0.50, 0.65, 0.75),
    'hw_source_threshold': (0.0, 0.25, 0.50, 0.65, 0.75, 0.85, 0.90),
    'resident_ecotype_threshold': (0.0, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80),
    'transient_ecotype_threshold': (0.0, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80),
    'humpback_threshold': (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60),
    'resident_threshold': (0.02, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70),
    'transient_threshold': (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70),
    'humpback_min_windows': (1, 2, 3),
    'resident_min_windows': (1, 2, 3),
    'transient_min_windows': (1, 2, 3),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=Path.cwd(),
                        help='Checkout of the aibatchelor22/pods-ai training fork')
    parser.add_argument('--selection-audit', type=Path, required=True)
    parser.add_argument('--wav-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--models', nargs='+', metavar='NAME=CHECKPOINT',
                        help='Checkpoint directories or Hugging Face IDs, with optional @revision')
    parser.add_argument('--prepare-audio-only', action='store_true')
    parser.add_argument('--download-missing-audio', action='store_true')
    parser.add_argument('--expected-clips', type=int, default=90)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', help='For example cuda:0 or cpu')
    parser.add_argument('--max-grid-runs', type=int, default=4000,
                        help='Maximum number of threshold combinations per model')
    parser.add_argument('--aggregation-modes', nargs='+', choices=AGGREGATION_MODES,
                        default=AGGREGATION_MODES,
                        help='Aggregation rules to compare on the same window probabilities')
    parser.add_argument('--cv-folds', type=int, default=5, help='Session-grouped folds, or 0 to disable')
    parser.add_argument('--seed', type=int, default=401)
    args = parser.parse_args()
    if not args.models and not args.prepare_audio_only:
        parser.error('--models is required for tuning')
    if min(args.expected_clips, args.batch_size, args.max_grid_runs) < 1 or args.cv_folds == 1 or args.cv_folds < 0:
        parser.error('Clip count, batch size and grid size must be positive; CV folds must be 0 or at least 2')
    return args


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_validation(path, wav_dir, expected_clips):
    required = {'split', 'selection_id', 'session_group_id', 'source_kind',
                'window_start_utc', 'Category', 'NodeName', 'Timestamp', 'URI'}
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path} is missing audit columns: {sorted(missing)}')
        rows = list(reader)
    validation = [row for row in rows if row['split'] == 'validation']
    if len(validation) != expected_clips:
        raise ValueError(f'Expected {expected_clips} validation windows in {path}, found {len(validation)}')
    other_rows = [row for row in rows if row['split'] != 'validation']
    other_sessions = {row['session_group_id'] for row in other_rows}
    other_ids = {row['selection_id'] for row in other_rows}
    ids, paths = set(), set()
    for row in validation:
        if row['Category'] not in LABELS or row['source_kind'] not in {
            'dclde_full_recording', 'orcasound_event_centered',
        }:
            raise ValueError(f'Unexpected label or source in {row}')
        if not row['selection_id'] or row['selection_id'] in ids or row['selection_id'] in other_ids:
            raise ValueError(f'Missing, duplicate, or cross-split selection_id in {row}')
        ids.add(row['selection_id'])
        if not row['session_group_id'] or row['session_group_id'] in other_sessions:
            raise ValueError(f'Missing or cross-split session_group_id in {row}')
        if not re.fullmatch(r'[\w-]+', row['NodeName']) or not re.fullmatch(
            r'\d{4}(?:_\d{2}){5}_(?:PST|PDT)', row['Timestamp']
        ):
            raise ValueError(f'Invalid node name or timestamp in {row}')
        node = row['NodeName'].replace('_', '-')
        wav = wav_dir / row['Category'] / f"{node}_{row['Timestamp']}.wav"
        if wav.resolve() in paths:
            raise ValueError(f'Multiple validation rows resolve to {wav}')
        paths.add(wav.resolve())
        row['wav_path'] = wav
    counts = Counter(row['Category'] for row in validation)
    if set(counts) != set(LABELS):
        raise ValueError(f'Validation requires all four classes, found {dict(counts)}')
    print(f'Validation coverage: {len(validation)} windows, {dict(counts)}', flush=True)
    return validation


@dataclass
class HLSSegment:
    start: float
    duration: float
    url: str
    gap: bool


@lru_cache(maxsize=None)
def hls_folders(node):
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    client = boto3.client('s3', region_name='us-west-2', config=Config(signature_version=UNSIGNED))
    prefix = f'{node}/hls/'
    pages = client.get_paginator('list_objects_v2').paginate(
        Bucket=HLS_BUCKET, Prefix=prefix, Delimiter='/',
    )
    names = [entry['Prefix'][len(prefix):].rstrip('/')
             for page in pages for entry in page.get('CommonPrefixes', ())]
    return sorted((int(name) for name in names if name.isascii() and name.isdecimal()), reverse=True)


def hls_interval(playlist, folder, start, end):
    # Match Orcasound's HLS clock: use program timestamps when available,
    # otherwise the first audio segment begins two seconds after the folder epoch.
    cursor = folder + 2.0
    elapsed = 0.0
    for segment in playlist.segments:
        if segment.discontinuity:
            break
        stamp = segment.program_date_time or segment.current_program_date_time
        if stamp is not None:
            if stamp.utcoffset() is None:
                return []
            cursor = stamp.timestamp() - elapsed
            break
        if not isfinite(segment.duration) or segment.duration <= 0:
            return []
        elapsed += segment.duration

    selected = []
    for segment in playlist.segments:
        if segment.discontinuity and segment.program_date_time is None:
            break
        stamp = segment.program_date_time or segment.current_program_date_time
        if stamp is not None:
            if stamp.utcoffset() is None:
                return []
            cursor = stamp.timestamp()
        if not isfinite(segment.duration) or segment.duration <= 0:
            return []
        if cursor < end and cursor + segment.duration > start:
            selected.append(HLSSegment(cursor, segment.duration, segment.absolute_uri, bool(segment.gap_tag)))
        cursor += segment.duration

    if (not selected or selected[0].start > start + HLS_TOLERANCE
            or selected[-1].start + selected[-1].duration < end - HLS_TOLERANCE
            or any(segment.gap for segment in selected)
            or any(abs(a.start + a.duration - b.start) > HLS_TOLERANCE
                   for a, b in zip(selected, selected[1:]))):
        return []
    return selected


def download_hls_window(node, start, staged):
    import m3u8
    import requests

    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('The Orcasound HLS downloader requires the ffmpeg executable.')
    start_sec = start.timestamp()
    end_sec = start_sec + 60
    prefix = f'/{HLS_BUCKET}/{node}/hls/'
    combined = staged.with_suffix('.ts')
    with requests.Session() as session:
        for folder in hls_folders(node):
            if not start_sec - 86401 <= folder < end_sec:
                continue
            playlist_url = f'https://{HLS_HOST}{prefix}{folder}/live.m3u8'
            response = session.get(playlist_url, timeout=30)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            segments = hls_interval(m3u8.loads(response.text, uri=playlist_url), folder, start_sec, end_sec)
            if not segments:
                continue
            with combined.open('wb') as output:
                for segment in segments:
                    uri = urlparse(segment.url)
                    path = unquote(uri.path)
                    if (uri.scheme != 'https' or uri.netloc != HLS_HOST
                            or not path.startswith(f'{prefix}{folder}/') or '..' in path.split('/')):
                        raise ValueError(f'Unexpected Orcasound HLS segment URL: {segment.url}')
                    with session.get(segment.url, stream=True, timeout=60, allow_redirects=False) as audio:
                        audio.raise_for_status()
                        if audio.status_code != 200:
                            raise RuntimeError(f'Unexpected segment HTTP status {audio.status_code}')
                        for chunk in audio.iter_content(256 * 1024):
                            output.write(chunk)
            subprocess.run([
                ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin',
                '-ss', f'{max(0, start_sec - segments[0].start):.9f}', '-i', str(combined),
                '-t', '60', '-vn', '-acodec', 'pcm_s16le', '-ar', '44100', '-ac', '1', str(staged),
            ], check=True)
            return
    raise RuntimeError(f'Orcasound archive has no continuous 60s window for {node} from {start.isoformat()}')


def download_audio(row):
    import soundfile as sf

    wav = row['wav_path']
    wav.parent.mkdir(parents=True, exist_ok=True)
    uri = urlparse(row['URI'])
    with TemporaryDirectory(dir=wav.parent) as directory:
        staged = Path(directory) / 'audio.wav'
        if row['source_kind'] == 'dclde_full_recording':
            if uri.scheme != 'https' or uri.hostname != 'storage.googleapis.com':
                raise ValueError(f'Unexpected DCLDE URI: {row["URI"]}')
            with urlopen(row['URI'], timeout=90) as response, staged.open('wb') as handle:
                shutil.copyfileobj(response, handle)
        else:
            start = datetime.fromisoformat(row['window_start_utc'].replace('Z', '+00:00'))
            if start.utcoffset() is None:
                raise ValueError(f'Missing UTC offset for {row["selection_id"]}')
            node = row['NodeName'].replace('-', '_')
            if not node.startswith('rpi_'):
                node = 'rpi_' + node
            download_hls_window(node, start, staged)
        check_audio(sf, staged, row['source_kind'])
        staged.replace(wav)


def check_audio(sf, wav, source_kind):
    duration = sf.info(wav).duration
    if source_kind == 'dclde_full_recording':
        # The curated V3 source inventory includes nominal 60s DCLDE
        # recordings as short as 52.37s. Use the complete source WAV as-is.
        minimum, maximum = 50.0, 62.0
    else:
        minimum, maximum = 59.75, 60.25
    if not minimum <= duration <= maximum:
        raise ValueError(f'{wav} has duration {duration:.2f}s, expected {minimum:g}–{maximum:g}s')
    return duration


def prepare_audio(rows, args):
    import soundfile as sf

    for index, row in enumerate(rows, 1):
        path = row['wav_path']
        if not path.is_file() and args.download_missing_audio:
            print(f'Downloading {index}/{len(rows)}: {path.name}', flush=True)
            download_audio(row)
    missing = [str(row['wav_path']) for row in rows if not row['wav_path'].is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} validation WAVs missing. Examples:\n' + '\n'.join(missing[:8]))
    for row in rows:
        row['wav_duration_seconds'] = check_audio(sf, row['wav_path'], row['source_kind'])


def load_backend(repo):
    # The fork's src layout and the reorganized MCD layout expose the same heads.
    if (repo / 'src/multispecies_cetacean_inference_full_spectrogram.py').is_file():
        base = import_module('multispecies_cetacean_inference')
        fast = import_module('multispecies_cetacean_inference_full_spectrogram')
        return base, fast.FullSpectrogramMultispeciesCetaceanInference
    if (repo / 'models/mcd/mcd_inference_full_spectrogram.py').is_file():
        base = import_module('models.mcd.mcd_inference')
        fast = import_module('models.mcd.mcd_inference_full_spectrogram')
        return base, fast.FullSpectrogramMCDInference
    raise FileNotFoundError(f'Compact-crop inference modules are missing from {repo}')


def parse_models(specs):
    models = []
    names = set()
    for spec in specs:
        name, separator, checkpoint = spec.partition('=')
        if not separator or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', name) or not checkpoint:
            raise ValueError(f'Expected NAME=CHECKPOINT, got {spec!r}')
        if name in names:
            raise ValueError(f'Duplicate model name: {name}')
        names.add(name)
        if Path(checkpoint).expanduser().is_dir():
            models.append((name, str(Path(checkpoint).expanduser().resolve()), None))
        else:
            checkpoint, _, revision = checkpoint.partition('@')
            models.append((name, checkpoint, revision or None))
    return models


def make_configs(backend, baseline, count, seed):
    base = asdict(baseline)
    yield baseline
    if count == 1:
        return
    # Include the most recent operating points alongside the common random grid.
    for override in (
        dict(trigger_threshold=0.2, trigger_combination='product', kw_source_threshold=0.0, top_k=2,
             hw_source_threshold=0.9, resident_ecotype_threshold=0.25, transient_ecotype_threshold=0.6,
             humpback_threshold=0.1, resident_threshold=0.7, transient_threshold=0.5,
             humpback_min_windows=1, resident_min_windows=3, transient_min_windows=1),
        dict(trigger_threshold=0.25, trigger_combination='gate', kw_source_threshold=0.5, top_k=3,
             hw_source_threshold=0.75, resident_ecotype_threshold=0.0, transient_ecotype_threshold=0.4,
             humpback_threshold=0.4, resident_threshold=0.02, transient_threshold=0.1,
             humpback_min_windows=1, resident_min_windows=2, transient_min_windows=1),
    ):
        config = backend.AggregationConfig.from_mapping({**base, **override,
                                                         'ecotype_mode': 'srkw_tkw_conditional', 'smoothing': False})
        yield config
        count -= 1
        if count == 1:
            return
    size = prod(map(len, GRID.values()))
    for index in random.Random(seed).sample(range(size), min(size, count - 1)):
        chosen = {}
        for key, options in GRID.items():
            index, digit = divmod(index, len(options))
            chosen[key] = options[digit]
        yield backend.AggregationConfig.from_mapping({**base, **chosen, 'smoothing': False})


def infer_probabilities(predictor, rows, np):
    probabilities, modes = [], Counter()
    for index, row in enumerate(rows, 1):
        path = row['wav_path']
        result = predictor.predict_window_probabilities(str(path), segment_duration=3, hop_duration=2)
        if isinstance(result, tuple):
            parts, mode = result
        else:
            parts, mode = result, 'fork backend (mode unreported)'
        sizes = {len(parts[head]) for head in HEADS}
        if 0 in sizes or len(sizes) != 1 or not all(np.isfinite(parts[head]).all() for head in HEADS):
            raise ValueError(f'Empty, inconsistent, or nonfinite window probabilities for {path}')
        modes[mode] += 1
        probabilities.append(parts)
        if index % 10 == 0 or index == len(rows):
            print(f'  Inferred {index}/{len(rows)}', flush=True)
    return probabilities, dict(modes)


def score_grid(backend, configs, probabilities, np):
    starts = np.cumsum([0] + [len(parts['trigger']) for parts in probabilities[:-1]])
    joined = {head: np.concatenate([parts[head] for parts in probabilities]) for head in HEADS}
    for config in configs:
        if config.smoothing:
            scores_and_gates = (backend.score_windows(parts, config) for parts in probabilities)
            columns = [[int((gates[label] & (scores[label] >= getattr(config, f'{label}_threshold'))).sum())
                        for label in WHALES] for scores, gates in scores_and_gates]
            counts = np.array(columns)
        else:
            scores, gates = backend.score_windows(joined, config)
            counts = np.column_stack([
                np.add.reduceat(gates[label] & (scores[label] >= getattr(config, f'{label}_threshold')), starts)
                for label in WHALES
            ])
        # compare_models.py scores every qualifying label. Top-k orders those
        # labels but does not change membership in its reported whale F1.
        whale_calls = counts >= [getattr(config, f'{label}_min_windows') for label in WHALES]
        yield np.column_stack([whale_calls, ~whale_calls.any(axis=1)])


def shared_cutoff_configs(baseline):
    # Keep the checkpoint's gates, score formula and window counts fixed.
    return [replace(baseline, **{f'{label}_threshold': cutoff for label in WHALES})
            for cutoff in (0.0, 0.02, *(step / 20 for step in range(1, 20)), 1.0)]


def event_votes(eligible_scores, cutoff, np):
    """Count one vote per class per pair of adjacent positive windows."""
    winners = eligible_scores.argmax(axis=1)
    positive = eligible_scores.max(axis=1) >= cutoff
    votes = np.zeros(len(WHALES), dtype=int)
    seen = set()
    run_length = 0
    for winner, is_positive in zip(winners, positive):
        if not is_positive:
            run_length = 0
            continue
        if run_length % 2 == 0:
            seen.clear()
        if winner not in seen:
            votes[winner] += 1
            seen.add(winner)
        run_length += 1
    required = min(2, (len(positive) + 9) // 10)
    return votes >= required


def score_event_grid(backend, configs, probabilities, np):
    # Use MCD scores and gates, then apply PODS-AI-style event grouping.
    # PODS-AI itself uses a different confidence score and local classifier.
    eligible = []
    for parts in probabilities:
        scores, gates = backend.score_windows(parts, configs[0])
        eligible.append(np.column_stack([
            np.where(gates[label], scores[label], -np.inf) for label in WHALES
        ]))
    for config in configs:
        whale_calls = np.array([event_votes(values, config.humpback_threshold, np)
                                for values in eligible])
        yield np.column_stack([whale_calls, ~whale_calls.any(axis=1)])


def metrics(actual, predicted, np):
    tp = (actual & predicted).sum(axis=-2)
    denom = actual.sum(axis=-2) + predicted.sum(axis=-2)
    f1 = np.divide(2 * tp, denom, where=denom != 0, out=np.zeros_like(denom, dtype=float))
    return f1[..., :3].mean(axis=-1), f1.mean(axis=-1), f1


def select_config(actual, predictions, np):
    whale, overall, _ = metrics(actual, predictions, np)
    # Earlier configurations win exact ties, including the checkpoint baseline.
    return int(np.lexsort((np.arange(len(whale)), -overall, -whale))[0])


def cv_partitions(rows, args):
    if not args.cv_folds:
        return []
    from sklearn.model_selection import StratifiedGroupKFold

    labels = [row['Category'] for row in rows]
    groups = [row['session_group_id'] for row in rows]
    if min(Counter(labels).values()) < args.cv_folds or len(set(groups)) < args.cv_folds:
        raise ValueError('Too few clips or sessions for --cv-folds; use fewer folds or 0')
    splitter = StratifiedGroupKFold(args.cv_folds, shuffle=True, random_state=args.seed)
    return list(splitter.split(rows, labels, groups))


def tune_model(backend, predictor_class, model, rows, actual, partitions, args, np, torch):
    name, checkpoint, revision = model
    print(f'Tuning {name}: {checkpoint}', flush=True)
    predictor = predictor_class(checkpoint, device=args.device, model_revision=revision,
                                inference_batch_size=args.batch_size, compact_ast_frames=True,
                                compact_position_embedding_mode='crop')
    baseline = predictor.aggregation
    model_directory = str(getattr(predictor, 'model_directory', checkpoint))
    probabilities, modes = infer_probabilities(predictor, rows, np)
    del predictor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    baseline_calls = next(score_grid(backend, [baseline], probabilities, np))
    baseline_whale, _, _ = metrics(actual, baseline_calls, np)
    summaries = []
    for mode in dict.fromkeys(args.aggregation_modes):
        configs = (list(make_configs(backend, baseline, args.max_grid_runs, args.seed))
                   if mode == 'current' else shared_cutoff_configs(baseline))
        scorer = score_event_grid if mode == 'event-voting' else score_grid
        predictions = np.stack(list(scorer(backend, configs, probabilities, np)))
        summaries.append(summarize_mode(backend, mode, configs, predictions, probabilities,
                                       actual, partitions, rows, model, model_directory,
                                       modes, baseline_whale, args, np))
    return summaries


def summarize_mode(backend, mode, configs, predictions, probabilities, actual, partitions,
                   rows, model, model_directory, modes, baseline_whale, args, np):
    name, checkpoint, revision = model
    winner = select_config(actual, predictions, np)
    best_calls = predictions[winner]
    # Newer backends expose the complete deployment label set. Check that the
    # vectorized grid agrees before exporting the chosen configuration.
    if mode != 'event-voting':
        for parts, calls in zip(probabilities, best_calls):
            labels = backend.aggregate_probabilities(parts, configs[winner]).get('global_labels')
            if labels is not None and set(labels) != {label for label, yes in zip(WHALES, calls) if yes}:
                raise RuntimeError('Tuned label sets disagree with the backend aggregation')
    model_out = args.output_dir / name
    if mode != 'current':
        model_out /= mode
    model_out.mkdir(parents=True, exist_ok=True)
    config = asdict(configs[winner])
    if mode == 'event-voting':
        config_path = model_out / 'selected_event_voting_settings.json'
        write_json(config_path, {
            'aggregation_mode': mode,
            'shared_cutoff': config['humpback_threshold'],
            'window_score_config': config,
            'max_adjacent_windows_per_event': 2,
            'windows_per_required_event': 10,
            'max_required_events': 2,
        })
    else:
        config_path = model_out / 'selected_aggregation_config.json'
        write_json(config_path, config)
    whale, overall, per_class = metrics(actual, best_calls, np)
    cv_whale, cv_all = None, None
    if partitions:
        oof = np.zeros_like(actual)
        for train, validation in partitions:
            selected = select_config(actual[train], predictions[:, train], np)
            oof[validation] = predictions[selected, validation]
        cv_whale, cv_all, _ = metrics(actual, oof, np)
    write_csv(model_out / 'selected_validation_predictions.csv', [
        {'selection_id': row['selection_id'], 'session_group_id': row['session_group_id'],
         'actual_label': row['Category'],
         'predicted_labels': '|'.join(label for label, yes in zip(LABELS, calls) if yes)}
        for row, calls in zip(rows, best_calls)
    ])
    summary = {
        'model': name, 'checkpoint': checkpoint, 'revision': revision, 'model_directory': model_directory,
        'aggregation_mode': mode,
        'compare_models_compatible': mode != 'event-voting',
        'shared_cutoff': None if mode == 'current' else config['humpback_threshold'],
        'validation_clips': len(rows), 'grid_runs': len(configs), 'cv_folds': len(partitions),
        'inference_path': 'compact-crop', 'segment_seconds': 3, 'hop_seconds': 2,
        'baseline_validation_whale_macro_f1': float(baseline_whale),
        'selected_validation_whale_macro_f1': float(whale), 'selected_validation_all_class_macro_f1': float(overall),
        **{f'validation_{label}_f1': float(value) for label, value in zip((*WHALES, 'background'), per_class)},
        'cv_whale_macro_f1': None if cv_whale is None else float(cv_whale),
        'cv_all_class_macro_f1': None if cv_all is None else float(cv_all),
        'feature_modes': json.dumps(modes), 'aggregation_config': str(config_path),
    }
    write_json(model_out / 'summary.json', summary)
    print(f'  {mode} validation whale macro F1: {float(whale):.4f}; config: {config_path}', flush=True)
    return summary


def main():
    args = parse_args()
    repo = args.repo_root.resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f'PODS-AI checkout not found: {repo}')
    sys.path[:0] = [str(repo / 'src'), str(repo)]
    models = parse_models(args.models) if args.models else []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_validation(args.selection_audit, args.wav_dir, args.expected_clips)
    prepare_audio(rows, args)
    write_csv(args.output_dir / 'validation_inventory.csv', rows)
    if args.prepare_audio_only:
        print(f'All {len(rows)} validation WAVs ready in {args.wav_dir}')
        return

    import numpy as np
    import torch

    backend, predictor = load_backend(repo)
    partitions = cv_partitions(rows, args)
    actual = np.array([[row['Category'] == label for label in LABELS] for row in rows])
    summaries = []
    for model in models:
        summaries.extend(tune_model(backend, predictor, model, rows, actual, partitions, args, np, torch))
        rank_metric = 'cv_whale_macro_f1' if partitions else 'selected_validation_whale_macro_f1'
        summaries.sort(key=lambda item: item[rank_metric], reverse=True)
        write_csv(args.output_dir / 'model_tuning_summary.csv', summaries)


if __name__ == '__main__':
    main()
