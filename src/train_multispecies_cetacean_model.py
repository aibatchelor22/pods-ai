#!/usr/bin/env python3
"""Train the Multispecies Cetacean model with an optionally frozen AST.

This first-stage trainer discovers builder-created shard manifests below one or
more Kaggle input roots, reads individual FLAC members directly from each
``clips.zip`` archive, caches one pooled AST embedding per clip, and trains:

* a binary known-whale trigger (Abiotic=negative; KW/HW=positive),
* a four-class source head (Abiotic, KW, HW, UndBio), and
* a five-class killer-whale ecotype head.

UndBio rows are ignored by the binary trigger by default. The source head sees
all four classes. Ecotype loss is computed only for eligible KW annotations.
Use ``--freeze-backbone`` for the first-stage cached-embedding head baseline.
Without it, the script fine-tunes the AST and heads together. Checkpoint
loading, legacy AST key compatibility, and strict backbone validation are
implemented here so the script has no project-local Python dependencies. An
annotation sidecar can independently mask ambiguous trigger, source, or
ecotype supervision and optionally balance repeated windows from the same
annotated event.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Collection

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    get_scheduler,
)


SAMPLE_RATE = 16_000
IGNORE_INDEX = -100
TRIGGER_LABELS = {"not_whale": 0, "known_whale": 1}
SOURCE_LABELS = {"Abiotic": 0, "KW": 1, "HW": 2, "UndBio": 3}
ECOTYPE_LABELS = {"NRKW": 0, "SRKW": 1, "OKW": 2, "SAR": 3, "TKW": 4}
TRIGGER_ID2LABEL = {value: key for key, value in TRIGGER_LABELS.items()}
SOURCE_ID2LABEL = {value: key for key, value in SOURCE_LABELS.items()}
ECOTYPE_ID2LABEL = {value: key for key, value in ECOTYPE_LABELS.items()}


def clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.casefold() in {"", "nan", "none", "null", "na", "n/a"} else text


def bool_value(value: Any) -> bool:
    return clean(value).casefold() in {"1", "true", "yes", "y"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_duration(seconds: float) -> str:
    total = max(0, round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}"


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def atomic_torch_save(path: Path, payload: object) -> None:
    """Atomically replace a PyTorch checkpoint after serialization succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class ArchiveManifestDataset(Dataset):
    """Manifest metadata for clips stored as members of shard ZIP archives."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


class WaveformAugmenter:
    """Training-only random gain and zero-padded time-shift augmentation."""

    def __init__(
        self,
        sample_rate: int,
        random_gain: bool = False,
        random_gain_prob: float = 1.0,
        gain_db: float = 6.0,
        gain_clipping_mode: str = "clip",
        time_shift: bool = False,
        time_shift_prob: float = 1.0,
        max_shift_ms: float = 250.0,
        time_shift_fade_ms: float = 0.0,
    ) -> None:
        self.random_gain = random_gain
        self.random_gain_prob = random_gain_prob
        self.gain_db = gain_db
        self.gain_clipping_mode = gain_clipping_mode
        self.time_shift = time_shift
        self.time_shift_prob = time_shift_prob
        self.max_shift = round(sample_rate * max_shift_ms / 1000.0)
        self.time_shift_fade = round(sample_rate * time_shift_fade_ms / 1000.0)

    @staticmethod
    def _zero_pad_shift(audio: np.ndarray, shift: int, fade_samples: int) -> np.ndarray:
        if shift == 0:
            return audio
        if abs(shift) >= len(audio):
            return np.zeros_like(audio)
        shifted = np.zeros_like(audio)
        if shift > 0:
            shifted[shift:] = audio[:-shift]
            fade_len = min(fade_samples, len(shifted) - shift)
            if fade_len:
                shifted[shift : shift + fade_len] *= np.linspace(
                    0.0, 1.0, fade_len, endpoint=True, dtype=shifted.dtype
                )
        else:
            shifted[:shift] = audio[-shift:]
            fade_len = min(fade_samples, len(shifted) + shift)
            if fade_len:
                fade_end = len(shifted) + shift
                shifted[fade_end - fade_len : fade_end] *= np.linspace(
                    1.0, 0.0, fade_len, endpoint=True, dtype=shifted.dtype
                )
        return shifted

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        output = audio.astype(np.float32, copy=True)
        if self.random_gain and random.random() < self.random_gain_prob:
            gain = 10.0 ** (random.uniform(-self.gain_db, self.gain_db) / 20.0)
            if self.gain_clipping_mode == "safe":
                peak = float(np.max(np.abs(output)))
                if peak > 0.0:
                    gain = min(gain, 1.0 / peak)
            output *= gain
            if self.gain_clipping_mode == "normalize":
                peak = float(np.max(np.abs(output)))
                if peak > 1.0:
                    output /= peak
            elif self.gain_clipping_mode == "soft":
                output = np.tanh(output)
        if self.time_shift and self.max_shift > 0 and random.random() < self.time_shift_prob:
            output = self._zero_pad_shift(
                output,
                random.randint(-self.max_shift, self.max_shift),
                self.time_shift_fade,
            )
        return np.clip(output, -1.0, 1.0).astype(np.float32, copy=False)


class ActiveRmsNormalizer:
    """Apply bounded, robust waveform-level normalization.

    Level is estimated from the loudest fraction of short-time RMS frames so
    silence does not dominate the estimate. Nearly silent clips are left
    unchanged, and gain/attenuation are bounded to avoid extreme corrections.
    """

    def __init__(
        self,
        sample_rate: int,
        target_dbfs: float = -45.0,
        max_gain_db: float = 12.0,
        max_attenuation_db: float = 12.0,
        floor_dbfs: float = -70.0,
        active_percentile: float = 80.0,
    ) -> None:
        self.target_dbfs = target_dbfs
        self.max_gain_db = max_gain_db
        self.max_attenuation_db = max_attenuation_db
        self.floor_dbfs = floor_dbfs
        self.active_percentile = active_percentile
        self.frame_samples = max(1, round(sample_rate * 0.025))
        self.hop_samples = max(1, round(sample_rate * 0.010))

    def active_rms(self, audio: np.ndarray) -> float:
        if audio.size == 0:
            return 0.0
        if len(audio) < self.frame_samples:
            return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        starts = np.arange(0, len(audio) - self.frame_samples + 1, self.hop_samples)
        squared = np.square(audio, dtype=np.float64)
        cumulative = np.pad(np.cumsum(squared), (1, 0))
        frame_energy = cumulative[starts + self.frame_samples] - cumulative[starts]
        frame_rms = np.sqrt(frame_energy / self.frame_samples)
        frame_rms = frame_rms[np.isfinite(frame_rms)]
        if frame_rms.size == 0:
            return 0.0
        threshold = float(np.percentile(frame_rms, self.active_percentile))
        active = frame_rms[frame_rms >= threshold]
        if active.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(active))))

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        level = self.active_rms(audio)
        floor = 10.0 ** (self.floor_dbfs / 20.0)
        if not math.isfinite(level) or level < floor:
            return audio.astype(np.float32, copy=False)
        current_dbfs = 20.0 * math.log10(max(level, np.finfo(np.float32).tiny))
        gain_db = float(
            np.clip(
                self.target_dbfs - current_dbfs,
                -self.max_attenuation_db,
                self.max_gain_db,
            )
        )
        output = audio.astype(np.float32, copy=True)
        output *= 10.0 ** (gain_db / 20.0)
        peak = float(np.max(np.abs(output))) if output.size else 0.0
        if peak > 1.0:
            output /= peak
        return output.astype(np.float32, copy=False)


class ASTFeatureAugmenter:
    """Training-only random frequency-response curves for normalized AST features."""

    def __init__(
        self,
        feature_extractor: Any,
        filteraugment_prob: float = 0.3,
        filteraugment_mode: str = "linear",
        filteraugment_num_bands_min: int = 3,
        filteraugment_num_bands_max: int = 6,
        filteraugment_gain_db_min: float = -3.0,
        filteraugment_gain_db_max: float = 3.0,
        filteraugment_min_bandwidth_bins: int = 4,
    ) -> None:
        self.filteraugment_prob = filteraugment_prob
        self.filteraugment_mode = filteraugment_mode
        self.filteraugment_num_bands_min = filteraugment_num_bands_min
        self.filteraugment_num_bands_max = filteraugment_num_bands_max
        self.filteraugment_gain_db_min = filteraugment_gain_db_min
        self.filteraugment_gain_db_max = filteraugment_gain_db_max
        self.filteraugment_min_bandwidth_bins = filteraugment_min_bandwidth_bins

        # ASTFeatureExtractor computes natural-log filterbank energies and, when
        # normalization is enabled, applies (x - mean) / (2 * std). Convert an
        # acoustic power change in dB to that normalized feature scale.
        do_normalize = bool(getattr(feature_extractor, "do_normalize", True))
        mean = float(np.asarray(getattr(feature_extractor, "mean", 0.0)).mean())
        std = float(np.asarray(getattr(feature_extractor, "std", 1.0)).mean())
        if do_normalize and std <= 0.0:
            raise ValueError(f"AST feature extractor std must be positive, got {std}")
        normalization_divisor = 2.0 * std if do_normalize else 1.0
        self.db_to_feature_scale = (math.log(10.0) / 10.0) / normalization_divisor
        self.padding_value = (-mean / normalization_divisor) if do_normalize else 0.0

    def __call__(self, input_values: torch.Tensor) -> torch.Tensor:
        if input_values.ndim != 3:
            raise ValueError(
                "AST FilterAugment expects [batch, time, frequency] features, "
                f"got shape {tuple(input_values.shape)}"
            )
        output = input_values.clone()
        for batch_index in range(output.shape[0]):
            if random.random() >= self.filteraugment_prob:
                continue
            sample = output[batch_index]
            frequency_bins = int(sample.shape[-1])
            curve = self._filteraugment_curve(
                frequency_bins,
                device=sample.device,
                dtype=sample.dtype,
            )
            # Do not turn constant normalized padding frames into artificial
            # frequency stripes when the feature extractor pads an example.
            valid_time = torch.any(
                torch.abs(sample - self.padding_value) > 1e-6,
                dim=-1,
            )
            sample[valid_time] += curve
        return output

    def _filteraugment_curve(
        self,
        frequency_bins: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        max_bands = min(
            self.filteraugment_num_bands_max,
            frequency_bins // self.filteraugment_min_bandwidth_bins,
        )
        if max_bands < 1:
            raise ValueError(
                "FilterAugment minimum bandwidth exceeds the number of mel bins"
            )
        min_bands = min(self.filteraugment_num_bands_min, max_bands)
        number_of_bands = random.randint(min_bands, max_bands)
        remaining = frequency_bins - number_of_bands * self.filteraugment_min_bandwidth_bins
        extra_widths = np.random.multinomial(
            remaining,
            np.full(number_of_bands, 1.0 / number_of_bands),
        )
        widths = extra_widths + self.filteraugment_min_bandwidth_bins
        boundaries = np.concatenate(([0], np.cumsum(widths))).astype(np.int64)

        if self.filteraugment_mode == "step":
            curve = np.empty(frequency_bins, dtype=np.float32)
            gains_db = np.random.uniform(
                self.filteraugment_gain_db_min,
                self.filteraugment_gain_db_max,
                size=number_of_bands,
            )
            for index, gain_db in enumerate(gains_db):
                curve[boundaries[index] : boundaries[index + 1]] = gain_db
        elif self.filteraugment_mode == "linear":
            gains_db = np.random.uniform(
                self.filteraugment_gain_db_min,
                self.filteraugment_gain_db_max,
                size=number_of_bands + 1,
            )
            curve = np.interp(
                np.arange(frequency_bins, dtype=np.float32),
                boundaries,
                gains_db,
            ).astype(np.float32)
        else:
            raise ValueError(f"Unsupported FilterAugment mode: {self.filteraugment_mode}")
        return torch.as_tensor(
            curve * self.db_to_feature_scale,
            device=device,
            dtype=dtype,
        )


class ArchiveAudioCollator:
    """Load only requested ZIP members and convert waveforms to AST features."""

    def __init__(
        self,
        feature_extractor: Any,
        clip_seconds: float,
        mean_subtract: bool,
        high_pass_cutoff_hz: float | None,
        high_pass_order: int,
        runtime_resample: bool = True,
        level_normalizer: ActiveRmsNormalizer | None = None,
        augmenter: WaveformAugmenter | None = None,
        feature_augmenter: ASTFeatureAugmenter | None = None,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.target_samples = round(clip_seconds * SAMPLE_RATE)
        self.mean_subtract = mean_subtract
        self.runtime_resample = runtime_resample
        self.level_normalizer = level_normalizer
        self.augmenter = augmenter
        self.feature_augmenter = feature_augmenter
        self.handles: dict[str, zipfile.ZipFile] = {}
        self.high_pass_sos: np.ndarray | None = None
        if high_pass_cutoff_hz is not None:
            if not 0 < high_pass_cutoff_hz < SAMPLE_RATE / 2:
                raise ValueError("high-pass cutoff must lie between 0 and Nyquist")
            self.high_pass_sos = butter(
                high_pass_order,
                high_pass_cutoff_hz,
                btype="highpass",
                fs=SAMPLE_RATE,
                output="sos",
            )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["handles"] = {}
        return state

    def _read(self, row: dict[str, Any]) -> np.ndarray:
        audio_file = row.get("audio_file", "")
        member_path = row["archive_member_path"]
        if audio_file:
            try:
                audio, rate = sf.read(audio_file, dtype="float32", always_2d=False)
            except Exception as exc:
                raise RuntimeError(f"Could not read audio file: {audio_file}") from exc
            source_description = audio_file
        else:
            archive_path = row["archive_file"]
            handle = self.handles.get(archive_path)
            if handle is None:
                handle = zipfile.ZipFile(archive_path, "r")
                self.handles[archive_path] = handle
            try:
                with handle.open(member_path, "r") as member:
                    audio_bytes = member.read()
            except Exception as exc:
                raise RuntimeError(f"Could not read {member_path!r} from {archive_path}") from exc
            audio, rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
            source_description = f"{archive_path}::{member_path}"
        if audio.ndim == 2:
            audio = audio[:, 0]
        if rate != SAMPLE_RATE:
            if not self.runtime_resample:
                raise ValueError(
                    f"{source_description} is {rate} Hz, expected {SAMPLE_RATE}; "
                    "enable --runtime-resample for unmodified supplemental audio"
                )
            divisor = math.gcd(int(rate), SAMPLE_RATE)
            audio = resample_poly(
                audio,
                SAMPLE_RATE // divisor,
                int(rate) // divisor,
            ).astype(np.float32, copy=False)
        if len(audio) > self.target_samples:
            audio = audio[: self.target_samples]
        elif len(audio) < self.target_samples:
            audio = np.pad(audio, (0, self.target_samples - len(audio)))
        audio = audio.astype(np.float32, copy=False)
        if self.mean_subtract:
            audio = audio - float(audio.mean())
        if self.high_pass_sos is not None:
            try:
                audio = sosfiltfilt(self.high_pass_sos, audio).astype(np.float32)
            except ValueError:
                audio = sosfilt(self.high_pass_sos, audio).astype(np.float32)
        if self.level_normalizer is not None:
            audio = self.level_normalizer(audio)
        if self.augmenter is not None:
            audio = self.augmenter(audio)
        return audio

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        audio = [self._read(row) for row in rows]
        features = self.feature_extractor(
            audio,
            sampling_rate=SAMPLE_RATE,
            padding=True,
            return_tensors="pt",
        )
        if self.feature_augmenter is not None:
            features["input_values"] = self.feature_augmenter(features["input_values"])
        features["trigger_labels"] = torch.tensor(
            [row["trigger_label"] for row in rows], dtype=torch.long
        )
        features["source_labels"] = torch.tensor(
            [row["source_label"] for row in rows], dtype=torch.long
        )
        features["source_original_labels"] = torch.tensor(
            [row["source_original_label"] for row in rows], dtype=torch.long
        )
        features["ecotype_labels"] = torch.tensor(
            [row["ecotype_label"] for row in rows], dtype=torch.long
        )
        features["event_group_sizes"] = torch.tensor(
            [row["event_group_size"] for row in rows], dtype=torch.long
        )
        features["clip_ids"] = [row["clip_id"] for row in rows]
        return features


class FrozenMultispeciesHeads(nn.Module):
    def __init__(self, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.trigger_classifier = nn.Linear(hidden_size, len(TRIGGER_LABELS))
        self.source_classifier = nn.Linear(hidden_size, len(SOURCE_LABELS))
        self.ecotype_classifier = nn.Linear(hidden_size, len(ECOTYPE_LABELS))

    def forward(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, ...]:
        values = self.dropout(embeddings)
        return (
            self.trigger_classifier(values),
            self.source_classifier(values),
            self.ecotype_classifier(values),
        )


class MultispeciesCetaceanModel(nn.Module):
    """AST backbone plus the three challenge heads."""

    def __init__(self, base_model: nn.Module, dropout: float) -> None:
        super().__init__()
        self.config = base_model.config
        self.ast = base_model.audio_spectrogram_transformer
        hidden_size = int(self.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.trigger_classifier = nn.Linear(hidden_size, len(TRIGGER_LABELS))
        self.source_classifier = nn.Linear(hidden_size, len(SOURCE_LABELS))
        self.ecotype_classifier = nn.Linear(hidden_size, len(ECOTYPE_LABELS))

    @staticmethod
    def pool(sequence: torch.Tensor) -> torch.Tensor:
        return (
            (sequence[:, 0] + sequence[:, 1]) / 2.0
            if sequence.shape[1] >= 2
            else sequence[:, 0]
        )

    def pooled_embeddings(self, input_values: torch.Tensor) -> torch.Tensor:
        output = self.ast(input_values=input_values, return_dict=True)
        return self.pool(output.last_hidden_state)

    def forward(self, input_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        values = self.dropout(self.pooled_embeddings(input_values))
        return (
            self.trigger_classifier(values),
            self.source_classifier(values),
            self.ecotype_classifier(values),
        )


class FrozenAstEmbeddingExtractor(nn.Module):
    """Return pooled AST embeddings in a DataParallel-friendly tensor form."""

    def __init__(self, ast: nn.Module) -> None:
        super().__init__()
        self.ast = ast

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        output = self.ast(input_values=input_values, return_dict=True)
        return MultispeciesCetaceanModel.pool(output.last_hidden_state)


LEGACY_AST_KEY_REPLACEMENTS = (
    ("ast.encoder.layer.", "ast.encoder.layers."),
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
    (".intermediate.dense.", ".mlp.fc1."),
    (".output.dense.", ".mlp.fc2."),
)


def remap_legacy_keys(
    state: dict[str, torch.Tensor], expected_keys: Collection[str]
) -> tuple[dict[str, torch.Tensor], int]:
    expected = set(expected_keys)
    result: dict[str, torch.Tensor] = {}
    changed = 0
    for original, value in state.items():
        output = original
        if original not in expected:
            candidate = original
            for old, new in LEGACY_AST_KEY_REPLACEMENTS:
                candidate = candidate.replace(old, new)
            candidates = (
                candidate,
                candidate.replace("ast.encoder.layers.", "ast.layers."),
            )
            output = next((item for item in candidates if item in expected), original)
        if output in result:
            raise ValueError(f"Checkpoint key collision after compatibility remap: {output}")
        result[output] = value
        changed += int(output != original)
    return result, changed


def find_local_weights(directory: Path) -> Path | None:
    for name in ("model.safetensors", "pytorch_model.bin"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def download_weights(model_name: str) -> Path:
    errors = []
    for name in ("model.safetensors", "pytorch_model.bin"):
        try:
            return Path(hf_hub_download(model_name, name))
        except EntryNotFoundError:
            errors.append(f"{name}: absent")
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise FileNotFoundError(f"No supported checkpoint weights in {model_name}: {'; '.join(errors)}")


def checkpoint_metadata(model_name: str) -> tuple[dict[str, Any], str] | None:
    """Read V2/legacy metadata without downloading its potentially large weights."""
    local = Path(model_name)
    config_names = (
        ("multispecies_cetacean_config.json", "new"),
        ("multitask_config.json", "legacy"),
    )
    if local.is_dir():
        for name, kind in config_names:
            path = local / name
            if path.is_file():
                with path.open("r", encoding="utf-8") as handle:
                    return json.load(handle), kind
        return None
    for name, kind in config_names:
        try:
            config_path = Path(hf_hub_download(model_name, name))
        except Exception:
            continue
        with config_path.open("r", encoding="utf-8") as handle:
            return json.load(handle), kind
    return None


def checkpoint_files(model_name: str) -> tuple[dict[str, Any], Path, str] | None:
    metadata = checkpoint_metadata(model_name)
    if metadata is None:
        return None
    values, kind = metadata
    local = Path(model_name)
    weights = find_local_weights(local) if local.is_dir() else download_weights(model_name)
    if weights is None:
        raise FileNotFoundError(f"No supported checkpoint weights in {model_name}")
    return values, weights, kind


def resolve_ast_config(
    model_name: str,
    metadata: dict[str, Any],
) -> tuple[Any, str]:
    """Resolve an AST architecture through V2 checkpoint ancestry.

    Some externally uploaded V2 repositories contain the complete model state
    and V2 metadata but an incomplete generic ``config.json``. The state can
    still be loaded safely by following ``base_model`` links until a valid
    Transformers architecture configuration is found. This resolver reads
    metadata only; it does not download ancestor weights.
    """
    current = model_name
    current_metadata = metadata
    visited: set[str] = set()
    errors: list[str] = []
    for _ in range(32):
        if current in visited:
            raise RuntimeError(
                "Cycle detected while resolving checkpoint architecture: "
                + " -> ".join([*visited, current])
            )
        visited.add(current)
        try:
            return AutoConfig.from_pretrained(current), current
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f"{current}: {type(exc).__name__}: {exc}")
        parent = clean(current_metadata.get("architecture_source")) or clean(
            current_metadata.get("base_model")
        )
        if not parent or parent == current:
            break
        parent_checkpoint = checkpoint_metadata(parent)
        current = parent
        current_metadata = parent_checkpoint[0] if parent_checkpoint is not None else {}
    detail = "; ".join(errors[-4:])
    raise RuntimeError(
        f"Could not reconstruct the AST architecture for {model_name}. "
        f"Checked checkpoint ancestry; recent errors: {detail}"
    )


def read_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.name.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("Install safetensors to load this checkpoint") from exc
        state: Any = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint did not contain a state dictionary: {path}")
    return state


def load_model(
    model_name: str, dropout: float, freeze_backbone: bool
) -> tuple[MultispeciesCetaceanModel, dict[str, Any], str]:
    checkpoint = checkpoint_files(model_name)
    if checkpoint is None:
        base = AutoModelForAudioClassification.from_pretrained(model_name)
        model = MultispeciesCetaceanModel(base, dropout)
        feature_source = model_name
        identity = {"model_name": model_name, "weights": None, "kind": "base_ast"}
    else:
        metadata, weights_path, kind = checkpoint
        standalone = bool(metadata.get("standalone", False)) or kind == "new"
        architecture_source = model_name if standalone else clean(metadata.get("base_model"))
        if not architecture_source:
            raise ValueError("Checkpoint metadata is missing base_model")
        if standalone:
            architecture_config, architecture_source = resolve_ast_config(
                model_name, metadata
            )
            base = AutoModelForAudioClassification.from_config(architecture_config)
        else:
            base = AutoModelForAudioClassification.from_pretrained(architecture_source)
        model = MultispeciesCetaceanModel(base, dropout)
        state = read_state_dict(weights_path)
        state, remapped = remap_legacy_keys(state, model.state_dict().keys())
        if remapped:
            print(f"Remapped {remapped} legacy AST parameter names")
        if kind == "new":
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    "New-format checkpoint is incomplete or incompatible; "
                    f"missing={missing[:12]}, unexpected={unexpected[:12]}"
                )
        else:
            expected_ast = {key for key in model.state_dict() if key.startswith("ast.")}
            checkpoint_ast = {key for key in state if key.startswith("ast.")}
            missing_ast = sorted(expected_ast.difference(checkpoint_ast))
            unexpected_ast = sorted(checkpoint_ast.difference(expected_ast))
            shape_errors = [
                key
                for key in expected_ast & checkpoint_ast
                if state[key].shape != model.state_dict()[key].shape
            ]
            if missing_ast or unexpected_ast or shape_errors:
                raise RuntimeError(
                    "Refusing partial AST load; "
                    f"missing={missing_ast[:8]}, unexpected={unexpected_ast[:8]}, "
                    f"shape_mismatch={shape_errors[:8]}"
                )
            model.load_state_dict(
                {key: state[key] for key in expected_ast}, strict=False
            )
            ecotype_keys = {
                key: value
                for key, value in state.items()
                if key.startswith("ecotype_classifier.")
                and key in model.state_dict()
                and value.shape == model.state_dict()[key].shape
            }
            if len(ecotype_keys) == 2:
                model.load_state_dict(ecotype_keys, strict=False)
                print("Transferred the compatible ecotype head")
            print("Initialized new trigger and four-class source heads")
        # The resolved ancestor is guaranteed to have a valid Transformers
        # configuration and carries the unchanged AST feature-extractor setup.
        feature_source = architecture_source
        identity = {
            "model_name": model_name,
            "weights": file_identity(weights_path),
            "kind": kind,
            "architecture_source": architecture_source,
        }
    for parameter in model.ast.parameters():
        parameter.requires_grad = not freeze_backbone
    return model, identity, feature_source


def parse_class_weights(
    value: str | None, label2id: dict[str, int], argument_name: str
) -> list[float] | None:
    if value is None or not value.strip():
        return None
    parts = [item.strip() for item in value.split(",") if item.strip()]
    weights = [1.0] * len(label2id)
    if all("=" not in item for item in parts):
        if len(parts) != len(label2id):
            raise ValueError(f"{argument_name} requires {len(label2id)} weights")
        weights = [float(item) for item in parts]
    else:
        for item in parts:
            if "=" not in item:
                raise ValueError(f"Malformed {argument_name} item: {item!r}")
            label, number = (part.strip() for part in item.split("=", 1))
            if label not in label2id:
                raise ValueError(f"Unknown {argument_name} label: {label!r}")
            weights[label2id[label]] = float(number)
    if any(number < 0 for number in weights):
        raise ValueError(f"{argument_name} cannot contain negative weights")
    return weights


def trigger_label(source: str, undbio_policy: str) -> int:
    if source == "Abiotic":
        return TRIGGER_LABELS["not_whale"]
    if source in {"KW", "HW"}:
        return TRIGGER_LABELS["known_whale"]
    if source == "UndBio":
        if undbio_policy == "ignore":
            return IGNORE_INDEX
        return TRIGGER_LABELS["known_whale" if undbio_policy == "positive" else "not_whale"]
    raise ValueError(f"Unknown source label: {source!r}")


def load_overlap_audit(path: Path | None) -> dict[str, dict[str, str]]:
    """Load deterministic per-head supervision actions keyed by annotation_id."""
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(path)
    required = {
        "annotation_id",
        "source_recording_id",
        "model_source_label",
        "recommended_source_action",
        "recommended_trigger_action",
        "recommended_ecotype_action",
        "event_group_id",
        "event_group_size",
    }
    result: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Overlap audit missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            annotation_id = clean(row.get("annotation_id"))
            if not annotation_id or annotation_id in result:
                raise ValueError(
                    f"Overlap audit has a missing or duplicate annotation_id at row {row_number}"
                )
            for field in (
                "recommended_source_action",
                "recommended_trigger_action",
                "recommended_ecotype_action",
            ):
                action = clean(row.get(field)).casefold()
                if action not in {"keep", "mask"}:
                    raise ValueError(
                        f"Overlap audit row {row_number} has invalid {field}: {action!r}"
                    )
                row[field] = action
            event_group_id = clean(row.get("event_group_id"))
            try:
                event_group_size = int(clean(row.get("event_group_size")))
            except ValueError as exc:
                raise ValueError(
                    f"Overlap audit row {row_number} has invalid event_group_size"
                ) from exc
            if not event_group_id or event_group_size < 1:
                raise ValueError(
                    f"Overlap audit row {row_number} has an invalid event group"
                )
            row["event_group_id"] = event_group_id
            row["event_group_size"] = str(event_group_size)
            result[annotation_id] = row
    print(f"Loaded overlap sidecar: {len(result):,} annotated clips from {path}")
    return result


def input_dataset_identity(path: Path, roots: Collection[Path]) -> tuple[str, str]:
    """Infer the Kaggle dataset identity containing a discovered manifest."""
    resolved = path.resolve()
    parts = resolved.parts
    lowered = [part.casefold() for part in parts]
    for index in range(len(parts) - 1):
        if lowered[index] != "input":
            continue
        if index + 3 < len(parts) and lowered[index + 1] == "datasets":
            root = Path(*parts[: index + 4])
            return f"{parts[index + 2]}/{parts[index + 3]}", str(root)
        if index + 1 < len(parts):
            root = Path(*parts[: index + 2])
            return parts[index + 1], str(root)
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        return f"local:{root.resolve().name}", str(root.resolve())
    return "local:unresolved", str(resolved.parent)


def data_provenance(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    """Summarize the selected post-filter/post-subsample rows by manifest."""
    grouped: Counter[tuple[str, str, str]] = Counter(
        (
            str(row["input_dataset_id"]),
            str(row["input_dataset_root"]),
            str(row["manifest_path"]),
        )
        for row in rows
    )
    return [
        {
            "split": split,
            "input_dataset_id": dataset_id,
            "input_dataset_root": dataset_root,
            "manifest_path": manifest_path,
            "selected_clips": count,
        }
        for (dataset_id, dataset_root, manifest_path), count in sorted(grouped.items())
    ]


def print_data_provenance(title: str, records: list[dict[str, Any]]) -> None:
    print(f"\n{title} input datasets")
    by_dataset: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_dataset[
            (str(record["input_dataset_id"]), str(record["input_dataset_root"]))
        ].append(record)
    for (dataset_id, dataset_root), manifests in by_dataset.items():
        clips = sum(int(record["selected_clips"]) for record in manifests)
        print(f"  {dataset_id}: {clips:,} selected clips")
        print(f"    root: {dataset_root}")
        for record in manifests:
            print(
                f"    manifest ({int(record['selected_clips']):,}): "
                f"{record['manifest_path']}"
            )


REMOTE_MARKER = re.compile(r"(^|[\\/_-])remote([\\/_-]|$)", re.IGNORECASE)


def direct_remote_reason(row: dict[str, Any], manifest: Path) -> str:
    if clean(row.get("is_remote")) and bool_value(row.get("is_remote")):
        return "is_remote"
    if clean(row.get("donor_is_remote")) and bool_value(row.get("donor_is_remote")):
        return "donor_is_remote"
    if clean(row.get("background_is_remote")) and bool_value(
        row.get("background_is_remote")
    ):
        return "background_is_remote"
    if clean(row.get("extraction_mode")).casefold() == "remote_seek":
        return "extraction_mode"
    for column in ("shard_id", "storage_key", "kaggle_dataset_id"):
        if REMOTE_MARKER.search(clean(row.get(column))):
            return column
    if REMOTE_MARKER.search(str(manifest)):
        return "manifest_path"
    return ""


def discover_remote_recording_ids(
    roots: Collection[Path], manifests: Collection[Path]
) -> set[str]:
    """Collect remote-mode source IDs from plans and original shard manifests."""
    result: set[str] = set()
    plan_name = "multispecies_cetacean_source_recording_plan.csv"
    plans = sorted({path.resolve() for root in roots for path in root.rglob(plan_name)})
    for plan in plans:
        with plan.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"source_recording_id", "extraction_mode"}.issubset(
                reader.fieldnames or []
            ):
                continue
            for row in reader:
                if clean(row.get("extraction_mode")).casefold() == "remote_seek":
                    recording_id = clean(row.get("source_recording_id"))
                    if recording_id:
                        result.add(recording_id)
    for manifest in manifests:
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if direct_remote_reason(row, manifest):
                    recording_id = clean(row.get("source_recording_id"))
                    if recording_id and not recording_id.startswith("synthetic|"):
                        result.add(recording_id)
    return result


def remote_row_reason(
    row: dict[str, Any], manifest: Path, remote_recording_ids: set[str]
) -> str:
    direct = direct_remote_reason(row, manifest)
    if direct:
        return direct
    source_id = clean(row.get("source_recording_id"))
    if source_id in remote_recording_ids:
        return "source_recording_id"
    donor_id = clean(row.get("donor_source_recording_id"))
    if donor_id and donor_id in remote_recording_ids:
        return "synthetic_remote_donor"
    background_id = clean(row.get("background_source_recording_id"))
    if background_id and background_id in remote_recording_ids:
        return "synthetic_remote_background"
    return ""


def remote_background_reason(
    row: dict[str, Any], manifest: Path, remote_recording_ids: set[str]
) -> str:
    """Identify questionable background derived from remote-mode recordings.

    Original annotated remote clips are intentionally retained. Synthetic
    mixtures are excluded only when their background recording was remote;
    a remote annotated foreground donor remains eligible.
    """
    clip_kind = clean(row.get("clip_kind")).casefold()
    source_id = clean(row.get("source_recording_id"))
    if clean(row.get("background_is_remote")) and bool_value(
        row.get("background_is_remote")
    ):
        return "synthetic_remote_background"
    if clip_kind == "background" and (
        source_id in remote_recording_ids or direct_remote_reason(row, manifest)
    ):
        return "original_remote_background"
    background_id = clean(row.get("background_source_recording_id"))
    if background_id and background_id in remote_recording_ids:
        return "synthetic_remote_background"
    return ""


def discover_rows(
    roots: list[Path],
    split: str,
    manifest_name: str,
    undbio_policy: str,
    domain_columns: Collection[str],
    overlap_audit: dict[str, dict[str, str]],
    conflict_policy: str,
    require_audit_coverage: bool,
    audit_usage: Counter[str],
    exclude_remote_data: bool = False,
    exclude_remote_background: bool = False,
    remote_filter_usage: Counter[str] | None = None,
    input_dataset_pattern: re.Pattern[str] | None = None,
) -> tuple[list[dict[str, Any]], list[Path], list[Path]]:
    manifests = sorted({path.resolve() for root in roots for path in root.rglob(manifest_name)})
    if not manifests:
        raise FileNotFoundError(f"No {manifest_name} files found below: {roots}")
    remote_recording_ids = (
        discover_remote_recording_ids(roots, manifests)
        if exclude_remote_data or exclude_remote_background
        else set()
    )
    rows: list[dict[str, Any]] = []
    used_manifests: list[Path] = []
    archives: set[Path] = set()
    clip_ids: set[str] = set()
    required = {
        "clip_id",
        "split",
        "model_source_label",
        "clean_ecotype",
        "archive_path",
        "archive_member_path",
    }
    required.update(domain_columns)
    for manifest in manifests:
        used = False
        dataset_id, dataset_root = input_dataset_identity(manifest, roots)
        if input_dataset_pattern is not None and not input_dataset_pattern.fullmatch(
            dataset_id
        ):
            continue
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{manifest} missing required columns: {sorted(missing)}")
            for raw in reader:
                if clean(raw.get("split")).casefold() != split.casefold():
                    continue
                if exclude_remote_data:
                    reason = remote_row_reason(raw, manifest, remote_recording_ids)
                    if reason:
                        if remote_filter_usage is not None:
                            remote_filter_usage[f"{split}:{reason}"] += 1
                            remote_filter_usage[f"{split}:total"] += 1
                        continue
                elif exclude_remote_background:
                    reason = remote_background_reason(raw, manifest, remote_recording_ids)
                    if reason:
                        if remote_filter_usage is not None:
                            remote_filter_usage[f"{split}:{reason}"] += 1
                            remote_filter_usage[f"{split}:total"] += 1
                        continue
                source = clean(raw["model_source_label"])
                if source not in SOURCE_LABELS:
                    raise ValueError(f"{manifest}: unknown model_source_label {source!r}")
                clip_id = clean(raw["clip_id"])
                if not clip_id or clip_id in clip_ids:
                    raise ValueError(f"Missing or duplicate clip_id: {clip_id!r}")
                annotated = clean(raw.get("clip_kind")).casefold() == "annotated" or clip_id.startswith("ann_")
                audit_row = overlap_audit.get(clip_id)
                if overlap_audit and annotated and audit_row is None:
                    audit_usage[f"{split}_missing_annotated"] += 1
                    if require_audit_coverage:
                        raise ValueError(
                            f"Annotated clip {clip_id!r} from {manifest} is absent from the overlap audit"
                        )
                if audit_row is not None:
                    if clean(audit_row.get("source_recording_id")) != clean(raw.get("source_recording_id")):
                        raise ValueError(f"Overlap audit source_recording_id mismatch for {clip_id}")
                    if clean(audit_row.get("model_source_label")) != source:
                        raise ValueError(f"Overlap audit source label mismatch for {clip_id}")
                    audit_usage[f"{split}_matched"] += 1
                    if conflict_policy == "exclude" and any(
                        audit_row[field] == "mask"
                        for field in (
                            "recommended_source_action",
                            "recommended_trigger_action",
                            "recommended_ecotype_action",
                        )
                    ):
                        audit_usage[f"{split}_excluded"] += 1
                        continue
                clip_ids.add(clip_id)
                archive = (manifest.parent / clean(raw["archive_path"])).resolve()
                member_path = clean(raw["archive_member_path"]).replace("\\", "/")
                audio_file = ""
                archive_file = ""
                if archive.is_file():
                    archive_file = str(archive)
                    archives.add(archive)
                else:
                    # Kaggle may expose an uploaded ZIP as a directory named
                    # after the archive stem instead of retaining clips.zip.
                    directory_candidates = [archive, archive.with_suffix("")]
                    direct = next(
                        (
                            candidate.joinpath(*Path(member_path).parts)
                            for candidate in directory_candidates
                            if candidate.joinpath(*Path(member_path).parts).is_file()
                        ),
                        None,
                    )
                    if direct is None:
                        raise FileNotFoundError(
                            f"Neither archive nor expanded member was found for "
                            f"{manifest}: {archive} / {member_path}"
                        )
                    audio_file = str(direct.resolve())
                    archives.add(direct.parents[len(Path(member_path).parts) - 1])
                ecotype = clean(raw["clean_ecotype"])
                ecotype_eligible = (
                    source == "KW"
                    and ecotype in ECOTYPE_LABELS
                    and ("ecotype_head_eligible" not in raw or bool_value(raw["ecotype_head_eligible"]))
                )
                source_eligible = (
                    "source_head_eligible" not in raw or bool_value(raw["source_head_eligible"])
                )
                trigger_value = trigger_label(source, undbio_policy)
                source_value = SOURCE_LABELS[source] if source_eligible else IGNORE_INDEX
                ecotype_value = ECOTYPE_LABELS[ecotype] if ecotype_eligible else IGNORE_INDEX
                if audit_row is not None and conflict_policy == "mask":
                    if audit_row["recommended_trigger_action"] == "mask":
                        trigger_value = IGNORE_INDEX
                        audit_usage[f"{split}_trigger_masked"] += 1
                    if audit_row["recommended_source_action"] == "mask":
                        source_value = IGNORE_INDEX
                        audit_usage[f"{split}_source_masked"] += 1
                    if audit_row["recommended_ecotype_action"] == "mask":
                        ecotype_value = IGNORE_INDEX
                        audit_usage[f"{split}_ecotype_masked"] += 1
                rows.append(
                    {
                        "clip_id": clip_id,
                        "archive_file": archive_file,
                        "audio_file": audio_file,
                        "archive_member_path": member_path,
                        "trigger_label": trigger_value,
                        "source_label": source_value,
                        "source_original_label": SOURCE_LABELS[source],
                        "ecotype_label": ecotype_value,
                        "event_group_id": clean(audit_row.get("event_group_id")) if audit_row else "",
                        "event_group_size": (
                            max(1, int(audit_row["event_group_size"])) if audit_row else 1
                        ),
                        "domain_key": tuple(
                            clean(raw.get(column)) or "<missing>" for column in domain_columns
                        ),
                        "manifest_path": str(manifest),
                        "input_dataset_id": dataset_id,
                        "input_dataset_root": dataset_root,
                    }
                )
                used = True
        if used:
            used_manifests.append(manifest)
    if not rows:
        raise ValueError(f"No eligible rows found for split {split!r}")
    return rows, used_manifests, sorted(archives)


def load_training_clip_exclusions(paths: Collection[Path]) -> set[str]:
    """Load clip IDs from CSV sidecars or one-ID-per-line text files."""
    excluded: set[str] = set()
    for path in paths:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Training clip exclusion file not found: {resolved}")
        if resolved.suffix.casefold() == ".csv":
            with resolved.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if "clip_id" not in (reader.fieldnames or []):
                    raise ValueError(f"{resolved} must contain a clip_id column")
                excluded.update(
                    clip_id for row in reader
                    if (clip_id := clean(row.get("clip_id")))
                )
        else:
            excluded.update(
                value for line in resolved.read_text(encoding="utf-8-sig").splitlines()
                if (value := clean(line)) and not value.startswith("#")
            )
    return excluded


def random_subset(rows: list[dict[str, Any]], maximum: int | None, seed: int) -> list[dict[str, Any]]:
    if maximum is None or maximum >= len(rows):
        return rows
    if maximum < 1:
        raise ValueError("maximum clip counts must be positive")
    indices = np.random.default_rng(seed).choice(len(rows), size=maximum, replace=False)
    return [rows[index] for index in sorted(indices.tolist())]


def assign_domain_sizes(rows: list[dict[str, Any]]) -> Counter[tuple[str, ...]]:
    counts: Counter[tuple[str, ...]] = Counter(row["domain_key"] for row in rows)
    for row in rows:
        row["domain_size"] = counts[row["domain_key"]]
    return counts


def preprocessing_from_checkpoint(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint = checkpoint_files(args.model_name)
    metadata = checkpoint[0] if checkpoint is not None else {}
    augmentation = metadata.get("preprocessing", metadata.get("augmentation", {}))
    settings = {
        "mean_subtract": bool(augmentation.get("mean_subtract", False)),
        "high_pass_filter": bool(augmentation.get("high_pass_filter", False)),
        "high_pass_cutoff_hz": float(augmentation.get("high_pass_cutoff_hz", 50.0)),
        "high_pass_order": int(augmentation.get("high_pass_order", 4)),
        "level_normalization": bool(augmentation.get("level_normalization", False)),
        "level_normalization_mode": str(
            augmentation.get("level_normalization_mode", "active_rms")
        ),
        "target_active_rms_dbfs": float(
            augmentation.get("target_active_rms_dbfs", -45.0)
        ),
        "level_normalization_max_gain_db": float(
            augmentation.get("level_normalization_max_gain_db", 12.0)
        ),
        "level_normalization_max_attenuation_db": float(
            augmentation.get("level_normalization_max_attenuation_db", 12.0)
        ),
        "level_normalization_floor_dbfs": float(
            augmentation.get("level_normalization_floor_dbfs", -70.0)
        ),
        "level_normalization_active_percentile": float(
            augmentation.get("level_normalization_active_percentile", 80.0)
        ),
        "clip_seconds": args.clip_seconds,
        "runtime_resample": args.runtime_resample,
    }
    if args.mean_subtract is not None:
        settings["mean_subtract"] = args.mean_subtract
    if args.high_pass_filter is not None:
        settings["high_pass_filter"] = args.high_pass_filter
    if args.high_pass_cutoff_hz is not None:
        settings["high_pass_cutoff_hz"] = args.high_pass_cutoff_hz
    if args.high_pass_order is not None:
        settings["high_pass_order"] = args.high_pass_order
    if args.level_normalization is not None:
        settings["level_normalization"] = args.level_normalization
    if args.level_normalization_mode is not None:
        settings["level_normalization_mode"] = args.level_normalization_mode
    if args.target_active_rms_dbfs is not None:
        settings["target_active_rms_dbfs"] = args.target_active_rms_dbfs
    if args.level_normalization_max_gain_db is not None:
        settings["level_normalization_max_gain_db"] = args.level_normalization_max_gain_db
    if args.level_normalization_max_attenuation_db is not None:
        settings["level_normalization_max_attenuation_db"] = (
            args.level_normalization_max_attenuation_db
        )
    if args.level_normalization_floor_dbfs is not None:
        settings["level_normalization_floor_dbfs"] = args.level_normalization_floor_dbfs
    if args.level_normalization_active_percentile is not None:
        settings["level_normalization_active_percentile"] = (
            args.level_normalization_active_percentile
        )
    identity = {
        "model_name": args.model_name,
        "weights": file_identity(checkpoint[1]) if checkpoint is not None else None,
        "kind": checkpoint[2] if checkpoint is not None else "base_ast",
    }
    return settings, identity


def cache_signature(
    split: str,
    manifests: list[Path],
    archives: list[Path],
    checkpoint: dict[str, Any],
    preprocessing: dict[str, Any],
    rows: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    supervision = "\n".join(
        f"{row['clip_id']}|{row['trigger_label']}|{row['source_label']}|"
        f"{row['source_original_label']}|{row['ecotype_label']}|"
        f"{row['event_group_size']}"
        for row in rows
    )
    return {
        "split": split,
        "manifests": [file_identity(path) for path in manifests],
        "archives": [file_identity(path) for path in archives],
        "checkpoint": checkpoint,
        "preprocessing": preprocessing,
        "rows": len(rows),
        "clip_id_digest": hashlib.sha256("\n".join(row["clip_id"] for row in rows).encode()).hexdigest(),
        "supervision_digest": hashlib.sha256(supervision.encode()).hexdigest(),
        "seed": seed,
    }


def cache_paths(cache_dir: Path, split: str) -> tuple[Path, Path, Path]:
    return (
        cache_dir / f"{split}_embeddings.npy",
        cache_dir / f"{split}_labels.npz",
        cache_dir / f"{split}_cache.json",
    )


def load_cache(
    cache_dir: Path, split: str, signature: dict[str, Any]
) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
    embedding_path, label_path, metadata_path = cache_paths(cache_dir, split)
    if not all(path.exists() for path in (embedding_path, label_path, metadata_path)):
        return None
    with metadata_path.open("r", encoding="utf-8") as handle:
        if json.load(handle).get("signature") != signature:
            return None
    embeddings = np.load(embedding_path, mmap_mode="r")
    label_file = np.load(label_path, allow_pickle=False)
    labels = {name: label_file[name] for name in label_file.files}
    required_labels = {
        "trigger", "source", "source_original", "ecotype", "event_group_size", "clip_id"
    }
    if not required_labels.issubset(labels) or len(embeddings) != len(labels["source"]):
        return None
    print(f"Reusing {split} embedding cache: {len(embeddings):,} clips")
    return embeddings, labels


def extract_embeddings(
    split: str,
    dataset: ArchiveManifestDataset,
    model: Any,
    collator: ArchiveAudioCollator,
    device: torch.device,
    cache_dir: Path,
    signature: dict[str, Any],
    batch_size: int,
    workers: int,
    multi_gpu: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    embedding_path, label_path, metadata_path = cache_paths(cache_dir, split)
    hidden_size = int(model.config.hidden_size)
    embeddings = np.lib.format.open_memmap(
        embedding_path, mode="w+", dtype=np.float32, shape=(len(dataset), hidden_size)
    )
    trigger = np.empty(len(dataset), dtype=np.int64)
    source = np.empty(len(dataset), dtype=np.int64)
    source_original = np.empty(len(dataset), dtype=np.int64)
    ecotype = np.empty(len(dataset), dtype=np.int64)
    event_group_size = np.empty(len(dataset), dtype=np.int64)
    clip_ids: list[str] = []
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    offset = 0
    extractor: nn.Module = FrozenAstEmbeddingExtractor(model.ast).to(device)
    if multi_gpu and device.type == "cuda" and torch.cuda.device_count() > 1:
        device_ids = list(range(torch.cuda.device_count()))
        extractor = nn.DataParallel(extractor, device_ids=device_ids)
        print(
            f"Using DataParallel across {len(device_ids)} GPUs for frozen "
            "embedding extraction"
        )
    extractor.eval()
    print(f"Extracting {split} embeddings: {len(dataset):,} clips")
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            values = batch["input_values"].to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                pooled = extractor(values)
            count = len(values)
            embeddings[offset : offset + count] = pooled.float().cpu().numpy()
            trigger[offset : offset + count] = batch["trigger_labels"].numpy()
            source[offset : offset + count] = batch["source_labels"].numpy()
            source_original[offset : offset + count] = batch["source_original_labels"].numpy()
            ecotype[offset : offset + count] = batch["ecotype_labels"].numpy()
            event_group_size[offset : offset + count] = batch["event_group_sizes"].numpy()
            clip_ids.extend(batch["clip_ids"])
            offset += count
            if batch_index % 250 == 0 or offset == len(dataset):
                print(f"  {split}: {offset:,}/{len(dataset):,}")
    embeddings.flush()
    np.savez_compressed(
        label_path,
        trigger=trigger,
        source=source,
        source_original=source_original,
        ecotype=ecotype,
        event_group_size=event_group_size,
        clip_id=np.asarray(clip_ids, dtype=str),
    )
    atomic_json(
        metadata_path,
        {"signature": signature, "rows": len(dataset), "hidden_size": hidden_size},
    )
    return np.load(embedding_path, mmap_mode="r"), {
        "trigger": trigger,
        "source": source,
        "source_original": source_original,
        "ecotype": ecotype,
        "event_group_size": event_group_size,
        "clip_id": np.asarray(clip_ids, dtype=str),
    }


def f1(true: np.ndarray, predicted: np.ndarray, average: str, **kwargs: Any) -> float:
    return float(
        precision_recall_fscore_support(
            true, predicted, average=average, zero_division=0, **kwargs
        )[2]
    )


def class_f1(true: np.ndarray, predicted: np.ndarray, class_id: int) -> float:
    return float(
        precision_recall_fscore_support(
            true, predicted, labels=[class_id], average=None, zero_division=0
        )[2][0]
    )


def metrics_for_predictions(
    labels: dict[str, np.ndarray], predictions: dict[str, np.ndarray]
) -> dict[str, float]:
    result: dict[str, float] = {}
    trigger_mask = labels["trigger"] != IGNORE_INDEX
    if np.any(trigger_mask):
        trigger_true = labels["trigger"][trigger_mask]
        trigger_pred = predictions["trigger"][trigger_mask]
        result["trigger_accuracy"] = float(accuracy_score(trigger_true, trigger_pred))
        result["trigger_f1"] = f1(
            trigger_true,
            trigger_pred,
            "binary",
            pos_label=TRIGGER_LABELS["known_whale"],
        )
    else:
        result["trigger_accuracy"] = 0.0
        result["trigger_f1"] = 0.0
    source_mask = labels["source"] != IGNORE_INDEX
    if np.any(source_mask):
        source_true = labels["source"][source_mask]
        source_pred = predictions["source"][source_mask]
        result["source_accuracy"] = float(accuracy_score(source_true, source_pred))
        result["source_macro_f1"] = f1(source_true, source_pred, "macro")
        for class_id, name in SOURCE_ID2LABEL.items():
            result[f"source_f1_{name}"] = class_f1(source_true, source_pred, class_id)
    else:
        result["source_accuracy"] = 0.0
        result["source_macro_f1"] = 0.0
        for name in SOURCE_ID2LABEL.values():
            result[f"source_f1_{name}"] = 0.0
    if "source_original" in labels:
        original_true = labels["source_original"]
        result["source_all_rows_accuracy"] = float(
            accuracy_score(original_true, predictions["source"])
        )
        result["source_all_rows_macro_f1"] = f1(
            original_true, predictions["source"], "macro"
        )
    ecotype_mask = labels["ecotype"] != IGNORE_INDEX
    if np.any(ecotype_mask):
        true = labels["ecotype"][ecotype_mask]
        pred = predictions["ecotype"][ecotype_mask]
        result["ecotype_accuracy"] = float(accuracy_score(true, pred))
        result["ecotype_macro_f1"] = f1(true, pred, "macro")
        for class_id, name in ECOTYPE_ID2LABEL.items():
            result[f"ecotype_f1_{name}"] = class_f1(true, pred, class_id)
    else:
        result["ecotype_accuracy"] = 0.0
        result["ecotype_macro_f1"] = 0.0
    result["combined_score"] = (
        0.3 * result["trigger_f1"]
        + 0.4 * result["source_macro_f1"]
        + 0.3 * result["ecotype_macro_f1"]
    )
    return result


def print_epoch_metrics(
    epoch: int, train_loss: float, metrics: dict[str, float]
) -> None:
    """Print a complete, consistently ordered validation report."""
    print(f"\nValidation metrics after epoch {epoch}")
    print(f"  {'train_loss':31s}: {train_loss:.6f}")
    ordered_names = [
        "loss",
        "trigger_accuracy",
        "trigger_f1",
        "source_accuracy",
        "source_macro_f1",
        *[f"source_f1_{name}" for name in SOURCE_LABELS],
        "source_all_rows_accuracy",
        "source_all_rows_macro_f1",
        "ecotype_accuracy",
        "ecotype_macro_f1",
        *[f"ecotype_f1_{name}" for name in ECOTYPE_LABELS],
        "combined_score",
    ]
    printed: set[str] = set()
    for name in ordered_names:
        if name in metrics:
            label = "validation_loss" if name == "loss" else name
            print(f"  {label:31s}: {metrics[name]:.6f}")
            printed.add(name)
    for name in sorted(metrics):
        if name not in printed:
            print(f"  {name:31s}: {metrics[name]:.6f}")


def predict(
    head: FrozenMultispeciesHeads,
    embeddings: np.ndarray,
    labels: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.asarray(embeddings))), batch_size=batch_size
    )
    parts: list[list[np.ndarray]] = [[], [], []]
    head.eval()
    with torch.inference_mode():
        for (values,) in loader:
            outputs = head(values.to(device, non_blocking=True))
            for index, output in enumerate(outputs):
                parts[index].append(output.cpu().numpy())
    logits = [np.concatenate(group) for group in parts]
    predictions = {
        "trigger": logits[0].argmax(axis=1),
        "source": logits[1].argmax(axis=1),
        "ecotype": logits[2].argmax(axis=1),
        "trigger_logits": logits[0],
        "source_logits": logits[1],
        "ecotype_logits": logits[2],
    }
    return metrics_for_predictions(labels, predictions), predictions


def automatic_weights(values: np.ndarray, classes: int, ignore_index: int | None = None) -> list[float]:
    if ignore_index is not None:
        values = values[values != ignore_index]
    counts = np.bincount(values, minlength=classes)
    if np.any(counts == 0):
        raise ValueError(f"All classes must occur when automatic weights are enabled: {counts.tolist()}")
    weights = len(values) / (classes * counts.astype(np.float64))
    return weights.tolist()


def weight_tensor(values: list[float] | None, device: torch.device) -> torch.Tensor | None:
    return None if values is None else torch.tensor(values, dtype=torch.float32, device=device)


def training_sampler(
    event_group_sizes: Collection[int],
    event_group_mode: str,
    domain_sizes: Collection[int],
    domain_mode: str,
    seed: int,
) -> WeightedRandomSampler | None:
    if event_group_mode == "none" and domain_mode == "none":
        return None
    event_sizes = np.asarray(list(event_group_sizes), dtype=np.float64)
    domains = np.asarray(list(domain_sizes), dtype=np.float64)
    if len(event_sizes) == 0 or len(event_sizes) != len(domains):
        raise ValueError("Sampling metadata must be non-empty and aligned")
    if np.any(event_sizes < 1):
        raise ValueError("Event group sizes must be positive")
    if np.any(domains < 1):
        raise ValueError("Domain sizes must be positive")
    weights = np.ones(len(event_sizes), dtype=np.float64)
    if event_group_mode == "inverse_size":
        weights /= event_sizes
    if domain_mode == "inverse_sqrt":
        weights /= np.sqrt(domains)
    elif domain_mode == "inverse_frequency":
        weights /= domains
    weights /= weights.mean()
    return WeightedRandomSampler(
        torch.from_numpy(weights),
        num_samples=len(weights),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def train_head(
    args: argparse.Namespace,
    head: FrozenMultispeciesHeads,
    train_embeddings: np.ndarray,
    train_labels: dict[str, np.ndarray],
    val_embeddings: np.ndarray,
    val_labels: dict[str, np.ndarray],
    weights: dict[str, list[float] | None],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], pd.DataFrame]:
    dataset = TensorDataset(
        torch.from_numpy(np.asarray(train_embeddings)),
        torch.from_numpy(train_labels["trigger"]),
        torch.from_numpy(train_labels["source"]),
        torch.from_numpy(train_labels["ecotype"]),
    )
    sampler = training_sampler(
        train_labels["event_group_size"],
        args.event_group_sampling,
        train_labels["domain_size"],
        args.domain_balanced_sampling,
        args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.head_batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        generator=torch.Generator().manual_seed(args.seed) if sampler is None else None,
        pin_memory=device.type == "cuda",
    )
    head.to(device)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": list(head.trigger_classifier.parameters())
                + list(head.source_classifier.parameters()),
                "lr": args.learning_rate,
            },
            {"params": head.ecotype_classifier.parameters(), "lr": args.ecotype_learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    tensors = {name: weight_tensor(value, device) for name, value in weights.items()}
    best_score = -math.inf
    best_state: dict[str, torch.Tensor] = {}
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        total_loss = 0.0
        examples = 0
        interval_loss = 0.0
        interval_examples = 0
        interval_batches = 0
        epoch_started = time.monotonic()
        interval_started = epoch_started
        for batch_index, (features, trigger, source, ecotype) in enumerate(loader, start=1):
            features = features.to(device, non_blocking=True)
            trigger = trigger.to(device, non_blocking=True)
            source = source.to(device, non_blocking=True)
            ecotype = ecotype.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            trigger_logits, source_logits, ecotype_logits = head(features)
            loss = multitask_loss(
                (trigger_logits, source_logits, ecotype_logits),
                trigger,
                source,
                ecotype,
                tensors,
                args,
            )
            loss.backward()
            optimizer.step()
            batch_examples = len(features)
            weighted_loss = float(loss.detach()) * batch_examples
            total_loss += weighted_loss
            examples += batch_examples
            interval_loss += weighted_loss
            interval_examples += batch_examples
            interval_batches += 1
            if (
                batch_index % args.progress_every_batches == 0
                or batch_index == len(loader)
            ):
                now = time.monotonic()
                elapsed = max(now - epoch_started, 1e-9)
                interval_elapsed = max(now - interval_started, 1e-9)
                batch_rate = batch_index / elapsed
                remaining = len(loader) - batch_index
                eta = remaining / batch_rate if batch_rate > 0 else 0.0
                print(
                    f"  epoch {epoch}: {batch_index:,}/{len(loader):,} batches; "
                    f"recent_loss={interval_loss / max(interval_examples, 1):.5f}; "
                    f"running_loss={total_loss / max(examples, 1):.5f}; "
                    f"elapsed={format_duration(elapsed)}; "
                    f"epoch_eta={format_duration(eta)}; "
                    f"rate={interval_batches / interval_elapsed:.2f} batch/s"
                )
                interval_loss = 0.0
                interval_examples = 0
                interval_batches = 0
                interval_started = now
        metrics, _ = predict(
            head, val_embeddings, val_labels, args.head_batch_size, device
        )
        row = {"epoch": float(epoch), "train_loss": total_loss / max(examples, 1), **metrics}
        history.append(row)
        print_epoch_metrics(epoch, row["train_loss"], metrics)
        if metrics["combined_score"] > best_score + 1e-8:
            best_score = metrics["combined_score"]
            best_state = {
                name: value.detach().cpu().clone() for name, value in head.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if args.early_stopping_patience and stale >= args.early_stopping_patience:
                print(f"Early stopping after {stale} non-improving epochs")
                break
    if not best_state:
        raise RuntimeError("No best head checkpoint was selected")
    return best_state, pd.DataFrame(history)


def multitask_loss(
    logits: tuple[torch.Tensor, ...],
    trigger: torch.Tensor,
    source: torch.Tensor,
    ecotype: torch.Tensor,
    weights: dict[str, torch.Tensor | None],
    args: argparse.Namespace,
) -> torch.Tensor:
    trigger_logits, source_logits, ecotype_logits = logits
    losses: list[torch.Tensor] = []
    source_mask = source != IGNORE_INDEX
    if torch.any(source_mask):
        losses.append(
            args.source_loss_weight
            * nn.functional.cross_entropy(
                source_logits[source_mask], source[source_mask], weight=weights["source"]
            )
        )
    trigger_mask = trigger != IGNORE_INDEX
    if torch.any(trigger_mask):
        losses.append(
            args.trigger_loss_weight
            * nn.functional.cross_entropy(
                trigger_logits[trigger_mask],
                trigger[trigger_mask],
                weight=weights["trigger"],
            )
        )
    ecotype_mask = ecotype != IGNORE_INDEX
    if torch.any(ecotype_mask):
        losses.append(
            args.ecotype_loss_weight
            * nn.functional.cross_entropy(
                ecotype_logits[ecotype_mask],
                ecotype[ecotype_mask],
                weight=weights["ecotype"],
            )
        )
    if not losses:
        return sum(value.sum() for value in logits) * 0.0
    return torch.stack(losses).sum()


def evaluate_audio_model(
    model: nn.Module,
    dataset: ArchiveManifestDataset,
    collator: ArchiveAudioCollator,
    batch_size: int,
    workers: int,
    device: torch.device,
    weight_values: dict[str, list[float] | None],
    args: argparse.Namespace,
) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray]]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    weights = {name: weight_tensor(value, device) for name, value in weight_values.items()}
    logit_parts: list[list[np.ndarray]] = [[], [], []]
    label_parts: dict[str, list[np.ndarray]] = {
        "trigger": [], "source": [], "source_original": [], "ecotype": []
    }
    clip_ids: list[str] = []
    total_loss = 0.0
    examples = 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            values = batch["input_values"].to(device, non_blocking=True)
            trigger = batch["trigger_labels"].to(device, non_blocking=True)
            source = batch["source_labels"].to(device, non_blocking=True)
            source_original = batch["source_original_labels"]
            ecotype = batch["ecotype_labels"].to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                logits = model(values)
                loss = multitask_loss(logits, trigger, source, ecotype, weights, args)
            total_loss += float(loss) * len(values)
            examples += len(values)
            for index, value in enumerate(logits):
                logit_parts[index].append(value.float().cpu().numpy())
            label_parts["trigger"].append(trigger.cpu().numpy())
            label_parts["source"].append(source.cpu().numpy())
            label_parts["source_original"].append(source_original.numpy())
            label_parts["ecotype"].append(ecotype.cpu().numpy())
            clip_ids.extend(batch["clip_ids"])
    logits = [np.concatenate(group) for group in logit_parts]
    labels = {name: np.concatenate(group) for name, group in label_parts.items()}
    labels["clip_id"] = np.asarray(clip_ids, dtype=str)
    predictions = {
        "trigger": logits[0].argmax(axis=1),
        "source": logits[1].argmax(axis=1),
        "ecotype": logits[2].argmax(axis=1),
        "trigger_logits": logits[0],
        "source_logits": logits[1],
        "ecotype_logits": logits[2],
    }
    metrics = metrics_for_predictions(labels, predictions)
    metrics["loss"] = total_loss / max(examples, 1)
    return metrics, predictions, labels


def ordered_dataset_hash(dataset: ArchiveManifestDataset) -> str:
    digest = hashlib.sha256()
    for row in dataset.rows:
        domain_size_value = clean(row.get("domain_size"))
        event_group_size_value = clean(row.get("event_group_size"))
        signature = {
            "clip_id": clean(row.get("clip_id")),
            "trigger_label": int(row["trigger_label"]),
            "source_label": int(row["source_label"]),
            "ecotype_label": int(row["ecotype_label"]),
            "event_group_size": (
                int(event_group_size_value) if event_group_size_value else None
            ),
            # Validation rows are not sampled and therefore do not carry this
            # training-only field.
            "domain_size": int(domain_size_value) if domain_size_value else None,
        }
        digest.update(
            json.dumps(signature, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def resolve_training_state_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        resolved = resolved / "training_state_last.pt"
    if not resolved.is_file():
        raise FileNotFoundError(f"Training state not found: {resolved}")
    return resolved


def move_optimizer_state_to_device(
    optimizer: torch.optim.Optimizer, device: torch.device
) -> None:
    for state in optimizer.state.values():
        for name, value in state.items():
            if torch.is_tensor(value):
                state[name] = value.to(device)


def load_training_state(path: Path) -> dict[str, object]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        raise RuntimeError(f"Training state is not a dictionary: {path}")
    if state.get("format") != "multispecies_cetacean_training_state_v1":
        raise RuntimeError(
            f"Unsupported training-state format in {path}: {state.get('format')!r}"
        )
    return state


def train_audio_model(
    args: argparse.Namespace,
    model: MultispeciesCetaceanModel,
    train_dataset: ArchiveManifestDataset,
    val_dataset: ArchiveManifestDataset,
    train_collator: ArchiveAudioCollator,
    validation_collator: ArchiveAudioCollator,
    weight_values: dict[str, list[float] | None],
    device: torch.device,
    output_dir: Path,
) -> tuple[dict[str, torch.Tensor], pd.DataFrame, dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray]]:
    sampler = training_sampler(
        (row["event_group_size"] for row in train_dataset.rows),
        args.event_group_sampling,
        (row["domain_size"] for row in train_dataset.rows),
        args.domain_balanced_sampling,
        args.seed,
    )
    loader_generator = torch.Generator().manual_seed(args.seed)
    sampler_generator = sampler.generator if sampler is not None else None
    resumable = bool(args.save_training_state or args.resume_training_state)
    loader = DataLoader(
        train_dataset,
        batch_size=args.embedding_batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        generator=loader_generator,
        collate_fn=train_collator,
        num_workers=args.preprocessing_workers,
        pin_memory=device.type == "cuda",
        # Recreating workers each epoch makes their random augmentation seeds
        # reproducible across a process boundary when a run is resumed.
        persistent_workers=args.preprocessing_workers > 0 and not resumable,
    )
    model.to(device)
    training_model: nn.Module = model
    if args.multi_gpu:
        visible_gpus = torch.cuda.device_count()
        if device.type != "cuda" or visible_gpus < 2:
            print(
                "Multi-GPU requested, but fewer than two CUDA GPUs are visible; "
                "continuing on one device."
            )
        else:
            device_ids = list(range(visible_gpus))
            training_model = nn.DataParallel(model, device_ids=device_ids)
            print(
                f"Using DataParallel across {visible_gpus} GPUs: "
                + ", ".join(torch.cuda.get_device_name(index) for index in device_ids)
            )
    head_parameters = (
        list(model.trigger_classifier.parameters())
        + list(model.source_classifier.parameters())
        + list(model.ecotype_classifier.parameters())
    )
    groups = [{"params": head_parameters, "lr": args.learning_rate}]
    backbone_parameters = [parameter for parameter in model.ast.parameters() if parameter.requires_grad]
    if backbone_parameters:
        groups.append({"params": backbone_parameters, "lr": args.backbone_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(loader) / args.gradient_accumulation_steps)
    total_updates = updates_per_epoch * args.epochs
    scheduler = get_scheduler(
        args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=round(total_updates * args.warmup_ratio),
        num_training_steps=total_updates,
    )
    weights = {name: weight_tensor(value, device) for name, value in weight_values.items()}
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    state_signature = {
        "total_epochs": int(args.epochs),
        "updates_per_epoch": int(updates_per_epoch),
        "total_updates": int(total_updates),
        "train_clip_count": int(len(train_dataset)),
        "train_dataset_hash": ordered_dataset_hash(train_dataset),
        "validation_clip_count": int(len(val_dataset)),
        "validation_dataset_hash": ordered_dataset_hash(val_dataset),
        "embedding_batch_size": int(args.embedding_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "lr_scheduler_type": str(args.lr_scheduler_type),
        "warmup_ratio": float(args.warmup_ratio),
        "learning_rate": float(args.learning_rate),
        "backbone_learning_rate": float(args.backbone_learning_rate),
        "weight_decay": float(args.weight_decay),
        "dropout": float(args.dropout),
        "max_grad_norm": float(args.max_grad_norm),
        "early_stopping_patience": int(args.early_stopping_patience),
        "seed": int(args.seed),
        "event_group_sampling": str(args.event_group_sampling),
        "domain_balanced_sampling": str(args.domain_balanced_sampling),
        "loss_weights": {
            "trigger": float(args.trigger_loss_weight),
            "source": float(args.source_loss_weight),
            "ecotype": float(args.ecotype_loss_weight),
        },
        "class_weights": weight_values,
        "preprocessing": {
            "clip_seconds": float(args.clip_seconds),
            "runtime_resample": bool(args.runtime_resample),
            "mean_subtract_argument": args.mean_subtract,
            "high_pass_filter_argument": args.high_pass_filter,
            "high_pass_cutoff_hz_argument": args.high_pass_cutoff_hz,
            "high_pass_order_argument": args.high_pass_order,
        },
        "augmentation": {
            "random_gain": bool(args.random_gain),
            "random_gain_prob": float(args.random_gain_prob),
            "gain_db": float(args.gain_db),
            "gain_clipping_mode": str(args.gain_clipping_mode),
            "time_shift": bool(args.time_shift),
            "time_shift_prob": float(args.time_shift_prob),
            "max_shift_ms": float(args.max_shift_ms),
            "time_shift_fade_ms": float(args.time_shift_fade_ms),
            "filteraugment": bool(args.filteraugment),
            "filteraugment_prob": float(args.filteraugment_prob),
            "filteraugment_mode": str(args.filteraugment_mode),
            "filteraugment_num_bands_min": int(args.filteraugment_num_bands_min),
            "filteraugment_num_bands_max": int(args.filteraugment_num_bands_max),
            "filteraugment_gain_db_min": float(args.filteraugment_gain_db_min),
            "filteraugment_gain_db_max": float(args.filteraugment_gain_db_max),
            "filteraugment_min_bandwidth_bins": int(
                args.filteraugment_min_bandwidth_bins
            ),
        },
    }
    level_normalization_signature = {
        "level_normalization_argument": args.level_normalization,
        "level_normalization_mode_argument": args.level_normalization_mode,
        "target_active_rms_dbfs_argument": args.target_active_rms_dbfs,
        "level_normalization_max_gain_db_argument": (
            args.level_normalization_max_gain_db
        ),
        "level_normalization_max_attenuation_db_argument": (
            args.level_normalization_max_attenuation_db
        ),
        "level_normalization_floor_dbfs_argument": (
            args.level_normalization_floor_dbfs
        ),
        "level_normalization_active_percentile_argument": (
            args.level_normalization_active_percentile
        ),
    }
    # Preserve exact compatibility with training states created before level
    # normalization was added. New fields become part of the signature only
    # when the user explicitly configures this preprocessing step.
    if any(value is not None for value in level_normalization_signature.values()):
        state_signature["preprocessing"].update(level_normalization_signature)
    best_score = -math.inf
    best_state: dict[str, torch.Tensor] = {}
    best_evaluation: tuple[dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray]] | None = None
    history: list[dict[str, float]] = []
    stale = 0
    completed_epochs = 0
    if args.resume_training_state:
        resume_path = resolve_training_state_path(args.resume_training_state)
        saved = load_training_state(resume_path)
        saved_signature = saved.get("signature")
        if saved_signature != state_signature:
            mismatches: list[str] = []
            saved_signature_dict = saved_signature if isinstance(saved_signature, dict) else {}
            for name in sorted(set(state_signature) | set(saved_signature_dict)):
                expected = saved_signature_dict.get(name, "<missing>")
                actual = state_signature.get(name, "<missing>")
                if expected != actual:
                    mismatches.append(f"  {name}: saved={expected!r}, current={actual!r}")
            raise RuntimeError(
                "Resume settings/data do not match the saved training state:\n"
                + "\n".join(mismatches)
            )
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        move_optimizer_state_to_device(optimizer, device)
        scheduler.load_state_dict(saved["scheduler_state"])
        scaler.load_state_dict(saved["scaler_state"])
        completed_epochs = int(saved["completed_epochs"])
        best_score = float(saved["best_score"])
        best_state = saved["best_state"]
        best_evaluation = saved["best_evaluation"]
        history = list(saved["history"])
        stale = int(saved["stale"])
        random.setstate(saved["python_random_state"])
        np.random.set_state(saved["numpy_random_state"])
        torch.set_rng_state(saved["torch_random_state"])
        if device.type == "cuda" and saved.get("cuda_random_states") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_random_states"])
        loader_generator.set_state(saved["loader_generator_state"])
        if sampler_generator is not None:
            sampler_state = saved.get("sampler_generator_state")
            if sampler_state is None:
                raise RuntimeError("Saved state is missing the sampler generator state")
            sampler_generator.set_state(sampler_state)
        print(
            f"Resumed exact training state from {resume_path}: "
            f"{completed_epochs}/{args.epochs} epochs complete; "
            f"current learning rates={scheduler.get_last_lr()}"
        )
    if completed_epochs >= args.epochs:
        raise RuntimeError(
            f"Training state already completed {completed_epochs} epochs, "
            f"which meets --epochs {args.epochs}"
        )
    remaining_epochs = args.epochs - completed_epochs
    epochs_this_run = (
        remaining_epochs
        if args.max_epochs_this_run is None
        else min(remaining_epochs, args.max_epochs_this_run)
    )
    final_epoch_this_run = completed_epochs + epochs_this_run
    print(
        f"Global schedule: {args.epochs} epochs; this process will run epochs "
        f"{completed_epochs + 1}-{final_epoch_this_run}."
    )
    for epoch in range(completed_epochs + 1, final_epoch_this_run + 1):
        training_model.train()
        epoch_started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        examples = 0
        interval_loss = 0.0
        interval_examples = 0
        for batch_index, batch in enumerate(loader, start=1):
            values = batch["input_values"].to(device, non_blocking=True)
            trigger = batch["trigger_labels"].to(device, non_blocking=True)
            source = batch["source_labels"].to(device, non_blocking=True)
            ecotype = batch["ecotype_labels"].to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                logits = training_model(values)
                raw_loss = multitask_loss(logits, trigger, source, ecotype, weights, args)
                loss = raw_loss / args.gradient_accumulation_steps
            scaler.scale(loss).backward()
            should_step = (
                batch_index % args.gradient_accumulation_steps == 0
                or batch_index == len(loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scale_before_step = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer_step_succeeded = (
                    not scaler.is_enabled() or scaler.get_scale() >= scale_before_step
                )
                optimizer.zero_grad(set_to_none=True)
                if optimizer_step_succeeded:
                    scheduler.step()
            total_loss += float(raw_loss.detach()) * len(values)
            examples += len(values)
            interval_loss += float(raw_loss.detach()) * len(values)
            interval_examples += len(values)
            if batch_index % args.progress_every_batches == 0 or batch_index == len(loader):
                elapsed = time.monotonic() - epoch_started
                batches_per_second = batch_index / max(elapsed, 1e-9)
                remaining_seconds = (
                    len(loader) - batch_index
                ) / max(batches_per_second, 1e-9)
                print(
                    f"  epoch {epoch}: {batch_index:,}/{len(loader):,} batches; "
                    f"recent_loss={interval_loss / max(interval_examples, 1):.5f}; "
                    f"running_loss={total_loss / max(examples, 1):.5f}; "
                    f"elapsed={format_duration(elapsed)}; "
                    f"epoch_eta={format_duration(remaining_seconds)}; "
                    f"rate={batches_per_second:.2f} batch/s"
                )
                interval_loss = 0.0
                interval_examples = 0
        evaluation = evaluate_audio_model(
            training_model,
            val_dataset,
            validation_collator,
            args.embedding_batch_size,
            args.preprocessing_workers,
            device,
            weight_values,
            args,
        )
        metrics, _, _ = evaluation
        row = {"epoch": float(epoch), "train_loss": total_loss / max(examples, 1), **metrics}
        history.append(row)
        print_epoch_metrics(epoch, row["train_loss"], metrics)
        if metrics["combined_score"] > best_score + 1e-8:
            best_score = metrics["combined_score"]
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
            best_evaluation = evaluation
            stale = 0
        else:
            stale += 1
        should_stop = bool(
            args.early_stopping_patience and stale >= args.early_stopping_patience
        )
        if resumable:
            training_state_path = output_dir / "training_state_last.pt"
            atomic_torch_save(
                training_state_path,
                {
                    "format": "multispecies_cetacean_training_state_v1",
                    "signature": state_signature,
                    "completed_epochs": int(epoch),
                    "model_state": {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    },
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "best_score": float(best_score),
                    "best_state": best_state,
                    "best_evaluation": best_evaluation,
                    "history": history,
                    "stale": int(stale),
                    "python_random_state": random.getstate(),
                    "numpy_random_state": np.random.get_state(),
                    "torch_random_state": torch.get_rng_state(),
                    "cuda_random_states": (
                        torch.cuda.get_rng_state_all() if device.type == "cuda" else None
                    ),
                    "loader_generator_state": loader_generator.get_state(),
                    "sampler_generator_state": (
                        sampler_generator.get_state()
                        if sampler_generator is not None
                        else None
                    ),
                },
            )
            print(f"Saved resumable training state: {training_state_path}")
        if should_stop:
            print(f"Early stopping after {stale} non-improving epochs")
            break
    if not best_state or best_evaluation is None:
        raise RuntimeError("No best full-model checkpoint was selected")
    return best_state, pd.DataFrame(history), *best_evaluation


def confusion_frame(
    true: np.ndarray, predicted: np.ndarray, id2label: dict[int, str]
) -> pd.DataFrame:
    ids = sorted(id2label)
    names = [id2label[index] for index in ids]
    return pd.DataFrame(
        confusion_matrix(true, predicted, labels=ids),
        index=[f"actual_{name}" for name in names],
        columns=[f"predicted_{name}" for name in names],
    )


def label_counts(values: np.ndarray, id2label: dict[int, str]) -> dict[str, int]:
    counts = Counter(values.tolist())
    return {name: counts[index] for index, name in id2label.items()}


def save_loss_plot(history: pd.DataFrame, output_path: Path) -> None:
    """Save available epoch-level training and validation loss curves."""
    if history.empty or "epoch" not in history or "train_loss" not in history:
        print("Loss plot skipped: training history does not contain loss values")
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(8, 5))
        axis.plot(history["epoch"], history["train_loss"], marker="o", label="Training loss")
        if "loss" in history and history["loss"].notna().any():
            axis.plot(history["epoch"], history["loss"], marker="o", label="Validation loss")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.set_title("Training and validation loss")
        axis.grid(True, alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(figure)
        print(f"Saved loss plot:        {output_path}")
    except Exception as exc:
        print(f"WARNING: could not save loss plot: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        action="append",
        default=None,
        help="Root searched recursively for shard manifests; repeatable (default: /kaggle/input).",
    )
    parser.add_argument("--manifest-name", default="multispecies_cetacean_manifest.csv")
    parser.add_argument(
        "--input-dataset-id-regex",
        help=(
            "Optional full-match regex for Kaggle dataset IDs. Use this to select "
            "only the physical V3 shards when V2 or ablation datasets are attached."
        ),
    )
    parser.add_argument(
        "--exclude-training-clips-csv",
        type=Path,
        action="append",
        default=[],
        help=(
            "CSV containing a clip_id column (or one-ID-per-line text file) whose "
            "matching rows are excluded from the training split only; repeatable."
        ),
    )
    parser.add_argument(
        "--exclude-remote-data",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Exclude original remote_seek rows and synthetic mixtures whose donor "
            "or background source recording was remote (default: disabled)."
        ),
    )
    parser.add_argument(
        "--exclude-remote-background",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Exclude original background clips sampled from remote_seek recordings "
            "and synthetic mixtures using a remote background recording, while "
            "retaining annotated remote clips and remote annotated foreground donors "
            "(default: disabled)."
        ),
    )
    parser.add_argument(
        "--overlap-audit-csv",
        type=Path,
        help="Optional annotation_id-keyed overlap sidecar used for per-head masking.",
    )
    parser.add_argument(
        "--overlap-conflict-policy",
        choices=["mask", "exclude", "include"],
        default="mask",
        help=(
            "How to apply sidecar recommendations: mask only affected head losses "
            "(default), exclude conflicting clips entirely, or include all supervision."
        ),
    )
    parser.add_argument(
        "--require-overlap-audit-coverage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require every annotated shard row to occur in the supplied sidecar.",
    )
    parser.add_argument(
        "--event-group-sampling",
        choices=["none", "inverse_size"],
        default="none",
        help=(
            "Optional training sampler based on the sidecar event groups. "
            "inverse_size gives each annotated event approximately equal total "
            "sampling weight; ambient background rows remain singleton groups."
        ),
    )
    parser.add_argument(
        "--domain-balanced-sampling",
        choices=["none", "inverse_sqrt", "inverse_frequency"],
        default="none",
        help=(
            "Optional domain-aware training sampler. inverse_sqrt tempers large-domain "
            "dominance while retaining some frequency information; inverse_frequency "
            "gives each observed domain approximately equal total sampling probability."
        ),
    )
    parser.add_argument(
        "--domain-columns",
        nargs="+",
        default=["Provider", "Dataset"],
        help=(
            "Manifest columns whose combined values define a sampling domain "
            "(default: Provider Dataset)."
        ),
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--output-dir",
        default="/kaggle/working/multispecies_cetacean_model",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
        help=(
            "Total epochs in the global learning-rate schedule. When splitting a "
            "run across sessions, keep this value unchanged in every session."
        ),
    )
    parser.add_argument(
        "--max-epochs-this-run",
        type=int,
        help=(
            "Optional cap on epochs executed in this process. For example, use "
            "--epochs 7 --max-epochs-this-run 4, then resume to run epochs 5-7."
        ),
    )
    parser.add_argument(
        "--save-training-state",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Save output-dir/training_state_last.pt after every full-model epoch. "
            "The rolling checkpoint includes current/best model weights, optimizer, "
            "scheduler, AMP scaler, history, and random-generator states."
        ),
    )
    parser.add_argument(
        "--resume-training-state",
        type=Path,
        help=(
            "Resume full-model training from training_state_last.pt. A directory is "
            "accepted and resolves to its training_state_last.pt file."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-6)
    parser.add_argument("--ecotype-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--head-batch-size", type=int, default=2048)
    parser.add_argument("--preprocessing-workers", type=int, default=2)
    parser.add_argument(
        "--progress-every-batches",
        type=int,
        default=100,
        help="Print training loss, rate, and epoch ETA every N batches.",
    )
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument(
        "--multi-gpu",
        action="store_true",
        help=(
            "Use all visible CUDA GPUs with PyTorch DataParallel during full-backbone "
            "training and frozen-backbone embedding extraction."
        ),
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--lr-scheduler-type",
        choices=["linear", "constant_with_warmup", "cosine"],
        default="linear",
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--max-train-files", type=int)
    parser.add_argument("--max-val-files", type=int)
    parser.add_argument("--clip-seconds", type=float, default=3.0)
    parser.add_argument(
        "--runtime-resample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Resample unmodified supplemental WAVs to 16 kHz in memory during "
            "training without changing the stored dataset files (default: enabled)."
        ),
    )
    parser.add_argument(
        "--undbio-trigger-policy",
        choices=["ignore", "positive", "negative"],
        default="ignore",
    )
    parser.add_argument(
        "--reuse-embedding-cache", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze AST and train heads from one cached embedding per clip.",
    )
    parser.add_argument(
        "--automatic-class-weights", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--trigger-class-weights")
    parser.add_argument("--source-class-weights")
    parser.add_argument("--ecotype-class-weights")
    parser.add_argument("--trigger-loss-weight", type=float, default=1.0)
    parser.add_argument("--source-loss-weight", type=float, default=1.0)
    parser.add_argument("--ecotype-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--mean-subtract", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--high-pass-filter", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--high-pass-cutoff-hz", type=float)
    parser.add_argument("--high-pass-order", type=int)
    parser.add_argument(
        "--level-normalization",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Apply bounded active-RMS waveform normalization after deterministic "
            "filtering and before training-only augmentation."
        ),
    )
    parser.add_argument(
        "--level-normalization-mode",
        choices=["active_rms"],
        default=None,
    )
    parser.add_argument("--target-active-rms-dbfs", type=float)
    parser.add_argument("--level-normalization-max-gain-db", type=float)
    parser.add_argument("--level-normalization-max-attenuation-db", type=float)
    parser.add_argument("--level-normalization-floor-dbfs", type=float)
    parser.add_argument("--level-normalization-active-percentile", type=float)
    parser.add_argument(
        "--random-gain",
        action="store_true",
        help="Apply random waveform gain during full-backbone training only.",
    )
    parser.add_argument("--random-gain-prob", type=float, default=1.0)
    parser.add_argument("--gain-db", type=float, default=6.0)
    parser.add_argument(
        "--gain-clipping-mode",
        choices=["clip", "safe", "normalize", "soft"],
        default="clip",
    )
    parser.add_argument(
        "--time-shift",
        action="store_true",
        help="Apply a zero-padded random time shift during full-backbone training only.",
    )
    parser.add_argument("--time-shift-prob", type=float, default=1.0)
    parser.add_argument("--max-shift-ms", type=float, default=250.0)
    parser.add_argument("--time-shift-fade-ms", type=float, default=0.0)
    parser.add_argument(
        "--filteraugment",
        action="store_true",
        help=(
            "Apply training-only random frequency-response curves to normalized "
            "AST log-mel features during full-backbone training."
        ),
    )
    parser.add_argument(
        "--filteraugment-prob",
        type=float,
        default=0.3,
        help="Per-example FilterAugment probability (default: 0.3).",
    )
    parser.add_argument(
        "--filteraugment-mode",
        choices=["linear", "step"],
        default="linear",
        help="Frequency-response curve type (default: linear).",
    )
    parser.add_argument("--filteraugment-num-bands-min", type=int, default=3)
    parser.add_argument("--filteraugment-num-bands-max", type=int, default=6)
    parser.add_argument("--filteraugment-gain-db-min", type=float, default=-3.0)
    parser.add_argument("--filteraugment-gain-db-max", type=float, default=3.0)
    parser.add_argument("--filteraugment-min-bandwidth-bins", type=int, default=4)
    args = parser.parse_args()
    args.data_root = args.data_root or ["/kaggle/input"]
    if min(
        args.epochs,
        args.embedding_batch_size,
        args.head_batch_size,
        args.gradient_accumulation_steps,
    ) < 1:
        parser.error("epochs and batch sizes must be positive")
    if (
        args.learning_rate <= 0
        or args.ecotype_learning_rate < 0
        or args.backbone_learning_rate < 0
    ):
        parser.error("learning rates must be non-negative and the new-head LR must be positive")
    if not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be at least 0 and less than 1")
    if args.max_grad_norm <= 0:
        parser.error("--max-grad-norm must be positive")
    if args.clip_seconds <= 0:
        parser.error("--clip-seconds must be positive")
    if args.progress_every_batches < 1:
        parser.error("--progress-every-batches must be positive")
    for value, name in (
        (args.random_gain_prob, "--random-gain-prob"),
        (args.time_shift_prob, "--time-shift-prob"),
        (args.filteraugment_prob, "--filteraugment-prob"),
    ):
        if not 0.0 <= value <= 1.0:
            parser.error(f"{name} must be between 0 and 1")
    if args.gain_db < 0:
        parser.error("--gain-db cannot be negative")
    for value, name in (
        (args.level_normalization_max_gain_db, "--level-normalization-max-gain-db"),
        (
            args.level_normalization_max_attenuation_db,
            "--level-normalization-max-attenuation-db",
        ),
    ):
        if value is not None and value < 0:
            parser.error(f"{name} cannot be negative")
    if (
        args.level_normalization_active_percentile is not None
        and not 0.0 <= args.level_normalization_active_percentile < 100.0
    ):
        parser.error("--level-normalization-active-percentile must be in [0, 100)")
    if args.max_shift_ms < 0 or args.time_shift_fade_ms < 0:
        parser.error("time-shift durations cannot be negative")
    if args.max_shift_ms >= args.clip_seconds * 1000.0:
        parser.error("--max-shift-ms must be shorter than --clip-seconds")
    if args.filteraugment_num_bands_min < 1 or args.filteraugment_num_bands_max < 1:
        parser.error("FilterAugment band counts must be positive")
    if args.filteraugment_num_bands_min > args.filteraugment_num_bands_max:
        parser.error(
            "--filteraugment-num-bands-min must be less than or equal to "
            "--filteraugment-num-bands-max"
        )
    if args.filteraugment_gain_db_min > args.filteraugment_gain_db_max:
        parser.error(
            "--filteraugment-gain-db-min must be less than or equal to "
            "--filteraugment-gain-db-max"
        )
    if args.filteraugment_min_bandwidth_bins < 1:
        parser.error("--filteraugment-min-bandwidth-bins must be positive")
    if args.freeze_backbone and (args.random_gain or args.time_shift or args.filteraugment):
        parser.error(
            "stochastic waveform/feature augmentation is unavailable with --freeze-backbone "
            "because each clip is embedded only once"
        )
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.max_epochs_this_run is not None and args.max_epochs_this_run < 1:
        parser.error("--max-epochs-this-run must be positive")
    if args.freeze_backbone and (args.save_training_state or args.resume_training_state):
        parser.error(
            "resumable optimizer/scheduler state is currently supported only for "
            "full-model training without --freeze-backbone"
        )
    return args


def main() -> int:
    args = parse_args()
    if args.exclude_remote_data and args.exclude_remote_background:
        raise ValueError(
            "Choose either --exclude-remote-data or --exclude-remote-background, not both"
        )
    if args.resume_training_state is not None:
        args.resume_training_state = resolve_training_state_path(
            args.resume_training_state
        )
        args.save_training_state = True
    if (
        args.max_epochs_this_run is not None
        and args.max_epochs_this_run < args.epochs
        and not args.save_training_state
    ):
        args.save_training_state = True
        print(
            "Enabled --save-training-state automatically because this process "
            "is capped before the global schedule ends."
        )
    set_seed(args.seed)
    roots = [Path(value).expanduser().resolve() for value in args.data_root]
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)
    output_dir = Path(args.output_dir).expanduser().resolve()
    cache_dir = output_dir / "embedding_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    overlap_audit_path = (
        args.overlap_audit_csv.expanduser().resolve()
        if args.overlap_audit_csv is not None
        else None
    )
    overlap_audit = load_overlap_audit(overlap_audit_path)
    if args.event_group_sampling != "none" and not overlap_audit:
        raise ValueError(
            "--event-group-sampling requires --overlap-audit-csv so event groups "
            "can be identified"
        )
    audit_usage: Counter[str] = Counter()
    remote_filter_usage: Counter[str] = Counter()
    input_dataset_pattern = (
        re.compile(args.input_dataset_id_regex, re.IGNORECASE)
        if args.input_dataset_id_regex
        else None
    )

    train_rows, train_manifests, train_archives = discover_rows(
        roots,
        "train",
        args.manifest_name,
        args.undbio_trigger_policy,
        args.domain_columns,
        overlap_audit,
        args.overlap_conflict_policy,
        args.require_overlap_audit_coverage,
        audit_usage,
        args.exclude_remote_data,
        args.exclude_remote_background,
        remote_filter_usage,
        input_dataset_pattern,
    )
    val_rows, val_manifests, val_archives = discover_rows(
        roots,
        "validation",
        args.manifest_name,
        args.undbio_trigger_policy,
        args.domain_columns,
        overlap_audit,
        args.overlap_conflict_policy,
        args.require_overlap_audit_coverage,
        audit_usage,
        args.exclude_remote_data,
        args.exclude_remote_background,
        remote_filter_usage,
        input_dataset_pattern,
    )
    excluded_training_ids = load_training_clip_exclusions(args.exclude_training_clips_csv)
    matched_training_exclusions: set[str] = set()
    if excluded_training_ids:
        before = len(train_rows)
        matched_training_exclusions = {
            str(row["clip_id"]) for row in train_rows
            if str(row["clip_id"]) in excluded_training_ids
        }
        train_rows = [
            row for row in train_rows
            if str(row["clip_id"]) not in excluded_training_ids
        ]
        if not train_rows:
            raise ValueError("Training clip exclusions removed every training row")
        print("\nTraining clip-ID exclusion enabled")
        print(f"  Requested unique IDs: {len(excluded_training_ids):,}")
        print(f"  Matched training rows: {len(matched_training_exclusions):,}")
        print(f"  Unmatched IDs:         {len(excluded_training_ids - matched_training_exclusions):,}")
        print(f"  Remaining train rows:  {len(train_rows):,} (from {before:,})")
        exclusion_report = pd.DataFrame(
            {
                "clip_id": sorted(excluded_training_ids),
                "matched_training_row": [
                    clip_id in matched_training_exclusions
                    for clip_id in sorted(excluded_training_ids)
                ],
            }
        )
        exclusion_report.to_csv(output_dir / "training_clip_exclusions.csv", index=False)
    train_rows = random_subset(train_rows, args.max_train_files, args.seed)
    val_rows = random_subset(val_rows, args.max_val_files, args.seed + 1)
    train_provenance = data_provenance(train_rows, "train")
    val_provenance = data_provenance(val_rows, "validation")
    input_provenance = [*train_provenance, *val_provenance]
    pd.DataFrame(input_provenance).to_csv(
        output_dir / "input_data_provenance.csv", index=False
    )
    print_data_provenance("Training", train_provenance)
    print_data_provenance("Validation", val_provenance)
    if args.exclude_remote_data or args.exclude_remote_background:
        label = "Remote-data" if args.exclude_remote_data else "Remote-background"
        print(f"\n{label} exclusion enabled")
        print(f"  Excluded rows: {dict(sorted(remote_filter_usage.items()))}")
        (output_dir / "remote_data_exclusions.json").write_text(
            json.dumps(dict(sorted(remote_filter_usage.items())), indent=2),
            encoding="utf-8",
        )
    train_domain_counts = assign_domain_sizes(train_rows)
    train_dataset = ArchiveManifestDataset(train_rows)
    val_dataset = ArchiveManifestDataset(val_rows)
    preprocessing, _ = preprocessing_from_checkpoint(args)
    model, checkpoint_identity, feature_source = load_model(
        args.model_name, args.dropout, args.freeze_backbone
    )
    hidden_size = int(model.config.hidden_size)
    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained(feature_source)
    except Exception:
        feature_extractor = AutoFeatureExtractor.from_pretrained(args.model_name)
    feature_augmenter = (
        ASTFeatureAugmenter(
            feature_extractor=feature_extractor,
            filteraugment_prob=args.filteraugment_prob,
            filteraugment_mode=args.filteraugment_mode,
            filteraugment_num_bands_min=args.filteraugment_num_bands_min,
            filteraugment_num_bands_max=args.filteraugment_num_bands_max,
            filteraugment_gain_db_min=args.filteraugment_gain_db_min,
            filteraugment_gain_db_max=args.filteraugment_gain_db_max,
            filteraugment_min_bandwidth_bins=args.filteraugment_min_bandwidth_bins,
        )
        if args.filteraugment
        else None
    )
    level_normalizer = (
        ActiveRmsNormalizer(
            sample_rate=SAMPLE_RATE,
            target_dbfs=preprocessing["target_active_rms_dbfs"],
            max_gain_db=preprocessing["level_normalization_max_gain_db"],
            max_attenuation_db=preprocessing[
                "level_normalization_max_attenuation_db"
            ],
            floor_dbfs=preprocessing["level_normalization_floor_dbfs"],
            active_percentile=preprocessing[
                "level_normalization_active_percentile"
            ],
        )
        if preprocessing["level_normalization"]
        else None
    )
    validation_collator = ArchiveAudioCollator(
        feature_extractor,
        args.clip_seconds,
        preprocessing["mean_subtract"],
        preprocessing["high_pass_cutoff_hz"] if preprocessing["high_pass_filter"] else None,
        preprocessing["high_pass_order"],
        runtime_resample=args.runtime_resample,
        level_normalizer=level_normalizer,
    )
    waveform_augmenter = (
        WaveformAugmenter(
            sample_rate=SAMPLE_RATE,
            random_gain=args.random_gain,
            random_gain_prob=args.random_gain_prob,
            gain_db=args.gain_db,
            gain_clipping_mode=args.gain_clipping_mode,
            time_shift=args.time_shift,
            time_shift_prob=args.time_shift_prob,
            max_shift_ms=args.max_shift_ms,
            time_shift_fade_ms=args.time_shift_fade_ms,
        )
        if args.random_gain or args.time_shift
        else None
    )
    training_collator = ArchiveAudioCollator(
        feature_extractor,
        args.clip_seconds,
        preprocessing["mean_subtract"],
        preprocessing["high_pass_cutoff_hz"] if preprocessing["high_pass_filter"] else None,
        preprocessing["high_pass_order"],
        runtime_resample=args.runtime_resample,
        level_normalizer=level_normalizer,
        augmenter=waveform_augmenter,
        feature_augmenter=feature_augmenter,
    )

    print("\nMultispecies Cetacean training")
    print(f"Base model:             {args.model_name}")
    print(f"Device:                 {device}")
    print(f"Visible CUDA GPUs:      {torch.cuda.device_count()}")
    print(f"Multi-GPU requested:    {args.multi_gpu}")
    print(f"Backbone frozen:        {args.freeze_backbone}")
    print(f"Train/validation clips: {len(train_rows):,} / {len(val_rows):,}")
    print(f"Input dataset filter:   {args.input_dataset_id_regex or 'none'}")
    print(f"Runtime resampling:     {args.runtime_resample}")
    print(f"Train shard archives:   {len(train_archives)}")
    print(f"Validation archives:    {len(val_archives)}")
    print(f"UndBio trigger policy:  {args.undbio_trigger_policy}")
    print(f"Overlap audit:          {overlap_audit_path or 'none'}")
    print(f"Overlap policy:         {args.overlap_conflict_policy}")
    print(f"Event-group sampling:   {args.event_group_sampling}")
    print(
        "Domain sampling:        "
        f"{args.domain_balanced_sampling} by {', '.join(args.domain_columns)}"
    )
    domain_sizes = np.asarray(list(train_domain_counts.values()), dtype=np.int64)
    print(
        "Training domains:       "
        f"{len(train_domain_counts):,} "
        f"(clips/domain min={domain_sizes.min():,}, "
        f"median={int(np.median(domain_sizes)):,}, max={domain_sizes.max():,})"
    )
    if overlap_audit:
        print(f"Overlap audit usage:    {dict(sorted(audit_usage.items()))}")
    print(f"Mean subtraction:       {preprocessing['mean_subtract']}")
    print(f"High-pass filter:       {preprocessing['high_pass_filter']}")
    if preprocessing["high_pass_filter"]:
        print(
            f"High-pass settings:     {preprocessing['high_pass_cutoff_hz']:g} Hz, "
            f"order {preprocessing['high_pass_order']}"
        )
    print(f"Level normalization:    {preprocessing['level_normalization']}")
    if preprocessing["level_normalization"]:
        print(
            "Level-normalization settings: "
            f"{preprocessing['level_normalization_mode']}, "
            f"target={preprocessing['target_active_rms_dbfs']:g} dBFS, "
            f"gain=+{preprocessing['level_normalization_max_gain_db']:g}/"
            f"-{preprocessing['level_normalization_max_attenuation_db']:g} dB, "
            f"floor={preprocessing['level_normalization_floor_dbfs']:g} dBFS, "
            f"active percentile={preprocessing['level_normalization_active_percentile']:g}"
        )
    print(
        "Training augmentation:   "
        f"random_gain={args.random_gain} (p={args.random_gain_prob:g}, "
        f"±{args.gain_db:g} dB, {args.gain_clipping_mode}); "
        f"time_shift={args.time_shift} (p={args.time_shift_prob:g}, "
        f"max={args.max_shift_ms:g} ms, fade={args.time_shift_fade_ms:g} ms); "
        f"filteraugment={args.filteraugment} (p={args.filteraugment_prob:g}, "
        f"{args.filteraugment_mode}, bands={args.filteraugment_num_bands_min}-"
        f"{args.filteraugment_num_bands_max}, gain={args.filteraugment_gain_db_min:g}.."
        f"{args.filteraugment_gain_db_max:g} dB, min_width="
        f"{args.filteraugment_min_bandwidth_bins} bins)"
    )

    train_label_values = {
        name: np.asarray([row[f"{name}_label"] for row in train_rows], dtype=np.int64)
        for name in ("trigger", "source", "ecotype")
    }
    weights = {
        "trigger": parse_class_weights(
            args.trigger_class_weights, TRIGGER_LABELS, "--trigger-class-weights"
        ),
        "source": parse_class_weights(
            args.source_class_weights, SOURCE_LABELS, "--source-class-weights"
        ),
        "ecotype": parse_class_weights(
            args.ecotype_class_weights, ECOTYPE_LABELS, "--ecotype-class-weights"
        ),
    }
    if args.automatic_class_weights:
        if weights["trigger"] is None:
            weights["trigger"] = automatic_weights(train_label_values["trigger"], 2, IGNORE_INDEX)
        if weights["source"] is None:
            weights["source"] = automatic_weights(
                train_label_values["source"], 4, IGNORE_INDEX
            )
        if weights["ecotype"] is None:
            weights["ecotype"] = automatic_weights(train_label_values["ecotype"], 5, IGNORE_INDEX)

    print(f"Train trigger counts:   {label_counts(train_label_values['trigger'][train_label_values['trigger'] != IGNORE_INDEX], TRIGGER_ID2LABEL)}")
    print(f"Train source counts:    {label_counts(train_label_values['source'][train_label_values['source'] != IGNORE_INDEX], SOURCE_ID2LABEL)}")
    print(f"Train source masks:     {int(np.sum(train_label_values['source'] == IGNORE_INDEX)):,}")
    print(f"Train ecotype counts:   {label_counts(train_label_values['ecotype'][train_label_values['ecotype'] != IGNORE_INDEX], ECOTYPE_ID2LABEL)}")
    print(f"Class weights:          {weights}")
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"Trainable parameters:   {trainable:,}")

    if args.freeze_backbone:
        train_signature = cache_signature(
            "train", train_manifests, train_archives, checkpoint_identity,
            preprocessing, train_rows, args.seed
        )
        val_signature = cache_signature(
            "validation", val_manifests, val_archives, checkpoint_identity,
            preprocessing, val_rows, args.seed + 1
        )
        train_cache = (
            load_cache(cache_dir, "train", train_signature)
            if args.reuse_embedding_cache else None
        )
        val_cache = (
            load_cache(cache_dir, "validation", val_signature)
            if args.reuse_embedding_cache else None
        )
        model.to(device)
        if train_cache is None:
            train_cache = extract_embeddings(
                "train", train_dataset, model, validation_collator, device, cache_dir,
                train_signature, args.embedding_batch_size, args.preprocessing_workers,
                args.multi_gpu,
            )
        if val_cache is None:
            val_cache = extract_embeddings(
                "validation", val_dataset, model, validation_collator, device, cache_dir,
                val_signature, args.embedding_batch_size, args.preprocessing_workers,
                args.multi_gpu,
            )
        train_embeddings, train_labels = train_cache
        val_embeddings, val_labels = val_cache
        train_labels["domain_size"] = np.asarray(
            [row["domain_size"] for row in train_rows], dtype=np.int64
        )
        model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        head = FrozenMultispeciesHeads(hidden_size, args.dropout)
        head.trigger_classifier.load_state_dict(model.trigger_classifier.state_dict())
        head.source_classifier.load_state_dict(model.source_classifier.state_dict())
        head.ecotype_classifier.load_state_dict(model.ecotype_classifier.state_dict())
        best_head_state, history = train_head(
            args, head, train_embeddings, train_labels,
            val_embeddings, val_labels, weights, device
        )
        head.load_state_dict(best_head_state)
        head.to(device)
        best_metrics, predictions = predict(
            head, val_embeddings, val_labels, args.head_batch_size, device
        )
        head.to("cpu")
        model.trigger_classifier.load_state_dict(head.trigger_classifier.state_dict())
        model.source_classifier.load_state_dict(head.source_classifier.state_dict())
        model.ecotype_classifier.load_state_dict(head.ecotype_classifier.state_dict())
        full_state = {
            name: value.detach().cpu().clone() for name, value in model.state_dict().items()
        }
    else:
        full_state, history, best_metrics, predictions, val_labels = train_audio_model(
            args,
            model,
            train_dataset,
            val_dataset,
            training_collator,
            validation_collator,
            weights,
            device,
            output_dir,
        )
        model.load_state_dict(full_state)
        model.to("cpu")

    torch.save(full_state, output_dir / "pytorch_model.bin")
    history.to_csv(output_dir / "training_history.csv", index=False)
    save_loss_plot(history, output_dir / "training_loss.png")
    trigger_mask = val_labels["trigger"] != IGNORE_INDEX
    confusion_frame(
        val_labels["trigger"][trigger_mask], predictions["trigger"][trigger_mask], TRIGGER_ID2LABEL
    ).to_csv(output_dir / "trigger_confusion_matrix.csv")
    source_mask = val_labels["source"] != IGNORE_INDEX
    confusion_frame(
        val_labels["source"][source_mask], predictions["source"][source_mask], SOURCE_ID2LABEL
    ).to_csv(output_dir / "source_confusion_matrix.csv")
    confusion_frame(
        val_labels["source_original"], predictions["source"], SOURCE_ID2LABEL
    ).to_csv(output_dir / "source_confusion_matrix_all_rows.csv")
    ecotype_mask = val_labels["ecotype"] != IGNORE_INDEX
    confusion_frame(
        val_labels["ecotype"][ecotype_mask], predictions["ecotype"][ecotype_mask], ECOTYPE_ID2LABEL
    ).to_csv(output_dir / "ecotype_confusion_matrix.csv")

    trigger_prob = torch.softmax(torch.from_numpy(predictions["trigger_logits"]), dim=1).numpy()
    source_prob = torch.softmax(torch.from_numpy(predictions["source_logits"]), dim=1).numpy()
    ecotype_prob = torch.softmax(torch.from_numpy(predictions["ecotype_logits"]), dim=1).numpy()
    report: dict[str, Any] = {
        "clip_id": val_labels["clip_id"],
        "trigger_true": val_labels["trigger"],
        "trigger_pred": predictions["trigger"],
        "trigger_probability_known_whale": trigger_prob[:, 1],
        "source_true": val_labels["source_original"],
        "source_supervision_label": val_labels["source"],
        "source_evaluation_eligible": source_mask,
        "source_pred": predictions["source"],
        "ecotype_true": val_labels["ecotype"],
        "ecotype_pred": predictions["ecotype"],
    }
    for class_id, name in SOURCE_ID2LABEL.items():
        report[f"source_probability_{name}"] = source_prob[:, class_id]
    for class_id, name in ECOTYPE_ID2LABEL.items():
        report[f"ecotype_probability_{name}"] = ecotype_prob[:, class_id]
    pd.DataFrame(report).to_csv(output_dir / "validation_predictions.csv", index=False)

    configuration = {
        "format": "multispecies_cetacean_model_v1",
        "standalone": True,
        "base_model": args.model_name,
        "base_checkpoint_identity": checkpoint_identity,
        "total_training_epochs": args.epochs,
        "max_epochs_this_run": args.max_epochs_this_run,
        "completed_training_epochs": (
            int(history["epoch"].max()) if not history.empty else 0
        ),
        "resumed_training_state": (
            file_identity(args.resume_training_state)
            if args.resume_training_state is not None
            else None
        ),
        "saved_training_state": (
            file_identity(output_dir / "training_state_last.pt")
            if (output_dir / "training_state_last.pt").is_file()
            else None
        ),
        "backbone_frozen": args.freeze_backbone,
        "multi_gpu_requested": args.multi_gpu,
        "visible_cuda_gpus": torch.cuda.device_count(),
        "hidden_size": hidden_size,
        "trainable_parameters": trainable,
        "trigger_labels": TRIGGER_LABELS,
        "source_labels": SOURCE_LABELS,
        "ecotype_labels": ECOTYPE_LABELS,
        "undbio_trigger_policy": args.undbio_trigger_policy,
        "overlap_audit": (
            file_identity(overlap_audit_path) if overlap_audit_path is not None else None
        ),
        "overlap_conflict_policy": args.overlap_conflict_policy,
        "require_overlap_audit_coverage": args.require_overlap_audit_coverage,
        "event_group_sampling": args.event_group_sampling,
        "domain_balanced_sampling": args.domain_balanced_sampling,
        "domain_columns": args.domain_columns,
        "input_dataset_id_regex": args.input_dataset_id_regex,
        "runtime_resample": args.runtime_resample,
        "training_domain_count": len(train_domain_counts),
        "input_data_provenance": input_provenance,
        "exclude_remote_data": args.exclude_remote_data,
        "exclude_remote_background": args.exclude_remote_background,
        "remote_data_exclusions": dict(sorted(remote_filter_usage.items())),
        "training_clip_exclusion_files": [
            file_identity(path.expanduser().resolve())
            for path in args.exclude_training_clips_csv
        ],
        "training_clip_exclusions_requested": len(excluded_training_ids),
        "training_clip_exclusions_matched": len(matched_training_exclusions),
        "overlap_audit_usage": dict(sorted(audit_usage.items())),
        "preprocessing": preprocessing,
        "training_augmentation": {
            "random_gain": args.random_gain,
            "random_gain_probability": args.random_gain_prob,
            "gain_db": args.gain_db,
            "gain_clipping_mode": args.gain_clipping_mode,
            "time_shift": args.time_shift,
            "time_shift_probability": args.time_shift_prob,
            "max_shift_ms": args.max_shift_ms,
            "time_shift_fade_ms": args.time_shift_fade_ms,
            "filteraugment": args.filteraugment,
            "filteraugment_probability": args.filteraugment_prob,
            "filteraugment_mode": args.filteraugment_mode,
            "filteraugment_num_bands_min": args.filteraugment_num_bands_min,
            "filteraugment_num_bands_max": args.filteraugment_num_bands_max,
            "filteraugment_gain_db_min": args.filteraugment_gain_db_min,
            "filteraugment_gain_db_max": args.filteraugment_gain_db_max,
            "filteraugment_min_bandwidth_bins": args.filteraugment_min_bandwidth_bins,
        },
        "class_weights": weights,
        "learning_rate": args.learning_rate,
        "backbone_learning_rate": args.backbone_learning_rate,
        "ecotype_learning_rate": args.ecotype_learning_rate,
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_ratio": args.warmup_ratio,
        "loss_weights": {
            "trigger": args.trigger_loss_weight,
            "source": args.source_loss_weight,
            "ecotype": args.ecotype_loss_weight,
        },
        "best_validation_metrics": best_metrics,
        "seed": args.seed,
    }
    atomic_json(output_dir / "multispecies_cetacean_config.json", configuration)
    model.config.save_pretrained(output_dir)
    feature_extractor.save_pretrained(output_dir)
    print("\nBest validation metrics")
    for name, value in best_metrics.items():
        print(f"{name:28s}: {value:.6f}")
    print(f"Saved outputs to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
