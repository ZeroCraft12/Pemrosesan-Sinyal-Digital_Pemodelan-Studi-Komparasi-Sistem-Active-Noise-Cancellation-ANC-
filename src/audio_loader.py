"""Audio loading, standardization, and persistence utilities for ANC experiments."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import scipy.signal
import soundfile as sf


def direktori_primer_bawaan() -> Path:
    """Resolve the default primary recording directory from config if available."""
    try:
        import config

        return Path(config.DATA_PRIMARY_DIR)
    except Exception:
        return Path("data/primary")


def loop_crossfade(signal: np.ndarray, target_len: int, crossfade_samples: int) -> np.ndarray:
    """Tile a 1D signal to ``target_len`` with linear crossfades at loop seams."""
    src = np.asarray(signal, dtype=np.float64)
    src_len = len(src)
    if src_len == 0:
        return np.zeros(target_len, dtype=np.float64)

    cf = min(max(int(crossfade_samples), 0), src_len // 2)
    if cf == 0 or src_len <= cf:
        reps = int(np.ceil(target_len / src_len))
        return np.tile(src, reps)[:target_len].astype(np.float64, copy=False)

    fade_out = np.linspace(1.0, 0.0, cf, endpoint=False, dtype=np.float64)
    fade_in = 1.0 - fade_out

    chunks: list[np.ndarray] = [src.copy()]
    total_len = src_len
    while total_len < target_len:
        prev = chunks[-1]
        prev[-cf:] = prev[-cf:] * fade_out + src[:cf] * fade_in
        tail = src[cf:]
        chunks.append(tail.copy())
        total_len += len(tail)

    return np.concatenate(chunks)[:target_len].astype(np.float64, copy=False)


def muat_audio_mentah(filepath: str | Path, fs: int = 16000) -> tuple[np.ndarray, int]:
    """Load an audio file as 1D float64 mono resampled to ``fs`` Hz.

    Tries ``soundfile.read`` first and falls back to ``librosa.load`` when
    needed for unsupported container/codec formats.
    """
    path = Path(filepath)
    target_fs = int(fs)
    if target_fs <= 0:
        raise ValueError(f"Target sampling rate must be positive, got {fs}")

    try:
        y, sr = sf.read(str(path), dtype="float64", always_2d=False)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 2:
            y = np.mean(y, axis=1)
    except Exception:
        y, sr = librosa.load(str(path), sr=None, mono=False)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 2:
            y = np.mean(y, axis=0)

    y = np.asarray(y, dtype=np.float64).ravel()
    orig_sr = int(round(float(sr)))

    if orig_sr != target_fs and y.size > 0:
        gcd = math.gcd(target_fs, orig_sr)
        up = target_fs // gcd
        down = orig_sr // gcd
        if max(up, down) <= 1000:
            y = scipy.signal.resample_poly(y, up, down)
        else:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_fs, res_type="soxr_hq")
        y = np.asarray(y, dtype=np.float64).ravel()

    return y, target_fs


def muat_dan_standarkan_audio(
    filepath: str | Path,
    fs: int = 16000,
    duration: float = 10.0,
    peak_norm: float | None = 0.9,
    pad_mode: str = "loop",
    trim_mode: str = "center",
) -> np.ndarray:
    """Load audio and standardize length, DC offset, and peak amplitude.

    Returns a 1D ``np.float64`` array of shape ``(int(round(fs * duration)),)``.
    """
    if pad_mode not in {"loop", "zero"}:
        raise ValueError(f"Unsupported pad_mode={pad_mode!r}; expected 'loop' or 'zero'.")
    if trim_mode not in {"center", "start"}:
        raise ValueError(f"Unsupported trim_mode={trim_mode!r}; expected 'center' or 'start'.")

    target_fs = int(fs)
    target_len = int(round(target_fs * float(duration)))
    if target_len <= 0:
        raise ValueError(f"Target sample count must be positive, got {target_len}")

    y, _ = muat_audio_mentah(filepath, fs=target_fs)

    if len(y) > target_len:
        if trim_mode == "center":
            start = (len(y) - target_len) // 2
            y = y[start : start + target_len]
        else:
            y = y[:target_len]
    elif len(y) < target_len:
        if pad_mode == "loop":
            y = loop_crossfade(y, target_len=target_len, crossfade_samples=int(0.01 * target_fs))
        else:
            y = np.pad(y, (0, target_len - len(y)), mode="constant", constant_values=0.0)

    y = np.asarray(y, dtype=np.float64)
    y = y - np.mean(y)

    if peak_norm is not None:
        peak = float(np.max(np.abs(y)))
        if peak > 0.0:
            y = y * (float(peak_norm) / peak)

    return np.asarray(y, dtype=np.float64)


def muat_folder_primer(
    primary_dir: str | Path | None = None,
    fs: int = 16000,
    duration: float = 10.0,
) -> dict[str, Any]:
    """Scan and standardize WAV files in the local primary recording folder.

    Returns a structured dict with ``available=False`` when the folder is
    missing or contains no ``*.wav`` files.
    """
    folder = Path(primary_dir) if primary_dir is not None else direktori_primer_bawaan()
    if not folder.exists() or not folder.is_dir():
        return {"available": False, "noise": {}, "speech": {}, "other": {}, "files": []}

    wav_files = sorted(folder.glob("*.wav"), key=lambda p: p.name.lower())
    if not wav_files:
        return {"available": False, "noise": {}, "speech": {}, "other": {}, "files": []}

    noise: dict[str, np.ndarray] = {}
    speech: dict[str, np.ndarray] = {}
    other: dict[str, np.ndarray] = {}
    filenames: list[str] = []

    for wav_path in wav_files:
        name = wav_path.name
        if name.startswith("noise_"):
            category = noise
            pad_mode = "loop"
        elif name.startswith("speech_"):
            category = speech
            pad_mode = "zero"
        else:
            category = other
            pad_mode = "loop"

        category[wav_path.stem] = muat_dan_standarkan_audio(
            wav_path,
            fs=fs,
            duration=duration,
            pad_mode=pad_mode,
            trim_mode="center",
        )
        filenames.append(name)

    return {
        "available": True,
        "noise": noise,
        "speech": speech,
        "other": other,
        "files": filenames,
    }


def simpan_wav(
    filepath: str | Path,
    signal: np.ndarray,
    fs: int = 16000,
    subtype: str = "PCM_16",
) -> None:
    """Write a 1D or 2D audio array to WAV, creating parent directories if needed."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(signal, dtype=np.float64), int(fs), subtype=subtype)


# Alias kompatibilitas mundur untuk nama Inggris lama (notebook/app lama)
load_raw_audio = muat_audio_mentah
load_and_standardize = muat_dan_standarkan_audio
load_primary_folder = muat_folder_primer
save_wav = simpan_wav
