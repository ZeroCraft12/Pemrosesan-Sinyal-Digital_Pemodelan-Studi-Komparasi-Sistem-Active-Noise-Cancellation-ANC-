"""Download and curate secondary datasets (DEMAND, ESC-50, LibriSpeech, MIT RIR).

Supports `--mode standard|extended` (default: `extended`) and is idempotent.
Core curated files (< 7.5 MB total) are placed in `data/secondary_curated/` for GitHub,
while extended files are placed in `data_raw/extended_curated/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import librosa
import numpy as np
import requests
import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

DEMAND_CORE_ENVS = ["OOFFICE", "TCAR", "STRAFFIC", "PCAFETER"]
DEMAND_EXTENDED_ENVS = ["TMETRO", "OMEETING", "TBUS"]
DEMAND_URL_TMPL = "https://zenodo.org/records/1227121/files/{env}_16k.zip?download=1"

ESC50_CATEGORIES = ["car_horn", "siren", "door_wood_knock"]
ESC50_CSV_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
ESC50_AUDIO_TMPL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{filename}"

LIBRISPEECH_REPO = "openslr/librispeech_asr"
MIT_RIR_REPO = "davidscripka/MIT_environmental_impulse_responses"

EXTENDED_CURATED_DIR = config.DATA_RAW_DIR / "extended_curated"


def sha256_file(filepath: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with filepath.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_size_bytes(path: Path) -> int:
    """Compute total recursive file size in bytes for a directory."""
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def download_file(url: str, dest: Path, timeout: int = 60, max_retries: int = 5) -> Path:
    """Download a URL to `dest` idempotently with streaming, retries, and progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(
                url,
                stream=True,
                timeout=timeout,
                headers={"User-Agent": "PSD-ANC-DatasetLoader/1.0"},
            ) as resp:
                if resp.status_code == 429:
                    wait_s = int(resp.headers.get("Retry-After", "60")) + 1
                    print(f"[download] 429 rate-limited on {dest.name}, sleeping {wait_s}s", flush=True)
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", "0") or 0)
                written = 0
                next_report = 10 * 1024 * 1024
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                            if total >= 10 * 1024 * 1024 and written >= next_report:
                                f.flush()
                                pct = 100.0 * written / total
                                print(
                                    f"[download] {dest.name}: {written / (1024*1024):.1f}/{total / (1024*1024):.1f} MB ({pct:.0f}%)",
                                    flush=True,
                                )
                                next_report += 10 * 1024 * 1024
            tmp_path.replace(dest)
            print(f"[download] Finished {dest.name} ({dest.stat().st_size / (1024*1024):.2f} MB)", flush=True)
            return dest
        except Exception as exc:  # pragma: no cover - network retry path
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(3.0 * attempt)
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_err}")


def to_mono_float64(y: np.ndarray) -> np.ndarray:
    """Convert audio array to 1D float64 mono."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    return arr.reshape(-1)


def standardize_segment(
    y: np.ndarray,
    orig_sr: int,
    target_sr: int = config.FS,
    target_len: int | None = config.N_SAMPLES,
    pad_mode: str = "zero",
    peak_norm: float = config.PEAK_NORM,
) -> np.ndarray:
    """Resample, DC-remove, optionally fix length, and peak-normalize audio."""
    arr = to_mono_float64(y)
    if orig_sr != target_sr:
        arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr, res_type="soxr_hq")

    arr = arr - np.mean(arr)

    if target_len is not None:
        if len(arr) > target_len:
            start = (len(arr) - target_len) // 2
            arr = arr[start : start + target_len]
        elif len(arr) < target_len:
            if pad_mode == "loop" and len(arr) > 0:
                reps = int(np.ceil(target_len / len(arr)))
                arr = np.tile(arr, reps)[:target_len]
            else:
                arr = np.pad(arr, (0, target_len - len(arr)), mode="constant")

    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    if peak > 0.0 and peak_norm > 0.0:
        arr = arr * (peak_norm / peak)
    return np.asarray(arr, dtype=np.float64)


def write_pcm16_wav(dest: Path, y: np.ndarray, fs: int = config.FS) -> None:
    """Write a 16-bit PCM WAV file ensuring parent directory exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), np.asarray(y, dtype=np.float64), fs, subtype="PCM_16")


def _extract_demand_segments(y: np.ndarray, fs: int) -> list[tuple[np.ndarray, float, float]]:
    """Extract 2 non-overlapping 10s segments (t=30..40s and t=150..160s, or fallback)."""
    seg_len = int(config.DURATION * fs)
    candidates: list[tuple[int, int]] = []
    if len(y) >= 160 * fs:
        candidates = [(30 * fs, 40 * fs), (150 * fs, 160 * fs)]
    elif len(y) >= 2 * seg_len:
        # Fallback: pick two non-overlapping active 10s windows preferring t=30..40s if available.
        windows = [(i * seg_len, (i + 1) * seg_len) for i in range(len(y) // seg_len)]
        scored = []
        for s_idx, e_idx in windows:
            rms = float(np.sqrt(np.mean(y[s_idx:e_idx] ** 2)))
            scored.append((rms, s_idx, e_idx))
        scored.sort(key=lambda item: item[0], reverse=True)
        chosen = sorted(scored[:2], key=lambda item: item[1])
        candidates = [(c[1], c[2]) for c in chosen]
    else:
        # Very short recording fallback: pad second half if needed
        seg1 = y[:seg_len]
        seg2 = y[seg_len : 2 * seg_len] if len(y) > seg_len else y[:seg_len]
        return [
            (seg1, 0.0, len(seg1) / fs),
            (seg2, min(len(y), seg_len) / fs, len(y) / fs),
        ]

    return [(y[s:e], s / fs, e / fs) for s, e in candidates]


def _fetch_demand_ch01(env: str, raw_dir: Path) -> Path:
    """Download a DEMAND zip if needed and extract only its ch01.wav member."""
    url = DEMAND_URL_TMPL.format(env=env)
    zip_path = raw_dir / f"{env}_16k.zip"
    ch01_path = raw_dir / f"{env}_ch01.wav"
    if ch01_path.exists() and ch01_path.stat().st_size > 0:
        return ch01_path

    download_file(url, zip_path, timeout=90)
    with zipfile.ZipFile(zip_path, "r") as zf:
        ch01_members = [m for m in zf.namelist() if m.lower().endswith("ch01.wav")]
        if not ch01_members:
            raise RuntimeError(f"ch01.wav not found inside {zip_path}")
        ch01_path.write_bytes(zf.read(ch01_members[0]))
    return ch01_path


def process_demand(mode: str) -> list[dict[str, Any]]:
    """Download and curate DEMAND 16k noise clips."""
    envs = list(DEMAND_CORE_ENVS)
    if mode == "extended":
        envs.extend(DEMAND_EXTENDED_ENVS)

    raw_dir = config.DATA_RAW_DIR / "demand"
    raw_dir.mkdir(parents=True, exist_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = {env: pool.submit(_fetch_demand_ch01, env, raw_dir) for env in envs}
        ch01_paths = {env: fut.result() for env, fut in futures.items()}

    entries: list[dict[str, Any]] = []
    for env in envs:
        tier = "core" if env in DEMAND_CORE_ENVS else "extended"
        url = DEMAND_URL_TMPL.format(env=env)
        ch01_path = ch01_paths[env]

        y_raw, orig_sr = sf.read(str(ch01_path), dtype="float64")
        y_mono = to_mono_float64(y_raw)
        if orig_sr != config.FS:
            y_mono = librosa.resample(y_mono, orig_sr=orig_sr, target_sr=config.FS, res_type="soxr_hq")

        segments = _extract_demand_segments(y_mono, config.FS)
        out_dir = (
            config.DATA_NOISE_DIR if tier == "core" else EXTENDED_CURATED_DIR / "noise"
        )
        for seg_idx, (seg_audio, t_start, t_end) in enumerate(segments, start=1):
            out_name = f"demand_{env.lower()}_seg{seg_idx}.wav"
            out_path = out_dir / out_name
            if not out_path.exists() or out_path.stat().st_size == 0:
                std_audio = standardize_segment(
                    seg_audio,
                    orig_sr=config.FS,
                    target_sr=config.FS,
                    target_len=config.N_SAMPLES,
                    pad_mode="loop",
                )
                write_pcm16_wav(out_path, std_audio, config.FS)

            entries.append(
                {
                    "dataset": "DEMAND",
                    "tier": tier,
                    "category": "noise",
                    "environment": env,
                    "segment": seg_idx,
                    "window_sec": [round(t_start, 2), round(t_end, 2)],
                    "path": str(out_path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
                    "source_url": url,
                    "original_sr": int(orig_sr),
                    "target_sr": config.FS,
                    "duration_sec": config.DURATION,
                    "sha256": sha256_file(out_path),
                    "size_bytes": out_path.stat().st_size,
                }
            )
    return entries


def process_esc50(mode: str) -> list[dict[str, Any]]:
    """Download and curate ESC-50 impulsive noise clips ranked by crest factor."""
    raw_dir = config.DATA_RAW_DIR / "esc50"
    audio_dir = raw_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    csv_path = download_file(ESC50_CSV_URL, raw_dir / "esc50.csv")

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    entries: list[dict[str, Any]] = []
    for cat in ESC50_CATEGORIES:
        cat_rows = sorted(
            [r for r in rows if r["category"] == cat],
            key=lambda r: r["filename"],
        )
        candidates: list[dict[str, Any]] = []
        for r in cat_rows:
            if len(candidates) >= 4:
                break
            fname = r["filename"]
            url = ESC50_AUDIO_TMPL.format(filename=fname)
            raw_wav = download_file(url, audio_dir / fname)
            y_raw, orig_sr = sf.read(str(raw_wav), dtype="float64")
            y_16k = standardize_segment(
                y_raw,
                orig_sr=orig_sr,
                target_sr=config.FS,
                target_len=None,
            )
            rms = float(np.sqrt(np.mean(y_16k**2)))
            if rms < 1e-4:
                continue
            peak = float(np.max(np.abs(y_16k)))
            crest_factor = peak / (rms + 1e-12)
            crest_db = float(20.0 * np.log10(crest_factor + 1e-12))
            candidates.append(
                {
                    "filename": fname,
                    "url": url,
                    "orig_sr": int(orig_sr),
                    "audio": y_16k,
                    "crest_factor": float(crest_factor),
                    "crest_factor_db": crest_db,
                    "duration_sec": float(len(y_16k) / config.FS),
                }
            )

        candidates.sort(key=lambda c: c["crest_factor"], reverse=True)
        limit = 4 if mode == "extended" else 2
        for rank, cand in enumerate(candidates[:limit], start=1):
            tier = "core" if rank <= 2 else "extended"
            out_dir = (
                config.DATA_NOISE_DIR if tier == "core" else EXTENDED_CURATED_DIR / "noise"
            )
            out_path = out_dir / f"esc50_{cat}_{rank}.wav"
            if not out_path.exists() or out_path.stat().st_size == 0:
                write_pcm16_wav(out_path, cand["audio"], config.FS)

            entries.append(
                {
                    "dataset": "ESC-50",
                    "tier": tier,
                    "category": f"impulsive_{cat}",
                    "rank_by_crest_factor": rank,
                    "crest_factor": round(cand["crest_factor"], 4),
                    "crest_factor_db": round(cand["crest_factor_db"], 3),
                    "source_filename": cand["filename"],
                    "path": str(out_path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
                    "source_url": cand["url"],
                    "original_sr": cand["orig_sr"],
                    "target_sr": config.FS,
                    "duration_sec": round(cand["duration_sec"], 3),
                    "sha256": sha256_file(out_path),
                    "size_bytes": out_path.stat().st_size,
                }
            )
    return entries


def _estimate_median_f0(y: np.ndarray, sr: int = config.FS) -> float | None:
    """Estimate median voiced F0 (Hz) using librosa.yin on active RMS frames."""
    frame_length = 2048
    hop_length = 512
    overall_rms = float(np.sqrt(np.mean(y**2)))
    if overall_rms < 1e-5:
        return None
    f0 = librosa.yin(y, fmin=60.0, fmax=350.0, sr=sr, frame_length=frame_length, hop_length=hop_length)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    n_frames = min(len(f0), len(rms))
    active = (rms[:n_frames] > 0.25 * overall_rms) & (f0[:n_frames] > 65.0) & (f0[:n_frames] < 340.0)
    if int(np.sum(active)) < 10:
        return None
    return float(np.median(f0[:n_frames][active]))


def process_librispeech(mode: str) -> list[dict[str, Any]]:
    """Stream LibriSpeech test.clean (Audio decode=False) and curate distinct M/F speakers."""
    target_per_gender = 4 if mode == "extended" else 2
    raw_dir = config.DATA_RAW_DIR / "librispeech"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_meta_path = raw_dir / "selected_speakers.json"

    selected: dict[str, list[dict[str, Any]]] | None = None
    if cache_meta_path.exists():
        cached = json.loads(cache_meta_path.read_text(encoding="utf-8"))
        if (
            len(cached.get("male", [])) >= target_per_gender
            and len(cached.get("female", [])) >= target_per_gender
        ):
            all_present = True
            for gender in ("male", "female"):
                for idx, item in enumerate(cached[gender][:target_per_gender], start=1):
                    out_dir = (
                        config.DATA_SPEECH_DIR
                        if idx <= 2
                        else EXTENDED_CURATED_DIR / "speech"
                    )
                    p = out_dir / item["filename"]
                    if not p.exists() or p.stat().st_size == 0:
                        all_present = False
                        break
            if all_present:
                selected = cached

    if selected is None:
        ds = load_dataset(LIBRISPEECH_REPO, "clean", split="test", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))

        selected = {"male": [], "female": []}
        seen_speakers: set[str] = set()

        for row in ds:
            if (
                len(selected["male"]) >= 4
                and len(selected["female"]) >= 4
            ):
                break

            spk_id = str(row["speaker_id"])
            if spk_id in seen_speakers:
                continue

            audio_info = row["audio"]
            raw_bytes = audio_info.get("bytes")
            if raw_bytes is not None:
                y_raw, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float64")
            elif audio_info.get("path"):
                y_raw, orig_sr = sf.read(audio_info["path"], dtype="float64")
            else:
                continue

            y_mono = to_mono_float64(y_raw)
            dur_sec = len(y_mono) / float(orig_sr)
            if not (7.5 <= dur_sec <= 13.0):
                continue

            if orig_sr != config.FS:
                y_16k = librosa.resample(y_mono, orig_sr=orig_sr, target_sr=config.FS, res_type="soxr_hq")
            else:
                y_16k = y_mono

            f0_med = _estimate_median_f0(y_16k, sr=config.FS)
            if f0_med is None:
                continue

            if 85.0 <= f0_med <= 155.0 and len(selected["male"]) < 4:
                gender = "male"
            elif 175.0 <= f0_med <= 260.0 and len(selected["female"]) < 4:
                gender = "female"
            else:
                continue

            seen_speakers.add(spk_id)
            rank = len(selected[gender]) + 1
            fname = f"librispeech_{gender}_{rank}_spk{spk_id}.wav"

            # Save raw clip into data_raw/librispeech/
            raw_clip_path = raw_dir / f"raw_{row['id']}.wav"
            if not raw_clip_path.exists():
                write_pcm16_wav(raw_clip_path, y_16k, config.FS)

            std_audio = standardize_segment(
                y_16k,
                orig_sr=config.FS,
                target_sr=config.FS,
                target_len=config.N_SAMPLES,
                pad_mode="zero",
            )
            out_dir = (
                config.DATA_SPEECH_DIR if rank <= 2 else EXTENDED_CURATED_DIR / "speech"
            )
            out_path = out_dir / fname
            write_pcm16_wav(out_path, std_audio, config.FS)

            selected[gender].append(
                {
                    "utterance_id": str(row["id"]),
                    "speaker_id": spk_id,
                    "gender": gender,
                    "rank": rank,
                    "filename": fname,
                    "f0_median_hz": round(f0_med, 2),
                    "original_sr": int(orig_sr),
                    "original_duration_sec": round(dur_sec, 3),
                    "text": str(row.get("text", "")),
                }
            )

        if len(selected["male"]) < target_per_gender or len(selected["female"]) < target_per_gender:
            raise RuntimeError(
                f"Insufficient LibriSpeech speakers found: male={len(selected['male'])}, female={len(selected['female'])}"
            )
        cache_meta_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    entries: list[dict[str, Any]] = []
    for gender in ("male", "female"):
        for item in selected[gender][:target_per_gender]:
            rank = int(item["rank"])
            tier = "core" if rank <= 2 else "extended"
            out_dir = (
                config.DATA_SPEECH_DIR if tier == "core" else EXTENDED_CURATED_DIR / "speech"
            )
            out_path = out_dir / item["filename"]
            entries.append(
                {
                    "dataset": "LibriSpeech",
                    "tier": tier,
                    "category": "speech",
                    "gender": gender,
                    "rank": rank,
                    "speaker_id": item["speaker_id"],
                    "utterance_id": item["utterance_id"],
                    "f0_median_hz": item["f0_median_hz"],
                    "original_duration_sec": item["original_duration_sec"],
                    "path": str(out_path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
                    "source_url": f"https://huggingface.co/datasets/{LIBRISPEECH_REPO}",
                    "original_sr": item["original_sr"],
                    "target_sr": config.FS,
                    "duration_sec": config.DURATION,
                    "sha256": sha256_file(out_path),
                    "size_bytes": out_path.stat().st_size,
                }
            )
    return entries


def _schroeder_rt60(h: np.ndarray, fs: int = config.FS) -> float:
    """Estimate RT60 in seconds using Schroeder backward integration."""
    arr = to_mono_float64(h)
    idx_peak = int(np.argmax(np.abs(arr)))
    tail = arr[idx_peak:]
    energy = tail**2
    total = float(np.sum(energy))
    if total <= 1e-18 or len(tail) < 16:
        return 0.0
    edc = np.cumsum(energy[::-1])[::-1] / total
    edc_db = 10.0 * np.log10(np.maximum(edc, 1e-12))
    t = np.arange(len(edc_db), dtype=np.float64) / float(fs)

    for low_db in (-35.0, -25.0, -15.0):
        mask = (edc_db <= -5.0) & (edc_db >= low_db)
        if int(np.sum(mask)) >= 5:
            slope, _ = np.polyfit(t[mask], edc_db[mask], 1)
            if slope < -1e-6:
                return float(-60.0 / slope)
    below_60 = np.where(edc_db <= -60.0)[0]
    if len(below_60) > 0:
        return float(t[below_60[0]])
    return float(len(tail) / float(fs))


def _select_mit_rirs(candidates: list[dict[str, Any]]) -> list[tuple[str, str, dict[str, Any]]]:
    """Select 2 short, 2 long, and 2 medium room RIRs deterministically."""
    valid = [c for c in candidates if c["rt60_sec"] >= 0.03]
    valid.sort(key=lambda c: (c["rt60_sec"], c["stem"]))

    used_stems: set[str] = set()

    def pick_matching(preferred_tokens: list[str], from_end: bool = False) -> dict[str, Any]:
        pool = reversed(valid) if from_end else iter(valid)
        for cand in pool:
            if cand["stem"] in used_stems:
                continue
            low = cand["stem"].lower()
            if any(tok in low for tok in preferred_tokens):
                used_stems.add(cand["stem"])
                return cand
        pool2 = reversed(valid) if from_end else iter(valid)
        for cand in pool2:
            if cand["stem"] not in used_stems:
                used_stems.add(cand["stem"])
                return cand
        raise RuntimeError("Not enough MIT RIR candidates")

    short_1 = pick_matching(["office_small", "small", "booth", "bedroom"], from_end=False)
    short_2 = pick_matching(["car", "automobile", "vehicle", "booth"], from_end=False)
    long_1 = pick_matching(["largebrick", "openplan", "hallway", "cafeteria"], from_end=True)
    long_2 = pick_matching(["hallway", "cafeteria", "atrium", "auditorium", "stair"], from_end=True)

    remaining = [c for c in valid if c["stem"] not in used_stems]
    mid_idx = len(remaining) // 2
    medium_1 = remaining[max(0, mid_idx - 1)]
    medium_2 = remaining[min(len(remaining) - 1, mid_idx)]

    return [
        ("core", "short_1", short_1),
        ("core", "short_2", short_2),
        ("core", "long_1", long_1),
        ("core", "long_2", long_2),
        ("extended", "medium_1", medium_1),
        ("extended", "medium_2", medium_2),
    ]


def process_mit_rir(mode: str) -> list[dict[str, Any]]:
    """Download MIT RIR dataset, compute RT60 across 16khz/*.wav, and curate RIRs."""
    rir_raw_dir = config.DATA_RAW_DIR / "mit_rir"
    existing_16k = list((rir_raw_dir / "16khz").glob("*.wav")) if (rir_raw_dir / "16khz").exists() else []
    if len(existing_16k) < 50:
        snapshot_download(
            repo_id=MIT_RIR_REPO,
            repo_type="dataset",
            local_dir=str(rir_raw_dir),
            allow_patterns=["16khz/*.wav"],
            max_workers=4,
        )

    wav_files = sorted((rir_raw_dir / "16khz").glob("*.wav"))
    if not wav_files:
        wav_files = sorted(rir_raw_dir.rglob("*.wav"))
    if not wav_files:
        raise RuntimeError(f"No WAV files found in {rir_raw_dir}")

    candidates: list[dict[str, Any]] = []
    for wf in wav_files:
        y_raw, orig_sr = sf.read(str(wf), dtype="float64")
        y_mono = to_mono_float64(y_raw)
        if orig_sr != config.FS:
            y_mono = librosa.resample(y_mono, orig_sr=orig_sr, target_sr=config.FS, res_type="soxr_hq")
        rt60 = _schroeder_rt60(y_mono, config.FS)
        candidates.append(
            {
                "stem": wf.stem,
                "src_path": wf,
                "orig_sr": int(orig_sr),
                "duration_sec": len(y_mono) / float(config.FS),
                "rt60_sec": rt60,
                "audio": y_mono,
            }
        )

    selected = _select_mit_rirs(candidates)
    entries: list[dict[str, Any]] = []
    for tier, role, cand in selected:
        if tier == "extended" and mode != "extended":
            continue
        out_dir = config.DATA_RIR_DIR if tier == "core" else EXTENDED_CURATED_DIR / "rir"
        clean_stem = cand["stem"].replace(" ", "_")
        out_path = out_dir / f"rir_{role}_{clean_stem}.wav"
        if not out_path.exists() or out_path.stat().st_size == 0:
            y_out = cand["audio"]
            peak = float(np.max(np.abs(y_out)))
            if peak > 0.99:
                y_out = y_out * (0.95 / peak)
            write_pcm16_wav(out_path, y_out, config.FS)

        entries.append(
            {
                "dataset": "MIT_RIR",
                "tier": tier,
                "category": "rir",
                "role": role,
                "room_name": cand["stem"],
                "rt60_sec": round(cand["rt60_sec"], 4),
                "path": str(out_path.relative_to(config.PROJECT_ROOT)).replace("\\", "/"),
                "source_url": f"https://huggingface.co/datasets/{MIT_RIR_REPO}",
                "original_sr": cand["orig_sr"],
                "target_sr": config.FS,
                "duration_sec": round(cand["duration_sec"], 4),
                "sha256": sha256_file(out_path),
                "size_bytes": out_path.stat().st_size,
            }
        )
    return entries


def main() -> None:
    """Run dataset download, curation, manifest generation, and size checks."""
    parser = argparse.ArgumentParser(description="Download & curate ANC datasets.")
    parser.add_argument(
        "--mode",
        choices=["standard", "extended"],
        default="extended",
        help="Dataset acquisition mode (default: extended).",
    )
    args = parser.parse_args()

    print(f"[download_datasets] Starting curation in mode={args.mode} ...", flush=True)
    entries: list[dict[str, Any]] = []
    print("[download_datasets] [1/4] ESC-50 ...", flush=True)
    entries.extend(process_esc50(args.mode))
    print("[download_datasets] [2/4] LibriSpeech ...", flush=True)
    entries.extend(process_librispeech(args.mode))
    print("[download_datasets] [3/4] MIT RIR ...", flush=True)
    entries.extend(process_mit_rir(args.mode))
    print("[download_datasets] [4/4] DEMAND 16k ...", flush=True)
    entries.extend(process_demand(args.mode))

    manifest_path = config.DATA_CURATED_DIR / "manifest.json"
    curated_bytes = sum(
        p.stat().st_size
        for p in config.DATA_CURATED_DIR.rglob("*")
        if p.is_file() and p != manifest_path
    )
    raw_bytes = dir_size_bytes(config.DATA_RAW_DIR)

    manifest = {
        "mode": args.mode,
        "fs": config.FS,
        "duration_sec": config.DURATION,
        "peak_norm": config.PEAK_NORM,
        "counts": {
            "total_entries": len(entries),
            "core_entries": sum(1 for e in entries if e["tier"] == "core"),
            "extended_entries": sum(1 for e in entries if e["tier"] == "extended"),
        },
        "sizes": {
            "secondary_curated_bytes": curated_bytes,
            "secondary_curated_mb": round(curated_bytes / (1024 * 1024), 3),
            "data_raw_bytes": raw_bytes,
            "data_raw_mb": round(raw_bytes / (1024 * 1024), 3),
        },
        "files": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Recompute exact secondary_curated size including manifest.json
    total_curated_mb = dir_size_bytes(config.DATA_CURATED_DIR) / (1024 * 1024)
    total_raw_mb = dir_size_bytes(config.DATA_RAW_DIR) / (1024 * 1024)

    print(
        f"[download_datasets] Done: {len(entries)} files "
        f"(core={manifest['counts']['core_entries']}, extended={manifest['counts']['extended_entries']})."
    )
    print(f"[download_datasets] data/secondary_curated size: {total_curated_mb:.3f} MB")
    print(f"[download_datasets] data_raw size: {total_raw_mb:.3f} MB")

    if total_curated_mb >= 7.5:
        raise RuntimeError(
            f"data/secondary_curated ({total_curated_mb:.3f} MB) exceeds 7.5 MB budget!"
        )
    if total_raw_mb >= 1536.0:
        raise RuntimeError(
            f"data_raw ({total_raw_mb:.3f} MB) exceeds 1.5 GB budget!"
        )


if __name__ == "__main__":
    main()
