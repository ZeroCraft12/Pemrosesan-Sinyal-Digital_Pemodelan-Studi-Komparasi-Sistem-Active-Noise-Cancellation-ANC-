"""Konfigurasi global dan kontrak konstanta proyek ANC Digital (PSD Kelompok 10)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Parameter sinyal standar (Kontrak 2)
FS = 16000
DURATION = 10.0
N_SAMPLES = int(FS * DURATION)  # 160000
SEED = 42
PEAK_NORM = 0.9

# Parameter lintasan akustik Primary & Secondary Path (RIR)
PRIMARY_PATH_TAPS = 128
SECONDARY_PATH_TAPS = 64
PRIMARY_PRE_DELAY_SAMPLES = 24
SECONDARY_PRE_DELAY_SAMPLES = 16

# Parameter stress test Pilar 3 (Galat Fasa & Degradasi ADC)
PHASE_ERROR_ANGLES_DEG = [0, 30, 60, 80, 90, 105, 120]
ADC_BIT_DEPTHS = [16, 12, 8, 6, 4]
ADC_DOWNSAMPLE_TARGETS = [8000, 4000]

# Kunci wajib setiap paket skenario .npz (Kontrak 2)
SCENARIO_REQUIRED_KEYS = ("x", "s", "h_p", "h_s", "h_s_hat", "d", "fs", "meta")

# Direktori proyek
DATA_RAW_DIR = PROJECT_ROOT / "data_raw"
DATA_DIR = PROJECT_ROOT / "data"
DATA_CURATED_DIR = DATA_DIR / "secondary_curated"
DATA_NOISE_DIR = DATA_CURATED_DIR / "noise"
DATA_SPEECH_DIR = DATA_CURATED_DIR / "speech"
DATA_RIR_DIR = DATA_CURATED_DIR / "rir"
DATA_PRIMARY_DIR = DATA_DIR / "primary"
DATA_SCENARIOS_DIR = DATA_DIR / "scenarios"
DATA_SCENARIOS_EXTENDED_DIR = DATA_DIR / "scenarios_extended"
RESULTS_DIR = PROJECT_ROOT / "results"
AUDIO_PREVIEW_DIR = RESULTS_DIR / "audio_preview"
DOCS_DIR = PROJECT_ROOT / "docs"
REFERENCES_DIR = DOCS_DIR / "references"
