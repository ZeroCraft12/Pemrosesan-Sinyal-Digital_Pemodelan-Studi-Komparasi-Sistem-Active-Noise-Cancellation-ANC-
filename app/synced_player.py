"""Spotify-dark synchronized A/B/C audio player with 60fps vertical playhead canvas.

Provides ``render_synced_audio_player`` for instant, click-free Web Audio API
switching between Before ``d[n]``, Anti-Noise ``y_sec[n]``, and After ANC
``e[n]`` while sweeping a live vertical playhead across precomputed waveform
envelopes and optional time-aligned MSE convergence trace.
"""

from __future__ import annotations

import base64
import html
import io
import json
import re
from typing import Any

import numpy as np
import soundfile as sf
import streamlit.components.v1 as components


def _valid_prefix(arr: np.ndarray) -> np.ndarray:
    """Return finite prefix before the first NaN/Inf (matching ambil_sampel_valid)."""
    flat = np.asarray(arr, dtype=np.float64).ravel()
    mask = np.isfinite(flat)
    if np.all(mask):
        return flat
    return flat[: int(np.argmin(mask))]


def _encode_wav_base64(signal_arr: np.ndarray, fs: int) -> str:
    """Encode a finite 1D float64 signal into base64 PCM-16 WAV."""
    buf = io.BytesIO()
    sf.write(
        buf,
        np.clip(signal_arr, -1.0, 1.0),
        int(fs),
        format="WAV",
        subtype="PCM_16",
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _compute_minmax_bins(signal_arr: np.ndarray, num_bins: int = 500) -> tuple[list[float], list[float]]:
    """Compute lightweight min/max waveform envelope bins for 60fps canvas rendering."""
    n = signal_arr.size
    if n == 0:
        return [], []

    bins = max(1, min(int(num_bins), n))
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    mins = np.empty(bins, dtype=np.float64)
    maxs = np.empty(bins, dtype=np.float64)

    for idx in range(bins):
        lo = int(edges[idx])
        hi = int(edges[idx + 1])
        if hi <= lo:
            val = float(signal_arr[min(lo, n - 1)])
            mins[idx] = val
            maxs[idx] = val
        else:
            seg = signal_arr[lo:hi]
            mins[idx] = float(np.min(seg))
            maxs[idx] = float(np.max(seg))

    return np.round(mins, 4).tolist(), np.round(maxs, 4).tolist()


def _compute_mse_bins(
    mse_inst: np.ndarray | None,
    target_len: int,
    *,
    num_bins: int = 300,
    smooth_samples: int = 64,
) -> tuple[list[float], float, float] | None:
    """Compute smoothed MSE (dB) binned across the playback timeline."""
    if mse_inst is None:
        return None

    raw = np.asarray(mse_inst, dtype=np.float64).ravel()
    valid = _valid_prefix(raw[:target_len])
    if valid.size < 4:
        return None

    win = max(1, int(smooth_samples))
    if win > 1 and valid.size > win:
        kernel = np.ones(win, dtype=np.float64) / float(win)
        smoothed = np.convolve(np.maximum(valid, 0.0), kernel, mode="valid")
    else:
        smoothed = np.maximum(valid, 0.0)

    bins = max(4, min(int(num_bins), smoothed.size))
    edges = np.linspace(0, smoothed.size, bins + 1, dtype=np.int64)
    binned_power = np.empty(bins, dtype=np.float64)
    for idx in range(bins):
        lo = int(edges[idx])
        hi = int(edges[idx + 1])
        if hi <= lo:
            binned_power[idx] = float(smoothed[min(lo, smoothed.size - 1)])
        else:
            binned_power[idx] = float(np.mean(smoothed[lo:hi]))

    mse_db = 10.0 * np.log10(np.maximum(binned_power, 0.0) + 1e-18)
    finite = mse_db[np.isfinite(mse_db)]
    if finite.size == 0:
        return None

    lo_db = float(np.percentile(finite, 2.0)) - 2.0
    hi_db = float(np.percentile(finite, 98.0)) + 2.0
    if not np.isfinite(lo_db) or not np.isfinite(hi_db) or hi_db <= lo_db:
        lo_db, hi_db = -80.0, 0.0

    return np.round(mse_db, 2).tolist(), round(lo_db, 1), round(hi_db, 1)


def _safe_dom_id(key: str) -> str:
    """Return an HTML-safe identifier suffix derived from key."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", str(key or "live"))
    return cleaned or "live"


def build_synced_player_html(
    d: np.ndarray,
    y_sec: np.ndarray,
    e: np.ndarray,
    fs: int,
    mse_inst: np.ndarray | None = None,
    method_name: str = "ANC",
    key: str = "live",
) -> tuple[str, int]:
    """Build self-contained Spotify-dark HTML and recommended iframe height."""
    if int(fs) <= 0:
        raise ValueError("Laju cuplik fs harus bernilai positif.")

    d_arr = np.asarray(d, dtype=np.float64).ravel()
    y_arr = np.asarray(y_sec, dtype=np.float64).ravel()
    e_arr = np.asarray(e, dtype=np.float64).ravel()

    for label, arr in (("Before d[n]", d_arr), ("Anti-Noise y_sec[n]", y_arr), ("After ANC e[n]", e_arr)):
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"Sinyal {label} kosong atau mengandung nilai non-finit; pemutar tersinkronisasi dinonaktifkan."
            )

    n = min(d_arr.size, y_arr.size, e_arr.size)
    d_cut = d_arr[:n]
    y_cut = y_arr[:n]
    e_cut = e_arr[:n]
    duration_sec = float(n) / float(fs)

    d_min, d_max = _compute_minmax_bins(d_cut, num_bins=500)
    y_min, y_max = _compute_minmax_bins(y_cut, num_bins=500)
    e_min, e_max = _compute_minmax_bins(e_cut, num_bins=500)

    peak_amp = max(
        float(np.max(np.abs(d_cut))),
        float(np.max(np.abs(y_cut))),
        float(np.max(np.abs(e_cut))),
        1e-6,
    )

    mse_bundle = _compute_mse_bins(mse_inst, n, num_bins=300, smooth_samples=64)
    has_mse = mse_bundle is not None

    payload: dict[str, Any] = {
        "duration": round(duration_sec, 4),
        "fs": int(fs),
        "method": str(method_name or "ANC"),
        "peakAmp": round(peak_amp, 6),
        "audio": {
            "before": _encode_wav_base64(d_cut, int(fs)),
            "antinoise": _encode_wav_base64(y_cut, int(fs)),
            "after": _encode_wav_base64(e_cut, int(fs)),
        },
        "env": {
            "before": [d_min, d_max],
            "antinoise": [y_min, y_max],
            "after": [e_min, e_max],
        },
        "mse": {
            "values": mse_bundle[0],
            "minDb": mse_bundle[1],
            "maxDb": mse_bundle[2],
        }
        if mse_bundle is not None
        else None,
    }

    payload_json = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    dom_id = _safe_dom_id(key)
    safe_method = html.escape(str(method_name or "ANC"))
    iframe_height = 456 if has_mse else 384
    canvas_desktop_h = 288 if has_mse else 216
    canvas_mobile_h = 152 if has_mse else 108

    doc = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');

*, *::before, *::after {{
  box-sizing: border-box;
}}

html, body {{
  margin: 0;
  padding: 2px;
  background: transparent;
  color: #ffffff;
  font-family: "Plus Jakarta Sans", "Helvetica Neue", Arial, sans-serif;
  overflow: hidden;
  -webkit-font-smoothing: antialiased;
}}

.sp-player {{
  background: #181818;
  border: 1px solid #2e2e2e;
  border-radius: 8px;
  padding: 12px 14px 10px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}}

.sp-top {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
}}

.sp-transport {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}}

.sp-play-btn {{
  width: 44px;
  height: 44px;
  min-width: 44px;
  min-height: 44px;
  border-radius: 50%;
  border: none;
  background: #1ed760;
  color: #000000;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: background-color 140ms ease, transform 100ms ease;
  padding: 0;
}}

.sp-play-btn:hover {{
  background: #1fdf64;
}}

.sp-play-btn:active {{
  transform: scale(0.96);
}}

.sp-play-btn:focus-visible,
.sp-pill:focus-visible,
.sp-loop-btn:focus-visible,
.sp-vol-range:focus-visible,
.sp-canvas-wrap:focus-visible {{
  outline: 2px solid #1ed760;
  outline-offset: 2px;
}}

.sp-pills {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}}

.sp-pill {{
  min-height: 44px;
  padding: 0 13px;
  border-radius: 9999px;
  border: 1px solid #7c7c7c;
  background: #1f1f1f;
  color: #ffffff;
  font-family: inherit;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.3px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
}}

.sp-pill:hover {{
  background: #272727;
  border-color: #b3b3b3;
}}

.sp-pill.is-active {{
  background: #1ed760;
  color: #000000;
  border-color: #1ed760;
}}

.sp-pill-key {{
  font-size: 10px;
  font-weight: 700;
  opacity: 0.78;
}}

.sp-util {{
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}}

.sp-time {{
  font-size: 12px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: #ffffff;
  background: #121212;
  border: 1px solid #4d4d4d;
  border-radius: 9999px;
  padding: 6px 11px;
  white-space: nowrap;
}}

.sp-time-dur {{
  color: #b3b3b3;
  font-weight: 400;
}}

.sp-loop-btn {{
  min-width: 44px;
  min-height: 44px;
  padding: 0 11px;
  border-radius: 9999px;
  border: 1px solid #7c7c7c;
  background: #1f1f1f;
  color: #b3b3b3;
  font-family: inherit;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.6px;
  text-transform: uppercase;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
}}

.sp-loop-btn:hover {{
  background: #272727;
  color: #ffffff;
}}

.sp-loop-btn.is-active {{
  border-color: #1ed760;
  color: #1ed760;
  background: #16241a;
}}

.sp-vol {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: #b3b3b3;
}}

.sp-vol-range {{
  width: 74px;
  height: 24px;
  accent-color: #1ed760;
  cursor: pointer;
}}

.sp-canvas-wrap {{
  position: relative;
  width: 100%;
  height: {canvas_desktop_h}px;
  background: #121212;
  border: 1px solid #303030;
  border-radius: 6px;
  overflow: hidden;
  cursor: pointer;
  touch-action: none;
  user-select: none;
}}

.sp-canvas {{
  display: block;
  width: 100%;
  height: 100%;
}}

.sp-footer {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px 12px;
  font-size: 11px;
  color: #b3b3b3;
  line-height: 1.3;
}}

.sp-legend {{
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  color: #b3b3b3;
  font-size: 11px;
}}

.sp-leg-item {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
}}

.sp-leg-line {{
  display: inline-block;
  width: 12px;
  height: 3px;
  border-radius: 2px;
}}

.sp-status {{
  color: #cbcbcb;
  font-weight: 600;
}}

.sp-status strong {{
  color: #1ed760;
  font-weight: 700;
}}

@media (max-width: 600px) {{
  .sp-player {{
    padding: 10px 10px 8px;
    gap: 8px;
  }}
  .sp-pill {{
    padding: 0 10px;
    font-size: 11px;
  }}
  .sp-pill-key {{
    display: none;
  }}
  .sp-vol-range {{
    width: 60px;
  }}
  .sp-canvas-wrap {{
    height: {canvas_mobile_h}px;
  }}
  .sp-legend {{
    gap: 4px 8px;
    font-size: 10.5px;
  }}
  .sp-hint {{
    display: none;
  }}
}}
</style>
</head>
<body>
<div class="sp-player" id="player-{dom_id}">
  <div class="sp-top">
    <div class="sp-transport">
      <button type="button" class="sp-play-btn" id="play-{dom_id}" aria-label="Putar audio">
        <svg id="play-icon-{dom_id}" width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
          <path d="M8 5.14v13.72a1 1 0 0 0 1.52.85l10.86-6.86a1 1 0 0 0 0-1.7L9.52 4.29A1 1 0 0 0 8 5.14z"></path>
        </svg>
      </button>
      <div class="sp-pills" role="group" aria-label="Pilih jalur audio sinkron">
        <button type="button" class="sp-pill" data-track="before" aria-pressed="false">
          <span>Before d[n]</span><span class="sp-pill-key">1</span>
        </button>
        <button type="button" class="sp-pill" data-track="antinoise" aria-pressed="false">
          <span>Anti-Noise y_sec[n]</span><span class="sp-pill-key">2</span>
        </button>
        <button type="button" class="sp-pill is-active" data-track="after" aria-pressed="true">
          <span>After ANC e[n]</span><span class="sp-pill-key">3</span>
        </button>
      </div>
    </div>
    <div class="sp-util">
      <div class="sp-time" id="time-{dom_id}">00:00.0 <span class="sp-time-dur">/ 00:10.0</span></div>
      <button type="button" class="sp-loop-btn" id="loop-{dom_id}" aria-pressed="false" aria-label="Ulangi pemutaran">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M17 2l4 4-4 4"></path>
          <path d="M3 11V9a4 4 0 0 1 4-4h14"></path>
          <path d="M7 22l-4-4 4-4"></path>
          <path d="M21 13v2a4 4 0 0 1-4 4H3"></path>
        </svg>
        <span>Loop</span>
      </button>
      <div class="sp-vol">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
          <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
        </svg>
        <input type="range" class="sp-vol-range" id="vol-{dom_id}" min="0" max="1" step="0.01" value="0.85" aria-label="Volume audio" />
      </div>
    </div>
  </div>

  <div class="sp-canvas-wrap" id="wrap-{dom_id}" tabindex="0" role="slider" aria-label="Posisi pemutaran gelombang dan MSE" aria-valuemin="0" aria-valuemax="{duration_sec:.2f}" aria-valuenow="0">
    <canvas class="sp-canvas" id="canvas-{dom_id}"></canvas>
  </div>

  <div class="sp-footer">
    <div class="sp-legend">
      <span class="sp-status" id="status-{dom_id}">Jalur aktif: <strong>After ANC e[n]</strong> ({safe_method})</span>
      <span class="sp-leg-item"><span class="sp-leg-line" style="background:#8c8c8c;"></span>Before</span>
      <span class="sp-leg-item"><span class="sp-leg-line" style="background:#1ed760;"></span>After</span>
      <span class="sp-leg-item"><span class="sp-leg-line" style="background:#539df5;"></span>Anti-Noise / MSE</span>
    </div>
    <span class="sp-hint">Klik/seret grafik untuk seek | Spasi: Putar/Jeda | Panah: +/-1 dtk | 1/2/3: Jalur</span>
  </div>
</div>

<script>
(function() {{
  const DATA = {payload_json};
  const TRACK_LABELS = {{
    before: "Before d[n]",
    antinoise: "Anti-Noise y_sec[n]",
    after: "After ANC e[n]"
  }};

  const root = document.getElementById("player-{dom_id}");
  const playBtn = document.getElementById("play-{dom_id}");
  const playIcon = document.getElementById("play-icon-{dom_id}");
  const timeEl = document.getElementById("time-{dom_id}");
  const loopBtn = document.getElementById("loop-{dom_id}");
  const volInput = document.getElementById("vol-{dom_id}");
  const wrap = document.getElementById("wrap-{dom_id}");
  const canvas = document.getElementById("canvas-{dom_id}");
  const statusEl = document.getElementById("status-{dom_id}");
  const pillButtons = Array.from(root.querySelectorAll(".sp-pill"));
  const ctx2d = canvas.getContext("2d");

  const duration = Math.max(0.01, Number(DATA.duration) || 10.0);
  let activeTrack = "after";
  let isPlaying = false;
  let isLooping = false;
  let volume = 0.85;
  let playheadSec = 0.0;
  let rafId = null;

  // Web Audio API state + HTMLAudioElement fallback
  const AudioCtx = window.AudioContext || window.webkitAudioContext || null;
  let audioCtx = null;
  let buffers = null;
  let decodePromise = null;
  let activeSources = null;
  let trackGains = null;
  let masterGain = null;
  let startedAtCtxTime = 0.0;
  let startedAtPerfMs = 0.0;
  let startOffsetSec = 0.0;
  let useHtmlFallback = !AudioCtx;
  let fallbackAudios = null;

  function formatTime(sec) {{
    const clamped = Math.max(0, Math.min(duration, sec));
    const mins = Math.floor(clamped / 60);
    const rem = clamped - mins * 60;
    const whole = Math.floor(rem);
    const tenths = Math.floor((rem - whole) * 10);
    return String(mins).padStart(2, "0") + ":" + String(whole).padStart(2, "0") + "." + String(tenths);
  }}

  function updateTimeDisplay() {{
    timeEl.innerHTML = formatTime(playheadSec) + ' <span class="sp-time-dur">/ ' + formatTime(duration) + "</span>";
    wrap.setAttribute("aria-valuenow", playheadSec.toFixed(2));
  }}

  function updatePlayButtonVisual() {{
    if (isPlaying) {{
      playBtn.setAttribute("aria-label", "Jeda audio");
      playIcon.innerHTML = '<rect x="6" y="4" width="4" height="16" rx="1"></rect><rect x="14" y="4" width="4" height="16" rx="1"></rect>';
    }} else {{
      playBtn.setAttribute("aria-label", "Putar audio");
      playIcon.innerHTML = '<path d="M8 5.14v13.72a1 1 0 0 0 1.52.85l10.86-6.86a1 1 0 0 0 0-1.7L9.52 4.29A1 1 0 0 0 8 5.14z"></path>';
    }}
  }}

  function updateStatusText() {{
    const label = TRACK_LABELS[activeTrack] || activeTrack;
    statusEl.innerHTML = "Jalur aktif: <strong>" + label + "</strong> (" + DATA.method.replace(/</g, "&lt;") + ")";
  }}

  function base64ToArrayBuffer(b64) {{
    const binary = atob(b64);
    const len = binary.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {{
      bytes[i] = binary.charCodeAt(i);
    }}
    return bytes.buffer;
  }}

  function ensureDecoded() {{
    if (useHtmlFallback) {{
      if (!fallbackAudios) {{
        fallbackAudios = {{}};
        ["before", "antinoise", "after"].forEach(function(key) {{
          const el = new Audio("data:audio/wav;base64," + DATA.audio[key]);
          el.preload = "auto";
          el.loop = isLooping;
          fallbackAudios[key] = el;
        }});
      }}
      return Promise.resolve();
    }}
    if (buffers) {{
      return Promise.resolve();
    }}
    if (decodePromise) {{
      return decodePromise;
    }}
    decodePromise = (async function() {{
      try {{
        if (!audioCtx) {{
          audioCtx = new AudioCtx();
        }}
        const keys = ["before", "antinoise", "after"];
        const decoded = await Promise.all(
          keys.map(function(k) {{
            return audioCtx.decodeAudioData(base64ToArrayBuffer(DATA.audio[k]));
          }})
        );
        buffers = {{
          before: decoded[0],
          antinoise: decoded[1],
          after: decoded[2]
        }};
      }} catch (_err) {{
        useHtmlFallback = true;
        fallbackAudios = {{}};
        ["before", "antinoise", "after"].forEach(function(key) {{
          const el = new Audio("data:audio/wav;base64," + DATA.audio[key]);
          el.preload = "auto";
          el.loop = isLooping;
          fallbackAudios[key] = el;
        }});
      }}
    }})();
    return decodePromise;
  }}

  function stopSourcesOnly() {{
    if (activeSources) {{
      ["before", "antinoise", "after"].forEach(function(k) {{
        try {{
          activeSources[k].onended = null;
          activeSources[k].stop();
          activeSources[k].disconnect();
        }} catch (_e) {{}}
      }});
      activeSources = null;
    }}
    if (trackGains) {{
      ["before", "antinoise", "after"].forEach(function(k) {{
        try {{ trackGains[k].disconnect(); }} catch (_e) {{}}
      }});
      trackGains = null;
    }}
    if (masterGain) {{
      try {{ masterGain.disconnect(); }} catch (_e) {{}}
      masterGain = null;
    }}
    if (fallbackAudios) {{
      ["before", "antinoise", "after"].forEach(function(k) {{
        try {{ fallbackAudios[k].pause(); }} catch (_e) {{}}
      }});
    }}
  }}

  function applyTrackGains(immediate) {{
    if (trackGains && audioCtx) {{
      const now = audioCtx.currentTime;
      const ramp = immediate ? 0.002 : 0.015;
      ["before", "antinoise", "after"].forEach(function(k) {{
        const g = trackGains[k].gain;
        const target = k === activeTrack ? 1.0 : 0.0;
        g.cancelScheduledValues(now);
        g.setValueAtTime(g.value, now);
        g.linearRampToValueAtTime(target, now + ramp);
      }});
    }}
    if (fallbackAudios) {{
      ["before", "antinoise", "after"].forEach(function(k) {{
        fallbackAudios[k].muted = (k !== activeTrack);
        fallbackAudios[k].volume = volume;
      }});
    }}
  }}

  async function startPlayback(fromSec) {{
    const clampedStart = (fromSec >= duration - 0.02) ? 0.0 : Math.max(0.0, fromSec);
    playheadSec = clampedStart;
    startOffsetSec = clampedStart;
    startedAtPerfMs = performance.now();
    isPlaying = true;
    updatePlayButtonVisual();
    updateTimeDisplay();
    scheduleDraw();

    await ensureDecoded();
    if (!isPlaying) {{
      return;
    }}
    stopSourcesOnly();

    if (!useHtmlFallback && audioCtx && buffers) {{
      try {{
        if (audioCtx.state === "suspended") {{
          await audioCtx.resume();
        }}
      }} catch (_e) {{}}

      masterGain = audioCtx.createGain();
      masterGain.gain.setValueAtTime(volume, audioCtx.currentTime);
      masterGain.connect(audioCtx.destination);

      trackGains = {{}};
      activeSources = {{}};
      const startWhen = audioCtx.currentTime;
      startedAtCtxTime = startWhen;
      startedAtPerfMs = performance.now();

      ["before", "antinoise", "after"].forEach(function(k) {{
        const g = audioCtx.createGain();
        g.gain.setValueAtTime(k === activeTrack ? 1.0 : 0.0, startWhen);
        g.connect(masterGain);

        const src = audioCtx.createBufferSource();
        src.buffer = buffers[k];
        src.loop = isLooping;
        src.loopStart = 0;
        src.loopEnd = duration;
        src.connect(g);
        src.start(startWhen, clampedStart);

        trackGains[k] = g;
        activeSources[k] = src;
      }});
    }} else if (fallbackAudios) {{
      startedAtPerfMs = performance.now();
      ["before", "antinoise", "after"].forEach(function(k) {{
        const el = fallbackAudios[k];
        el.loop = isLooping;
        el.currentTime = clampedStart;
        el.muted = (k !== activeTrack);
        el.volume = volume;
        el.play().catch(function() {{}});
      }});
    }}
  }}

  function pausePlayback() {{
    if (!isPlaying) {{
      return;
    }}
    playheadSec = computeLivePosition();
    isPlaying = false;
    stopSourcesOnly();
    updatePlayButtonVisual();
    updateTimeDisplay();
    drawCanvas();
  }}

  function computeLivePosition() {{
    if (!isPlaying) {{
      return playheadSec;
    }}
    let elapsed = (performance.now() - startedAtPerfMs) / 1000.0;
    if (!useHtmlFallback && audioCtx && audioCtx.state === "running") {{
      const ctxElapsed = audioCtx.currentTime - startedAtCtxTime;
      if (ctxElapsed > 0.005) {{
        elapsed = ctxElapsed;
      }}
    }}
    const raw = startOffsetSec + Math.max(0.0, elapsed);
    if (isLooping) {{
      return raw % duration;
    }}
    return Math.min(duration, raw);
  }}

  function seekTo(targetSec) {{
    const clamped = Math.max(0.0, Math.min(duration, targetSec));
    playheadSec = clamped;
    startOffsetSec = clamped;
    if (isPlaying) {{
      startPlayback(clamped);
    }} else {{
      updateTimeDisplay();
      drawCanvas();
    }}
  }}

  function setActiveTrack(trackKey) {{
    if (!TRACK_LABELS[trackKey]) {{
      return;
    }}
    activeTrack = trackKey;
    pillButtons.forEach(function(btn) {{
      const active = btn.getAttribute("data-track") === trackKey;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }});
    applyTrackGains(false);
    updateStatusText();
    drawCanvas();
  }}

  // Canvas drawing (HiDPI crisp rendering)
  let cssWidth = 600;
  let cssHeight = {canvas_desktop_h};

  function resizeCanvas() {{
    const rect = wrap.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {{
      return;
    }}
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    cssWidth = rect.width;
    cssHeight = rect.height;
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawCanvas();
  }}

  function drawEnvelope(minArr, maxArr, plotX, plotW, midY, halfH, fillStyle, strokeStyle) {{
    const count = minArr.length;
    if (!count) {{
      return;
    }}
    const scale = Math.max(DATA.peakAmp, 1e-6);
    ctx2d.beginPath();
    for (let i = 0; i < count; i++) {{
      const x = plotX + (i / Math.max(1, count - 1)) * plotW;
      const yTop = midY - (maxArr[i] / scale) * halfH;
      if (i === 0) ctx2d.moveTo(x, yTop);
      else ctx2d.lineTo(x, yTop);
    }}
    for (let i = count - 1; i >= 0; i--) {{
      const x = plotX + (i / Math.max(1, count - 1)) * plotW;
      const yBot = midY - (minArr[i] / scale) * halfH;
      ctx2d.lineTo(x, yBot);
    }}
    ctx2d.closePath();
    ctx2d.fillStyle = fillStyle;
    ctx2d.fill();

    ctx2d.beginPath();
    for (let i = 0; i < count; i++) {{
      const x = plotX + (i / Math.max(1, count - 1)) * plotW;
      const yTop = midY - (maxArr[i] / scale) * halfH;
      if (i === 0) ctx2d.moveTo(x, yTop);
      else ctx2d.lineTo(x, yTop);
    }}
    ctx2d.strokeStyle = strokeStyle;
    ctx2d.lineWidth = 1.0;
    ctx2d.stroke();
  }}

  function drawCanvas() {{
    const w = cssWidth;
    const h = cssHeight;
    ctx2d.clearRect(0, 0, w, h);

    // Background fill
    ctx2d.fillStyle = "#121212";
    ctx2d.fillRect(0, 0, w, h);

    const padL = 10;
    const padR = 10;
    const padT = 22;
    const padB = 18;
    const plotX = padL;
    const plotW = Math.max(20, w - padL - padR);
    const hasMse = Boolean(DATA.mse && DATA.mse.values && DATA.mse.values.length > 1);

    const usableH = Math.max(40, h - padT - padB);
    const waveTop = padT;
    const waveH = hasMse ? Math.round(usableH * 0.62) : usableH;
    const waveMidY = waveTop + waveH * 0.5;
    const waveHalfH = Math.max(12, waveH * 0.44);

    const mseTop = waveTop + waveH + 8;
    const mseH = hasMse ? Math.max(24, h - padB - mseTop) : 0;

    // Vertical time gridlines every 2 seconds
    const stepSec = duration <= 4 ? 1 : 2;
    ctx2d.font = '400 10px "Plus Jakarta Sans", Arial, sans-serif';
    ctx2d.textBaseline = "bottom";
    for (let s = 0; s <= duration + 0.001; s += stepSec) {{
      const gx = plotX + (Math.min(s, duration) / duration) * plotW;
      ctx2d.strokeStyle = "rgba(255, 255, 255, 0.06)";
      ctx2d.lineWidth = 1;
      ctx2d.beginPath();
      ctx2d.moveTo(gx, padT);
      ctx2d.lineTo(gx, h - padB);
      ctx2d.stroke();

      ctx2d.fillStyle = "#b3b3b3";
      ctx2d.textAlign = s === 0 ? "left" : (s >= duration - 0.1 ? "right" : "center");
      ctx2d.fillText(Math.round(s) + "s", gx, h - 3);
    }}

    // Played progress subtle tint
    const headFrac = Math.max(0, Math.min(1, playheadSec / duration));
    const headX = plotX + headFrac * plotW;
    if (headX > plotX) {{
      ctx2d.fillStyle = "rgba(30, 215, 96, 0.055)";
      ctx2d.fillRect(plotX, padT, headX - plotX, h - padT - padB);
    }}

    // Waveform zero centerline
    ctx2d.strokeStyle = "rgba(255, 255, 255, 0.14)";
    ctx2d.lineWidth = 1;
    ctx2d.beginPath();
    ctx2d.moveTo(plotX, waveMidY);
    ctx2d.lineTo(plotX + plotW, waveMidY);
    ctx2d.stroke();

    // Draw waveform envelopes according to active track focus
    const beforeFill = activeTrack === "before" ? "rgba(179, 179, 179, 0.55)" : "rgba(140, 140, 140, 0.28)";
    const beforeStroke = activeTrack === "before" ? "rgba(255, 255, 255, 0.85)" : "rgba(179, 179, 179, 0.45)";
    drawEnvelope(DATA.env.before[0], DATA.env.before[1], plotX, plotW, waveMidY, waveHalfH, beforeFill, beforeStroke);

    if (activeTrack === "antinoise") {{
      drawEnvelope(
        DATA.env.after[0], DATA.env.after[1], plotX, plotW, waveMidY, waveHalfH,
        "rgba(30, 215, 96, 0.16)", "rgba(30, 215, 96, 0.35)"
      );
      drawEnvelope(
        DATA.env.antinoise[0], DATA.env.antinoise[1], plotX, plotW, waveMidY, waveHalfH,
        "rgba(83, 157, 245, 0.48)", "#539df5"
      );
    }} else {{
      const afterFill = activeTrack === "after" ? "rgba(30, 215, 96, 0.48)" : "rgba(30, 215, 96, 0.22)";
      const afterStroke = activeTrack === "after" ? "#1ed760" : "rgba(30, 215, 96, 0.50)";
      drawEnvelope(DATA.env.after[0], DATA.env.after[1], plotX, plotW, waveMidY, waveHalfH, afterFill, afterStroke);
    }}

    // Optional bottom MSE strip
    if (hasMse && mseH >= 24) {{
      ctx2d.strokeStyle = "rgba(255, 255, 255, 0.12)";
      ctx2d.lineWidth = 1;
      ctx2d.beginPath();
      ctx2d.moveTo(plotX, mseTop - 4);
      ctx2d.lineTo(plotX + plotW, mseTop - 4);
      ctx2d.stroke();

      const vals = DATA.mse.values;
      const minDb = DATA.mse.minDb;
      const maxDb = DATA.mse.maxDb;
      const spanDb = Math.max(1.0, maxDb - minDb);

      ctx2d.beginPath();
      for (let i = 0; i < vals.length; i++) {{
        const x = plotX + (i / Math.max(1, vals.length - 1)) * plotW;
        const norm = Math.max(0, Math.min(1, (vals[i] - minDb) / spanDb));
        const y = mseTop + mseH - norm * (mseH - 12);
        if (i === 0) ctx2d.moveTo(x, y);
        else ctx2d.lineTo(x, y);
      }}
      ctx2d.strokeStyle = "#539df5";
      ctx2d.lineWidth = 1.6;
      ctx2d.stroke();

      // Subtle area fill under MSE trace
      ctx2d.lineTo(plotX + plotW, mseTop + mseH);
      ctx2d.lineTo(plotX, mseTop + mseH);
      ctx2d.closePath();
      ctx2d.fillStyle = "rgba(83, 157, 245, 0.14)";
      ctx2d.fill();

      // MSE strip labels
      ctx2d.font = '600 10px "Plus Jakarta Sans", Arial, sans-serif';
      ctx2d.textAlign = "left";
      ctx2d.textBaseline = "top";
      ctx2d.fillStyle = "#b3b3b3";
      ctx2d.fillText("MSE Halus (dB)", plotX + 2, mseTop);

      ctx2d.textAlign = "right";
      ctx2d.fillStyle = "#8c8c8c";
      ctx2d.fillText(maxDb.toFixed(0) + " dB / " + minDb.toFixed(0) + " dB", plotX + plotW - 2, mseTop);
    }}

    // Live vertical green playhead bar spanning both waveform & MSE lanes
    ctx2d.strokeStyle = "#1ed760";
    ctx2d.lineWidth = 2;
    ctx2d.beginPath();
    ctx2d.moveTo(headX, padT - 4);
    ctx2d.lineTo(headX, h - padB);
    ctx2d.stroke();

    // Grab handle circle on waveform centerline
    ctx2d.fillStyle = "#1ed760";
    ctx2d.beginPath();
    ctx2d.arc(headX, waveMidY, 4.5, 0, Math.PI * 2);
    ctx2d.fill();
    ctx2d.strokeStyle = "#121212";
    ctx2d.lineWidth = 1.5;
    ctx2d.stroke();

    // Compact timestamp badge at top of playhead
    const badgeText = formatTime(playheadSec);
    ctx2d.font = '700 10px "Plus Jakarta Sans", Arial, sans-serif';
    const textW = ctx2d.measureText(badgeText).width;
    const badgeW = textW + 10;
    const badgeH = 16;
    const badgeX = Math.max(plotX, Math.min(plotX + plotW - badgeW, headX - badgeW / 2));
    const badgeY = 3;

    ctx2d.fillStyle = "#252525";
    ctx2d.strokeStyle = "#1ed760";
    ctx2d.lineWidth = 1;
    ctx2d.beginPath();
    if (ctx2d.roundRect) {{
      ctx2d.roundRect(badgeX, badgeY, badgeW, badgeH, 4);
    }} else {{
      ctx2d.rect(badgeX, badgeY, badgeW, badgeH);
    }}
    ctx2d.fill();
    ctx2d.stroke();

    ctx2d.fillStyle = "#ffffff";
    ctx2d.textAlign = "center";
    ctx2d.textBaseline = "middle";
    ctx2d.fillText(badgeText, badgeX + badgeW / 2, badgeY + badgeH / 2 + 0.5);
  }}

  function tick() {{
    rafId = null;
    if (!isPlaying) {{
      return;
    }}
    playheadSec = computeLivePosition();
    if (!isLooping && playheadSec >= duration - 0.005) {{
      playheadSec = duration;
      isPlaying = false;
      stopSourcesOnly();
      updatePlayButtonVisual();
      updateTimeDisplay();
      drawCanvas();
      return;
    }}
    updateTimeDisplay();
    drawCanvas();
    scheduleDraw();
  }}

  function scheduleDraw() {{
    if (rafId === null) {{
      rafId = requestAnimationFrame(tick);
    }}
  }}

  // Event listeners
  playBtn.addEventListener("click", function() {{
    if (isPlaying) {{
      pausePlayback();
    }} else {{
      startPlayback(playheadSec);
    }}
  }});

  pillButtons.forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      setActiveTrack(btn.getAttribute("data-track"));
    }});
  }});

  loopBtn.addEventListener("click", function() {{
    isLooping = !isLooping;
    loopBtn.classList.toggle("is-active", isLooping);
    loopBtn.setAttribute("aria-pressed", isLooping ? "true" : "false");
    if (activeSources) {{
      ["before", "antinoise", "after"].forEach(function(k) {{
        activeSources[k].loop = isLooping;
      }});
    }}
    if (fallbackAudios) {{
      ["before", "antinoise", "after"].forEach(function(k) {{
        fallbackAudios[k].loop = isLooping;
      }});
    }}
  }});

  volInput.addEventListener("input", function() {{
    volume = Math.max(0, Math.min(1, parseFloat(volInput.value) || 0));
    if (masterGain && audioCtx) {{
      masterGain.gain.setTargetAtTime(volume, audioCtx.currentTime, 0.01);
    }}
    if (fallbackAudios) {{
      ["before", "antinoise", "after"].forEach(function(k) {{
        fallbackAudios[k].volume = volume;
      }});
    }}
  }});

  // Pointer click and drag-to-seek on canvas
  let dragging = false;
  function pointerToSeconds(evt) {{
    const rect = wrap.getBoundingClientRect();
    const padL = 10;
    const padR = 10;
    const usable = Math.max(1, rect.width - padL - padR);
    const rel = Math.max(0, Math.min(1, (evt.clientX - rect.left - padL) / usable));
    return rel * duration;
  }}

  wrap.addEventListener("pointerdown", function(evt) {{
    dragging = true;
    wrap.focus();
    if (wrap.setPointerCapture) {{
      try {{ wrap.setPointerCapture(evt.pointerId); }} catch (_e) {{}}
    }}
    seekTo(pointerToSeconds(evt));
  }});

  wrap.addEventListener("pointermove", function(evt) {{
    if (!dragging) return;
    seekTo(pointerToSeconds(evt));
  }});

  function endDrag(evt) {{
    if (!dragging) return;
    dragging = false;
    if (wrap.releasePointerCapture) {{
      try {{ wrap.releasePointerCapture(evt.pointerId); }} catch (_e) {{}}
    }}
  }}
  wrap.addEventListener("pointerup", endDrag);
  wrap.addEventListener("pointercancel", endDrag);

  // Keyboard shortcuts when player has focus
  root.addEventListener("keydown", function(evt) {{
    if (evt.target && evt.target.tagName === "INPUT") {{
      return;
    }}
    if (evt.code === "Space") {{
      evt.preventDefault();
      if (isPlaying) pausePlayback();
      else startPlayback(playheadSec);
    }} else if (evt.key === "ArrowLeft") {{
      evt.preventDefault();
      seekTo(playheadSec - 1.0);
    }} else if (evt.key === "ArrowRight") {{
      evt.preventDefault();
      seekTo(playheadSec + 1.0);
    }} else if (evt.key === "1") {{
      evt.preventDefault();
      setActiveTrack("before");
    }} else if (evt.key === "2") {{
      evt.preventDefault();
      setActiveTrack("antinoise");
    }} else if (evt.key === "3") {{
      evt.preventDefault();
      setActiveTrack("after");
    }}
  }});

  // Responsive HiDPI canvas resizing
  if (typeof ResizeObserver !== "undefined") {{
    const ro = new ResizeObserver(function() {{
      resizeCanvas();
    }});
    ro.observe(wrap);
  }} else {{
    window.addEventListener("resize", resizeCanvas);
  }}

  updateTimeDisplay();
  updatePlayButtonVisual();
  updateStatusText();
  resizeCanvas();
}})();
</script>
</body>
</html>
"""
    return doc, iframe_height


def render_synced_audio_player(
    d: np.ndarray,
    y_sec: np.ndarray,
    e: np.ndarray,
    fs: int,
    mse_inst: np.ndarray | None = None,
    method_name: str = "ANC",
    key: str = "live",
) -> None:
    """Render the interactive Spotify-dark A/B/C synced audio & waveform player."""
    html_doc, iframe_height = build_synced_player_html(
        d=d,
        y_sec=y_sec,
        e=e,
        fs=fs,
        mse_inst=mse_inst,
        method_name=method_name,
        key=key,
    )
    components.html(html_doc, height=iframe_height, scrolling=False)
