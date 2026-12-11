"""Interactive Plotly chart builders styled for the Spotify dark ANC workspace.

Each function returns a responsive ``plotly.graph_objects.Figure`` preserving
the DSP calculation semantics of ``src.visualizer`` and ``src.static_filters``
while downsampling long time-domain arrays for smooth browser rendering.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal

from src import static_filters as _static_filters
from src.visualizer import ambil_sampel_valid, rancang_filter_bank_3pita

# Spotify dark palette tokens (all foregrounds verified >= 4.5:1 on #121212 and #181818)
PAPER_BG = "#181818"
PLOT_BG = "#121212"
HOVER_BG = "#252525"
HOVER_BORDER = "#4d4d4d"
FONT_FAMILY = "Plus Jakarta Sans, Helvetica Neue, Arial, sans-serif"

TEXT_PRIMARY = "#ffffff"
TEXT_MUTED = "#b3b3b3"
BEFORE_COLOR = "#8c8c8c"
AFTER_COLOR = "#1ed760"
GRID_COLOR = "rgba(255, 255, 255, 0.08)"
ZERO_LINE_COLOR = "#4d4d4d"

WARNING_COLOR = "#ffa42b"
NEGATIVE_COLOR = "#f3727f"
INFO_COLOR = "#539df5"

SERIES_PALETTE: tuple[str, ...] = (
    "#1ed760",  # Spotify Green (primary ANC series)
    "#539df5",  # Announcement Blue
    "#ffa42b",  # Warning Amber
    "#f3727f",  # Negative Red
    "#d4d4d8",  # Bright Neutral Silver
    "#2dd4bf",  # High-Contrast Teal
)

# Perceptual monotonically increasing luminance scale on dark surfaces (zero violet)
SPECTROGRAM_COLORSCALE: list[list[Any]] = [
    [0.00, "#121212"],
    [0.22, "#0e3136"],
    [0.46, "#146b55"],
    [0.72, "#1ed760"],
    [0.88, "#ffd166"],
    [1.00, "#fdfdfd"],
]

_ANALYZE_FILTER = getattr(_static_filters, "analisis_filter", None) or getattr(
    _static_filters, "analyze_filter"
)


def _base_layout(
    title: str,
    *,
    height: int = 420,
    hovermode: str = "x unified",
    margin: dict[str, int] | None = None,
    showlegend: bool = True,
) -> dict[str, Any]:
    """Return consistent Spotify dark layout defaults for Plotly figures."""
    title_y = round(max(0.80, 1.0 - 28.0 / float(max(height, 240))), 4)
    default_top = 104 if showlegend else 84
    return {
        "title": {
            "text": title,
            "font": {"family": FONT_FAMILY, "size": 14, "color": TEXT_PRIMARY},
            "xref": "container",
            "yref": "container",
            "x": 0.015,
            "xanchor": "left",
            "y": title_y,
            "yanchor": "top",
        },
        "paper_bgcolor": PAPER_BG,
        "plot_bgcolor": PLOT_BG,
        "font": {"family": FONT_FAMILY, "size": 12, "color": TEXT_PRIMARY},
        "hovermode": hovermode,
        "hoverlabel": {
            "bgcolor": HOVER_BG,
            "bordercolor": HOVER_BORDER,
            "font": {"family": FONT_FAMILY, "size": 12, "color": TEXT_PRIMARY},
        },
        "modebar": {
            "bgcolor": "rgba(24, 24, 24, 0.85)",
            "color": TEXT_MUTED,
            "activecolor": AFTER_COLOR,
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0, 0, 0, 0)",
            "font": {"family": FONT_FAMILY, "size": 11, "color": TEXT_MUTED},
        },
        "showlegend": showlegend,
        "autosize": True,
        "height": height,
        "margin": margin or {"l": 60, "r": 24, "t": default_top, "b": 72},
    }


def _axis_style(title: str | None = None, **extra: Any) -> dict[str, Any]:
    """Build axis styling with readable ticks and subtle dark gridlines."""
    cfg: dict[str, Any] = {
        "showgrid": True,
        "gridcolor": GRID_COLOR,
        "gridwidth": 1,
        "zeroline": True,
        "zerolinecolor": ZERO_LINE_COLOR,
        "zerolinewidth": 1,
        "linecolor": ZERO_LINE_COLOR,
        "tickfont": {"family": FONT_FAMILY, "size": 11, "color": TEXT_MUTED},
        "title_font": {"family": FONT_FAMILY, "size": 12, "color": TEXT_MUTED},
        "title_standoff": 10,
        "automargin": True,
    }
    if title is not None:
        cfg["title_text"] = title
    cfg.update(extra)
    return cfg


def _empty_figure(title: str, message: str, *, height: int = 340) -> go.Figure:
    """Return an honest dark-surface placeholder figure when data is invalid or empty."""
    fig = go.Figure()
    fig.update_layout(
        **_base_layout(title, height=height, hovermode="closest", showlegend=False),
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[
            {
                "text": message,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"family": FONT_FAMILY, "size": 13, "color": TEXT_MUTED},
                "align": "center",
            }
        ],
    )
    return fig


def _downsample_minmax(
    t: np.ndarray, y: np.ndarray, max_points: int = 3600
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a dense waveform using chronological min/max envelope binning."""
    n = y.size
    if n <= max_points or max_points < 4:
        return t, y

    n_bins = max_points // 2
    usable = (n // n_bins) * n_bins
    y_reshaped = y[:usable].reshape(n_bins, -1)
    t_reshaped = t[:usable].reshape(n_bins, -1)

    idx_min = np.argmin(y_reshaped, axis=1)
    idx_max = np.argmax(y_reshaped, axis=1)
    first_idx = np.minimum(idx_min, idx_max)
    second_idx = np.maximum(idx_min, idx_max)

    rows = np.arange(n_bins)
    out_t = np.empty(n_bins * 2, dtype=np.float64)
    out_y = np.empty(n_bins * 2, dtype=np.float64)
    out_t[0::2] = t_reshaped[rows, first_idx]
    out_t[1::2] = t_reshaped[rows, second_idx]
    out_y[0::2] = y_reshaped[rows, first_idx]
    out_y[1::2] = y_reshaped[rows, second_idx]

    if usable < n:
        tail_t = t[usable:]
        tail_y = y[usable:]
        i_min = int(np.argmin(tail_y))
        i_max = int(np.argmax(tail_y))
        i1, i2 = (i_min, i_max) if i_min <= i_max else (i_max, i_min)
        out_t = np.concatenate([out_t, np.array([tail_t[i1], tail_t[i2]])])
        out_y = np.concatenate([out_y, np.array([tail_y[i1], tail_y[i2]])])

    return out_t, out_y


def _downsample_mean_power(
    t: np.ndarray, power: np.ndarray, max_points: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Bin-average linear power values to <= max_points before dB conversion."""
    n = power.size
    if n <= max_points or max_points < 4:
        return t, power

    usable = (n // max_points) * max_points
    t_binned = t[:usable].reshape(max_points, -1).mean(axis=1)
    p_binned = power[:usable].reshape(max_points, -1).mean(axis=1)

    if usable < n:
        t_binned = np.append(t_binned, float(np.mean(t[usable:])))
        p_binned = np.append(p_binned, float(np.mean(power[usable:])))

    return t_binned, p_binned


def _downsample_spectrogram(
    frek: np.ndarray,
    waktu: np.ndarray,
    sxx: np.ndarray,
    *,
    max_freq_bins: int = 128,
    max_time_bins: int = 240,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool STFT power spectrogram bins so Plotly heatmaps stay fast and crisp."""
    f_out = frek
    t_out = waktu
    z_out = sxx

    if z_out.shape[0] > max_freq_bins:
        f_factor = int(np.ceil(z_out.shape[0] / max_freq_bins))
        usable_f = (z_out.shape[0] // f_factor) * f_factor
        z_out = z_out[:usable_f, :].reshape(-1, f_factor, z_out.shape[1]).mean(axis=1)
        f_out = f_out[:usable_f].reshape(-1, f_factor).mean(axis=1)

    if z_out.shape[1] > max_time_bins:
        t_factor = int(np.ceil(z_out.shape[1] / max_time_bins))
        usable_t = (z_out.shape[1] // t_factor) * t_factor
        z_out = z_out[:, :usable_t].reshape(z_out.shape[0], -1, t_factor).mean(axis=2)
        t_out = t_out[:usable_t].reshape(-1, t_factor).mean(axis=1)

    return f_out, t_out, z_out


def plot_waveform_plotly(
    d: np.ndarray,
    e: np.ndarray,
    fs: int,
    title: str = "Gelombang Sinyal: Before d[n] vs After e[n]",
    anti_noise: np.ndarray | None = None,
) -> go.Figure:
    """Compare raw noise d[n], anti-noise y_sec[n], and residual ANC output e[n]."""
    if fs <= 0:
        return _empty_figure(title, "Laju cuplik fs tidak valid untuk memplot gelombang sinyal.")

    raw_d = np.asarray(d, dtype=np.float64).ravel()
    raw_e = np.asarray(e, dtype=np.float64).ravel()
    raw_y = None if anti_noise is None else np.asarray(anti_noise, dtype=np.float64).ravel()
    sinyal_d = ambil_sampel_valid(raw_d)
    sinyal_e = ambil_sampel_valid(raw_e)
    sinyal_y = None if raw_y is None else ambil_sampel_valid(raw_y)
    panjang = [sinyal_d.size, sinyal_e.size]
    if sinyal_y is not None:
        panjang.append(sinyal_y.size)
    n = min(panjang)

    if n == 0:
        return _empty_figure(
            title,
            "Tidak ada sampel sinyal valid (sinyal kosong atau divergen sejak sampel awal).",
        )

    t = np.arange(n, dtype=np.float64) / float(fs)
    t_d, y_d = _downsample_minmax(t, sinyal_d[:n], max_points=3600)
    t_e, y_e = _downsample_minmax(t, sinyal_e[:n], max_points=3600)
    t_y: np.ndarray | None = None
    y_y: np.ndarray | None = None
    if sinyal_y is not None:
        t_y, y_y = _downsample_minmax(t, sinyal_y[:n], max_points=3600)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_d,
            y=y_d,
            mode="lines",
            name="Before d[n]",
            line={"color": BEFORE_COLOR, "width": 1.1},
            opacity=0.72,
            hovertemplate="Before d[n]: %{y:.4f}<extra></extra>",
        )
    )
    if t_y is not None and y_y is not None:
        fig.add_trace(
            go.Scatter(
                x=t_y,
                y=y_y,
                mode="lines",
                name="Anti-Noise y_sec[n]",
                line={"color": INFO_COLOR, "width": 1.0},
                opacity=0.85,
                hovertemplate="Anti-Noise y_sec[n]: %{y:.4f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=t_e,
            y=y_e,
            mode="lines",
            name="After e[n]",
            line={"color": AFTER_COLOR, "width": 1.25},
            opacity=0.95,
            hovertemplate="After e[n]: %{y:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        **_base_layout(title, height=400, hovermode="x unified"),
        xaxis=_axis_style("Waktu (detik)", hoverformat=".3f"),
        yaxis=_axis_style("Amplitudo"),
    )

    terpotong = sinyal_d.size < raw_d.size or sinyal_e.size < raw_e.size
    if sinyal_y is not None and raw_y is not None:
        terpotong = terpotong or sinyal_y.size < raw_y.size
    if terpotong:
        fig.add_annotation(
            text=f"Dipotong pada {n / float(fs):.2f} dtk sebelum sampel NaN/Inf (divergen)",
            xref="paper",
            yref="paper",
            x=0.99,
            y=0.98,
            xanchor="right",
            yanchor="top",
            showarrow=False,
            font={"family": FONT_FAMILY, "size": 11, "color": WARNING_COLOR},
            bgcolor="rgba(18, 18, 18, 0.85)",
        )

    return fig


def plot_psd_plotly(
    d: np.ndarray,
    results: Sequence[dict[str, Any]],
    fs: int,
    title: str = "Spektrum Daya Welch PSD (20 Hz hingga 8 kHz)",
) -> go.Figure:
    """Compare Welch power spectral density (dB/Hz) across Before d[n] and ANC methods."""
    if fs <= 0:
        return _empty_figure(title, "Laju cuplik fs tidak valid untuk analisis Welch PSD.")

    sinyal_d = ambil_sampel_valid(d)
    if sinyal_d.size < 8:
        return _empty_figure(title, "Sinyal terlalu pendek untuk menghitung spektrum daya Welch PSD.")

    nperseg_d = int(min(sinyal_d.size, min(4096, max(256, sinyal_d.size // 4))))
    frek_d, psd_d = signal.welch(sinyal_d, fs=fs, nperseg=nperseg_d, scaling="density")
    mask_d = frek_d > 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frek_d[mask_d],
            y=10.0 * np.log10(psd_d[mask_d] + 1e-18),
            mode="lines",
            name="Before d[n]",
            line={"color": BEFORE_COLOR, "width": 1.8},
            hovertemplate="Before d[n]: %{y:.2f} dB/Hz<extra></extra>",
        )
    )

    skipped_count = 0
    for idx, hasil in enumerate(results):
        if not isinstance(hasil, dict) or "e" not in hasil:
            skipped_count += 1
            continue
        sinyal_e = ambil_sampel_valid(hasil["e"])
        n = min(sinyal_d.size, sinyal_e.size)
        if n < 8:
            skipped_count += 1
            continue

        nperseg_e = int(min(n, min(4096, max(256, n // 4))))
        frek_e, psd_e = signal.welch(sinyal_e[:n], fs=fs, nperseg=nperseg_e, scaling="density")
        mask_e = frek_e > 0.0
        nama = str(hasil.get("name", f"Metode {idx + 1}"))
        color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]

        fig.add_trace(
            go.Scatter(
                x=frek_e[mask_e],
                y=10.0 * np.log10(psd_e[mask_e] + 1e-18),
                mode="lines",
                name=nama,
                line={"color": color, "width": 1.9},
                hovertemplate=f"{nama}: %{{y:.2f}} dB/Hz<extra></extra>",
            )
        )

    nyquist = float(fs) / 2.0
    low_bound = min(20.0, nyquist * 0.1) if nyquist > 0 else 20.0
    x_range = [np.log10(max(low_bound, 1.0)), np.log10(max(nyquist, 21.0))]

    fig.update_layout(
        **_base_layout(title, height=440, hovermode="x unified"),
        xaxis=_axis_style(
            "Frekuensi (Hz, skala log)",
            type="log",
            range=x_range,
            hoverformat=".1f",
        ),
        yaxis=_axis_style("PSD (dB/Hz)"),
    )

    # Subtle subband boundaries at 500 Hz (Low/Mid) and 2000 Hz (Mid/High)
    for freq_cut, band_note in ((500.0, "500 Hz (Low | Mid)"), (2000.0, "2 kHz (Mid | High)")):
        if low_bound < freq_cut < nyquist:
            fig.add_vline(
                x=freq_cut,
                line_dash="dot",
                line_color="rgba(255, 255, 255, 0.24)",
                line_width=1,
            )
            fig.add_annotation(
                x=np.log10(freq_cut),
                y=0.98,
                xref="x",
                yref="paper",
                text=band_note,
                showarrow=False,
                xanchor="left",
                xshift=4,
                yanchor="top",
                font={"family": FONT_FAMILY, "size": 10, "color": TEXT_MUTED},
                bgcolor="rgba(18, 18, 18, 0.75)",
            )

    if skipped_count > 0:
        fig.add_annotation(
            text=f"{skipped_count} seri dilewati karena sinyal valid terlalu pendek atau divergen",
            xref="paper",
            yref="paper",
            x=0.99,
            y=0.02,
            xanchor="right",
            yanchor="bottom",
            showarrow=False,
            font={"family": FONT_FAMILY, "size": 11, "color": WARNING_COLOR},
            bgcolor="rgba(18, 18, 18, 0.85)",
        )

    return fig


def plot_spectrogram_plotly(
    d: np.ndarray,
    e: np.ndarray,
    fs: int,
    title: str = "Spektrogram STFT: Before vs After ANC",
) -> go.Figure:
    """Plot Before and After STFT spectrograms with a shared dB color range."""
    if fs <= 0:
        return _empty_figure(title, "Laju cuplik fs tidak valid untuk menghitung spektrogram STFT.")

    sinyal_d = ambil_sampel_valid(d)
    sinyal_e = ambil_sampel_valid(e)
    n = min(sinyal_d.size, sinyal_e.size)

    if n < 32:
        return _empty_figure(
            title,
            "Sampel valid terlalu sedikit untuk menghitung spektrogram STFT.",
            height=420,
        )

    nperseg = int(min(n, min(512, max(64, n // 16))))
    noverlap = int(min(nperseg - 1, nperseg * 3 // 4))

    frek_d, waktu_d, sxx_d = signal.spectrogram(
        sinyal_d[:n], fs=fs, nperseg=nperseg, noverlap=noverlap
    )
    frek_e, waktu_e, sxx_e = signal.spectrogram(
        sinyal_e[:n], fs=fs, nperseg=nperseg, noverlap=noverlap
    )

    frek_d, waktu_d, sxx_d = _downsample_spectrogram(frek_d, waktu_d, sxx_d)
    frek_e, waktu_e, sxx_e = _downsample_spectrogram(frek_e, waktu_e, sxx_e)

    db_d = np.round(10.0 * np.log10(np.maximum(sxx_d, 0.0) + 1e-18), 2)
    db_e = np.round(10.0 * np.log10(np.maximum(sxx_e, 0.0) + 1e-18), 2)
    frek_d = np.round(frek_d, 1)
    frek_e = np.round(frek_e, 1)
    waktu_d = np.round(waktu_d, 3)
    waktu_e = np.round(waktu_e, 3)

    combined = np.concatenate([db_d.ravel(), db_e.ravel()])
    finite_vals = combined[np.isfinite(combined)]
    if finite_vals.size == 0:
        return _empty_figure(title, "Energi spektrogram tidak valid untuk ditampilkan.", height=420)

    zmax = float(np.percentile(finite_vals, 99.5))
    zmin = max(zmax - 80.0, float(np.percentile(finite_vals, 2.0)))
    if not np.isfinite(zmin) or zmax <= zmin:
        zmin, zmax = -120.0, 0.0

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        shared_yaxes=True,
        vertical_spacing=0.11,
        subplot_titles=("Before: Sinyal Bising d[n]", "After: Residual ANC e[n]"),
    )

    fig.add_trace(
        go.Heatmap(
            x=waktu_d,
            y=frek_d,
            z=db_d,
            coloraxis="coloraxis",
            hovertemplate="Waktu: %{x:.2f} dtk<br>Frekuensi: %{y:.0f} Hz<br>Before: %{z:.1f} dB<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Heatmap(
            x=waktu_e,
            y=frek_e,
            z=db_e,
            coloraxis="coloraxis",
            hovertemplate="Waktu: %{x:.2f} dtk<br>Frekuensi: %{y:.0f} Hz<br>After: %{z:.1f} dB<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        **_base_layout(
            title,
            height=560,
            hovermode="closest",
            showlegend=False,
            margin={"l": 64, "r": 76, "t": 92, "b": 72},
        ),
        coloraxis={
            "colorscale": SPECTROGRAM_COLORSCALE,
            "cmin": zmin,
            "cmax": zmax,
            "colorbar": {
                "title": {"text": "dB", "font": {"color": TEXT_MUTED, "size": 11}},
                "tickfont": {"color": TEXT_MUTED, "size": 10},
                "thickness": 14,
                "len": 0.88,
                "outlinewidth": 0,
            },
        },
    )

    for ann in fig.layout.annotations:
        ann.font = {"family": FONT_FAMILY, "size": 12, "color": TEXT_MUTED}

    fig.update_xaxes(**_axis_style(showgrid=False, zeroline=False), row=1, col=1)
    fig.update_xaxes(**_axis_style("Waktu (detik)", showgrid=False, zeroline=False), row=2, col=1)
    fig.update_yaxes(**_axis_style("Frekuensi (Hz)", showgrid=False, zeroline=False), row=1, col=1)
    fig.update_yaxes(**_axis_style("Frekuensi (Hz)", showgrid=False, zeroline=False), row=2, col=1)
    return fig


def plot_learning_curve_plotly(
    results: Sequence[dict[str, Any]],
    fs: int,
    markers: Sequence[float] | None = None,
    title: str = "Kurva Konvergensi MSE Terhadap Waktu",
    smooth_samples: int = 64,
) -> go.Figure:
    """Plot smoothed MSE learning curves (dB) over time for one or more methods."""
    if fs <= 0:
        return _empty_figure(title, "Laju cuplik fs tidak valid untuk memplot kurva konvergensi.")

    fig = go.Figure()
    traces_added = 0
    smooth_win = max(1, int(smooth_samples))

    for idx, hasil in enumerate(results):
        if not isinstance(hasil, dict) or "mse_inst" not in hasil:
            continue
        mse = ambil_sampel_valid(np.asarray(hasil["mse_inst"], dtype=np.float64))
        if mse.size == 0:
            continue

        if smooth_win > 1 and mse.size > smooth_win:
            kernel = np.ones(smooth_win, dtype=np.float64) / float(smooth_win)
            halus = np.convolve(mse, kernel, mode="valid")
            offset = smooth_win // 2
        else:
            halus, offset = mse, 0

        t = np.arange(halus.size, dtype=np.float64) / float(fs) + offset / float(fs)
        t_ds, p_ds = _downsample_mean_power(t, np.maximum(halus, 0.0), max_points=2000)
        mse_db = 10.0 * np.log10(p_ds + 1e-18)

        nama = str(hasil.get("name", f"Metode {idx + 1}"))
        color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]

        fig.add_trace(
            go.Scatter(
                x=t_ds,
                y=mse_db,
                mode="lines",
                name=nama,
                line={"color": color, "width": 1.9},
                hovertemplate=f"{nama}: %{{y:.2f}} dB<extra></extra>",
            )
        )
        traces_added += 1

    if traces_added == 0:
        return _empty_figure(
            title,
            "Tidak ada data MSE valid untuk ditampilkan (algoritma mungkin divergen sejak awal).",
        )

    if markers:
        for t_mark in markers:
            val = float(t_mark)
            if np.isfinite(val):
                fig.add_vline(
                    x=val,
                    line_dash="dash",
                    line_color=WARNING_COLOR,
                    line_width=1.2,
                )

    fig.update_layout(
        **_base_layout(title, height=440, hovermode="x unified"),
        xaxis=_axis_style("Waktu (detik)", hoverformat=".3f"),
        yaxis=_axis_style("MSE Halus (dB)"),
    )
    return fig


def plot_phase_sweep_plotly(
    angles: Sequence[float],
    attenuations: Sequence[float] | dict[str, Sequence[float]],
    title: str = "Dampak Galat Fasa Lintasan Sekunder terhadap Redaman",
) -> go.Figure:
    """Plot noise attenuation vs secondary-path phase error with 0 dB and 90 deg limits."""
    sudut = np.asarray(list(angles), dtype=np.float64).ravel()
    if sudut.size == 0:
        return _empty_figure(title, "Daftar sudut galat fasa kosong.")

    seri = attenuations if isinstance(attenuations, dict) else {"Redaman ANC": attenuations}
    if not seri:
        return _empty_figure(title, "Tidak ada data redaman untuk sweep galat fasa.")

    fig = go.Figure()
    any_finite = False

    for idx, (label, nilai) in enumerate(seri.items()):
        redaman = np.asarray(list(nilai), dtype=np.float64).ravel()
        n = min(sudut.size, redaman.size)
        if n == 0:
            continue

        x_vals = sudut[:n]
        y_vals = np.where(np.isfinite(redaman[:n]), redaman[:n], np.nan)
        if np.any(np.isfinite(y_vals)):
            any_finite = True

        color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=str(label),
                line={"color": color, "width": 2.2},
                marker={"size": 7, "color": color, "line": {"width": 1, "color": PLOT_BG}},
                connectgaps=False,
                hovertemplate=f"{label}: %{{y:.2f}} dB pada %{{x:.0f}} deg<extra></extra>",
            )
        )

    if not any_finite:
        return _empty_figure(
            title,
            "Semua titik sweep galat fasa bernilai tidak valid atau divergen.",
        )

    # 0 dB neutral attenuation reference line
    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color=WARNING_COLOR,
        line_width=1.4,
        annotation_text="0 dB (Batas Tanpa Redaman)",
        annotation_position="bottom right",
        annotation_font={"family": FONT_FAMILY, "size": 11, "color": WARNING_COLOR},
    )

    # 90-degree FxLMS theoretical phase stability boundary
    fig.add_vline(
        x=90.0,
        line_dash="dash",
        line_color=NEGATIVE_COLOR,
        line_width=1.4,
        annotation_text="Batas Stabilitas 90 deg",
        annotation_position="top right",
        annotation_font={"family": FONT_FAMILY, "size": 11, "color": NEGATIVE_COLOR},
    )

    fig.update_layout(
        **_base_layout(title, height=440, hovermode="x unified", showlegend=len(seri) > 1),
        xaxis=_axis_style("Galat Fasa Lintasan Sekunder (derajat)"),
        yaxis=_axis_style("Redaman Bising (dB)"),
    )
    return fig


def plot_filter_response_plotly(
    b: np.ndarray,
    a: np.ndarray,
    fs: int,
    title: str = "Respons Magnitudo, Fasa, dan Group Delay Filter",
) -> go.Figure:
    """Plot 3-row shared-x filter magnitude (dB), unwrapped phase (rad), and group delay."""
    if fs <= 0:
        return _empty_figure(title, "Laju cuplik fs tidak valid untuk analisis filter.", height=540)

    try:
        b_arr = np.asarray(b, dtype=np.float64).ravel()
        a_arr = np.asarray(a, dtype=np.float64).ravel()
        if b_arr.size == 0 or a_arr.size == 0 or not (
            np.all(np.isfinite(b_arr)) and np.all(np.isfinite(a_arr))
        ):
            raise ValueError("Koefisien filter kosong atau mengandung nilai non-finit.")
        analisis = _ANALYZE_FILTER(b_arr, a_arr, fs=fs)
    except Exception as exc:
        return _empty_figure(title, f"Respons filter tidak dapat dihitung: {exc}", height=540)

    freqs = np.asarray(analisis["freqs"], dtype=np.float64)
    mag_db = np.asarray(analisis["mag_db"], dtype=np.float64)
    phase_rad = np.asarray(analisis["phase_rad"], dtype=np.float64)
    gd_freqs = np.asarray(analisis["group_delay_freqs"], dtype=np.float64)
    group_delay = np.asarray(analisis["group_delay"], dtype=np.float64)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.075,
        subplot_titles=("Magnitudo (dB)", "Fasa Terurai (rad)", "Group Delay (sampel)"),
    )

    fig.add_trace(
        go.Scatter(
            x=freqs,
            y=mag_db,
            mode="lines",
            name="Magnitudo",
            line={"color": AFTER_COLOR, "width": 2.0},
            hovertemplate="Magnitudo: %{y:.2f} dB<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=-3.0,
        line_dash="dash",
        line_color=WARNING_COLOR,
        line_width=1.2,
        annotation_text="-3 dB",
        annotation_position="top right",
        annotation_font={"family": FONT_FAMILY, "size": 10, "color": WARNING_COLOR},
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=freqs,
            y=phase_rad,
            mode="lines",
            name="Fasa",
            line={"color": INFO_COLOR, "width": 1.8},
            hovertemplate="Fasa: %{y:.2f} rad<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=gd_freqs,
            y=group_delay,
            mode="lines",
            name="Group Delay",
            line={"color": WARNING_COLOR, "width": 1.8},
            hovertemplate="Group Delay: %{y:.2f} sampel<extra></extra>",
        ),
        row=3,
        col=1,
    )

    finite_mag = mag_db[np.isfinite(mag_db)]
    y_floor = max(-120.0, float(np.min(finite_mag)) - 5.0) if finite_mag.size else -120.0
    y_ceil = max(6.0, float(np.max(finite_mag)) + 5.0) if finite_mag.size else 6.0

    fig.update_layout(
        **_base_layout(
            title,
            height=620,
            hovermode="x unified",
            showlegend=False,
            margin={"l": 64, "r": 24, "t": 92, "b": 72},
        )
    )

    for ann in fig.layout.annotations:
        if ann.text != "-3 dB":
            ann.font = {"family": FONT_FAMILY, "size": 12, "color": TEXT_MUTED}

    fig.update_yaxes(**_axis_style("dB", range=[y_floor, y_ceil]), row=1, col=1)
    fig.update_yaxes(**_axis_style("rad"), row=2, col=1)
    fig.update_yaxes(**_axis_style("sampel"), row=3, col=1)
    fig.update_xaxes(**_axis_style(), row=1, col=1)
    fig.update_xaxes(**_axis_style(), row=2, col=1)
    fig.update_xaxes(**_axis_style("Frekuensi (Hz)"), row=3, col=1)
    return fig


def plot_pole_zero_plotly(
    zeros: np.ndarray,
    poles: np.ndarray,
    title: str = "Diagram Pole-Zero Bidang Z (Lingkaran Satuan)",
) -> go.Figure:
    """Plot complex zeros and poles on the Z-plane with the |z|=1 unit circle."""
    z = np.asarray(zeros, dtype=np.complex128).ravel()
    p = np.asarray(poles, dtype=np.complex128).ravel()

    z = z[np.isfinite(z.real) & np.isfinite(z.imag)]
    p = p[np.isfinite(p.real) & np.isfinite(p.imag)]

    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=np.cos(theta),
            y=np.sin(theta),
            mode="lines",
            name="Lingkaran Satuan |z| = 1",
            line={"color": BEFORE_COLOR, "width": 1.3, "dash": "dash"},
            hoverinfo="skip",
        )
    )

    if z.size:
        fig.add_trace(
            go.Scatter(
                x=z.real,
                y=z.imag,
                mode="markers",
                name=f"Zeros ({z.size})",
                marker={
                    "symbol": "circle-open",
                    "size": 10,
                    "color": INFO_COLOR,
                    "line": {"width": 2.2, "color": INFO_COLOR},
                },
                customdata=np.abs(z),
                hovertemplate="Zero<br>Re: %{x:.4f}<br>Im: %{y:.4f}<br>|z|: %{customdata:.4f}<extra></extra>",
            )
        )

    if p.size:
        fig.add_trace(
            go.Scatter(
                x=p.real,
                y=p.imag,
                mode="markers",
                name=f"Poles ({p.size})",
                marker={
                    "symbol": "x",
                    "size": 10,
                    "color": NEGATIVE_COLOR,
                    "line": {"width": 2.0, "color": NEGATIVE_COLOR},
                },
                customdata=np.abs(p),
                hovertemplate="Pole<br>Re: %{x:.4f}<br>Im: %{y:.4f}<br>|z|: %{customdata:.4f}<extra></extra>",
            )
        )

    all_pts = np.concatenate([z, p]) if (z.size or p.size) else np.array([0.0 + 0.0j])
    max_extent = max(
        1.25,
        float(np.max(np.abs(all_pts.real))) * 1.15,
        float(np.max(np.abs(all_pts.imag))) * 1.15,
    )
    max_extent = min(max_extent, 5.0)

    fig.update_layout(
        **_base_layout(title, height=480, hovermode="closest"),
        xaxis=_axis_style("Bagian Real (Re)", range=[-max_extent, max_extent]),
        yaxis=_axis_style(
            "Bagian Imajiner (Im)",
            range=[-max_extent, max_extent],
            scaleanchor="x",
            scaleratio=1,
        ),
    )

    if p.size:
        is_stable = bool(np.all(np.abs(p) < 1.0))
        status_text = (
            "Stabil: seluruh pole berada di dalam |z| < 1"
            if is_stable
            else "Tidak stabil: ditemukan pole pada |z| >= 1"
        )
        status_color = AFTER_COLOR if is_stable else NEGATIVE_COLOR
        fig.add_annotation(
            text=status_text,
            xref="paper",
            yref="paper",
            x=0.99,
            y=0.02,
            xanchor="right",
            yanchor="bottom",
            showarrow=False,
            font={"family": FONT_FAMILY, "size": 11, "color": status_color},
            bgcolor="rgba(18, 18, 18, 0.8)",
        )

    return fig


def plot_filter_bank_3band_plotly(
    fs: int,
    numtaps: int = 129,
    low_cut: float = 500.0,
    high_cut: float = 2000.0,
) -> go.Figure:
    """Plot complementary 3-band FIR filter bank responses and their sum H1+H2+H3."""
    title = "Respons Filter Bank Analisis 3 Pita (Low, Mid, High)"
    if fs <= 0 or numtaps < 3:
        return _empty_figure(title, "Parameter fs atau numtaps tidak valid untuk filter bank.")
    if low_cut <= 0 or high_cut <= low_cut or high_cut >= float(fs) / 2.0:
        return _empty_figure(
            title,
            "Frekuensi cutoff harus memenuhi 0 < low_cut < high_cut < fs/2.",
        )

    try:
        pita = rancang_filter_bank_3pita(
            fs=fs, numtaps=numtaps, low_cut=low_cut, high_cut=high_cut
        )
    except Exception as exc:
        return _empty_figure(title, f"Filter bank 3 pita gagal dirancang: {exc}")

    fig = go.Figure()
    total = np.zeros(2048, dtype=np.complex128)
    band_specs = (
        ("Pita Low", AFTER_COLOR),
        ("Pita Mid", INFO_COLOR),
        ("Pita High", WARNING_COLOR),
    )
    frek = np.zeros(2048, dtype=np.float64)

    for h, (label, color) in zip(pita, band_specs):
        frek, resp = signal.freqz(h, worN=2048, fs=fs)
        total += resp
        fig.add_trace(
            go.Scatter(
                x=frek,
                y=20.0 * np.log10(np.abs(resp) + 1e-12),
                mode="lines",
                name=label,
                line={"color": color, "width": 1.9},
                hovertemplate=f"{label}: %{{y:.2f}} dB<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=frek,
            y=20.0 * np.log10(np.abs(total) + 1e-12),
            mode="lines",
            name="Jumlah H1 + H2 + H3",
            line={"color": TEXT_PRIMARY, "width": 1.5, "dash": "dash"},
            hovertemplate="Jumlah H1 + H2 + H3: %{y:.2f} dB<extra></extra>",
        )
    )

    for cut in (low_cut, high_cut):
        fig.add_vline(
            x=cut,
            line_dash="dot",
            line_color="rgba(255, 255, 255, 0.22)",
            line_width=1,
        )

    fig.update_layout(
        **_base_layout(title, height=440, hovermode="x unified"),
        xaxis=_axis_style("Frekuensi (Hz)", range=[0.0, float(fs) / 2.0]),
        yaxis=_axis_style("Magnitudo (dB)", range=[-80.0, 8.0]),
    )
    return fig


def plot_bandwise_attenuation_plotly(
    baris_list: Sequence[dict[str, Any]],
    title: str = "Redaman PSD per Pita Frekuensi (Low, Mid, High)",
) -> go.Figure:
    """Plot grouped bar chart of bandwise PSD attenuation (Low, Mid, High) across methods."""
    if not baris_list:
        return _empty_figure(
            title,
            "Belum ada hasil evaluasi untuk membandingkan redaman per pita frekuensi.",
        )

    band_keys = ("atten_low_db", "atten_mid_db", "atten_high_db")
    band_labels = ["Low (20-500 Hz)", "Mid (500-2000 Hz)", "High (2000-8000 Hz)"]

    fig = go.Figure()
    any_finite = False
    missing_methods: list[str] = []

    for idx, baris in enumerate(baris_list):
        if not isinstance(baris, dict):
            continue
        method_name = str(baris.get("method") or baris.get("name") or f"Metode {idx + 1}")
        values: list[float | None] = []
        texts: list[str] = []
        method_has_nan = False

        for key in band_keys:
            raw_val = baris.get(key, float("nan"))
            try:
                num = float(raw_val)
            except (TypeError, ValueError):
                num = float("nan")
            if np.isfinite(num):
                any_finite = True
                values.append(num)
                texts.append(f"{num:.1f} dB")
            else:
                method_has_nan = True
                values.append(None)
                texts.append("")

        if method_has_nan:
            missing_methods.append(method_name)

        color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
        fig.add_trace(
            go.Bar(
                name=method_name,
                x=band_labels,
                y=values,
                text=texts,
                textposition="outside",
                textfont={"family": FONT_FAMILY, "size": 11, "color": TEXT_MUTED},
                cliponaxis=False,
                marker={"color": color, "line": {"width": 0}},
                hovertemplate=f"{method_name}<br>%{{x}}: %{{y:.2f}} dB<extra></extra>",
            )
        )

    if not any_finite:
        return _empty_figure(
            title,
            "Nilai redaman per pita tidak tersedia (NaN atau semua metode divergen).",
        )

    fig.add_hline(y=0.0, line_color=ZERO_LINE_COLOR, line_width=1.2)
    fig.update_layout(
        **_base_layout(
            title,
            height=440,
            hovermode="x unified",
            margin={"l": 60, "r": 24, "t": 108, "b": 72},
        ),
        barmode="group",
        bargap=0.24,
        bargroupgap=0.10,
        xaxis=_axis_style("Pita Frekuensi", showgrid=False),
        yaxis=_axis_style("Redaman PSD (dB)"),
    )

    if missing_methods:
        note = "Sebagian nilai pita tidak tersedia (NaN/divergen): " + ", ".join(missing_methods)
        fig.add_annotation(
            text=note,
            xref="paper",
            yref="paper",
            x=0.99,
            y=0.98,
            xanchor="right",
            yanchor="top",
            showarrow=False,
            font={"family": FONT_FAMILY, "size": 11, "color": WARNING_COLOR},
            bgcolor="rgba(18, 18, 18, 0.85)",
        )

    return fig
