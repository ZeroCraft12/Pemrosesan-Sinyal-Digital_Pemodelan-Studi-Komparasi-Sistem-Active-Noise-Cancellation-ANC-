"""Spotify-inspired dark theme tokens, CSS injection, and UI helpers for ANC Sandbox.

Direction source: DESIGN-spotify.md (near-black layered surfaces, singular functional
Spotify Green #1ed760 accent, pill controls, heavy dark shadows, compact geometric type).
All text/surface pairings are verified against WCAG AA (R-25) and keyboard focus
indicators are preserved on every interactive control (R-32).
"""

from __future__ import annotations

import html
import math
from typing import Any

import streamlit as st

SPOTIFY_TOKENS: dict[str, str] = {
    "bg": "#121212",
    "surface": "#181818",
    "surface_hover": "#252525",
    "surface_alt": "#272727",
    "control": "#1f1f1f",
    "accent": "#1ed760",
    "accent_hover": "#1fdf64",
    "accent_border": "#1db954",
    "on_accent": "#000000",
    "text": "#ffffff",
    "text_bright": "#fdfdfd",
    "text_muted": "#b3b3b3",
    "text_soft": "#cbcbcb",
    "border": "#4d4d4d",
    "border_light": "#7c7c7c",
    "negative": "#f3727f",
    "warning": "#ffa42b",
    "info": "#539df5",
}

_FONT_IMPORT_CSS = (
    '@import url("https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:'
    'wght@400;500;600;700;800&display=swap");'
)


def _esc(text: Any) -> str:
    """HTML-escape any dynamic string value safely."""
    return html.escape(str(text), quote=True)


def _format_finite(value: Any, fmt: str, suffix: str = "") -> tuple[str, bool]:
    """Return formatted numeric text and whether a real finite value exists."""
    if value is None or isinstance(value, bool):
        return "Tidak tersedia", False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "Tidak tersedia", False
    if not math.isfinite(numeric):
        return "Tidak tersedia", False
    return f"{format(numeric, fmt)}{suffix}", True


def get_svg_icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Return a crisp custom inline SVG icon with acoustic/DSP geometric weight.

    Decorative icons carry ``aria-hidden="true"`` and ``focusable="false"``.
    """
    px = max(12, int(size))
    safe_color = _esc(color)
    common = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{px}" height="{px}" '
        f'viewBox="0 0 24 24" fill="none" aria-hidden="true" focusable="false" '
        f'style="display:inline-block;vertical-align:middle;flex-shrink:0;">'
    )

    bodies: dict[str, str] = {
        "brand": (
            f'<circle cx="12" cy="12" r="10.5" fill="{safe_color}"/>'
            '<path d="M6.8 9.7c3.4-1.1 7.2-.9 10.4.7" stroke="#000000" '
            'stroke-width="2.1" stroke-linecap="round"/>'
            '<path d="M7.8 13.1c2.8-.8 5.8-.7 8.4.6" stroke="#000000" '
            'stroke-width="1.9" stroke-linecap="round"/>'
            '<path d="M9.1 16.3c2-.5 4.2-.4 6 .5" stroke="#000000" '
            'stroke-width="1.7" stroke-linecap="round"/>'
        ),
        "waveform": (
            f'<rect x="2.5" y="10" width="2.4" height="4" rx="1.2" fill="{safe_color}"/>'
            f'<rect x="6.7" y="6" width="2.4" height="12" rx="1.2" fill="{safe_color}"/>'
            f'<rect x="10.8" y="3" width="2.4" height="18" rx="1.2" fill="{safe_color}"/>'
            f'<rect x="14.9" y="7" width="2.4" height="10" rx="1.2" fill="{safe_color}"/>'
            f'<rect x="19.1" y="9.5" width="2.4" height="5" rx="1.2" fill="{safe_color}"/>'
        ),
        "sliders": (
            f'<path d="M4 6h16M4 12h16M4 18h16" stroke="{safe_color}" '
            'stroke-width="2" stroke-linecap="round"/>'
            f'<circle cx="9" cy="6" r="2.3" fill="{safe_color}"/>'
            f'<circle cx="15.5" cy="12" r="2.3" fill="{safe_color}"/>'
            f'<circle cx="10.5" cy="18" r="2.3" fill="{safe_color}"/>'
        ),
        "audio": (
            f'<path d="M4.5 9.5h3.8l4.9-4.1v13.2l-4.9-4.1H4.5a1 1 0 0 1-1-1v-3'
            f'a1 1 0 0 1 1-1Z" fill="{safe_color}"/>'
            f'<path d="M16.5 8.8a4.5 4.5 0 0 1 0 6.4" stroke="{safe_color}" '
            'stroke-width="2" stroke-linecap="round"/>'
            f'<path d="M19.1 6.2a8.2 8.2 0 0 1 0 11.6" stroke="{safe_color}" '
            'stroke-width="2" stroke-linecap="round"/>'
        ),
        "shield": (
            f'<path d="M12 2.8 4.8 5.9v5.4c0 4.6 3.1 8.8 7.2 10 '
            f'4.1-1.2 7.2-5.4 7.2-10V5.9L12 2.8Z" stroke="{safe_color}" '
            'stroke-width="2.1" stroke-linejoin="round"/>'
            f'<path d="M12 8.2v4.6M12 16h.01" stroke="{safe_color}" '
            'stroke-width="2.2" stroke-linecap="round"/>'
        ),
        "filter": (
            f'<path d="M3.5 5.5h17l-6.4 7.2v5.3l-4.2 1.8v-7.1L3.5 5.5Z" '
            f'stroke="{safe_color}" stroke-width="2.1" stroke-linejoin="round"/>'
        ),
        "play": (
            f'<path d="M7.5 5.2 18.8 12 7.5 18.8V5.2Z" fill="{safe_color}"/>'
        ),
        "download": (
            f'<path d="M12 4v10.5M7.8 10.6 12 14.9l4.2-4.3" stroke="{safe_color}" '
            'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<path d="M4.5 18.5h15" stroke="{safe_color}" '
            'stroke-width="2.2" stroke-linecap="round"/>'
        ),
        "compare": (
            f'<rect x="3.5" y="11" width="4" height="9" rx="1.2" fill="{safe_color}"/>'
            f'<rect x="10" y="5" width="4" height="15" rx="1.2" fill="{safe_color}"/>'
            f'<rect x="16.5" y="8" width="4" height="12" rx="1.2" fill="{safe_color}"/>'
        ),
        "activity": (
            f'<path d="M2.5 12.5h4.2l2.6-6.5 4.6 12 2.9-5.5h4.7" stroke="{safe_color}" '
            'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
        ),
        "info": (
            f'<circle cx="12" cy="12" r="9.2" stroke="{safe_color}" stroke-width="2"/>'
            f'<path d="M12 11v5.2M12 7.8h.01" stroke="{safe_color}" '
            'stroke-width="2.2" stroke-linecap="round"/>'
        ),
    }

    body = bodies.get(name, bodies["waveform"])
    return f"{common}{body}</svg>"


def _build_spotify_css() -> str:
    """Compile the complete Spotify dark stylesheet for Streamlit 1.68+."""
    t = SPOTIFY_TOKENS
    return f"""<style>
{_FONT_IMPORT_CSS}
:root {{
    --sp-bg: {t["bg"]};
    --sp-surface: {t["surface"]};
    --sp-surface-hover: {t["surface_hover"]};
    --sp-surface-alt: {t["surface_alt"]};
    --sp-control: {t["control"]};
    --sp-accent: {t["accent"]};
    --sp-accent-hover: {t["accent_hover"]};
    --sp-accent-border: {t["accent_border"]};
    --sp-on-accent: {t["on_accent"]};
    --sp-text: {t["text"]};
    --sp-text-bright: {t["text_bright"]};
    --sp-text-muted: {t["text_muted"]};
    --sp-text-soft: {t["text_soft"]};
    --sp-border: {t["border"]};
    --sp-border-light: {t["border_light"]};
    --sp-negative: {t["negative"]};
    --sp-warning: {t["warning"]};
    --sp-info: {t["info"]};
    --sp-shadow-medium: 0 8px 8px rgba(0, 0, 0, 0.3);
    --sp-shadow-heavy: 0 8px 24px rgba(0, 0, 0, 0.5);
    --sp-inset-border: rgb(18, 18, 18) 0px 1px 0px, rgb(124, 124, 124) 0px 0px 0px 1px inset;
    --sp-font-sans: "Plus Jakarta Sans", "Helvetica Neue", Helvetica, Arial, sans-serif;
}}

html,
body,
.stApp {{
    background-color: var(--sp-bg);
    color: var(--sp-text);
    max-width: 100vw;
    overflow-x: clip;
    color-scheme: dark;
}}

.stApp,
.stApp p,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp label,
.stApp input,
.stApp textarea,
.stApp button,
.stApp select,
.stApp li,
[data-testid="stMarkdownContainer"],
[data-testid="stMetric"],
[data-testid="stSidebar"] {{
    font-family: var(--sp-font-sans);
}}

[data-testid="stIconMaterial"],
.material-symbols-rounded,
span[translate="no"] {{
    font-family: "Material Symbols Rounded", sans-serif !important;
}}

[data-testid="stAppViewContainer"] {{
    background-color: var(--sp-bg);
}}

[data-testid="stHeader"] {{
    background-color: rgba(18, 18, 18, 0.94);
    border-bottom: 1px solid var(--sp-surface-hover);
}}

[data-testid="stMainBlockContainer"],
.block-container {{
    padding-top: 4.25rem !important;
    padding-right: 2rem;
    padding-bottom: 3rem;
    padding-left: 2rem;
    max-width: 1400px;
}}

[data-testid="stColumn"] {{
    min-width: 0;
}}

/* Sidebar shell */
[data-testid="stSidebar"] {{
    background-color: var(--sp-bg);
    border-right: 1px solid var(--sp-surface-alt);
}}

[data-testid="stSidebar"] > div:first-child {{
    background-color: var(--sp-bg);
    padding-top: 1.25rem;
}}

.sp-sidebar-brand {{
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 2px 16px;
    border-bottom: 1px solid var(--sp-surface-alt);
    margin-bottom: 16px;
}}

.sp-sidebar-brand-title {{
    font-size: 1.125rem;
    font-weight: 700;
    color: var(--sp-text-bright);
    line-height: 1.2;
    letter-spacing: -0.01em;
}}

.sp-sidebar-brand-sub {{
    font-size: 0.75rem;
    font-weight: 400;
    color: var(--sp-text-muted);
    margin-top: 2px;
}}

.sp-sidebar-card {{
    background-color: var(--sp-surface);
    border: 1px solid var(--sp-surface-alt);
    border-radius: 8px;
    padding: 14px 16px;
    margin-bottom: 12px;
}}

[data-testid="stMarkdownContainer"] h2.sp-sidebar-heading,
.sp-sidebar-heading {{
    font-size: 0.75rem !important;
    font-weight: 700 !important;
    color: var(--sp-text-soft) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    margin: 0 0 10px 0 !important;
    padding: 0 !important;
    line-height: 1.3 !important;
}}

.sp-telemetry-list {{
    display: flex;
    flex-direction: column;
    gap: 10px;
}}

.sp-telemetry-row {{
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--sp-surface-hover);
}}

.sp-telemetry-row:last-child {{
    padding-bottom: 0;
    border-bottom: none;
}}

.sp-telemetry-label {{
    font-size: 0.75rem;
    font-weight: 400;
    color: var(--sp-text-muted);
}}

.sp-telemetry-value {{
    font-size: 0.875rem;
    font-weight: 700;
    color: var(--sp-text);
    font-variant-numeric: tabular-nums;
    word-break: break-word;
}}

.sp-telemetry-value--muted {{
    color: var(--sp-text-muted);
    font-weight: 400;
}}

.sp-telemetry-value--positive {{
    color: var(--sp-accent);
}}

.sp-telemetry-value--warning {{
    color: var(--sp-warning);
}}

.sp-telemetry-value--error {{
    color: var(--sp-negative);
}}

.sp-spec-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
}}

.sp-spec-cell {{
    background-color: var(--sp-control);
    border-radius: 6px;
    padding: 8px 10px;
}}

.sp-spec-label {{
    display: block;
    font-size: 0.7rem;
    color: var(--sp-text-muted);
    margin-bottom: 2px;
}}

.sp-spec-val {{
    display: block;
    font-size: 0.8125rem;
    font-weight: 700;
    color: var(--sp-text);
    font-variant-numeric: tabular-nums;
}}

/* App header */
.sp-header {{
    background-color: var(--sp-surface);
    border: 1px solid var(--sp-surface-alt);
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 20px;
}}

.sp-header-top {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
}}

.sp-header-copy {{
    min-width: 0;
    flex: 1 1 360px;
}}

[data-testid="stMarkdownContainer"] h1.sp-header-title,
.sp-header-title {{
    margin: 0 !important;
    padding: 0 !important;
    font-size: clamp(1.375rem, 2.4vw, 1.75rem) !important;
    font-weight: 700 !important;
    color: var(--sp-text-bright) !important;
    line-height: 1.2 !important;
    letter-spacing: -0.02em !important;
}}

.sp-header-subtitle {{
    margin: 6px 0 0 0;
    font-size: clamp(0.875rem, 1.2vw, 0.95rem);
    font-weight: 400;
    color: var(--sp-text-muted);
    line-height: 1.45;
}}

.sp-header-meta {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    flex-shrink: 0;
}}

.sp-meta-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background-color: var(--sp-control);
    color: var(--sp-text-soft);
    border: 1px solid var(--sp-border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}}

.sp-header-notice {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid var(--sp-surface-hover);
    font-size: 0.8125rem;
    color: var(--sp-text-muted);
    line-height: 1.45;
}}

/* Section headers */
.sp-section-header {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin: 18px 0 12px 0;
}}

[data-testid="stMarkdownContainer"] h2.sp-section-title,
.sp-section-title {{
    margin: 0 !important;
    padding: 0 !important;
    font-size: clamp(1.05rem, 1.6vw, 1.25rem) !important;
    font-weight: 700 !important;
    color: var(--sp-text) !important;
    line-height: 1.3 !important;
}}

.sp-header a,
.sp-section-header a,
.sp-sidebar-card a,
.sp-empty-state a {{
    display: none !important;
}}

.sp-section-desc {{
    margin: 4px 0 0 0;
    font-size: 0.875rem;
    color: var(--sp-text-muted);
    line-height: 1.45;
}}

.sp-status-badge {{
    display: inline-flex;
    align-items: center;
    padding: 4px 10px;
    border-radius: 4px;
    background-color: var(--sp-control);
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    line-height: 1.33;
    white-space: nowrap;
}}

.sp-status-badge--active {{
    color: var(--sp-accent);
    border: 1px solid var(--sp-accent-border);
}}

.sp-status-badge--warning {{
    color: var(--sp-warning);
    border: 1px solid var(--sp-warning);
}}

.sp-status-badge--error {{
    color: var(--sp-negative);
    border: 1px solid var(--sp-negative);
}}

.sp-status-badge--info {{
    color: var(--sp-info);
    border: 1px solid var(--sp-info);
}}

.sp-status-badge--neutral {{
    color: var(--sp-text-soft);
    border: 1px solid var(--sp-border-light);
}}

/* Spotify pill tab bar */
[data-testid="stTabs"] [role="tablist"] {{
    gap: 8px !important;
    border-bottom: 1px solid var(--sp-surface-alt) !important;
    padding-bottom: 12px !important;
    margin-bottom: 16px !important;
    flex-wrap: wrap !important;
    overflow: visible !important;
}}

[data-testid="stTabs"] [role="tablist"]::after,
[data-testid="stTabs"] [role="tablist"]::before {{
    display: none !important;
    content: none !important;
}}

[data-testid="stTabs"] .react-aria-SelectionIndicator,
[data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator,
[data-testid="stTabs"] [role="tab"] .react-aria-SelectionIndicator,
[data-testid="stTabs"] [data-testid="stTabHighlight"],
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] {{
    display: none !important;
    opacity: 0 !important;
    height: 0 !important;
    background-color: transparent !important;
    visibility: hidden !important;
}}

[data-testid="stTabs"] [role="tab"],
[data-testid="stTabs"] [data-testid="stTab"] {{
    background-color: var(--sp-control) !important;
    color: var(--sp-text-muted) !important;
    border-radius: 9999px !important;
    padding: 10px 18px !important;
    height: auto !important;
    min-height: 44px !important;
    border: 1px solid var(--sp-border-light) !important;
    box-shadow: none !important;
    font-size: 0.875rem !important;
    font-weight: 600 !important;
    transition: background-color 150ms ease, color 150ms ease, border-color 150ms ease;
}}

[data-testid="stTabs"] [role="tab"] p,
[data-testid="stTabs"] [data-testid="stTab"] p {{
    color: inherit !important;
    font-size: 0.875rem;
    font-weight: inherit;
    margin: 0;
}}

[data-testid="stTabs"] [role="tab"]:hover,
[data-testid="stTabs"] [data-testid="stTab"]:hover,
[data-testid="stTabs"] [role="tab"][data-hovered] {{
    background-color: var(--sp-surface-alt) !important;
    color: var(--sp-text) !important;
    border-color: var(--sp-text) !important;
    box-shadow: none !important;
}}

[data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][data-selected="true"],
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {{
    background-color: var(--sp-accent) !important;
    color: var(--sp-on-accent) !important;
    border: 1px solid var(--sp-accent) !important;
    box-shadow: none !important;
    font-weight: 700 !important;
}}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] p,
[data-testid="stTabs"] [role="tab"][data-selected="true"] p,
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p {{
    color: var(--sp-on-accent) !important;
    font-weight: 700 !important;
}}

[data-testid="stTabs"] [role="tab"][data-focus-visible],
[data-testid="stTabs"] [data-testid="stTab"][data-focus-visible] {{
    box-shadow: none !important;
}}

/* Metric cards */
[data-testid="stMetric"] {{
    background-color: var(--sp-surface);
    border: 1px solid var(--sp-surface-alt);
    border-radius: 8px;
    padding: 16px 18px;
    transition: background-color 150ms ease, box-shadow 150ms ease;
}}

[data-testid="stMetric"]:hover {{
    background-color: var(--sp-surface-hover);
    box-shadow: var(--sp-shadow-medium);
}}

[data-testid="stMetricLabel"] {{
    color: var(--sp-text-muted);
    font-size: 0.8125rem;
    font-weight: 600;
}}

[data-testid="stMetricLabel"] p {{
    color: var(--sp-text-muted);
    font-size: 0.8125rem;
    font-weight: 600;
}}

[data-testid="stMetricValue"] {{
    color: var(--sp-text-bright);
    font-size: clamp(1.3rem, 2.1vw, 1.7rem);
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    line-height: 1.25;
}}

[data-testid="stMetricDelta"] {{
    font-variant-numeric: tabular-nums;
    font-weight: 600;
}}

/* Buttons (pill geometry + uppercase tracking + WCAG contrast) */
[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button {{
    border-radius: 9999px !important;
    min-height: 44px !important;
    padding: 10px 24px !important;
    font-size: 0.85rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 1.4px !important;
    line-height: 1.1 !important;
    transition: background-color 150ms ease, box-shadow 150ms ease,
        border-color 150ms ease, transform 120ms ease;
}}

[data-testid="stButton"] button[kind="primary"],
[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] button[kind="primary"],
[data-testid="stFormSubmitButton"] button[data-testid="stBaseButton-primary"] {{
    background-color: var(--sp-accent) !important;
    color: var(--sp-on-accent) !important;
    border: 1px solid var(--sp-accent-border) !important;
}}

[data-testid="stButton"] button[kind="primary"] p,
[data-testid="stButton"] button[kind="primary"] span,
[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p,
[data-testid="stButton"] button[data-testid="stBaseButton-primary"] span,
[data-testid="stFormSubmitButton"] button[kind="primary"] p,
[data-testid="stFormSubmitButton"] button[data-testid="stBaseButton-primary"] p {{
    color: var(--sp-on-accent) !important;
    font-weight: 700 !important;
}}

[data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stFormSubmitButton"] button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] button[data-testid="stBaseButton-primary"]:hover {{
    background-color: var(--sp-accent-hover) !important;
    color: var(--sp-on-accent) !important;
    box-shadow: var(--sp-shadow-medium);
}}

[data-testid="stButton"] button[kind="primary"]:active,
[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:active {{
    background-color: var(--sp-accent-border) !important;
    transform: scale(0.98);
}}

[data-testid="stButton"] button[kind="secondary"],
[data-testid="stButton"] button[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {{
    background-color: var(--sp-control) !important;
    color: var(--sp-text) !important;
    border: 1px solid var(--sp-border-light) !important;
}}

[data-testid="stButton"] button[kind="secondary"] p,
[data-testid="stButton"] button[data-testid="stBaseButton-secondary"] p,
[data-testid="stDownloadButton"] button p {{
    color: var(--sp-text) !important;
    font-weight: 700 !important;
}}

[data-testid="stButton"] button[kind="secondary"]:hover,
[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stDownloadButton"] button:hover {{
    background-color: var(--sp-surface-alt) !important;
    border-color: var(--sp-text) !important;
    box-shadow: var(--sp-shadow-medium);
}}

[data-testid="stButton"] button:disabled,
[data-testid="stDownloadButton"] button:disabled {{
    opacity: 0.48;
    cursor: not-allowed;
}}

/* Compact side-by-side download/action bar alignment */
[data-testid="stHorizontalBlock"] [data-testid="stDownloadButton"],
[data-testid="stHorizontalBlock"] [data-testid="stDownloadButton"] button {{
    width: 100%;
    white-space: nowrap;
}}

[data-testid="stDownloadButton"] button {{
    padding: 10px 18px !important;
}}

/* Inputs, selects, sliders, radio, checkbox, file uploader */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {{
    background-color: var(--sp-control);
    color: var(--sp-text);
    border-radius: 6px;
    min-height: 44px;
    border: none;
    box-shadow: var(--sp-inset-border);
    scroll-margin-bottom: 96px;
}}

[data-testid="stNumberInput"] button {{
    min-height: 44px;
    min-width: 44px;
    background-color: var(--sp-control);
    color: var(--sp-text);
    border-color: var(--sp-border-light);
}}

[data-baseweb="select"] > div {{
    background-color: var(--sp-control);
    color: var(--sp-text);
    border-radius: 6px;
    min-height: 44px;
    border: none;
    box-shadow: var(--sp-inset-border);
}}

[data-baseweb="popover"],
[data-baseweb="menu"],
ul[role="listbox"] {{
    background-color: var(--sp-surface-hover) !important;
    color: var(--sp-text) !important;
    border-radius: 8px;
    box-shadow: var(--sp-shadow-heavy);
    border: 1px solid var(--sp-border-light);
}}

li[role="option"] {{
    color: var(--sp-text);
    min-height: 40px;
}}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {{
    background-color: var(--sp-surface-alt) !important;
    color: var(--sp-text) !important;
}}

[data-testid="stMultiSelect"] [data-baseweb="tag"],
[data-baseweb="select"] [data-baseweb="tag"],
span[data-baseweb="tag"],
[data-baseweb="tag"],
[data-testid="stMultiSelect"] [data-tag],
[data-testid="stMultiSelectTagsContainer"] [data-tag] {{
    background-color: var(--sp-surface-alt) !important;
    color: var(--sp-text) !important;
    border: 1px solid var(--sp-border-light) !important;
    border-radius: 9999px !important;
}}

[data-testid="stMultiSelect"] [data-baseweb="tag"] span,
[data-baseweb="select"] [data-baseweb="tag"] span,
span[data-baseweb="tag"] span,
[data-baseweb="tag"] span,
[data-baseweb="tag"] svg,
[data-testid="stMultiSelect"] [data-tag] span,
[data-testid="stMultiSelect"] [data-tag] button,
[data-testid="stMultiSelect"] [data-tag] svg,
[data-testid="stMultiSelectTagsContainer"] [data-tag] span,
[data-testid="stMultiSelectTagsContainer"] [data-tag] button,
[data-testid="stMultiSelectTagsContainer"] [data-tag] svg {{
    color: var(--sp-text) !important;
    fill: var(--sp-text) !important;
}}

[data-testid="stRadio"] > div {{
    flex-wrap: wrap;
    gap: 8px;
}}

[data-testid="stRadio"] label,
[data-testid="stCheckbox"] label {{
    min-height: 44px;
    display: inline-flex;
    align-items: center;
    color: var(--sp-text);
}}

[data-testid="stSlider"] [data-testid="stThumbValue"] {{
    font-variant-numeric: tabular-nums;
    font-weight: 700;
}}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--sp-surface);
    border: 1px dashed var(--sp-border-light);
    border-radius: 8px;
    padding: 16px;
}}

[data-testid="stFileUploader"] button {{
    border-radius: 9999px;
    min-height: 44px;
    background-color: var(--sp-control);
    color: var(--sp-text);
    border: 1px solid var(--sp-border-light);
}}

/* Expanders */
[data-testid="stExpander"] {{
    background-color: var(--sp-surface);
    border: 1px solid var(--sp-surface-alt);
    border-radius: 8px;
}}

[data-testid="stExpander"] summary {{
    min-height: 44px;
    padding: 10px 16px;
    font-weight: 600;
    color: var(--sp-text);
}}

/* Dataframes & tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {{
    background-color: var(--sp-surface);
    border: 1px solid var(--sp-surface-alt);
    border-radius: 8px;
    font-variant-numeric: tabular-nums;
}}

/* Alerts with semantic accent borders */
[data-testid="stAlert"] {{
    background-color: var(--sp-surface);
    color: var(--sp-text);
    border: 1px solid var(--sp-surface-alt);
    border-left: 4px solid var(--sp-info);
    border-radius: 8px;
}}

[data-testid="stAlert"] p {{
    color: var(--sp-text);
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {{
    background-color: var(--sp-surface);
    border-left-color: var(--sp-info);
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{
    background-color: var(--sp-surface);
    border-left-color: var(--sp-warning);
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{
    background-color: var(--sp-surface);
    border-left-color: var(--sp-negative);
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {{
    background-color: var(--sp-surface);
    border-left-color: var(--sp-accent);
}}

/* Audio deck cards */
.sp-audio-deck-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background-color: var(--sp-surface);
    border: 1px solid var(--sp-surface-alt);
    border-radius: 8px;
    padding: 12px 14px 10px;
    margin-bottom: 6px;
}}

.sp-audio-deck-header--accent {{
    border-color: var(--sp-accent-border);
}}

.sp-audio-deck-left {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
}}

.sp-audio-icon-chip {{
    width: 28px;
    height: 28px;
    border-radius: 6px;
    background-color: var(--sp-control);
    border: 1px solid var(--sp-border);
    color: var(--sp-text-soft);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    pointer-events: none;
}}

.sp-audio-icon-chip--accent {{
    background-color: var(--sp-control);
    border-color: var(--sp-accent-border);
    color: var(--sp-accent);
}}

.sp-audio-title {{
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--sp-text);
    line-height: 1.25;
}}

.sp-audio-tag {{
    display: inline-flex;
    align-items: center;
    background-color: var(--sp-control);
    color: var(--sp-text-soft);
    border: 1px solid var(--sp-border-light);
    border-radius: 4px;
    padding: 3px 8px;
    font-size: 0.75rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}}

.sp-audio-tag--accent {{
    color: var(--sp-accent);
    border-color: var(--sp-accent-border);
}}

[data-testid="stAudio"] {{
    background-color: var(--sp-surface);
    border: 1px solid var(--sp-surface-alt);
    border-radius: 8px;
    padding: 8px 12px 10px;
    margin-bottom: 12px;
}}

[data-testid="stAudio"] audio {{
    width: 100%;
    max-width: 100%;
    min-height: 44px;
    color-scheme: dark;
}}

/* Subband summary strip */
.sp-subband-strip {{
    background-color: var(--sp-surface);
    border: 1px solid var(--sp-surface-alt);
    border-radius: 8px;
    padding: 14px 16px;
    margin: 12px 0 18px 0;
}}

.sp-subband-grid {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
}}

.sp-subband-item {{
    background-color: var(--sp-control);
    border-radius: 6px;
    padding: 10px 12px;
    min-width: 0;
}}

.sp-subband-label {{
    display: block;
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--sp-text-muted);
    margin-bottom: 4px;
}}

.sp-subband-value {{
    display: block;
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--sp-text-bright);
    font-variant-numeric: tabular-nums;
}}

.sp-subband-value--missing {{
    font-size: 0.85rem;
    font-weight: 400;
    color: var(--sp-text-muted);
}}

/* Empty state card */
.sp-empty-state {{
    display: flex;
    align-items: flex-start;
    gap: 16px;
    background-color: var(--sp-surface);
    border: 1px dashed var(--sp-border-light);
    border-radius: 8px;
    padding: 20px 22px;
    margin: 14px 0 18px 0;
}}

.sp-empty-icon {{
    width: 44px;
    height: 44px;
    border-radius: 50%;
    background-color: var(--sp-surface-hover);
    color: var(--sp-text-soft);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}

[data-testid="stMarkdownContainer"] h3.sp-empty-title,
.sp-empty-title {{
    margin: 0 !important;
    padding: 0 !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    color: var(--sp-text) !important;
    line-height: 1.35 !important;
}}

.sp-empty-hint {{
    margin: 4px 0 0 0;
    font-size: 0.875rem;
    color: var(--sp-text-muted);
    line-height: 1.45;
}}

/* Plotly chart container */
[data-testid="stPlotlyChart"] {{
    background-color: var(--sp-surface);
    border: 1px solid var(--sp-surface-alt);
    border-radius: 8px;
    padding: 8px;
    max-width: 100%;
    overflow-x: auto;
}}

/* Caption readability */
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {{
    color: var(--sp-text-muted);
    font-size: 0.8125rem;
    line-height: 1.45;
}}

/* Keyboard accessibility: visible high-contrast focus ring (R-32) */
button:focus-visible,
a:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
summary:focus-visible,
[role="tab"]:focus-visible,
[role="slider"]:focus-visible,
[role="combobox"]:focus-visible,
[role="listbox"]:focus-visible,
[role="option"]:focus-visible,
[tabindex]:focus-visible,
audio:focus-visible {{
    outline: 2px solid var(--sp-accent) !important;
    outline-offset: 2px !important;
}}

[data-testid="stButton"] button[kind="primary"]:focus-visible,
[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:focus-visible {{
    outline: 2px solid var(--sp-accent) !important;
    outline-offset: 3px !important;
    box-shadow: 0 0 0 2px var(--sp-bg);
}}

@media (prefers-reduced-motion: reduce) {{
    *,
    *::before,
    *::after {{
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }}
}}

/* Responsive breakpoints: tablet large / small desktop (<=1024px) */
@media (max-width: 1024px) {{
    [data-testid="stMainBlockContainer"],
    .block-container {{
        padding-top: 4rem !important;
        padding-right: 1.25rem;
        padding-bottom: 2.5rem;
        padding-left: 1.25rem;
    }}

    .sp-subband-grid {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
}}

/* Responsive breakpoints: tablet (<=768px) */
@media (max-width: 768px) {{
    [data-testid="stMainBlockContainer"],
    .block-container {{
        padding-top: 3.75rem !important;
        padding-right: 0.9rem;
        padding-bottom: 2.25rem;
        padding-left: 0.9rem;
    }}

    [data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap !important;
        gap: 0.75rem !important;
    }}

    [data-testid="stColumn"] {{
        flex: 1 1 100% !important;
        width: 100% !important;
        min-width: 100% !important;
    }}

    .sp-header {{
        padding: 16px 18px;
    }}

    [data-testid="stTabs"] [role="tab"] {{
        padding: 10px 14px !important;
        font-size: 0.8125rem !important;
    }}

    .sp-subband-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}

    .sp-empty-state {{
        flex-direction: column;
        gap: 12px;
        padding: 16px 18px;
    }}
}}

/* Responsive breakpoints: mobile (<=576px) */
@media (max-width: 576px) {{
    [data-testid="stMainBlockContainer"],
    .block-container {{
        padding-top: 3.75rem !important;
        padding-right: 0.65rem;
        padding-bottom: 2rem;
        padding-left: 0.65rem;
    }}

    .sp-header {{
        padding: 14px 16px;
    }}

    .sp-header-meta {{
        width: 100%;
    }}

    .sp-meta-chip {{
        font-size: 0.75rem;
    }}

    [data-testid="stMetric"] {{
        padding: 12px 14px;
    }}

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button,
    [data-testid="stFormSubmitButton"] button {{
        width: 100%;
        min-height: 44px;
        padding: 10px 16px !important;
        white-space: normal;
        text-align: center;
    }}

    .sp-subband-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
    }}

    .sp-audio-deck-header {{
        padding: 10px 12px 8px;
    }}
}}
</style>
"""


def inject_spotify_theme() -> None:
    """Inject Google Fonts and the complete Spotify dark stylesheet via st.html."""
    st.html(_build_spotify_css())


def render_app_header(
    title: str,
    subtitle: str,
    fs: int,
    duration: float,
    notice: str = "",
) -> None:
    """Render compact, authoritative Spotify-styled dark application header."""
    fs_khz = fs / 1000.0
    fs_label = f"{fs_khz:g} kHz" if fs >= 1000 else f"{fs} Hz"
    dur_label = f"{duration:g} dtk"
    wave_icon = get_svg_icon("waveform", size=14, color=SPOTIFY_TOKENS["accent"])
    clock_icon = get_svg_icon("activity", size=14, color=SPOTIFY_TOKENS["text_soft"])

    notice_html = ""
    if notice.strip():
        info_icon = get_svg_icon("info", size=15, color=SPOTIFY_TOKENS["info"])
        notice_html = (
            '<div class="sp-header-notice">'
            f"{info_icon}"
            f"<span>{_esc(notice.strip())}</span>"
            "</div>"
        )

    header_html = (
        '<header class="sp-header">'
        '<div class="sp-header-top">'
        '<div class="sp-header-copy">'
        f'<h1 class="sp-header-title">{_esc(title)}</h1>'
        f'<p class="sp-header-subtitle">{_esc(subtitle)}</p>'
        "</div>"
        '<div class="sp-header-meta">'
        f'<span class="sp-meta-chip">{wave_icon}<span>{_esc(fs_label)}</span></span>'
        f'<span class="sp-meta-chip">{clock_icon}<span>{_esc(dur_label)}</span></span>'
        "</div>"
        "</div>"
        f"{notice_html}"
        "</header>"
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_sidebar_shell(
    scenario_count: int,
    fs: int,
    duration: float,
    active_scenario: str | None = None,
    active_method: str | None = None,
    last_nr_db: float | None = None,
    diverged: bool = False,
) -> None:
    """Render Spotify left sidebar with brand mark, live session telemetry, and DSP specs."""
    brand_icon = get_svg_icon("brand", size=30, color=SPOTIFY_TOKENS["accent"])

    scen_text = _esc(active_scenario) if active_scenario else "Belum dijalankan"
    scen_cls = "sp-telemetry-value" if active_scenario else "sp-telemetry-value sp-telemetry-value--muted"

    meth_text = _esc(active_method) if active_method else "Belum dijalankan"
    meth_cls = "sp-telemetry-value" if active_method else "sp-telemetry-value sp-telemetry-value--muted"

    if diverged:
        nr_text = "Divergen (Guard aktif)"
        nr_cls = "sp-telemetry-value sp-telemetry-value--error"
    else:
        formatted_nr, ok = _format_finite(last_nr_db, "+.2f", " dB")
        if ok:
            nr_text = _esc(formatted_nr)
            is_positive = float(last_nr_db) > 0.0  # type: ignore[arg-type]
            nr_cls = (
                "sp-telemetry-value sp-telemetry-value--positive"
                if is_positive
                else "sp-telemetry-value sp-telemetry-value--warning"
            )
        else:
            nr_text = "Belum dijalankan"
            nr_cls = "sp-telemetry-value sp-telemetry-value--muted"

    fs_khz = fs / 1000.0
    fs_text = f"{fs_khz:g} kHz" if fs >= 1000 else f"{fs} Hz"
    dur_text = f"{duration:g} dtk"
    scen_count_text = f"{int(scenario_count)} paket"

    sidebar_html = (
        '<div class="sp-sidebar-brand">'
        f"{brand_icon}"
        "<div>"
        '<div class="sp-sidebar-brand-title">ANC Sandbox</div>'
        '<div class="sp-sidebar-brand-sub">Kelompok 10, PSD UNESA</div>'
        "</div>"
        "</div>"
        '<section class="sp-sidebar-card" aria-label="Telemetri Sesi">'
        '<h2 class="sp-sidebar-heading">Telemetri Sesi</h2>'
        '<div class="sp-telemetry-list">'
        '<div class="sp-telemetry-row">'
        '<span class="sp-telemetry-label">Skenario aktif</span>'
        f'<span class="{scen_cls}">{scen_text}</span>'
        "</div>"
        '<div class="sp-telemetry-row">'
        '<span class="sp-telemetry-label">Algoritma terakhir</span>'
        f'<span class="{meth_cls}">{meth_text}</span>'
        "</div>"
        '<div class="sp-telemetry-row">'
        '<span class="sp-telemetry-label">Redaman bising terakhir</span>'
        f'<span class="{nr_cls}">{nr_text}</span>'
        "</div>"
        "</div>"
        "</section>"
        '<section class="sp-sidebar-card" aria-label="Referensi Lintasan Akustik">'
        '<h2 class="sp-sidebar-heading">Referensi DSP</h2>'
        '<div class="sp-spec-grid">'
        '<div class="sp-spec-cell">'
        '<span class="sp-spec-label">Laju sampel</span>'
        f'<span class="sp-spec-val">{_esc(fs_text)}</span>'
        "</div>"
        '<div class="sp-spec-cell">'
        '<span class="sp-spec-label">Durasi klip</span>'
        f'<span class="sp-spec-val">{_esc(dur_text)}</span>'
        "</div>"
        '<div class="sp-spec-cell">'
        '<span class="sp-spec-label">Skenario lokal</span>'
        f'<span class="sp-spec-val">{_esc(scen_count_text)}</span>'
        "</div>"
        '<div class="sp-spec-cell">'
        '<span class="sp-spec-label">Skema data</span>'
        '<span class="sp-spec-val">Kontrak 2 &amp; 3</span>'
        "</div>"
        "</div>"
        "</section>"
    )
    with st.sidebar:
        st.markdown(sidebar_html, unsafe_allow_html=True)


def render_section_header(
    title: str,
    description: str = "",
    status_label: str | None = None,
    status_kind: str = "neutral",
) -> None:
    """Render a section heading with optional description and functional status badge."""
    allowed_kinds = {"active", "warning", "error", "info", "neutral"}
    kind = status_kind if status_kind in allowed_kinds else "neutral"

    desc_html = f'<p class="sp-section-desc">{_esc(description)}</p>' if description.strip() else ""
    badge_html = (
        f'<span class="sp-status-badge sp-status-badge--{kind}">{_esc(status_label)}</span>'
        if status_label and status_label.strip()
        else ""
    )

    section_html = (
        '<div class="sp-section-header">'
        "<div>"
        f'<h2 class="sp-section-title">{_esc(title)}</h2>'
        f"{desc_html}"
        "</div>"
        f"{badge_html}"
        "</div>"
    )
    st.markdown(section_html, unsafe_allow_html=True)


def render_audio_deck_header(
    title: str,
    signal_tag: str,
    accent: bool = False,
) -> None:
    """Render a dark Spotify audio deck header with a clearly non-interactive label icon."""
    icon_name = "waveform" if accent else "audio"
    icon_color = SPOTIFY_TOKENS["accent"] if accent else SPOTIFY_TOKENS["text_soft"]
    icon_svg = get_svg_icon(icon_name, size=15, color=icon_color)

    header_cls = "sp-audio-deck-header sp-audio-deck-header--accent" if accent else "sp-audio-deck-header"
    chip_cls = "sp-audio-icon-chip sp-audio-icon-chip--accent" if accent else "sp-audio-icon-chip"
    tag_cls = "sp-audio-tag sp-audio-tag--accent" if accent else "sp-audio-tag"

    deck_html = (
        f'<div class="{header_cls}">'
        '<div class="sp-audio-deck-left">'
        f'<span class="{chip_cls}" aria-hidden="true">{icon_svg}</span>'
        f'<span class="sp-audio-title">{_esc(title)}</span>'
        "</div>"
        f'<span class="{tag_cls}">{_esc(signal_tag)}</span>'
        "</div>"
    )
    st.markdown(deck_html, unsafe_allow_html=True)


def render_subband_summary(baris: dict[str, Any]) -> None:
    """Render compact dark strip of bandwise PSD attenuation, STOI, and LSD."""
    items = [
        ("Pita Low (20-500 Hz)", baris.get("atten_low_db"), ".2f", " dB"),
        ("Pita Mid (0.5-2 kHz)", baris.get("atten_mid_db"), ".2f", " dB"),
        ("Pita High (2-8 kHz)", baris.get("atten_high_db"), ".2f", " dB"),
        ("STOI", baris.get("stoi"), ".3f", ""),
        ("LSD", baris.get("lsd_db"), ".2f", " dB"),
    ]

    cells: list[str] = []
    for label, raw_val, fmt, suffix in items:
        text_val, valid = _format_finite(raw_val, fmt, suffix)
        val_cls = "sp-subband-value" if valid else "sp-subband-value sp-subband-value--missing"
        cells.append(
            '<div class="sp-subband-item">'
            f'<span class="sp-subband-label">{_esc(label)}</span>'
            f'<span class="{val_cls}">{_esc(text_val)}</span>'
            "</div>"
        )

    strip_html = (
        '<div class="sp-subband-strip" aria-label="Ringkasan Subband dan Kualitas Suara">'
        f'<div class="sp-subband-grid">{"".join(cells)}</div>'
        "</div>"
    )
    st.markdown(strip_html, unsafe_allow_html=True)


def render_empty_state(
    title: str,
    action_hint: str,
    icon: str = "waveform",
) -> None:
    """Render a structured dark empty-state card naming cause and next action."""
    icon_svg = get_svg_icon(icon, size=22, color=SPOTIFY_TOKENS["text_soft"])
    empty_html = (
        '<div class="sp-empty-state" role="status">'
        f'<div class="sp-empty-icon">{icon_svg}</div>'
        "<div>"
        f'<h3 class="sp-empty-title">{_esc(title)}</h3>'
        f'<p class="sp-empty-hint">{_esc(action_hint)}</p>'
        "</div>"
        "</div>"
    )
    st.markdown(empty_html, unsafe_allow_html=True)
