"""
app.py — Interactive Python-Based Analysis and Optimization of Electric Vehicle
Energy Consumption for Motorway Driving (EV Motorway Energy Analyzer)

Developers:
- Muhammad Tayyab (2025-AU-20)
- Muhammad Usman Javid (2025-AU-22)

Supervisor: Prof. Usman Sheikh
Course: ICP for Data Science (3rd Semester)
Institution: Automotive Engineering Centre, UET Lahore
"""

from __future__ import annotations

import base64
import html
import io
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from PIL import Image
except ImportError:
    Image = None

from physics import (
    TripConfig,
    build_scenarios,
    compute_trip,
    find_optimal_speed,
    load_vehicles,
    speed_sweep,
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
UET_LOGO_NAME = "University of Engineering And Technology, Lahore.png"
AEC_LOGO_NAME = "Automotive Engineering Center.png"

IMAGE_EXTENSIONS = (".png", ".webp", ".jpg", ".jpeg", ".bmp", ".gif")

st.set_page_config(
    page_title="EV Motorway Energy Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
DEFAULTS = {
    "page": "Cover",
    "dark_mode": False,
    "vehicle_name": "BYD Seal Dynamic",
    "distance_km": 250.0,
    "speed_kmh": 100.0,
    "initial_soc_pct": 80.0,
    "min_soc_pct": 10.0,
    "max_time_h": 4.0,
    "speed_limit_kmh": 120.0,
    "driver_mass_kg": 75.0,
    "passenger_mass_kg": 0.0,
    "cargo_mass_kg": 0.0,
    "headwind_kmh": 0.0,
    "slope_deg": 0.0,
    "cabin_heating": False,
    "inputs_ver": 0,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


@st.cache_data(show_spinner=False)
def get_vehicles(csv_path_str: str, mtime_ns: int) -> pd.DataFrame:
    return load_vehicles(csv_path_str)


VEHICLES_CSV = BASE_DIR / "vehicles.csv"
_csv_mtime = VEHICLES_CSV.stat().st_mtime_ns if VEHICLES_CSV.is_file() else 0
vehicles_df = get_vehicles(str(VEHICLES_CSV), _csv_mtime)
vehicle_names = vehicles_df["name"].astype(str).tolist()
if st.session_state["vehicle_name"] not in vehicle_names and vehicle_names:
    st.session_state["vehicle_name"] = vehicle_names[0]


# ---------------------------------------------------------------------------
# Robust dynamic asset resolution & studio-matched base64 rendering
# ---------------------------------------------------------------------------
def _normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _sniff_mime(raw: bytes) -> str | None:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw.startswith(b"BM"):
        return "image/bmp"
    return None


def _detect_backdrop(raw: bytes, hint_text: str) -> str | None:
    if Image is not None:
        try:
            with Image.open(io.BytesIO(raw)) as im:
                rgba = im.convert("RGBA")
                w, h = rgba.size
                if w >= 2 and h >= 2:
                    corners = [
                        rgba.getpixel((0, 0)),
                        rgba.getpixel((w - 1, 0)),
                        rgba.getpixel((0, h - 1)),
                        rgba.getpixel((w - 1, h - 1)),
                    ]
                    if all(px[3] < 30 for px in corners):
                        return None
                    opaque = [px for px in corners if px[3] >= 200]
                    if opaque:
                        avg_r = sum(px[0] for px in opaque) / len(opaque)
                        avg_g = sum(px[1] for px in opaque) / len(opaque)
                        avg_b = sum(px[2] for px in opaque) / len(opaque)
                        luma = 0.299 * avg_r + 0.587 * avg_g + 0.114 * avg_b
                        if luma < 45:
                            return "#000000"
                        if luma > 215:
                            return "#FFFFFF"
                        return f"rgb({int(avg_r)}, {int(avg_g)}, {int(avg_b)})"
        except Exception:
            pass
    low = hint_text.lower()
    if "mg 4" in low or "mg4" in low:
        return "#000000"
    if "byd" in low or "seal" in low:
        return "#FFFFFF"
    return None


def resolve_asset_path(expected_name: str, keywords: tuple[str, ...] = ()) -> Path | None:
    expected_name = str(expected_name or "").strip()
    search_dirs = [d for d in (ASSETS_DIR, BASE_DIR) if d.is_dir()]
    if not search_dirs:
        return None

    if expected_name:
        for folder in search_dirs:
            direct = folder / expected_name
            if direct.is_file():
                return direct

    candidates: list[Path] = []
    for folder in search_dirs:
        try:
            for child in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
                if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS:
                    candidates.append(child)
        except OSError:
            continue

    if not candidates:
        return None

    if expected_name:
        exp_lower = expected_name.lower()
        exp_stem = Path(expected_name).stem.lower()
        exp_norm = _normalize_token(exp_stem)

        for child in candidates:
            if child.name.lower() == exp_lower:
                return child
        for child in candidates:
            if child.stem.lower() == exp_stem:
                return child
        if exp_norm:
            for child in candidates:
                child_norm = _normalize_token(child.stem)
                if child_norm == exp_norm or exp_norm in child_norm:
                    return child

    for kw in keywords:
        kw_norm = _normalize_token(kw)
        if not kw_norm:
            continue
        for child in candidates:
            if kw_norm in _normalize_token(child.stem):
                return child

    return None


@st.cache_data(show_spinner=False)
def _read_asset_payload(path_str: str, mtime_ns: int, hint_text: str) -> tuple[str | None, str | None]:
    try:
        raw = Path(path_str).read_bytes()
        if not raw:
            return None, None
        mime = _sniff_mime(raw)
        if mime is None:
            return None, None
        if Image is not None:
            with Image.open(io.BytesIO(raw)) as test_im:
                test_im.verify()
        encoded = base64.b64encode(raw).decode("ascii")
        uri = f"data:{mime};base64,{encoded}"
        backdrop = _detect_backdrop(raw, hint_text)
        return uri, backdrop
    except Exception:
        return None, None


def get_asset_info(expected_name: str, keywords: tuple[str, ...] = ()) -> tuple[str | None, str | None]:
    path = resolve_asset_path(expected_name, keywords=keywords)
    if path is None:
        return None, None
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return None, None
    return _read_asset_payload(str(path), mtime_ns, f"{expected_name} {path.name}")


def vehicle_keywords(vehicle_row: pd.Series) -> tuple[str, ...]:
    name = str(vehicle_row.get("name", ""))
    vid = str(vehicle_row.get("vehicle_id", ""))
    img_stem = Path(str(vehicle_row.get("image_file", ""))).stem
    kws = [img_stem, name, vid]
    low = name.lower()
    if "mg" in low and "4" in low:
        kws.extend(["mg4", "mg 4", "mg"])
    if "byd" in low or "seal" in low:
        kws.extend(["byd seal", "byd", "seal"])
    return tuple(k for k in kws if k)


def logo_html(filename: str, alt: str, keywords: tuple[str, ...], height_css: str) -> str:
    uri, _ = get_asset_info(filename, keywords=keywords)
    safe_alt = html.escape(alt, quote=True)
    if uri:
        return (
            f'<img src="{uri}" alt="{safe_alt}" '
            f'style="height:{height_css};width:auto;max-width:140px;'
            f'object-fit:contain;display:block;" />'
        )
    return f'<div class="ev-logo-fallback" style="height:{height_css};">{safe_alt}</div>'


def car_frame_html(vehicle_row: pd.Series, height_px: int, compact: bool = False) -> str:
    name = str(vehicle_row["name"])
    img_file = str(vehicle_row["image_file"])
    safe_name = html.escape(name, quote=True)
    safe_file = html.escape(img_file, quote=True)
    uri, detected_bg = get_asset_info(img_file, keywords=vehicle_keywords(vehicle_row))

    if detected_bg is not None:
        bg_css = detected_bg
        border_css = "#334155" if detected_bg == "#000000" else "#CBD5E1"
    else:
        bg_css = "#111C2E" if st.session_state["dark_mode"] else "#F1F5F9"
        border_css = "#334155" if st.session_state["dark_mode"] else "#CBD5E1"

    pad = "4px 6px" if compact else "10px 12px"
    radius = "8px" if compact else "10px"
    frame_h = height_px + (8 if compact else 20)

    if uri:
        return (
            f'<div style="background:{bg_css};border:1px solid {border_css};'
            f'border-radius:{radius};padding:{pad};height:{frame_h}px;'
            f'display:flex;align-items:center;justify-content:center;overflow:hidden;">'
            f'<img src="{uri}" alt="{safe_name}" '
            f'style="max-height:{height_px}px;max-width:100%;width:auto;height:auto;'
            f'object-fit:contain;display:block;" />'
            f"</div>"
        )
    return (
        f'<div class="ev-img-missing" style="height:{frame_h}px;border-radius:{radius};">'
        f"Image missing for <b>{safe_name}</b><br>"
        f"Place <code>{safe_file}</code> (or .png/.jpg/.webp) inside <code>assets/</code>"
        f"</div>"
    )


def render_page_header_with_car(title: str, vehicle_row: pd.Series, subtitle: str = "") -> None:
    safe_title = html.escape(title)
    sub_html = f'<div class="ev-muted" style="margin-top:2px;">{html.escape(subtitle)}</div>' if subtitle else ""
    thumb_html = car_frame_html(vehicle_row, height_px=42, compact=True)
    name = html.escape(str(vehicle_row["name"]))
    meta = (
        f"{float(vehicle_row['battery_kwh']):.0f} kWh &middot; "
        f"Cd {float(vehicle_row['cd']):.3f} &middot; "
        f"{float(vehicle_row['claimed_range_km']):.0f} km"
    )
    st.markdown(
        f'<div class="ev-page-hdr">'
        f'<div style="flex:1;min-width:220px;"><div class="ev-page-title">{safe_title}</div>{sub_html}</div>'
        f'<div class="ev-car-pill">'
        f'<div style="width:94px;flex-shrink:0;">{thumb_html}</div>'
        f'<div style="line-height:1.25;">'
        f'<div style="font-weight:700;font-size:0.86rem;">{name}</div>'
        f'<div class="ev-muted" style="font-size:0.73rem;">{meta}</div>'
        f"</div></div></div>",
        unsafe_allow_html=True,
    )


def render_selected_car_panel(vehicle_row: pd.Series, photo_height: int = 175, show_specs: bool = True) -> None:
    name = html.escape(str(vehicle_row["name"]))
    img_html = car_frame_html(vehicle_row, height_px=photo_height, compact=False)
    specs_html = ""
    if show_specs:
        specs_html = (
            f'<div class="ev-spec-grid">'
            f'<div class="ev-spec-cell"><span>Battery</span><b>{float(vehicle_row["battery_kwh"]):.0f} kWh</b></div>'
            f'<div class="ev-spec-cell"><span>Curb Mass</span><b>{float(vehicle_row["curb_mass_kg"]):.0f} kg</b></div>'
            f'<div class="ev-spec-cell"><span>Drag Coeff (Cd)</span><b>{float(vehicle_row["cd"]):.3f}</b></div>'
            f'<div class="ev-spec-cell"><span>Frontal Area</span><b>{float(vehicle_row["frontal_area_m2"]):.2f} m&sup2;</b></div>'
            f'<div class="ev-spec-cell"><span>Rolling (Crr)</span><b>{float(vehicle_row["crr"]):.4f}</b></div>'
            f'<div class="ev-spec-cell"><span>Drivetrain &eta;</span><b>{float(vehicle_row["drivetrain_eff"]) * 100:.0f}%</b></div>'
            f'<div class="ev-spec-cell"><span>Base Aux</span><b>{float(vehicle_row["aux_base_w"]):.0f} W</b></div>'
            f'<div class="ev-spec-cell"><span>Claimed Range</span><b>{float(vehicle_row["claimed_range_km"]):.0f} km</b></div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="ev-card ev-car-panel">'
        f'<div class="ev-car-panel-hdr">'
        f'<span class="ev-car-panel-title">{name}</span>'
        f'<span class="ev-car-panel-badge">Selected EV</span>'
        f"</div>{img_html}{specs_html}</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Theme & full-screen responsive CSS
# ---------------------------------------------------------------------------
def inject_styles(dark: bool, is_cover: bool = False) -> None:
    if dark:
        bg, card_bg = "#0B1220", "#111C2E"
        hero_bg = "linear-gradient(145deg, #0F1A2C 0%, #112536 55%, #0D292A 100%)"
        text, muted, border, accent = "#F1F5F9", "#94A3B8", "#24344D", "#14B8A6"
        cell_bg, badge_bg = "#0F172A", "rgba(20, 184, 166, 0.16)"
        btn_sec_bg, btn_sec_hover, input_bg = "#17253B", "#1E304C", "#0F172A"
    else:
        bg, card_bg = "#F1F5F9", "#FFFFFF"
        hero_bg = "linear-gradient(145deg, #FFFFFF 0%, #F0FDFA 58%, #EFF6FF 100%)"
        text, muted, border, accent = "#0F172A", "#475569", "#CBD5E1", "#0F766E"
        cell_bg, badge_bg = "#F8FAFC", "rgba(15, 118, 110, 0.10)"
        btn_sec_bg, btn_sec_hover, input_bg = "#FFFFFF", "#F8FAFC", "#FFFFFF"

    cover_css = (
        """
section[data-testid="stSidebar"],
div[data-testid="stSidebarCollapsedControl"],
div[data-testid="collapsedControl"] { display: none !important; }
.block-container {
    padding-top: 2.35rem !important;
    padding-bottom: 0.7rem !important;
    padding-left: clamp(1.0rem, 2.6vw, 2.5rem) !important;
    padding-right: clamp(1.0rem, 2.6vw, 2.5rem) !important;
    max-width: 100% !important;
}
.stApp button[kind="primary"],
.stApp button[kind="secondary"],
.stApp button[data-testid="stBaseButton-primary"],
.stApp button[data-testid="stBaseButton-secondary"] {
    min-height: 2.75rem !important;
    font-size: 0.96rem !important;
    border-radius: 10px !important;
}
"""
        if is_cover
        else """
.block-container {
    padding-top: 2.2rem !important;
    padding-bottom: 0.65rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    max-width: 100% !important;
}
"""
    )

    css = f"""
<style>
{cover_css}
.stApp {{ background-color: {bg} !important; color: {text} !important; }}
header[data-testid="stHeader"] {{ height: 2.15rem !important; background: transparent !important; }}
div[data-testid="stVerticalBlock"] {{ gap: 0.48rem !important; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] strong,
.stApp [data-testid="stMarkdownContainer"] b,
.stApp label {{ color: {text}; }}
.stApp [data-testid="stCaptionContainer"] p {{ color: {muted} !important; }}
.stApp button[kind="secondary"],
.stApp button[data-testid="stBaseButton-secondary"],
.stApp [data-testid="stDownloadButton"] button {{
    background-color: {btn_sec_bg} !important;
    color: {text} !important;
    border: 1px solid {border} !important;
    font-weight: 600 !important;
}}
.stApp button[kind="secondary"]:hover,
.stApp button[data-testid="stBaseButton-secondary"]:hover,
.stApp [data-testid="stDownloadButton"] button:hover {{
    background-color: {btn_sec_hover} !important;
    border-color: {accent} !important;
}}
.stApp button[kind="primary"],
.stApp button[data-testid="stBaseButton-primary"] {{
    background-color: {accent} !important;
    color: #FFFFFF !important;
    border: 1px solid {accent} !important;
    font-weight: 700 !important;
}}
.stApp input, .stApp [data-baseweb="select"] > div {{
    background-color: {input_bg} !important;
    color: {text} !important;
    border-color: {border} !important;
}}
.stApp [data-baseweb="select"] span, .stApp [data-baseweb="select"] svg {{
    color: {text} !important;
    fill: {text} !important;
}}
div[data-baseweb="popover"], ul[role="listbox"], li[role="option"] {{
    background-color: {card_bg} !important;
    color: {text} !important;
}}
li[role="option"]:hover, li[role="option"][aria-selected="true"] {{
    background-color: {btn_sec_hover} !important;
    color: {text} !important;
}}
.stApp [data-testid="stExpander"] details {{
    background-color: {card_bg} !important;
    border: 1px solid {border} !important;
    border-radius: 10px !important;
}}
.stApp [data-testid="stExpander"] summary {{ color: {text} !important; font-weight: 600 !important; }}
.ev-cover-hero {{
    width: 100%;
    min-height: clamp(390px, 72vh, 590px);
    background: {hero_bg};
    border: 1px solid {border};
    border-top: 5px solid {accent};
    border-radius: 18px;
    padding: clamp(1.1rem, 2.8vh, 2.1rem) clamp(1.4rem, 3.8vw, 3.4rem);
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.08);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    align-items: center;
    text-align: center;
    box-sizing: border-box;
}}
.ev-cover-top {{ width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 1.2rem; }}
.ev-cover-uni {{ flex: 1; text-align: center; }}
.ev-cover-uni-main {{
    font-size: clamp(0.76rem, 1.05vw, 0.92rem); font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.08em; color: {accent};
}}
.ev-cover-uni-sub {{
    font-size: clamp(0.86rem, 1.25vw, 1.12rem); font-weight: 700; color: {text}; margin-top: 3px;
}}
.ev-cover-center {{ max-width: 1040px; margin: clamp(0.65rem, 2.0vh, 1.5rem) auto; }}
.ev-cover-pill {{
    display: inline-block; background: {badge_bg}; color: {accent};
    border: 1px solid {accent}; border-radius: 999px;
    padding: 0.24rem 0.95rem; font-size: clamp(0.70rem, 0.9vw, 0.82rem);
    font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase;
    margin-bottom: clamp(0.6rem, 1.6vh, 1.1rem);
}}
.ev-cover-title {{
    font-size: clamp(1.65rem, 3.05vw, 2.75rem); font-weight: 800;
    line-height: 1.16; color: {text}; margin: 0 auto clamp(0.55rem, 1.5vh, 1.0rem) auto;
}}
.ev-cover-subtitle {{
    font-size: clamp(0.88rem, 1.2vw, 1.08rem); color: {muted};
    line-height: 1.48; max-width: 820px; margin: 0 auto;
}}
.ev-cover-meta {{
    width: 100%; max-width: 860px; border-top: 1px solid {border};
    padding-top: clamp(0.75rem, 1.8vh, 1.2rem);
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem;
}}
.ev-meta-name {{ font-size: clamp(0.95rem, 1.2vw, 1.12rem); font-weight: 700; color: {text}; }}
.ev-meta-sub {{ font-size: clamp(0.78rem, 0.95vw, 0.88rem); font-weight: 600; color: {accent}; margin-top: 2px; }}
.ev-cover-btn-gap {{ height: clamp(14px, 3.2vh, 30px); }}
.ev-logo-fallback {{
    border: 1px dashed {border}; border-radius: 10px; padding: 0 12px;
    display: flex; align-items: center; justify-content: center;
    color: {muted}; font-size: 0.78rem; font-weight: 600;
}}
.ev-card {{
    background: {card_bg}; border: 1px solid {border}; border-radius: 12px;
    padding: 0.82rem 0.98rem; margin-bottom: 0.42rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}}
.ev-page-hdr {{
    display: flex; align-items: center; justify-content: space-between;
    gap: 1rem; flex-wrap: wrap; margin-bottom: 0.35rem;
}}
.ev-page-title {{ font-size: 1.40rem; font-weight: 800; color: {text}; line-height: 1.18; }}
.ev-car-pill {{
    display: flex; align-items: center; gap: 0.75rem;
    background: {card_bg}; border: 1px solid {border}; border-radius: 10px;
    padding: 5px 11px 5px 6px;
}}
.ev-car-panel {{ padding: 0.78rem 0.9rem; }}
.ev-car-panel-hdr {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.45rem; }}
.ev-car-panel-title {{ font-size: 1.02rem; font-weight: 800; color: {text}; }}
.ev-car-panel-badge {{
    font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;
    background: {badge_bg}; color: {accent}; border: 1px solid {accent};
    border-radius: 999px; padding: 0.12rem 0.55rem;
}}
.ev-spec-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.35rem; margin-top: 0.55rem; }}
.ev-spec-cell {{
    background: {cell_bg}; border: 1px solid {border}; border-radius: 7px;
    padding: 0.32rem 0.52rem; display: flex; justify-content: space-between;
    align-items: center; gap: 0.35rem; font-size: 0.76rem;
}}
.ev-spec-cell span {{ color: {muted}; }}
.ev-spec-cell b {{ color: {text}; white-space: nowrap; }}
.ev-img-missing {{
    background: {cell_bg}; border: 1px dashed {border};
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    text-align: center; padding: 0.6rem; font-size: 0.76rem; color: {muted};
}}
.ev-kpi-label {{
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em;
    color: {muted}; margin-bottom: 0.14rem; font-weight: 600;
}}
.ev-kpi-val {{ font-size: 1.40rem; font-weight: 800; color: {text}; line-height: 1.16; }}
.ev-kpi-sub {{ font-size: 0.75rem; color: {muted}; margin-top: 0.16rem; }}
.ev-badge-pass {{
    display: inline-block; padding: 0.16rem 0.62rem; border-radius: 999px;
    font-weight: 700; font-size: 0.75rem; background: #DCFCE7; color: #166534; border: 1px solid #86EFAC;
}}
.ev-badge-fail {{
    display: inline-block; padding: 0.16rem 0.62rem; border-radius: 999px;
    font-weight: 700; font-size: 0.75rem; background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5;
}}
.ev-accent {{ color: {accent}; }}
.ev-muted {{ color: {muted}; font-size: 0.86rem; }}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_selected_vehicle_row() -> pd.Series:
    sel = st.session_state["vehicle_name"]
    matches = vehicles_df.loc[vehicles_df["name"] == sel]
    return matches.iloc[0] if not matches.empty else vehicles_df.iloc[0]


def get_trip_config() -> TripConfig:
    return TripConfig(
        distance_km=float(st.session_state["distance_km"]),
        speed_kmh=float(st.session_state["speed_kmh"]),
        initial_soc_pct=float(st.session_state["initial_soc_pct"]),
        min_soc_pct=float(st.session_state["min_soc_pct"]),
        max_time_h=float(st.session_state["max_time_h"]),
        speed_limit_kmh=float(st.session_state["speed_limit_kmh"]),
        driver_mass_kg=float(st.session_state["driver_mass_kg"]),
        passenger_mass_kg=float(st.session_state["passenger_mass_kg"]),
        cargo_mass_kg=float(st.session_state["cargo_mass_kg"]),
        headwind_kmh=float(st.session_state["headwind_kmh"]),
        slope_deg=float(st.session_state["slope_deg"]),
        hvac_power_w=1000.0 if st.session_state["cabin_heating"] else 0.0,
    )


def nav_bar() -> None:
    pages = ["Cover", "Hub", "Inputs", "Results", "Visualizations", "Scenarios"]
    cols = st.columns([0.95, 0.85, 0.95, 0.95, 1.25, 1.05, 1.05])
    for col, p in zip(cols[:6], pages):
        btn_type = "primary" if st.session_state["page"] == p else "secondary"
        if col.button(p, key=f"nav_{p}", type=btn_type, width="stretch"):
            st.session_state["page"] = p
            st.rerun()
    label = "Light" if st.session_state["dark_mode"] else "Dark"
    if cols[6].button(f"Theme: {label}", key="toggle_theme", width="stretch"):
        st.session_state["dark_mode"] = not st.session_state["dark_mode"]
        st.rerun()


def kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="ev-card">'
        f'<div class="ev-kpi-label">{html.escape(label)}</div>'
        f'<div class="ev-kpi-val">{html.escape(value)}</div>'
        f'<div class="ev-kpi-sub">{html.escape(sub)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def plotly_layout(fig: go.Figure, title: str, height: int = 300) -> go.Figure:
    is_dark = bool(st.session_state["dark_mode"])
    tpl = "plotly_dark" if is_dark else "plotly_white"
    font_color = "#F1F5F9" if is_dark else "#0F172A"
    grid_color = "#1E293B" if is_dark else "#E2E8F0"
    fig.update_layout(
        template=tpl,
        title=dict(text=title, font=dict(size=14, color=font_color)),
        height=height,
        margin=dict(l=46, r=18, t=42, b=38),
        font=dict(color=font_color),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor=grid_color),
        yaxis=dict(gridcolor=grid_color),
    )
    return fig


page = st.session_state["page"]
inject_styles(st.session_state["dark_mode"], is_cover=(page == "Cover"))

if page != "Cover":
    nav_bar()

cfg = get_trip_config()
vehicle_row = get_selected_vehicle_row()
res = compute_trip(vehicle_row, cfg)

# ---------------------------------------------------------------------------
# 1. COVER SCREEN (full laptop viewport, NO car images, lower buttons)
# ---------------------------------------------------------------------------
if page == "Cover":
    uet_logo = logo_html(
        UET_LOGO_NAME, "UET Lahore",
        keywords=("university of engineering", "uet"),
        height_css="clamp(60px, 9.5vh, 92px)",
    )
    aec_logo = logo_html(
        AEC_LOGO_NAME, "AEC UET",
        keywords=("automotive engineering", "aec"),
        height_css="clamp(60px, 9.5vh, 92px)",
    )

    hero_html = (
        '<div class="ev-cover-hero">'
        '<div class="ev-cover-top">'
        f"{uet_logo}"
        '<div class="ev-cover-uni">'
        '<div class="ev-cover-uni-main">University of Engineering and Technology, Lahore</div>'
        '<div class="ev-cover-uni-sub">Automotive Engineering Centre &middot; 3rd Semester &middot; ICP for Data Science</div>'
        f"</div>{aec_logo}</div>"
        '<div class="ev-cover-center">'
        '<div class="ev-cover-pill">Semester Project Dashboard</div>'
        '<div class="ev-cover-title">'
        'Interactive Python-Based Analysis &amp; Optimization of '
        '<span class="ev-accent">EV Energy Consumption</span> '
        'for Motorway Driving</div>'
        '<p class="ev-cover-subtitle">'
        "Physics-based longitudinal simulation for the <b>MG 4 Urban</b> and "
        "<b>BYD Seal Dynamic</b> along the Lahore&ndash;Islamabad M-2 Motorway "
        "corridor and custom highway segments, modeled on Wang et al. (2015, 2018)."
        "</p></div>"
        '<div class="ev-cover-meta">'
        '<div><div class="ev-meta-name">Muhammad Tayyab</div><div class="ev-meta-sub">2025-AU-20</div></div>'
        '<div><div class="ev-meta-name">Muhammad Usman Javid</div><div class="ev-meta-sub">2025-AU-22</div></div>'
        '<div><div class="ev-meta-name">Supervisor</div><div class="ev-meta-sub">Prof. Usman Sheikh</div></div>'
        "</div></div>"
    )
    st.markdown(hero_html, unsafe_allow_html=True)
    st.markdown('<div class="ev-cover-btn-gap"></div>', unsafe_allow_html=True)

    _, b1, b2, b3, _ = st.columns([0.14, 1.25, 1.15, 0.90, 0.14], gap="medium")
    if b1.button("Launch Dashboard Hub", type="primary", key="cover_hub", width="stretch"):
        st.session_state["page"] = "Hub"
        st.rerun()
    if b2.button("Go Straight to Inputs", key="cover_inputs", width="stretch"):
        st.session_state["page"] = "Inputs"
        st.rerun()
    t_lbl = "Light Mode" if st.session_state["dark_mode"] else "Dark Mode"
    if b3.button(t_lbl, key="cover_theme", width="stretch"):
        st.session_state["dark_mode"] = not st.session_state["dark_mode"]
        st.rerun()

# ---------------------------------------------------------------------------
# 2. HUB SCREEN
# ---------------------------------------------------------------------------
elif page == "Hub":
    status_badge = (
        '<span class="ev-badge-pass">FEASIBLE</span>'
        if res["feasible"]
        else '<span class="ev-badge-fail">INFEASIBLE</span>'
    )
    st.markdown('<div class="ev-page-title" style="margin-bottom:4px;">Navigation Hub</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="ev-muted" style="margin-bottom:0.65rem;">'
        f'Active configuration: <b>{html.escape(str(res["vehicle_name"]))}</b> &middot; '
        f'<b>{cfg.distance_km:.0f} km</b> &middot; <b>{cfg.speed_kmh:.0f} km/h</b> &middot; '
        f'Initial SoC <b>{cfg.initial_soc_pct:.0f}%</b> &nbsp;{status_badge}</div>',
        unsafe_allow_html=True,
    )

    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        st.markdown(
            '<div class="ev-card"><b>1. Inputs &amp; Route Setup</b><br>'
            '<span class="ev-muted">Select MG 4 Urban or BYD Seal Dynamic to preview its photo dynamically, and configure M-2 (375 km) or custom distance, speed, SoC, payload, wind, slope, and 1000 W heating.</span></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Inputs", key="hub_open_inputs", width="stretch", type="primary"):
            st.session_state["page"] = "Inputs"
            st.rerun()
    with r1c2:
        st.markdown(
            '<div class="ev-card"><b>2. Results &amp; Verification</b><br>'
            '<span class="ev-muted">Inspect KPIs, resistive force and power breakdown, feasibility constraints, and live step-by-step math verification.</span></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Results", key="hub_open_results", width="stretch"):
            st.session_state["page"] = "Results"
            st.rerun()

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        st.markdown(
            '<div class="ev-card"><b>3. Visualizations</b><br>'
            '<span class="ev-muted">Interactive Plotly charts: power breakdown, E₁₀₀ vs speed curve, usable range comparison, and arrival SoC vs speed.</span></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Visualizations", key="hub_open_viz", width="stretch"):
            st.session_state["page"] = "Visualizations"
            st.rerun()
    with r2c2:
        st.markdown(
            '<div class="ev-card"><b>4. Scenario Comparison</b><br>'
            '<span class="ev-muted">Compare MG 4 Urban vs BYD Seal Dynamic across 7 preset driving scenarios and export results to CSV.</span></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Scenarios", key="hub_open_scen", width="stretch"):
            st.session_state["page"] = "Scenarios"
            st.rerun()

    tbl_col, car_col = st.columns([1.85, 0.95], gap="medium")
    with tbl_col:
        st.markdown("#### Vehicle Fleet Specifications (`vehicles.csv`)")
        st.dataframe(
            vehicles_df[
                ["name", "battery_kwh", "curb_mass_kg", "cd", "frontal_area_m2", "crr", "drivetrain_eff", "aux_base_w", "claimed_range_km"]
            ].rename(columns={
                "name": "Vehicle",
                "battery_kwh": "Battery (kWh)",
                "curb_mass_kg": "Curb Mass (kg)",
                "cd": "Cd",
                "frontal_area_m2": "Frontal Area (m²)",
                "crr": "Crr",
                "drivetrain_eff": "Drivetrain η",
                "aux_base_w": "Base Aux (W)",
                "claimed_range_km": "Claimed Range (km)",
            }),
            hide_index=True,
            width="stretch",
        )
    with car_col:
        render_selected_car_panel(vehicle_row, photo_height=120, show_specs=False)

# ---------------------------------------------------------------------------
# 3. INPUTS SCREEN (dynamic selected-car photo updates immediately on change)
# ---------------------------------------------------------------------------
elif page == "Inputs":
    pver = st.session_state["inputs_ver"]
    st.markdown('<div class="ev-page-title" style="margin-bottom:2px;">Vehicle, Route &amp; Operating Inputs</div>', unsafe_allow_html=True)

    p1, p2, p3, p4, p5 = st.columns(5, gap="small")
    if p1.button("Benchmark 250 km", key="preset_250", width="stretch"):
        st.session_state["distance_km"] = 250.0
        st.session_state["inputs_ver"] += 1
        st.rerun()
    if p2.button("M-2 Lahore–Isb (375 km)", key="preset_375", width="stretch"):
        st.session_state["distance_km"] = 375.0
        st.session_state["inputs_ver"] += 1
        st.rerun()
    if p3.button("60 km/h", key="preset_60", width="stretch"):
        st.session_state["speed_kmh"] = 60.0
        st.session_state["inputs_ver"] += 1
        st.rerun()
    if p4.button("80 km/h", key="preset_80", width="stretch"):
        st.session_state["speed_kmh"] = 80.0
        st.session_state["inputs_ver"] += 1
        st.rerun()
    if p5.button("100 km/h", key="preset_100", width="stretch"):
        st.session_state["speed_kmh"] = 100.0
        st.session_state["inputs_ver"] += 1
        st.rerun()

    col_form, col_car = st.columns([2.15, 1.0], gap="medium")

    with col_form:
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.markdown("**Vehicle & Trip**")
            chosen_vehicle = st.selectbox(
                "Vehicle Model",
                options=vehicle_names,
                index=vehicle_names.index(st.session_state["vehicle_name"]),
                key=f"w_vehicle_name_{pver}",
            )
            st.session_state["vehicle_name"] = chosen_vehicle
            st.session_state["distance_km"] = st.number_input(
                "Trip Distance (km)", min_value=10.0, max_value=800.0,
                value=float(st.session_state["distance_km"]), step=5.0,
                key=f"w_distance_km_{pver}",
            )
            st.session_state["speed_kmh"] = st.slider(
                "Cruising Speed (km/h)", min_value=40.0, max_value=140.0,
                value=float(st.session_state["speed_kmh"]), step=2.0,
                key=f"w_speed_kmh_{pver}",
            )
            st.session_state["speed_limit_kmh"] = st.number_input(
                "Motorway Speed Limit (km/h)", min_value=60.0, max_value=140.0,
                value=float(st.session_state["speed_limit_kmh"]), step=5.0,
                key=f"w_speed_limit_{pver}",
            )

        with c2:
            st.markdown("**Battery & Constraints**")
            st.session_state["initial_soc_pct"] = st.slider(
                "Initial SoC (%)", min_value=20.0, max_value=100.0,
                value=float(st.session_state["initial_soc_pct"]), step=1.0,
                key=f"w_init_soc_{pver}",
            )
            st.session_state["min_soc_pct"] = st.slider(
                "Minimum Arrival SoC (%)", min_value=5.0, max_value=40.0,
                value=float(st.session_state["min_soc_pct"]), step=1.0,
                key=f"w_min_soc_{pver}",
            )
            st.session_state["max_time_h"] = st.number_input(
                "Max Journey Time (h)", min_value=1.0, max_value=10.0,
                value=float(st.session_state["max_time_h"]), step=0.25,
                key=f"w_max_time_{pver}",
            )
            st.session_state["cabin_heating"] = st.toggle(
                "Cabin Heating (+1000 W HVAC load)",
                value=bool(st.session_state["cabin_heating"]),
                key=f"w_heating_{pver}",
            )
            if st.session_state["min_soc_pct"] >= st.session_state["initial_soc_pct"]:
                st.caption("⚠️ Minimum Arrival SoC is at or above Initial SoC.")

        with c3:
            st.markdown("**Load & Environment**")
            st.session_state["driver_mass_kg"] = st.number_input(
                "Driver Mass (kg)", min_value=40.0, max_value=150.0,
                value=float(st.session_state["driver_mass_kg"]), step=5.0,
                key=f"w_driver_mass_{pver}",
            )
            st.session_state["passenger_mass_kg"] = st.number_input(
                "Passengers Mass (kg)", min_value=0.0, max_value=400.0,
                value=float(st.session_state["passenger_mass_kg"]), step=10.0,
                key=f"w_pax_mass_{pver}",
            )
            st.session_state["cargo_mass_kg"] = st.number_input(
                "Cargo Mass (kg)", min_value=0.0, max_value=250.0,
                value=float(st.session_state["cargo_mass_kg"]), step=5.0,
                key=f"w_cargo_mass_{pver}",
            )
            st.session_state["headwind_kmh"] = st.number_input(
                "Headwind (km/h, − tailwind)", min_value=-40.0, max_value=50.0,
                value=float(st.session_state["headwind_kmh"]), step=2.0,
                help="Positive = headwind, Negative = tailwind",
                key=f"w_headwind_{pver}",
            )
            st.session_state["slope_deg"] = st.number_input(
                "Road Slope (°)", min_value=-6.0, max_value=6.0,
                value=float(st.session_state["slope_deg"]), step=0.5,
                key=f"w_slope_{pver}",
            )

    cfg = get_trip_config()
    vehicle_row = get_selected_vehicle_row()
    res = compute_trip(vehicle_row, cfg)

    with col_car:
        render_selected_car_panel(vehicle_row, photo_height=175, show_specs=True)
        if st.button("View Results & Verification →", type="primary", key="inputs_to_results", width="stretch"):
            st.session_state["page"] = "Results"
            st.rerun()

    k1, k2, k3, k4 = st.columns(4, gap="small")
    with k1:
        kpi_card("Consumption (E₁₀₀)", f"{res['e_100_kwh']:.2f} kWh/100 km", f"P_bat = {res['p_bat_w']/1000:.2f} kW")
    with k2:
        kpi_card("Trip Energy", f"{res['trip_energy_kwh']:.2f} kWh", f"Total mass = {res['total_mass_kg']:.0f} kg")
    with k3:
        kpi_card("Arrival SoC", f"{res['arrival_soc_pct']:.1f}%", f"Min limit: {cfg.min_soc_pct:.0f}%")
    with k4:
        badge = "PASS" if res["feasible"] else "FAIL"
        kpi_card("Feasibility", badge, f"Time = {res['trip_time_h']:.2f} h (≤ {cfg.max_time_h:.1f} h)")

# ---------------------------------------------------------------------------
# 4. RESULTS SCREEN
# ---------------------------------------------------------------------------
elif page == "Results":
    render_page_header_with_car(
        f"Results & Live Math Verification — {res['vehicle_name']}",
        vehicle_row,
        subtitle=f"{cfg.distance_km:.0f} km trip @ {cfg.speed_kmh:.0f} km/h | Initial SoC {cfg.initial_soc_pct:.0f}% | Load {res['total_mass_kg']:.0f} kg",
    )

    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    with k1:
        kpi_card("E₁₀₀", f"{res['e_100_kwh']:.2f}", "kWh / 100 km")
    with k2:
        kpi_card("Trip Energy", f"{res['trip_energy_kwh']:.2f} kWh", f"{cfg.distance_km:.0f} km trip")
    with k3:
        kpi_card("Arrival SoC", f"{res['arrival_soc_pct']:.1f}%", f"Used {res['soc_used_pct']:.1f}%")
    with k4:
        kpi_card("Trip Time", f"{res['trip_time_h']:.2f} h", f"@ {cfg.speed_kmh:.0f} km/h")
    with k5:
        kpi_card("Usable Range", f"{res['est_range_usable_km']:.1f} km", f"Full pack: {res['est_range_full_km']:.1f} km")

    left, right = st.columns([1.1, 1.0], gap="medium")
    with left:
        st.markdown("**Force & Power Breakdown**")
        breakdown_df = pd.DataFrame([
            {"Component": "Rolling Resistance", "Force (N)": f"{res['f_roll_n']:.2f}", "Power (kW)": f"{res['p_roll_w'] / 1000:.3f}"},
            {"Component": "Aerodynamic Drag", "Force (N)": f"{res['f_aero_n']:.2f}", "Power (kW)": f"{res['p_aero_w'] / 1000:.3f}"},
            {"Component": "Road Grade", "Force (N)": f"{res['f_grade_n']:.2f}", "Power (kW)": f"{res['p_grade_w'] / 1000:.3f}"},
            {"Component": "Total Traction (Wheel)", "Force (N)": f"{res['f_total_n']:.2f}", "Power (kW)": f"{res['p_wheel_w'] / 1000:.3f}"},
            {"Component": "Drivetrain Input (Battery)", "Force (N)": "—", "Power (kW)": f"{res['p_traction_bat_w'] / 1000:.3f}"},
            {"Component": "Auxiliary + HVAC", "Force (N)": "—", "Power (kW)": f"{res['p_aux_w'] / 1000:.3f}"},
            {"Component": "Total Battery Power", "Force (N)": "—", "Power (kW)": f"{res['p_bat_w'] / 1000:.3f}"},
        ])
        st.dataframe(breakdown_df, hide_index=True, width="stretch")

    with right:
        st.markdown("**Constraint Verification**")
        constraints_df = pd.DataFrame([
            {
                "Constraint": "Arrival SoC",
                "Actual": f"{res['arrival_soc_pct']:.1f}%",
                "Limit": f"≥ {cfg.min_soc_pct:.1f}%",
                "Status": "PASS" if res["soc_ok"] else "FAIL",
            },
            {
                "Constraint": "Journey Time",
                "Actual": f"{res['trip_time_h']:.2f} h",
                "Limit": f"≤ {cfg.max_time_h:.2f} h",
                "Status": "PASS" if res["time_ok"] else "FAIL",
            },
            {
                "Constraint": "Motorway Speed",
                "Actual": f"{cfg.speed_kmh:.0f} km/h",
                "Limit": f"≤ {cfg.speed_limit_kmh:.0f} km/h",
                "Status": "PASS" if res["speed_ok"] else "FAIL",
            },
        ])
        st.dataframe(constraints_df, hide_index=True, width="stretch")

        sw = speed_sweep(vehicle_row, cfg, 50, 130, 1)
        opt = find_optimal_speed(sw)
        if opt is not None:
            st.success(
                f"Optimal feasible speed for {cfg.distance_km:.0f} km: "
                f"**{opt['speed_kmh']:.0f} km/h** — E₁₀₀ = **{opt['e_100_kwh']:.2f} kWh/100 km**, "
                f"Arrival SoC = **{opt['arrival_soc_pct']:.1f}%**, Time = **{opt['trip_time_h']:.2f} h**."
            )
        else:
            st.warning(
                f"No constant speed between 50–130 km/h satisfies all constraints simultaneously "
                f"for {cfg.distance_km:.0f} km at {cfg.initial_soc_pct:.0f}% initial SoC. "
                "Consider a higher initial SoC, shorter segment, or a mid-route fast-charging stop."
            )

    with st.expander("Live Step-by-Step Mathematical Verification & References"):
        st.latex(
            rf"F_r = C_{{rr}} m g \cos\theta = {res['crr']} \times {res['total_mass_kg']:.1f} \times 9.81 \times \cos({cfg.slope_deg:.1f}^\circ) = {res['f_roll_n']:.2f}\ \text{{N}}"
        )
        st.latex(
            rf"F_{{\text{{aero}}}} = \tfrac{{1}}{{2}} \rho C_d A v_{{\text{{rel}}}} |v_{{\text{{rel}}}}| = 0.5 \times 1.2 \times {res['cd']} \times {res['frontal_area_m2']:.5f} \times {res['v_rel_ms']:.2f} \times |{res['v_rel_ms']:.2f}| = {res['f_aero_n']:.2f}\ \text{{N}}"
        )
        if res["p_wheel_w"] >= 0:
            st.latex(
                rf"P_{{\text{{bat}}}} = \frac{{P_{{\text{{wheel}}}}}}{{\eta_{{dt}}}} + P_{{\text{{aux}}}} = \frac{{{res['p_wheel_w']:.1f}}}{{{res['drivetrain_eff']:.2f}}} + {res['p_aux_w']:.0f} = {res['p_bat_w']:.1f}\ \text{{W}}"
            )
        else:
            st.latex(
                rf"P_{{\text{{bat}}}} = P_{{\text{{wheel}}}} \eta_{{\text{{regen}}}} + P_{{\text{{aux}}}} = ({res['p_wheel_w']:.1f})({cfg.regen_efficiency:.2f}) + {res['p_aux_w']:.0f} = {res['p_bat_w']:.1f}\ \text{{W}}"
            )
        st.latex(
            rf"E_{{\text{{trip}}}} = \frac{{P_{{\text{{bat}}}}}}{{1000}} \cdot \frac{{d}}{{v}} = {res['trip_energy_kwh']:.2f}\ \text{{kWh}}, \quad E_{{100}} = {res['e_100_kwh']:.2f}\ \text{{kWh/100 km}}"
        )
        st.caption(
            "Model references: Wang, J., Besselink, I., & Nijmeijer, H. (2018), "
            "Proc. IMechE Part D: Journal of Automobile Engineering, 232(11), DOI: 10.1177/0954407017729938; "
            "and Wang et al. (2015), World Electric Vehicle Journal, 7(3), 447–458, DOI: 10.3390/wevj7030447."
        )

# ---------------------------------------------------------------------------
# 5. VISUALIZATIONS SCREEN
# ---------------------------------------------------------------------------
elif page == "Visualizations":
    render_page_header_with_car(
        "Interactive Performance Visualizations",
        vehicle_row,
        subtitle=f"{cfg.distance_km:.0f} km trip | Active speed {cfg.speed_kmh:.0f} km/h | Initial SoC {cfg.initial_soc_pct:.0f}%",
    )

    sweeps = {vr["name"]: speed_sweep(vr, cfg, 50, 130, 2) for _, vr in vehicles_df.iterrows()}

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        fig_e = go.Figure()
        for name, sw in sweeps.items():
            fig_e.add_trace(go.Scatter(x=sw["speed_kmh"], y=sw["e_100_kwh"], mode="lines", name=name, line=dict(width=2.6)))
        fig_e.add_vline(x=cfg.speed_kmh, line_dash="dash", line_color="#F59E0B", annotation_text=f"Selected {cfg.speed_kmh:.0f}")
        fig_e.add_vline(x=cfg.speed_limit_kmh, line_dash="dot", line_color="#EF4444", annotation_text=f"Limit {cfg.speed_limit_kmh:.0f}")
        fig_e.update_xaxes(title="Speed (km/h)")
        fig_e.update_yaxes(title="kWh / 100 km")
        st.plotly_chart(plotly_layout(fig_e, "Specific Energy Consumption (E₁₀₀) vs Speed", 285), width="stretch")

    with col2:
        fig_soc = go.Figure()
        for name, sw in sweeps.items():
            fig_soc.add_trace(go.Scatter(x=sw["speed_kmh"], y=sw["arrival_soc_pct"], mode="lines", name=name, line=dict(width=2.6)))
        fig_soc.add_hline(y=cfg.min_soc_pct, line_dash="dash", line_color="#EF4444", annotation_text=f"Min SoC {cfg.min_soc_pct:.0f}%")
        fig_soc.add_vline(x=cfg.speed_limit_kmh, line_dash="dot", line_color="#EF4444")
        fig_soc.update_xaxes(title="Speed (km/h)")
        fig_soc.update_yaxes(title="Arrival SoC (%)")
        st.plotly_chart(plotly_layout(fig_soc, f"Arrival SoC vs Speed ({cfg.distance_km:.0f} km Trip)", 285), width="stretch")

    col3, col4 = st.columns(2, gap="medium")
    with col3:
        labels = ["Rolling", "Aero Drag", "Grade", "Aux + HVAC"]
        vals = [res["p_roll_w"] / 1000, res["p_aero_w"] / 1000, res["p_grade_w"] / 1000, res["p_aux_w"] / 1000]
        colors = ["#0F766E", "#2563EB", "#D97706", "#7C3AED"]
        fig_p = go.Figure(go.Bar(x=labels, y=vals, marker_color=colors, text=[f"{v:.2f} kW" for v in vals], textposition="auto"))
        fig_p.update_yaxes(title="Power (kW)")
        st.plotly_chart(plotly_layout(fig_p, f"Power Demand Breakdown — {res['vehicle_name']} ({cfg.speed_kmh:.0f} km/h)", 250), width="stretch")

    with col4:
        names_cmp, rng_cmp = [], []
        for _, vr in vehicles_df.iterrows():
            rc = compute_trip(vr, cfg)
            names_cmp.append(rc["vehicle_name"])
            rng_cmp.append(rc["est_range_usable_km"])
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name="Usable Range (km)", x=names_cmp, y=rng_cmp, marker_color="#0F766E", text=[f"{v:.0f} km" for v in rng_cmp], textposition="auto"))
        fig_cmp.add_hline(y=cfg.distance_km, line_dash="dash", line_color="#EF4444", annotation_text=f"Trip {cfg.distance_km:.0f} km")
        fig_cmp.update_yaxes(title="Range (km)")
        st.plotly_chart(plotly_layout(fig_cmp, "Usable Range vs Trip Distance", 250), width="stretch")

# ---------------------------------------------------------------------------
# 6. SCENARIOS SCREEN
# ---------------------------------------------------------------------------
elif page == "Scenarios":
    render_page_header_with_car(
        f"Motorway Scenario Comparison ({cfg.distance_km:.0f} km, {cfg.initial_soc_pct:.0f}% Initial SoC)",
        vehicle_row,
        subtitle="Comparison of MG 4 Urban vs BYD Seal Dynamic across 7 preset driving scenarios",
    )

    scen_df = build_scenarios(vehicles_df, cfg)

    c_chart, c_tbl = st.columns([1.05, 1.25], gap="medium")
    with c_chart:
        fig_sc = go.Figure()
        for name in vehicle_names:
            sub = scen_df[scen_df["Vehicle"] == name]
            fig_sc.add_trace(go.Bar(x=sub["Scenario"], y=sub["E_100 (kWh/100 km)"], name=name))
        fig_sc.update_layout(barmode="group")
        fig_sc.update_xaxes(tickangle=-25)
        fig_sc.update_yaxes(title="kWh / 100 km")
        st.plotly_chart(plotly_layout(fig_sc, "E₁₀₀ Across Driving Scenarios", 360), width="stretch")

    with c_tbl:
        st.dataframe(scen_df, hide_index=True, width="stretch", height=320)
        csv_bytes = scen_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Scenario Results (CSV)",
            data=csv_bytes,
            file_name="ev_scenario_comparison.csv",
            mime="text/csv",
            width="stretch",
        )