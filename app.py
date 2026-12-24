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
import mimetypes
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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

CAR_IMAGE_BG: dict[str, str] = {
    "MG 4 Urban": "#000000",
    "BYD Seal Dynamic": "#FFFFFF",
}

st.set_page_config(
    page_title="EV Motorway Energy Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Data & Asset Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def get_vehicles() -> pd.DataFrame:
    return load_vehicles(BASE_DIR / "vehicles.csv")


vehicles_df = get_vehicles()
VEHICLE_NAMES: list[str] = vehicles_df["name"].tolist()


@st.cache_data
def get_asset_data_uri(filename: str) -> str | None:
    """Return a base64 data URI for an image in assets/, trying common extensions."""
    target = ASSETS_DIR / filename
    candidates = [target]
    stem = target.stem
    for ext in (".png", ".webp", ".jpg", ".jpeg"):
        alt = ASSETS_DIR / f"{stem}{ext}"
        if alt not in candidates:
            candidates.append(alt)

    for path in candidates:
        if path.exists() and path.is_file():
            mime, _ = mimetypes.guess_type(path.name)
            if not mime:
                mime = "image/webp" if path.suffix.lower() == ".webp" else "image/png"
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{b64}"
    return None


def logo_html(filename: str, alt: str, height_px: int, dark: bool) -> str:
    uri = get_asset_data_uri(filename)
    pill_style = (
        "background:rgba(255,255,255,0.94); padding:5px 10px; border-radius:10px;"
        if dark
        else "background:transparent; padding:2px;"
    )
    if uri:
        return (
            f'<div style="{pill_style} display:inline-flex; align-items:center; justify-content:center;">'
            f'<img src="{uri}" alt="{alt}" style="height:{height_px}px; width:auto; object-fit:contain; display:block;"/>'
            f'</div>'
        )
    return (
        f'<div style="height:{height_px}px; padding:0 12px; border:1px dashed #94A3B8; '
        f'border-radius:8px; display:inline-flex; align-items:center; font-size:0.75rem; color:#64748B;">'
        f'{alt}</div>'
    )


def car_thumb_html(vehicle_name: str, image_file: str, height_px: int = 58) -> str:
    uri = get_asset_data_uri(image_file)
    bg = CAR_IMAGE_BG.get(vehicle_name, "#FFFFFF")
    border = "#334155" if bg == "#000000" else "#CBD5E1"
    if uri:
        return (
            f'<div style="background:{bg}; border:1px solid {border}; border-radius:10px; '
            f'padding:4px 8px; height:{height_px + 10}px; width:136px; flex-shrink:0; '
            f'display:flex; align-items:center; justify-content:center; overflow:hidden;">'
            f'<img src="{uri}" alt="{vehicle_name}" '
            f'style="max-height:{height_px}px; max-width:100%; width:auto; object-fit:contain; display:block;"/>'
            f'</div>'
        )
    return (
        f'<div style="background:{bg}; border:1px dashed #94A3B8; border-radius:10px; '
        f'height:{height_px + 10}px; width:136px; flex-shrink:0; display:flex; align-items:center; '
        f'justify-content:center; font-size:0.72rem; color:#64748B; text-align:center;">'
        f'assets/{image_file}</div>'
    )


# ---------------------------------------------------------------------------
# Session State & Callbacks (single-click updates, full two-way sync)
# ---------------------------------------------------------------------------
DEFAULTS = {
    "page": "Cover",
    "dark_mode": False,
    "vehicle_name": VEHICLE_NAMES[1] if len(VEHICLE_NAMES) > 1 else VEHICLE_NAMES[0],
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
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _set_page(page_name: str) -> None:
    st.session_state["page"] = page_name


def _toggle_theme() -> None:
    st.session_state["dark_mode"] = not st.session_state["dark_mode"]


def _set_param(param: str, value: float | bool | str) -> None:
    st.session_state[param] = value
    wkey = f"w_{param}"
    if wkey in st.session_state:
        st.session_state[wkey] = value


def _sync_widget(param: str) -> None:
    wkey = f"w_{param}"
    if wkey in st.session_state:
        st.session_state[param] = st.session_state[wkey]


def _on_vehicle_change(src_key: str) -> None:
    chosen = st.session_state[src_key]
    st.session_state["vehicle_name"] = chosen
    for other in ("bar_vehicle_select", "inputs_vehicle_select"):
        if other != src_key and other in st.session_state:
            st.session_state[other] = chosen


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


# ---------------------------------------------------------------------------
# Theme & Viewport-Fitted CSS
# ---------------------------------------------------------------------------
def inject_styles(dark: bool, is_cover: bool) -> None:
    if dark:
        bg, card_bg, text, muted, border, accent = (
            "#0B1220", "#111C2E", "#F1F5F9", "#94A3B8", "#24344D", "#14B8A6"
        )
        soft_bg, btn_sec_bg, btn_sec_border, input_bg = "#16243A", "#16243A", "#334155", "#0F172A"
    else:
        bg, card_bg, text, muted, border, accent = (
            "#F8FAFC", "#FFFFFF", "#0F172A", "#475569", "#CBD5E1", "#0F766E"
        )
        soft_bg, btn_sec_bg, btn_sec_border, input_bg = "#F1F5F9", "#FFFFFF", "#CBD5E1", "#FFFFFF"

    # Cover gets extra top clearance so UET/AEC logos are never cut off by
    # Streamlit Cloud's Share bar. Inner pages keep padding-top: 2.8rem so the
    # upper navigation buttons stay in the exact same visible position.
    pad_top = "3.6rem" if is_cover else "2.8rem"
    pad_x = "1.2rem" if is_cover else "1.0rem"
    block_gap = "0.42rem" if not is_cover else "0.4rem"

    st.markdown(
        f"""
<style>
.stApp {{ background-color: {bg}; color: {text}; }}
header[data-testid="stHeader"] {{ height: 2rem !important; background: transparent !important; }}
div[data-testid="stToolbar"] {{ background: transparent !important; }}
.block-container, .stMainBlockContainer {{
    padding-top: {pad_top} !important;
    padding-bottom: 0.45rem !important;
    padding-left: {pad_x} !important;
    padding-right: {pad_x} !important;
    max-width: 100% !important;
}}
div[data-testid="stVerticalBlock"] {{ gap: {block_gap} !important; }}
div[data-testid="stHorizontalBlock"] {{ gap: 0.5rem !important; }}
section[data-testid="stSidebar"], div[data-testid="collapsedControl"] {{ display: none !important; }}
h1, h2, h3, h4, h5, label, .stMarkdown p, div[data-testid="stWidgetLabel"] p {{ color: {text} !important; }}
.stCaption, div[data-testid="stCaptionContainer"] p {{ color: {muted} !important; }}
div[data-testid="stButton"] button {{
    min-height: 2.0rem !important; padding: 0.22rem 0.42rem !important;
    font-size: 0.83rem !important; font-weight: 600 !important;
    border-radius: 8px !important; white-space: nowrap !important;
}}
div[data-testid="stButton"] button[kind="secondary"] {{
    background-color: {btn_sec_bg} !important; color: {text} !important; border: 1px solid {btn_sec_border} !important;
}}
div[data-testid="stButton"] button[kind="primary"] {{
    background-color: {accent} !important; color: #FFFFFF !important; border: 1px solid {accent} !important;
}}
div[data-testid="stNumberInput"] input, div[data-baseweb="select"] > div {{
    background-color: {input_bg} !important; color: {text} !important; border-color: {border} !important;
}}
div[data-testid="stNumberInput"] {{ margin-bottom: 0 !important; }}
div[data-testid="stExpander"] details {{
    background-color: {card_bg} !important; border: 1px solid {border} !important; border-radius: 10px !important;
}}
div[data-testid="stExpander"] summary {{ color: {text} !important; padding: 0.38rem 0.65rem !important; }}
.ev-cover-shell {{
    background: {card_bg}; border: 1px solid {border}; border-radius: 16px;
    padding: 1.4rem 2.2rem 1.25rem 2.2rem; min-height: calc(100vh - 7.6rem);
    width: 100%; display: flex; flex-direction: column;
    align-items: center; justify-content: center; text-align: center;
    box-shadow: 0 6px 24px rgba(15, 23, 42, 0.06);
}}
.ev-cover-logos {{ display: flex; justify-content: center; align-items: center; gap: 3rem; margin-bottom: 0.8rem; flex-wrap: wrap; }}
.ev-cover-eyebrow {{ font-size: 0.78rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; color: {accent}; margin-bottom: 0.25rem; }}
.ev-cover-inst {{ font-size: 0.96rem; font-weight: 700; color: {text}; margin-bottom: 0.18rem; }}
.ev-cover-meta {{ font-size: 0.84rem; color: {muted}; margin-bottom: 1.0rem; }}
.ev-cover-title {{ font-size: clamp(1.55rem, 2.55vw, 2.35rem); font-weight: 800; line-height: 1.18; color: {text}; max-width: 980px; margin: 0 auto 0.65rem auto; }}
.ev-cover-sub {{ font-size: 0.92rem; line-height: 1.45; color: {muted}; max-width: 820px; margin: 0 auto 1.1rem auto; }}
.ev-cover-team {{ display: grid; grid-template-columns: repeat(3, minmax(170px, 230px)); gap: 0.85rem; justify-content: center; width: 100%; max-width: 760px; margin: 0 auto; }}
.ev-person-card {{ background: {soft_bg}; border: 1px solid {border}; border-radius: 10px; padding: 0.6rem 0.9rem; }}
.ev-person-name {{ font-size: 0.96rem; font-weight: 700; color: {text}; }}
.ev-person-role {{ font-size: 0.78rem; font-weight: 600; color: {accent}; margin-top: 0.12rem; }}
.ev-veh-strip {{
    background: {card_bg}; border: 1px solid {border}; border-radius: 12px;
    padding: 0.4rem 0.8rem; display: flex; align-items: center; gap: 0.85rem; min-height: 76px;
}}
.ev-veh-info {{ flex: 1; min-width: 0; }}
.ev-veh-title {{ font-size: 1.0rem; font-weight: 800; color: {text}; line-height: 1.2; display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }}
.ev-veh-specs {{ font-size: 0.75rem; color: {muted}; margin-top: 0.16rem; line-height: 1.28; }}
.ev-veh-live {{ font-size: 0.77rem; font-weight: 600; color: {accent}; margin-top: 0.1rem; }}
.ev-card {{ background: {card_bg}; border: 1px solid {border}; border-radius: 11px; padding: 0.58rem 0.82rem; margin-bottom: 0.22rem; }}
.ev-kpi-label {{ font-size: 0.67rem; text-transform: uppercase; letter-spacing: 0.05em; color: {muted}; margin-bottom: 0.08rem; font-weight: 700; }}
.ev-kpi-val {{ font-size: 1.22rem; font-weight: 800; color: {text}; line-height: 1.15; }}
.ev-kpi-sub {{ font-size: 0.71rem; color: {muted}; margin-top: 0.08rem; }}
.ev-badge-pass {{ display: inline-block; padding: 0.1rem 0.48rem; border-radius: 999px; font-weight: 700; font-size: 0.68rem; background: #DCFCE7; color: #166534; }}
.ev-badge-fail {{ display: inline-block; padding: 0.1rem 0.48rem; border-radius: 999px; font-weight: 700; font-size: 0.68rem; background: #FEE2E2; color: #991B1B; }}
.ev-page-heading {{ font-size: 1.14rem; font-weight: 800; color: {text}; margin: 0.12rem 0 0.04rem 0; line-height: 1.2; }}
.ev-accent {{ color: {accent}; }}
.ev-muted {{ color: {muted}; font-size: 0.83rem; }}
.ev-sec-label {{ font-size: 0.80rem; font-weight: 700; color: {accent}; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 0.12rem; }}
</style>
""",
        unsafe_allow_html=True,
    )


def nav_bar() -> None:
    """Upper navigation bar kept strictly in its visible top position."""
    pages = ["Cover", "Hub", "Inputs", "Results", "Visualizations", "Scenarios"]
    cols = st.columns([0.95, 0.80, 0.90, 0.95, 1.32, 1.08, 1.00])
    for col, p in zip(cols[:6], pages):
        btn_type = "primary" if st.session_state["page"] == p else "secondary"
        col.button(
            p,
            key=f"nav_{p}",
            type=btn_type,
            width="stretch",
            on_click=_set_page,
            args=(p,),
        )
    lbl = "☀ Light" if st.session_state["dark_mode"] else "🌙 Dark"
    cols[6].button(
        lbl,
        key="toggle_theme",
        width="stretch",
        on_click=_toggle_theme,
    )


def render_selected_vehicle_bar(vehicle_row: pd.Series, cfg: TripConfig, res: dict) -> None:
    """Persistent selected-car showcase shown on every inner page until changed."""
    vname = str(vehicle_row["name"])
    thumb = car_thumb_html(vname, str(vehicle_row["image_file"]), height_px=58)
    badge = (
        '<span class="ev-badge-pass">FEASIBLE</span>'
        if res["feasible"]
        else '<span class="ev-badge-fail">INFEASIBLE</span>'
    )

    c_info, c_sel = st.columns([4.3, 1.4], vertical_alignment="center")
    with c_info:
        st.markdown(
            f"""
<div class="ev-veh-strip">
{thumb}
<div class="ev-veh-info">
<div class="ev-veh-title">{vname} {badge}</div>
<div class="ev-veh-specs">
{vehicle_row['battery_kwh']:.0f} kWh Battery &middot; Curb {vehicle_row['curb_mass_kg']:.0f} kg &middot;
Cd {vehicle_row['cd']:.3f} &middot; A {vehicle_row['frontal_area_m2']:.2f} m&sup2; &middot;
Claimed {vehicle_row['claimed_range_km']:.0f} km
</div>
<div class="ev-veh-live">
Active Trip: {cfg.distance_km:.0f} km @ {cfg.speed_kmh:.0f} km/h &middot;
E<sub>100</sub> = {res['e_100_kwh']:.2f} kWh/100 km &middot;
Arrival SoC = {res['arrival_soc_pct']:.1f}% &middot;
Time = {res['trip_time_h']:.2f} h
</div>
</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with c_sel:
        st.session_state["bar_vehicle_select"] = st.session_state["vehicle_name"]
        st.selectbox(
            "Selected Vehicle",
            options=VEHICLE_NAMES,
            key="bar_vehicle_select",
            on_change=_on_vehicle_change,
            args=("bar_vehicle_select",),
        )


def kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
<div class="ev-card">
<div class="ev-kpi-label">{label}</div>
<div class="ev-kpi-val">{value}</div>
<div class="ev-kpi-sub">{sub}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def plotly_layout(fig: go.Figure, title: str, height: int = 230) -> go.Figure:
    tpl = "plotly_dark" if st.session_state["dark_mode"] else "plotly_white"
    fig.update_layout(
        template=tpl,
        title=dict(text=title, font=dict(size=13)),
        height=height,
        margin=dict(l=40, r=16, t=36, b=32),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Render Shell
# ---------------------------------------------------------------------------
page = st.session_state["page"]
is_cover = page == "Cover"
inject_styles(st.session_state["dark_mode"], is_cover=is_cover)

cfg = get_trip_config()
vehicle_row = vehicles_df.loc[vehicles_df["name"] == st.session_state["vehicle_name"]].iloc[0]
res = compute_trip(vehicle_row, cfg)

if not is_cover:
    nav_bar()
    render_selected_vehicle_bar(vehicle_row, cfg, res)


# ---------------------------------------------------------------------------
# 1. FULL-SCREEN COVER (no cars stacked here; cars appear once inside app)
# ---------------------------------------------------------------------------
if page == "Cover":
    uet_html = logo_html(UET_LOGO_NAME, "UET Lahore", 76, st.session_state["dark_mode"])
    aec_html = logo_html(AEC_LOGO_NAME, "Automotive Engineering Centre", 76, st.session_state["dark_mode"])

    st.markdown(
        f"""
<div class="ev-cover-shell">
<div class="ev-cover-logos">
{uet_html}
{aec_html}
</div>
<div class="ev-cover-eyebrow">Semester Project Dashboard &middot; Complex Engineering Problem</div>
<div class="ev-cover-inst">University of Engineering and Technology, Lahore</div>
<div class="ev-cover-meta">Automotive Engineering Centre &nbsp;&bull;&nbsp; ICP for Data Science &nbsp;&bull;&nbsp; 3rd Semester</div>
<div class="ev-cover-title">
Interactive Python-Based Analysis &amp; Optimization of
<span class="ev-accent">EV Energy Consumption</span>
for Motorway Driving
</div>
<div class="ev-cover-sub">
Physics-based steady-state longitudinal simulation comparing the <b>MG 4 Urban</b> and
<b>BYD Seal Dynamic</b> along the Lahore&ndash;Islamabad M-2 Motorway corridor and custom highway
segments, modeled on Wang et al. (2015, 2018). Select a vehicle inside the dashboard to keep its
model preview and live metrics pinned across every view.
</div>
<div class="ev-cover-team">
<div class="ev-person-card">
<div class="ev-person-name">Muhammad Tayyab</div>
<div class="ev-person-role">2025-AU-20</div>
</div>
<div class="ev-person-card">
<div class="ev-person-name">Muhammad Usman Javid</div>
<div class="ev-person-role">2025-AU-22</div>
</div>
<div class="ev-person-card">
<div class="ev-person-name">Prof. Usman Sheikh</div>
<div class="ev-person-role">Supervisor</div>
</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

    _, b1, b2, b3, _ = st.columns([0.65, 1.45, 1.35, 1.05, 0.65])
    b1.button(
        "Launch Dashboard Hub →",
        key="cover_hub",
        type="primary",
        width="stretch",
        on_click=_set_page,
        args=("Hub",),
    )
    b2.button(
        "Go Straight to Inputs",
        key="cover_inputs",
        width="stretch",
        on_click=_set_page,
        args=("Inputs",),
    )
    t_lbl = "☀ Light Mode" if st.session_state["dark_mode"] else "🌙 Dark Mode"
    b3.button(
        t_lbl,
        key="cover_theme",
        width="stretch",
        on_click=_toggle_theme,
    )


# ---------------------------------------------------------------------------
# 2. HUB SCREEN
# ---------------------------------------------------------------------------
elif page == "Hub":
    st.markdown('<div class="ev-page-heading">Navigation Hub</div>', unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        st.markdown(
            '<div class="ev-card"><b>1. Inputs &amp; Route Setup</b><br>'
            '<span class="ev-muted">Select vehicle, M-2 (375 km) or custom distance, speed, SoC limits, payload, wind, slope, and 1000 W cabin heating.</span></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Inputs",
            key="hub_inputs",
            type="primary",
            width="stretch",
            on_click=_set_page,
            args=("Inputs",),
        )
    with r1c2:
        st.markdown(
            '<div class="ev-card"><b>2. Results &amp; Verification</b><br>'
            '<span class="ev-muted">KPIs, resistive force and power breakdown, feasibility constraints, optimal speed, and live step-by-step math &amp; references.</span></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Results",
            key="hub_results",
            width="stretch",
            on_click=_set_page,
            args=("Results",),
        )

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        st.markdown(
            '<div class="ev-card"><b>3. Visualizations</b><br>'
            '<span class="ev-muted">Interactive Plotly charts: E₁₀₀ vs speed, arrival SoC vs speed, power demand breakdown, and usable range vs trip distance.</span></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Visualizations",
            key="hub_viz",
            width="stretch",
            on_click=_set_page,
            args=("Visualizations",),
        )
    with r2c2:
        st.markdown(
            '<div class="ev-card"><b>4. Scenario Comparison</b><br>'
            '<span class="ev-muted">Compare MG 4 Urban vs BYD Seal Dynamic across 7 preset motorway driving scenarios and export CSV results.</span></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Scenarios",
            key="hub_scenarios",
            width="stretch",
            on_click=_set_page,
            args=("Scenarios",),
        )

    st.markdown('<div class="ev-sec-label" style="margin-top:0.35rem;">Vehicle Fleet Specifications (vehicles.csv)</div>', unsafe_allow_html=True)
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


# ---------------------------------------------------------------------------
# 3. INPUTS SCREEN
# ---------------------------------------------------------------------------
elif page == "Inputs":
    st.markdown('<div class="ev-page-heading">Vehicle, Route &amp; Operating Inputs</div>', unsafe_allow_html=True)

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.button(
        "Benchmark 250 km",
        key="preset_250",
        width="stretch",
        on_click=_set_param,
        args=("distance_km", 250.0),
    )
    p2.button(
        "M-2 Lahore–Isb (375 km)",
        key="preset_375",
        width="stretch",
        on_click=_set_param,
        args=("distance_km", 375.0),
    )
    p3.button(
        "60 km/h",
        key="preset_60",
        width="stretch",
        on_click=_set_param,
        args=("speed_kmh", 60.0),
    )
    p4.button(
        "80 km/h",
        key="preset_80",
        width="stretch",
        on_click=_set_param,
        args=("speed_kmh", 80.0),
    )
    p5.button(
        "100 km/h",
        key="preset_100",
        width="stretch",
        on_click=_set_param,
        args=("speed_kmh", 100.0),
    )

    for param in (
        "distance_km", "speed_kmh", "speed_limit_kmh",
        "initial_soc_pct", "min_soc_pct", "max_time_h", "cabin_heating",
        "driver_mass_kg", "passenger_mass_kg", "cargo_mass_kg",
        "headwind_kmh", "slope_deg",
    ):
        st.session_state[f"w_{param}"] = st.session_state[param]
    st.session_state["inputs_vehicle_select"] = st.session_state["vehicle_name"]

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown('<div class="ev-sec-label">Vehicle &amp; Trip</div>', unsafe_allow_html=True)
        st.selectbox(
            "Vehicle Model",
            options=VEHICLE_NAMES,
            key="inputs_vehicle_select",
            on_change=_on_vehicle_change,
            args=("inputs_vehicle_select",),
        )
        st.number_input(
            "Trip Distance (km)", min_value=10.0, max_value=800.0, step=5.0,
            key="w_distance_km", on_change=_sync_widget, args=("distance_km",),
        )
        st.slider(
            "Cruising Speed (km/h)", min_value=40.0, max_value=140.0, step=2.0,
            key="w_speed_kmh", on_change=_sync_widget, args=("speed_kmh",),
        )
        st.number_input(
            "Motorway Speed Limit (km/h)", min_value=60.0, max_value=140.0, step=5.0,
            key="w_speed_limit_kmh", on_change=_sync_widget, args=("speed_limit_kmh",),
        )

    with c2:
        st.markdown('<div class="ev-sec-label">Battery &amp; Constraints</div>', unsafe_allow_html=True)
        st.slider(
            "Initial SoC (%)", min_value=20.0, max_value=100.0, step=1.0,
            key="w_initial_soc_pct", on_change=_sync_widget, args=("initial_soc_pct",),
        )
        st.slider(
            "Minimum Arrival SoC (%)", min_value=5.0, max_value=40.0, step=1.0,
            key="w_min_soc_pct", on_change=_sync_widget, args=("min_soc_pct",),
        )
        st.number_input(
            "Max Journey Time (h)", min_value=1.0, max_value=10.0, step=0.25,
            key="w_max_time_h", on_change=_sync_widget, args=("max_time_h",),
        )
        st.toggle(
            "Cabin Heating (+1000 W HVAC load)",
            key="w_cabin_heating", on_change=_sync_widget, args=("cabin_heating",),
        )

    with c3:
        st.markdown('<div class="ev-sec-label">Load &amp; Environment</div>', unsafe_allow_html=True)
        st.number_input(
            "Driver Mass (kg)", min_value=40.0, max_value=150.0, step=5.0,
            key="w_driver_mass_kg", on_change=_sync_widget, args=("driver_mass_kg",),
        )
        st.number_input(
            "Passengers Mass (kg)", min_value=0.0, max_value=400.0, step=10.0,
            key="w_passenger_mass_kg", on_change=_sync_widget, args=("passenger_mass_kg",),
        )
        st.number_input(
            "Cargo Mass (kg)", min_value=0.0, max_value=250.0, step=5.0,
            key="w_cargo_mass_kg", on_change=_sync_widget, args=("cargo_mass_kg",),
        )
        w1, w2 = st.columns(2)
        w1.number_input(
            "Headwind (km/h)", min_value=-40.0, max_value=50.0, step=2.0,
            help="Positive = headwind, Negative = tailwind",
            key="w_headwind_kmh", on_change=_sync_widget, args=("headwind_kmh",),
        )
        w2.number_input(
            "Slope (°)", min_value=-6.0, max_value=6.0, step=0.5,
            key="w_slope_deg", on_change=_sync_widget, args=("slope_deg",),
        )

    k1, k2, k3, k4 = st.columns(4)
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
    st.markdown(f'<div class="ev-page-heading">Results &amp; Live Math Verification &mdash; {res["vehicle_name"]}</div>', unsafe_allow_html=True)

    k1, k2, k3, k4, k5 = st.columns(5)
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
        st.markdown('<div class="ev-sec-label">Force &amp; Power Breakdown</div>', unsafe_allow_html=True)
        breakdown_df = pd.DataFrame([
            {"Component": "Rolling Resistance", "Force (N)": round(res["f_roll_n"], 2), "Power (kW)": round(res["p_roll_w"] / 1000, 3)},
            {"Component": "Aerodynamic Drag", "Force (N)": round(res["f_aero_n"], 2), "Power (kW)": round(res["p_aero_w"] / 1000, 3)},
            {"Component": "Road Grade", "Force (N)": round(res["f_grade_n"], 2), "Power (kW)": round(res["p_grade_w"] / 1000, 3)},
            {"Component": "Total Traction (Wheel)", "Force (N)": round(res["f_total_n"], 2), "Power (kW)": round(res["p_wheel_w"] / 1000, 3)},
            {"Component": "Drivetrain Input (Battery)", "Force (N)": None, "Power (kW)": round(res["p_traction_bat_w"] / 1000, 3)},
            {"Component": "Auxiliary + HVAC", "Force (N)": None, "Power (kW)": round(res["p_aux_w"] / 1000, 3)},
            {"Component": "Total Battery Power", "Force (N)": None, "Power (kW)": round(res["p_bat_w"] / 1000, 3)},
        ])
        st.dataframe(breakdown_df, hide_index=True, width="stretch", height=255)

    with right:
        st.markdown('<div class="ev-sec-label">Constraint Verification</div>', unsafe_allow_html=True)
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
        st.dataframe(constraints_df, hide_index=True, width="stretch", height=142)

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
        st.markdown(
            "**Vehicle Specification References (EV Data Sources):**\n"
            "* **BYD Seal Dynamic:** "
            "[PakWheels – BYD Seal Dynamic 2026 Specs & Features](https://www.pakwheels.com/new-cars/byd/seal/dynamic--2/) | "
            "[EVKX – BYD Seal RWD Specifications](https://evkx.net/models/byd/seal/seal_rwd/specifications/?hl=en-US)\n"
            "* **MG 4 Urban:** "
            "[PakWheels – MG 4 Urban 2026 Specs & Features](https://www.pakwheels.com/new-cars/mg/4/urban/) | "
            "[EVKX – MG4 Electric Standard Specifications](https://evkx.net/models/mg/mg4/mg4_electric_standard/specifications/?hl=en-US)"
        )


# ---------------------------------------------------------------------------
# 5. VISUALIZATIONS SCREEN
# ---------------------------------------------------------------------------
elif page == "Visualizations":
    st.markdown('<div class="ev-page-heading">Interactive Performance Visualizations</div>', unsafe_allow_html=True)

    sweeps = {vr["name"]: speed_sweep(vr, cfg, 50, 130, 2) for _, vr in vehicles_df.iterrows()}

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        fig_e = go.Figure()
        for name, sw in sweeps.items():
            width = 3.2 if name == res["vehicle_name"] else 1.8
            fig_e.add_trace(go.Scatter(x=sw["speed_kmh"], y=sw["e_100_kwh"], mode="lines", name=name, line=dict(width=width)))
        fig_e.add_vline(x=cfg.speed_kmh, line_dash="dash", line_color="#F59E0B", annotation_text=f"Selected {cfg.speed_kmh:.0f}")
        fig_e.add_vline(x=cfg.speed_limit_kmh, line_dash="dot", line_color="#EF4444", annotation_text=f"Limit {cfg.speed_limit_kmh:.0f}")
        fig_e.update_xaxes(title="Speed (km/h)")
        fig_e.update_yaxes(title="kWh / 100 km")
        st.plotly_chart(plotly_layout(fig_e, "Specific Energy Consumption (E₁₀₀) vs Speed", 230), width="stretch")

    with col2:
        fig_soc = go.Figure()
        for name, sw in sweeps.items():
            width = 3.2 if name == res["vehicle_name"] else 1.8
            fig_soc.add_trace(go.Scatter(x=sw["speed_kmh"], y=sw["arrival_soc_pct"], mode="lines", name=name, line=dict(width=width)))
        fig_soc.add_hline(y=cfg.min_soc_pct, line_dash="dash", line_color="#EF4444", annotation_text=f"Min SoC {cfg.min_soc_pct:.0f}%")
        fig_soc.add_vline(x=cfg.speed_limit_kmh, line_dash="dot", line_color="#EF4444")
        fig_soc.update_xaxes(title="Speed (km/h)")
        fig_soc.update_yaxes(title="Arrival SoC (%)")
        st.plotly_chart(plotly_layout(fig_soc, f"Arrival SoC vs Speed ({cfg.distance_km:.0f} km Trip)", 230), width="stretch")

    col3, col4 = st.columns(2, gap="medium")
    with col3:
        labels = ["Rolling", "Aero Drag", "Grade", "Aux + HVAC"]
        vals = [res["p_roll_w"] / 1000, res["p_aero_w"] / 1000, res["p_grade_w"] / 1000, res["p_aux_w"] / 1000]
        colors = ["#0F766E", "#2563EB", "#D97706", "#7C3AED"]
        fig_p = go.Figure(go.Bar(x=labels, y=vals, marker_color=colors, text=[f"{v:.2f} kW" for v in vals], textposition="auto"))
        fig_p.update_yaxes(title="Power (kW)")
        st.plotly_chart(plotly_layout(fig_p, f"Power Demand Breakdown — {res['vehicle_name']} ({cfg.speed_kmh:.0f} km/h)", 215), width="stretch")

    with col4:
        names_cmp, rng_cmp = [], []
        for _, vr in vehicles_df.iterrows():
            rc = compute_trip(vr, cfg)
            names_cmp.append(rc["vehicle_name"])
            rng_cmp.append(rc["est_range_usable_km"])
        bar_colors = ["#0F766E" if n == res["vehicle_name"] else "#64748B" for n in names_cmp]
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name="Usable Range (km)", x=names_cmp, y=rng_cmp, marker_color=bar_colors, text=[f"{v:.0f} km" for v in rng_cmp], textposition="auto"))
        fig_cmp.add_hline(y=cfg.distance_km, line_dash="dash", line_color="#EF4444", annotation_text=f"Trip {cfg.distance_km:.0f} km")
        fig_cmp.update_yaxes(title="Range (km)")
        st.plotly_chart(plotly_layout(fig_cmp, "Usable Range vs Trip Distance", 215), width="stretch")


# ---------------------------------------------------------------------------
# 6. SCENARIOS SCREEN
# ---------------------------------------------------------------------------
elif page == "Scenarios":
    st.markdown(f'<div class="ev-page-heading">Motorway Scenario Comparison ({cfg.distance_km:.0f} km, {cfg.initial_soc_pct:.0f}% Initial SoC)</div>', unsafe_allow_html=True)

    scen_df = build_scenarios(vehicles_df, cfg)

    c_chart, c_tbl = st.columns([1.05, 1.25], gap="medium")
    with c_chart:
        fig_sc = go.Figure()
        for name in VEHICLE_NAMES:
            sub = scen_df[scen_df["Vehicle"] == name]
            fig_sc.add_trace(go.Bar(x=sub["Scenario"], y=sub["E_100 (kWh/100 km)"], name=name))
        fig_sc.update_layout(barmode="group")
        fig_sc.update_xaxes(tickangle=-25)
        fig_sc.update_yaxes(title="kWh / 100 km")
        st.plotly_chart(plotly_layout(fig_sc, "E₁₀₀ Across Driving Scenarios", 335), width="stretch")

    with c_tbl:
        st.dataframe(scen_df, hide_index=True, width="stretch", height=295)
        csv_bytes = scen_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Scenario Results (CSV)",
            data=csv_bytes,
            file_name="ev_scenario_comparison.csv",
            mime="text/csv",
            width="stretch",
        )