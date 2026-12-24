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

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"
UET_LOGO = ASSETS_DIR / "University of Engineering And Technology, Lahore.png"
AEC_LOGO = ASSETS_DIR / "Automotive Engineering Center.png"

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
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


@st.cache_data
def get_vehicles() -> pd.DataFrame:
    return load_vehicles(BASE_DIR / "vehicles.csv")


vehicles_df = get_vehicles()


# ---------------------------------------------------------------------------
# Theme & compact single-screen CSS
# ---------------------------------------------------------------------------
def inject_styles(dark: bool) -> None:
    if dark:
        bg, card_bg, text, muted, border, accent = (
            "#0B1220", "#111C2E", "#F1F5F9", "#94A3B8", "#223047", "#14B8A6"
        )
    else:
        bg, card_bg, text, muted, border, accent = (
            "#F8FAFC", "#FFFFFF", "#0F172A", "#475569", "#CBD5E1", "#0F766E"
        )
    st.markdown(
        f"""
        <style>
        .stApp {{ background-color: {bg}; color: {text}; }}
        .block-container {{
            padding-top: 2.8rem !important;
            padding-bottom: 0.6rem !important;
            max-width: 1320px;
        }}
        .ev-card {{
            background: {card_bg};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.6rem;
        }}
        .ev-kpi-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {muted};
            margin-bottom: 0.15rem;
        }}
        .ev-kpi-val {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {text};
            line-height: 1.15;
        }}
        .ev-kpi-sub {{
            font-size: 0.75rem;
            color: {muted};
            margin-top: 0.15rem;
        }}
        .ev-badge-pass {{
            display: inline-block; padding: 0.15rem 0.55rem;
            border-radius: 999px; font-weight: 700; font-size: 0.75rem;
            background: #DCFCE7; color: #166534;
        }}
        .ev-badge-fail {{
            display: inline-block; padding: 0.15rem 0.55rem;
            border-radius: 999px; font-weight: 700; font-size: 0.75rem;
            background: #FEE2E2; color: #991B1B;
        }}
        .ev-hero-title {{
            font-size: 2.0rem; font-weight: 800; line-height: 1.15;
            color: {text}; margin-bottom: 0.3rem;
        }}
        .ev-accent {{ color: {accent}; }}
        .ev-muted {{ color: {muted}; font-size: 0.88rem; }}
        header[data-testid="stHeader"] {{ height: 2rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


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


def safe_image(path: Path, width: int | str = "stretch", caption: str | None = None) -> bool:
    if path.exists():
        st.image(str(path), width=width, caption=caption)
        return True
    return False


def _set_state(key: str, value: object) -> None:
    st.session_state[key] = value


def _toggle_theme() -> None:
    st.session_state["dark_mode"] = not st.session_state["dark_mode"]


def nav_bar() -> None:
    pages = ["Cover", "Hub", "Inputs", "Results", "Visualizations", "Scenarios"]
    cols = st.columns([1.05, 0.9, 1.0, 1.0, 1.25, 1.1, 0.95])
    for col, p in zip(cols[:6], pages):
        btn_type = "primary" if st.session_state["page"] == p else "secondary"
        col.button(
            p,
            key=f"nav_{p}",
            type=btn_type,
            width="stretch",
            on_click=_set_state,
            args=("page", p),
        )
    label = "Light" if st.session_state["dark_mode"] else "Dark"
    cols[6].button(
        f"Theme: {label}",
        key="toggle_theme",
        width="stretch",
        on_click=_toggle_theme,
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


def plotly_layout(fig: go.Figure, title: str, height: int = 330) -> go.Figure:
    tpl = "plotly_dark" if st.session_state["dark_mode"] else "plotly_white"
    fig.update_layout(
        template=tpl,
        title=dict(text=title, font=dict(size=14)),
        height=height,
        margin=dict(l=42, r=18, t=42, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


inject_styles(st.session_state["dark_mode"])

# Show compact top navigation on all pages except Cover
if st.session_state["page"] != "Cover":
    nav_bar()

page = st.session_state["page"]
cfg = get_trip_config()
vehicle_row = vehicles_df.loc[vehicles_df["name"] == st.session_state["vehicle_name"]].iloc[0]
res = compute_trip(vehicle_row, cfg)

# ---------------------------------------------------------------------------
# 1. COVER SCREEN
# ---------------------------------------------------------------------------
if page == "Cover":
    h1, h2, h3 = st.columns([1.0, 4.0, 1.0])
    with h1:
        if not safe_image(UET_LOGO, width=95):
            st.caption("UET Lahore")
    with h2:
        st.markdown(
            """
            <div style="text-align:center; padding-top:0.6rem;">
                <div class="ev-kpi-label">University of Engineering and Technology, Lahore</div>
                <div style="font-weight:700; font-size:1.05rem;">Automotive Engineering Centre &middot; 3rd Semester &middot; ICP for Data Science</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h3:
        if not safe_image(AEC_LOGO, width=95):
            st.caption("AEC UET")

    st.write("")
    c_left, c_right = st.columns([1.45, 1.0], gap="large")
    with c_left:
        st.markdown(
            """
            <div class="ev-card" style="padding:1.5rem 1.7rem;">
                <div class="ev-kpi-label">Semester Project Dashboard</div>
                <div class="ev-hero-title">
                    Interactive Python-Based Analysis &amp; Optimization of
                    <span class="ev-accent">EV Energy Consumption</span>
                    for Motorway Driving
                </div>
                <p class="ev-muted">
                    Physics-based longitudinal simulation for the <b>MG 4 Urban</b> and
                    <b>BYD Seal Dynamic</b> along the Lahore&ndash;Islamabad M-2 Motorway
                    corridor and custom highway segments, modeled on Wang et al. (2015, 2018).
                </p>
                <hr style="opacity:0.25; margin:0.9rem 0;">
                <div style="display:flex; gap:2rem; flex-wrap:wrap; font-size:0.9rem;">
                    <div><b>Muhammad Tayyab</b><br><span class="ev-muted">2025-AU-20</span></div>
                    <div><b>Muhammad Usman Javid</b><br><span class="ev-muted">2025-AU-22</span></div>
                    <div><b>Supervisor</b><br><span class="ev-muted">Prof. Usman Sheikh</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2, b3 = st.columns([1.2, 1.0, 1.0])
        b1.button(
            "Launch Dashboard Hub",
            key="cover_hub",
            type="primary",
            width="stretch",
            on_click=_set_state,
            args=("page", "Hub"),
        )
        b2.button(
            "Go Straight to Inputs",
            key="cover_inputs",
            width="stretch",
            on_click=_set_state,
            args=("page", "Inputs"),
        )
        t_lbl = "Light Mode" if st.session_state["dark_mode"] else "Dark Mode"
        b3.button(
            t_lbl,
            key="cover_theme",
            width="stretch",
            on_click=_toggle_theme,
        )

    with c_right:
        for _, vr in vehicles_df.iterrows():
            st.markdown(
                f"""
                <div class="ev-card" style="padding:0.65rem 0.9rem;">
                    <b>{vr['name']}</b> &nbsp;<span class="ev-muted">
                    {vr['battery_kwh']:.0f} kWh &middot; Cd {vr['cd']:.3f} &middot; {vr['claimed_range_km']:.0f} km range
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            img_path = ASSETS_DIR / str(vr["image_file"])
            if not safe_image(img_path, width=320):
                st.caption(f"Place `{vr['image_file']}` inside `assets/` to display vehicle photo.")

# ---------------------------------------------------------------------------
# 2. HUB SCREEN
# ---------------------------------------------------------------------------
elif page == "Hub":
    st.markdown("### Navigation Hub")
    status_badge = (
        '<span class="ev-badge-pass">FEASIBLE</span>'
        if res["feasible"]
        else '<span class="ev-badge-fail">INFEASIBLE</span>'
    )
    st.markdown(
        f"Active configuration: **{res['vehicle_name']}** &middot; **{cfg.distance_km:.0f} km** "
        f"&middot; **{cfg.speed_kmh:.0f} km/h** &middot; Initial SoC **{cfg.initial_soc_pct:.0f}%** "
        f"&nbsp;{status_badge}",
        unsafe_allow_html=True,
    )

    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        st.markdown(
            '<div class="ev-card"><b>1. Inputs &amp; Route Setup</b><br>'
            '<span class="ev-muted">Select MG 4 Urban or BYD Seal Dynamic, M-2 (375 km) or custom distance, speed, SoC, payload, wind, slope, and 1000 W heating.</span></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Inputs",
            key="hub_inputs",
            width="stretch",
            type="primary",
            on_click=_set_state,
            args=("page", "Inputs"),
        )
    with r1c2:
        st.markdown(
            '<div class="ev-card"><b>2. Results &amp; Verification</b><br>'
            '<span class="ev-muted">Inspect KPIs, resistive force and power breakdown, feasibility constraints, and live step-by-step math verification.</span></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Results",
            key="hub_results",
            width="stretch",
            on_click=_set_state,
            args=("page", "Results"),
        )

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        st.markdown(
            '<div class="ev-card"><b>3. Visualizations</b><br>'
            '<span class="ev-muted">Interactive Plotly charts: power breakdown, E₁₀₀ vs speed curve, usable range comparison, and arrival SoC vs speed.</span></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Visualizations",
            key="hub_viz",
            width="stretch",
            on_click=_set_state,
            args=("page", "Visualizations"),
        )
    with r2c2:
        st.markdown(
            '<div class="ev-card"><b>4. Scenario Comparison</b><br>'
            '<span class="ev-muted">Compare MG 4 Urban vs BYD Seal Dynamic across 7 preset driving scenarios and export results to CSV.</span></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Open Scenarios",
            key="hub_scenarios",
            width="stretch",
            on_click=_set_state,
            args=("page", "Scenarios"),
        )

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

# ---------------------------------------------------------------------------
# 3. INPUTS SCREEN
# ---------------------------------------------------------------------------
elif page == "Inputs":
    st.markdown("### Vehicle, Route & Operating Inputs")

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.button(
        "Benchmark 250 km",
        key="preset_250",
        width="stretch",
        on_click=_set_state,
        args=("distance_km", 250.0),
    )
    p2.button(
        "M-2 Lahore–Isb (375 km)",
        key="preset_375",
        width="stretch",
        on_click=_set_state,
        args=("distance_km", 375.0),
    )
    p3.button(
        "60 km/h",
        key="preset_60",
        width="stretch",
        on_click=_set_state,
        args=("speed_kmh", 60.0),
    )
    p4.button(
        "80 km/h",
        key="preset_80",
        width="stretch",
        on_click=_set_state,
        args=("speed_kmh", 80.0),
    )
    p5.button(
        "100 km/h",
        key="preset_100",
        width="stretch",
        on_click=_set_state,
        args=("speed_kmh", 100.0),
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown("**Vehicle & Trip**")
        st.session_state["vehicle_name"] = st.selectbox(
            "Vehicle Model",
            options=vehicles_df["name"].tolist(),
            index=vehicles_df["name"].tolist().index(st.session_state["vehicle_name"]),
        )
        st.session_state["distance_km"] = st.number_input(
            "Trip Distance (km)", min_value=10.0, max_value=800.0,
            value=float(st.session_state["distance_km"]), step=5.0,
        )
        st.session_state["speed_kmh"] = st.slider(
            "Cruising Speed (km/h)", min_value=40.0, max_value=140.0,
            value=float(st.session_state["speed_kmh"]), step=2.0,
        )
        st.session_state["speed_limit_kmh"] = st.number_input(
            "Motorway Speed Limit (km/h)", min_value=60.0, max_value=140.0,
            value=float(st.session_state["speed_limit_kmh"]), step=5.0,
        )

    with c2:
        st.markdown("**Battery & Constraints**")
        st.session_state["initial_soc_pct"] = st.slider(
            "Initial SoC (%)", min_value=20.0, max_value=100.0,
            value=float(st.session_state["initial_soc_pct"]), step=1.0,
        )
        st.session_state["min_soc_pct"] = st.slider(
            "Minimum Arrival SoC (%)", min_value=5.0, max_value=40.0,
            value=float(st.session_state["min_soc_pct"]), step=1.0,
        )
        st.session_state["max_time_h"] = st.number_input(
            "Max Journey Time (h)", min_value=1.0, max_value=10.0,
            value=float(st.session_state["max_time_h"]), step=0.25,
        )
        st.session_state["cabin_heating"] = st.toggle(
            "Cabin Heating (+1000 W HVAC load)",
            value=bool(st.session_state["cabin_heating"]),
        )

    with c3:
        st.markdown("**Load & Environment**")
        st.session_state["driver_mass_kg"] = st.number_input(
            "Driver Mass (kg)", min_value=40.0, max_value=150.0,
            value=float(st.session_state["driver_mass_kg"]), step=5.0,
        )
        st.session_state["passenger_mass_kg"] = st.number_input(
            "Passengers Mass (kg)", min_value=0.0, max_value=400.0,
            value=float(st.session_state["passenger_mass_kg"]), step=10.0,
        )
        st.session_state["cargo_mass_kg"] = st.number_input(
            "Cargo Mass (kg)", min_value=0.0, max_value=250.0,
            value=float(st.session_state["cargo_mass_kg"]), step=5.0,
        )
        w1, w2 = st.columns(2)
        st.session_state["headwind_kmh"] = w1.number_input(
            "Headwind (km/h)", min_value=-40.0, max_value=50.0,
            value=float(st.session_state["headwind_kmh"]), step=2.0,
            help="Positive = headwind, Negative = tailwind",
        )
        st.session_state["slope_deg"] = w2.number_input(
            "Slope (°)", min_value=-6.0, max_value=6.0,
            value=float(st.session_state["slope_deg"]), step=0.5,
        )

    # Refresh live preview with updated session state
    cfg = get_trip_config()
    vehicle_row = vehicles_df.loc[vehicles_df["name"] == st.session_state["vehicle_name"]].iloc[0]
    res = compute_trip(vehicle_row, cfg)

    st.write("")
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
    st.markdown(f"### Results & Live Math Verification — {res['vehicle_name']}")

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
        st.markdown("**Force & Power Breakdown**")
        breakdown_df = pd.DataFrame([
            {"Component": "Rolling Resistance", "Force (N)": round(res["f_roll_n"], 2), "Power (kW)": round(res["p_roll_w"] / 1000, 3)},
            {"Component": "Aerodynamic Drag", "Force (N)": round(res["f_aero_n"], 2), "Power (kW)": round(res["p_aero_w"] / 1000, 3)},
            {"Component": "Road Grade", "Force (N)": round(res["f_grade_n"], 2), "Power (kW)": round(res["p_grade_w"] / 1000, 3)},
            {"Component": "Total Traction (Wheel)", "Force (N)": round(res["f_total_n"], 2), "Power (kW)": round(res["p_wheel_w"] / 1000, 3)},
            {"Component": "Drivetrain Input (Battery)", "Force (N)": None, "Power (kW)": round(res["p_traction_bat_w"] / 1000, 3)},
            {"Component": "Auxiliary + HVAC", "Force (N)": None, "Power (kW)": round(res["p_aux_w"] / 1000, 3)},
            {"Component": "Total Battery Power", "Force (N)": None, "Power (kW)": round(res["p_bat_w"] / 1000, 3)},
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
    st.markdown("### Interactive Performance Visualizations")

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
        st.plotly_chart(plotly_layout(fig_e, "Specific Energy Consumption (E₁₀₀) vs Speed", 300), width="stretch")

    with col2:
        fig_soc = go.Figure()
        for name, sw in sweeps.items():
            fig_soc.add_trace(go.Scatter(x=sw["speed_kmh"], y=sw["arrival_soc_pct"], mode="lines", name=name, line=dict(width=2.6)))
        fig_soc.add_hline(y=cfg.min_soc_pct, line_dash="dash", line_color="#EF4444", annotation_text=f"Min SoC {cfg.min_soc_pct:.0f}%")
        fig_soc.add_vline(x=cfg.speed_limit_kmh, line_dash="dot", line_color="#EF4444")
        fig_soc.update_xaxes(title="Speed (km/h)")
        fig_soc.update_yaxes(title="Arrival SoC (%)")
        st.plotly_chart(plotly_layout(fig_soc, f"Arrival SoC vs Speed ({cfg.distance_km:.0f} km Trip)", 300), width="stretch")

    col3, col4 = st.columns(2, gap="medium")
    with col3:
        labels = ["Rolling", "Aero Drag", "Grade", "Aux + HVAC"]
        vals = [res["p_roll_w"] / 1000, res["p_aero_w"] / 1000, res["p_grade_w"] / 1000, res["p_aux_w"] / 1000]
        colors = ["#0F766E", "#2563EB", "#D97706", "#7C3AED"]
        fig_p = go.Figure(go.Bar(x=labels, y=vals, marker_color=colors, text=[f"{v:.2f} kW" for v in vals], textposition="auto"))
        fig_p.update_yaxes(title="Power (kW)")
        st.plotly_chart(plotly_layout(fig_p, f"Power Demand Breakdown — {res['vehicle_name']} ({cfg.speed_kmh:.0f} km/h)", 260), width="stretch")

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
        st.plotly_chart(plotly_layout(fig_cmp, "Usable Range vs Trip Distance", 260), width="stretch")

# ---------------------------------------------------------------------------
# 6. SCENARIOS SCREEN
# ---------------------------------------------------------------------------
elif page == "Scenarios":
    st.markdown(f"### Motorway Scenario Comparison ({cfg.distance_km:.0f} km, {cfg.initial_soc_pct:.0f}% Initial SoC)")

    scen_df = build_scenarios(vehicles_df, cfg)

    c_chart, c_tbl = st.columns([1.05, 1.25], gap="medium")
    with c_chart:
        fig_sc = go.Figure()
        for name in vehicles_df["name"].tolist():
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