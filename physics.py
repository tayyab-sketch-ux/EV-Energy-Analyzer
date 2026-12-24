"""
physics.py — Steady-state longitudinal EV energy consumption engine.

References:
- Wang, J., Besselink, I., & Nijmeijer, H. (2018). Battery electric vehicle
  energy consumption prediction for a trip based on route information.
  Proceedings of the Institution of Mechanical Engineers, Part D: Journal of
  Automobile Engineering, 232(11). DOI: 10.1177/0954407017729938
- Wang, J., Besselink, I., & Nijmeijer, H. (2015). Electric vehicle energy
  consumption modelling and prediction based on road information.
  World Electric Vehicle Journal, 7(3), 447-458. DOI: 10.3390/wevj7030447
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

AIR_DENSITY_KG_M3 = 1.2
GRAVITY_M_S2 = 9.81


@dataclass(frozen=True)
class TripConfig:
    distance_km: float = 250.0
    speed_kmh: float = 100.0
    initial_soc_pct: float = 80.0
    min_soc_pct: float = 10.0
    max_time_h: float = 4.0
    speed_limit_kmh: float = 120.0
    driver_mass_kg: float = 75.0
    passenger_mass_kg: float = 0.0
    cargo_mass_kg: float = 0.0
    headwind_kmh: float = 0.0
    slope_deg: float = 0.0
    hvac_power_w: float = 0.0
    air_density_kg_m3: float = AIR_DENSITY_KG_M3
    gravity_m_s2: float = GRAVITY_M_S2
    regen_efficiency: float = 0.70


def load_vehicles(csv_path: str | Path = "vehicles.csv") -> pd.DataFrame:
    return pd.read_csv(csv_path)


def compute_trip(vehicle: pd.Series | Dict[str, float], cfg: TripConfig) -> Dict[str, float | bool | str]:
    """Compute steady-state longitudinal forces, power, energy, range, and feasibility."""
    v_ms = cfg.speed_kmh / 3.6
    vw_ms = cfg.headwind_kmh / 3.6
    v_rel = v_ms + vw_ms
    theta_rad = math.radians(cfg.slope_deg)

    curb_mass = float(vehicle["curb_mass_kg"])
    total_mass = curb_mass + cfg.driver_mass_kg + cfg.passenger_mass_kg + cfg.cargo_mass_kg
    crr = float(vehicle["crr"])
    cd = float(vehicle["cd"])
    frontal_area = float(vehicle["frontal_area_m2"])
    eta_dt = float(vehicle["drivetrain_eff"])
    battery_kwh = float(vehicle["battery_kwh"])
    aux_base_w = float(vehicle["aux_base_w"])

    # Resistive forces (N)
    f_roll = crr * total_mass * cfg.gravity_m_s2 * math.cos(theta_rad)
    f_aero = 0.5 * cfg.air_density_kg_m3 * cd * frontal_area * v_rel * abs(v_rel)
    f_grade = total_mass * cfg.gravity_m_s2 * math.sin(theta_rad)
    f_total = f_roll + f_aero + f_grade

    # Power (W)
    p_roll_w = f_roll * v_ms
    p_aero_w = f_aero * v_ms
    p_grade_w = f_grade * v_ms
    p_wheel_w = f_total * v_ms
    p_aux_w = aux_base_w + cfg.hvac_power_w

    if p_wheel_w >= 0.0:
        p_traction_bat_w = p_wheel_w / eta_dt
    else:
        p_traction_bat_w = p_wheel_w * cfg.regen_efficiency

    p_bat_w = p_traction_bat_w + p_aux_w

    # Trip time, energy, consumption, SoC, range
    trip_time_h = cfg.distance_km / cfg.speed_kmh
    trip_energy_kwh = (p_bat_w / 1000.0) * trip_time_h
    e_100_kwh = (trip_energy_kwh / cfg.distance_km) * 100.0

    soc_used_pct = (trip_energy_kwh / battery_kwh) * 100.0
    arrival_soc_pct = cfg.initial_soc_pct - soc_used_pct

    usable_energy_kwh = max(0.0, (cfg.initial_soc_pct - cfg.min_soc_pct) / 100.0 * battery_kwh)
    if e_100_kwh > 0:
        est_range_usable_km = (usable_energy_kwh / e_100_kwh) * 100.0
        est_range_full_km = (battery_kwh / e_100_kwh) * 100.0
    else:
        est_range_usable_km = float("inf")
        est_range_full_km = float("inf")

    # Feasibility checks
    soc_ok = arrival_soc_pct >= cfg.min_soc_pct
    time_ok = trip_time_h <= cfg.max_time_h
    speed_ok = cfg.speed_kmh <= cfg.speed_limit_kmh
    feasible = bool(soc_ok and time_ok and speed_ok)

    return {
        "vehicle_name": str(vehicle["name"]),
        "battery_kwh": battery_kwh,
        "curb_mass_kg": curb_mass,
        "total_mass_kg": total_mass,
        "cd": cd,
        "frontal_area_m2": frontal_area,
        "crr": crr,
        "drivetrain_eff": eta_dt,
        "aux_base_w": aux_base_w,
        "speed_kmh": cfg.speed_kmh,
        "speed_ms": v_ms,
        "v_rel_ms": v_rel,
        "f_roll_n": f_roll,
        "f_aero_n": f_aero,
        "f_grade_n": f_grade,
        "f_total_n": f_total,
        "p_roll_w": p_roll_w,
        "p_aero_w": p_aero_w,
        "p_grade_w": p_grade_w,
        "p_wheel_w": p_wheel_w,
        "p_aux_w": p_aux_w,
        "p_traction_bat_w": p_traction_bat_w,
        "p_bat_w": p_bat_w,
        "trip_time_h": trip_time_h,
        "trip_energy_kwh": trip_energy_kwh,
        "e_100_kwh": e_100_kwh,
        "soc_used_pct": soc_used_pct,
        "arrival_soc_pct": arrival_soc_pct,
        "usable_energy_kwh": usable_energy_kwh,
        "est_range_usable_km": est_range_usable_km,
        "est_range_full_km": est_range_full_km,
        "soc_ok": bool(soc_ok),
        "time_ok": bool(time_ok),
        "speed_ok": bool(speed_ok),
        "feasible": feasible,
    }


def speed_sweep(
    vehicle: pd.Series | Dict[str, float],
    base_cfg: TripConfig,
    v_min_kmh: int = 50,
    v_max_kmh: int = 130,
    step_kmh: int = 2,
) -> pd.DataFrame:
    """Evaluate trip metrics across constant cruising speeds."""
    rows: List[Dict[str, float | bool | str]] = []
    for spd in np.arange(v_min_kmh, v_max_kmh + 1, step_kmh):
        cfg = TripConfig(
            distance_km=base_cfg.distance_km,
            speed_kmh=float(spd),
            initial_soc_pct=base_cfg.initial_soc_pct,
            min_soc_pct=base_cfg.min_soc_pct,
            max_time_h=base_cfg.max_time_h,
            speed_limit_kmh=base_cfg.speed_limit_kmh,
            driver_mass_kg=base_cfg.driver_mass_kg,
            passenger_mass_kg=base_cfg.passenger_mass_kg,
            cargo_mass_kg=base_cfg.cargo_mass_kg,
            headwind_kmh=base_cfg.headwind_kmh,
            slope_deg=base_cfg.slope_deg,
            hvac_power_w=base_cfg.hvac_power_w,
            air_density_kg_m3=base_cfg.air_density_kg_m3,
            gravity_m_s2=base_cfg.gravity_m_s2,
            regen_efficiency=base_cfg.regen_efficiency,
        )
        rows.append(compute_trip(vehicle, cfg))
    return pd.DataFrame(rows)


def find_optimal_speed(sweep_df: pd.DataFrame) -> Dict[str, float | bool | str] | None:
    """Return the lowest E_100 feasible point, or None if no speed satisfies all constraints."""
    feas = sweep_df[sweep_df["feasible"]]
    if feas.empty:
        return None
    best_idx = feas["e_100_kwh"].idxmin()
    return feas.loc[best_idx].to_dict()


def build_scenarios(vehicles_df: pd.DataFrame, base_cfg: TripConfig) -> pd.DataFrame:
    """Compare preset motorway driving scenarios for all vehicles in vehicles_df."""
    presets = [
        ("Eco Cruise (60 km/h)", 60.0, 0.0, 0.0, 0.0, 0.0),
        ("Moderate (80 km/h)", 80.0, 0.0, 0.0, 0.0, 0.0),
        ("Motorway (100 km/h)", 100.0, 0.0, 0.0, 0.0, 0.0),
        ("Express (120 km/h)", 120.0, 0.0, 0.0, 0.0, 0.0),
        ("Winter Heating (+1000 W)", 100.0, 0.0, 0.0, 0.0, 1000.0),
        ("Headwind (20 km/h)", 100.0, 20.0, 0.0, 0.0, 0.0),
        ("Full Load (4 Pax + 60 kg)", 100.0, 0.0, 225.0, 60.0, 0.0),
    ]
    rows: List[Dict[str, float | bool | str]] = []
    for label, spd, wind, pax, cargo, hvac in presets:
        cfg = TripConfig(
            distance_km=base_cfg.distance_km,
            speed_kmh=spd,
            initial_soc_pct=base_cfg.initial_soc_pct,
            min_soc_pct=base_cfg.min_soc_pct,
            max_time_h=base_cfg.max_time_h,
            speed_limit_kmh=base_cfg.speed_limit_kmh,
            driver_mass_kg=base_cfg.driver_mass_kg,
            passenger_mass_kg=pax,
            cargo_mass_kg=cargo,
            headwind_kmh=wind,
            slope_deg=base_cfg.slope_deg,
            hvac_power_w=hvac,
        )
        for _, v in vehicles_df.iterrows():
            res = compute_trip(v, cfg)
            rows.append({
                "Scenario": label,
                "Vehicle": res["vehicle_name"],
                "Speed (km/h)": spd,
                "E_100 (kWh/100 km)": round(float(res["e_100_kwh"]), 2),
                "Trip Energy (kWh)": round(float(res["trip_energy_kwh"]), 2),
                "Arrival SoC (%)": round(float(res["arrival_soc_pct"]), 1),
                "Time (h)": round(float(res["trip_time_h"]), 2),
                "Usable Range (km)": round(float(res["est_range_usable_km"]), 1),
                "Status": "PASS" if res["feasible"] else "FAIL",
            })
    return pd.DataFrame(rows)