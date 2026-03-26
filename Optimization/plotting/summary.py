"""Performance summary table — three flight conditions per mission leg.

Outbound (full weight, payload carried):
    Stall Speed  — minimum level-flight speed
    Cruise Speed — required outbound speed (mission constraint, 80 kt)
    Max Speed    — fastest speed where P_avail ≥ P_req at outbound weight

Inbound (no payload):
    Stall Speed      — recomputed for inbound weight (V_stall ∝ √W)
    Max Range Speed  — velocity that maximises η_prop × L/D
    Max Speed        — same as outbound (conservative; true inbound max is slightly higher)
"""

import copy
import math
from typing import Optional, Tuple

import pandas as pd

from config.inputs import SET_INPUTS, WATER_BOTTLE_MASS_KG, BEACON_MASS_KG
from core.aircraft import init_velocity_arrays
from core.pipeline import run_velocity_sweep

COLUMN_ORDER = [
    "Condition",
    "V (m/s)",
    "CL",
    "CDp",
    "CDi",
    "CDtotal",
    "L/D",
    "Drag (N)",
    "Preq (W)",
    "Pavail (W)",
    "eta_prop",
    "Excess Pwr (W)",
    "ROC (m/s)",
    "gamma (deg)",
    "Range (km)",
]


def _evaluate_at_velocity(
    ac: dict, velocity: float, set_inputs: dict, weight_override_kg: Optional[float] = None
) -> dict:
    """Evaluate aircraft at a single velocity. Optional weight_override_kg for inbound (no payload)."""
    ac_copy = copy.deepcopy(ac)
    ac_copy["aero"] = init_velocity_arrays(1)
    ac_copy["trim"] = {"delta_e": [0.0], "alpha_trim": [0.0]}
    ac_copy["drag"] = init_velocity_arrays(1)
    ac_copy["propulsion"] = {"eta_prop": [0.0], "PA": [0.0]}
    ac_copy["performance"] = dict(ac.get("performance", {}))

    if weight_override_kg is not None:
        ac_copy["weight"] = dict(ac_copy["weight"])
        ac_copy["weight"]["total_weight"] = weight_override_kg

    run_velocity_sweep(ac_copy, [velocity], set_inputs)

    propeller_efficiency = ac_copy["propulsion"]["eta_prop"][0]
    power_available = ac_copy["propulsion"]["PA"][0]

    gravity = set_inputs["environment"]["gravity_ms2"]
    weight_used = ac_copy["weight"]["total_weight"] * gravity
    density = set_inputs["environment"]["density_kgm3"]
    reference_area = ac_copy["geometry"]["S_ref"]

    lift_coefficient = ac_copy["aero"]["CL"][0]
    parasite_drag = ac_copy["drag"]["CD_0"][0]
    induced_drag_wing = ac_copy["drag"]["CDi_w"][0]
    induced_drag_tail = ac_copy["drag"]["CDi_t"][0]
    horizontal_tail_area = ac_copy["inputs"]["S_t"]
    wing_area = ac_copy["inputs"]["S_w"]
    induced_drag_total = induced_drag_wing + (horizontal_tail_area / wing_area) * induced_drag_tail
    total_drag = ac_copy["drag"]["CD_total"][0]

    dynamic_pressure = 0.5 * density * velocity * velocity
    drag_force = dynamic_pressure * reference_area * total_drag if reference_area > 0 else 0.0
    power_required = drag_force * velocity
    excess_power = power_available - power_required
    rate_of_climb = excess_power / weight_used if weight_used > 0 else 0.0

    roc_over_velocity = rate_of_climb / velocity if velocity > 0 else 0.0
    roc_over_velocity = max(-1.0, min(1.0, roc_over_velocity))
    climb_angle_deg = math.degrees(math.asin(roc_over_velocity))

    lift_drag_ratio = lift_coefficient / total_drag if total_drag > 0 else 0.0

    engine = ac_copy["inputs"].get("engine", {})
    assert engine.get("type") == "electric", "Only electric propulsion is supported."
    motor_efficiency = engine.get("motor_efficiency", 0.9)
    battery_mass = ac_copy["inputs"].get("battery_mass_kg", 1.0)
    specific_energy_Whkg = engine.get("battery_specific_energy_Whkg", 200.0)
    energy_total_Wh = battery_mass * specific_energy_Whkg
    power_electric = (
        power_required / (propeller_efficiency * motor_efficiency)
        if (propeller_efficiency * motor_efficiency) > 0
        else 1e6
    )
    endurance_hr = energy_total_Wh / power_electric if power_electric > 0 else 0.0
    range_km = velocity * endurance_hr * 3.6

    return {
        "V (m/s)": round(velocity, 2),
        "CL": round(lift_coefficient, 4),
        "CDp": round(parasite_drag, 4),
        "CDi": round(induced_drag_total, 4),
        "CDtotal": round(total_drag, 4),
        "L/D": round(lift_drag_ratio, 4),
        "Drag (N)": round(drag_force, 2),
        "Preq (W)": round(power_required, 2),
        "Pavail (W)": round(power_available, 2),
        "eta_prop": round(propeller_efficiency, 4),
        "Excess Pwr (W)": round(excess_power, 2),
        "ROC (m/s)": round(rate_of_climb, 4),
        "gamma (deg)": round(climb_angle_deg, 2),
        "Range (km)": round(range_km, 2),
    }


def _get_outbound_conditions(ac: dict, set_inputs: dict) -> list:
    """Three conditions for the outbound leg (full weight, payload on board).

    Cruise Speed = outbound_velocity_constraint_ms — the speed the aircraft must
    sustain for the outbound mission leg, NOT min-power or max-range speed.
    """
    perf = ac.get("performance", {})
    req = ac.get("requirements", {})

    stall_speed = perf.get("stall_speed", 0.0)
    cruise_velocity = req.get("outbound_velocity_constraint_ms", 80 * 0.44704)
    max_speed = perf.get("max_speed", 0.0)

    return [
        ("Stall Speed",  max(stall_speed, 1.0)),
        ("Cruise Speed", max(cruise_velocity, 1.0)),
        ("Max Speed",    max(max_speed, 1.0)),
    ]


def _get_inbound_conditions(ac: dict, set_inputs: dict, inbound_weight_kg: float) -> list:
    """Three conditions for the inbound leg (payload removed).

    Stall speed is rescaled for the lighter inbound weight:
        V_stall_in = V_stall_out × √(W_in / W_out)
    since stall speed scales with √(W/S) at fixed S and CL_max.

    Max Range Speed = max_range_velocity from the optimizer (velocity maximising
    η_prop × L/D).
    """
    perf = ac.get("performance", {})
    w_out = ac["weight"]["total_weight"]
    stall_speed_full = perf.get("stall_speed", 0.0)

    if w_out > 0 and stall_speed_full > 0:
        stall_speed_inbound = stall_speed_full * math.sqrt(inbound_weight_kg / w_out)
    else:
        stall_speed_inbound = stall_speed_full

    max_range_velocity = perf.get("max_range_velocity", 0.0)
    max_speed = perf.get("max_speed", 0.0)

    return [
        ("Stall Speed",      max(stall_speed_inbound, 1.0)),
        ("Max Range Speed",  max(max_range_velocity, 1.0)),
        ("Max Speed",        max(max_speed, 1.0)),
    ]


def build_performance_tables(
    best_aircraft: Optional[dict],
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Build performance tables for outbound (with payload) and inbound (no payload).

    Outbound conditions: Stall Speed, Cruise Speed, Max Speed.
    Inbound conditions:  Stall Speed (rescaled for lighter weight), Max Range Speed, Max Speed.

    Each leg uses its own set of velocities so that the reported flight conditions are
    physically meaningful for that leg's weight.

    Returns (df_outbound, df_inbound) or (None, None).
    """
    if best_aircraft is None:
        return None, None

    set_inputs = SET_INPUTS
    payload_weight_kg = WATER_BOTTLE_MASS_KG + BEACON_MASS_KG
    total_weight_kg = best_aircraft["weight"]["total_weight"]
    inbound_weight_kg = max(total_weight_kg - payload_weight_kg, 0.1)

    outbound_conditions = _get_outbound_conditions(best_aircraft, set_inputs)
    inbound_conditions = _get_inbound_conditions(best_aircraft, set_inputs, inbound_weight_kg)

    rows_outbound = []
    for condition_name, velocity in outbound_conditions:
        row = _evaluate_at_velocity(best_aircraft, velocity, set_inputs, weight_override_kg=None)
        row["Condition"] = condition_name
        rows_outbound.append(row)

    rows_inbound = []
    for condition_name, velocity in inbound_conditions:
        row = _evaluate_at_velocity(
            best_aircraft, velocity, set_inputs, weight_override_kg=inbound_weight_kg
        )
        row["Condition"] = condition_name
        rows_inbound.append(row)

    df_outbound = pd.DataFrame(rows_outbound)[COLUMN_ORDER]
    df_inbound = pd.DataFrame(rows_inbound)[COLUMN_ORDER]
    return df_outbound, df_inbound


def build_performance_table(best_aircraft: Optional[dict]) -> Optional[pd.DataFrame]:
    """Build outbound performance table (backward compatible). Returns DataFrame or None."""
    df_out, _ = build_performance_tables(best_aircraft)
    return df_out
