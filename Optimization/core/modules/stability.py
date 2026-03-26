"""Stability module — neutral point, static margin, and derivatives."""

import math
from typing import Dict, List, Tuple

from utils import ensure_real
from config.inputs import WATER_BOTTLE_MASS_KG, BEACON_MASS_KG
from .weight import compute_cg_from_weights, _get_component_locations


def compute_aircraft_inertia(ac: dict) -> dict:
    """Estimate mass moments of inertia [kg·m²] using a uniform-stick model."""
    geom = ac["geometry"]
    weight = ac["weight"]

    mass = ensure_real(weight["total_weight"])
    wing_span = ensure_real(geom["b"])
    mean_chord = ensure_real(geom["c_bar"])
    horizontal_tail_arm = ensure_real(geom["l_t"])

    inertia_xx = (1 / 12) * mass * wing_span**2
    inertia_yy = (1 / 12) * mass * (horizontal_tail_arm + mean_chord) ** 2
    inertia_zz = (1 / 12) * mass * wing_span**2
    inertia_xz = 0.0

    return {
        "I_xx": ensure_real(inertia_xx),
        "I_yy": ensure_real(inertia_yy),
        "I_zz": ensure_real(inertia_zz),
        "I_xz": ensure_real(inertia_xz),
    }


def compute_stability_derivatives(ac: dict, set_inputs: dict) -> None:
    """Compute stability derivatives per lecture equations. Populates ac.stability_derivatives."""
    inp = ac["inputs"]
    geom = ac["geometry"]
    weight = ac["weight"]
    stability = ac["stability"]
    perf = ac.get("performance", {})

    aero = set_inputs["aerodynamics"]
    tail_efficiency = aero.get("tail_efficiency", 0.95)
    downwash_slope = aero.get("d_eps_d_alpha", 0.4)
    elevator_effectiveness = aero.get("elevator_effectiveness", 0.5)
    rudder_effectiveness = aero.get("rudder_effectiveness", 0.5)
    oswald_efficiency = aero.get("oswald_efficiency", 0.85)
    dihedral_rad = aero.get("dihedral_rad", 0.0)
    aileron_area_ratio = aero.get("aileron_area_ratio", 0.06)
    aileron_span_ratio = aero.get("aileron_span_ratio", 0.15)
    roll_control_effectiveness = aero.get("CL_delta_a", 0.15)

    wing_area = max(1e-10, ensure_real(inp["S_w"]))
    wing_span = ensure_real(geom["b"])
    mean_chord = max(1e-10, ensure_real(geom["c_bar"]))
    vertical_tail_area = ensure_real(inp["S_v"])
    horizontal_tail_area = ensure_real(inp["S_t"])
    horizontal_tail_arm = ensure_real(geom["l_t"])
    vertical_tail_arm = ensure_real(geom.get("l_v", inp.get("l_v", 0.8)))
    horizontal_tail_volume_ratio = ensure_real(geom["V_H"])
    vertical_tail_volume_ratio = ensure_real(
        geom.get("V_V", (vertical_tail_area * vertical_tail_arm) / (wing_area * wing_span) if wing_area > 0 and wing_span > 0 else 0.0)
    )

    aspect_ratio = ensure_real(inp["AR"])
    horizontal_tail_ar = ensure_real(inp["AR_t"])
    vertical_tail_ar = ensure_real(inp["AR_v"])
    sweep_rad = ensure_real(inp.get("sweep", 0.0))
    taper_ratio = ensure_real(inp.get("taper_ratio", 0.7))

    a0 = stability.get("a_w") or ac["airfoil"].get("a0_per_rad", 2 * math.pi)
    ar_safe = max(0.01, aspect_ratio)
    ar_t_safe = max(0.01, horizontal_tail_ar)
    ar_v_safe = max(0.01, vertical_tail_ar) if vertical_tail_ar > 0 else 0.01
    wing_lift_slope = stability.get("a_w", a0 / (1 + a0 / (math.pi * ar_safe * oswald_efficiency)))
    tail_lift_slope = stability.get("a_t", a0 / (1 + a0 / (math.pi * ar_t_safe * oswald_efficiency)))
    vertical_tail_lift_slope = (
        a0 / (1 + a0 / (math.pi * ar_v_safe * oswald_efficiency))
        if vertical_tail_ar > 0
        else 0.0
    )

    wing_lift_slope_alpha = wing_lift_slope
    tail_lift_slope_alpha = tail_lift_slope
    vertical_tail_sideforce_slope = vertical_tail_lift_slope

    mass = ensure_real(weight["total_weight"])

    # Longitudinal derivatives
    lift_pitch_rate = 2 * tail_efficiency * horizontal_tail_volume_ratio * tail_lift_slope_alpha
    lift_alpha_dot = 2 * tail_efficiency * horizontal_tail_volume_ratio * tail_lift_slope_alpha * downwash_slope
    moment_pitch_rate = (
        -2 * tail_efficiency * horizontal_tail_volume_ratio * tail_lift_slope_alpha * (horizontal_tail_arm / mean_chord)
        if mean_chord > 0
        else 0.0
    )
    moment_alpha_dot = (
        -2 * tail_efficiency * horizontal_tail_volume_ratio * tail_lift_slope_alpha * (horizontal_tail_arm / mean_chord) * downwash_slope
        if mean_chord > 0
        else 0.0
    )

    # Lateral-directional — side force
    sideforce_beta = (
        -tail_efficiency * vertical_tail_sideforce_slope * (vertical_tail_area / wing_area)
        if wing_area > 0
        else 0.0
    )
    # CY_dr: positive rudder deflection (right) → positive sideforce (starboard)
    sideforce_rudder = (
        tail_efficiency * vertical_tail_sideforce_slope * (vertical_tail_area / wing_area) * rudder_effectiveness
        if wing_area > 0
        else 0.0
    )

    # Roll
    roll_beta = -(wing_lift_slope_alpha / 4) * dihedral_rad - (wing_lift_slope_alpha / 4) * sweep_rad
    # Cl_p: nondimensional ∂Cl/∂(pb/2V). Wing: -a_w/12 * (1+3λ)/(1+λ) per tapered-wing formula
    taper_lam = max(0.01, min(0.99, taper_ratio))
    roll_damping = -(wing_lift_slope_alpha / 12) * (1 + 3 * taper_lam) / (1 + taper_lam)
    # Cl_r: wing contribution ≈ (CL/4)*(1+3λ)/(1+λ). Use nominal CL=0.5 for cruise.
    nominal_cl = 0.5
    roll_yaw_coupling = (nominal_cl / 4) * (1 + 3 * taper_lam) / (1 + taper_lam)
    roll_aileron = roll_control_effectiveness * aileron_area_ratio * aileron_span_ratio
    roll_rudder = roll_beta * (sideforce_rudder / sideforce_beta) if abs(sideforce_beta) > 1e-10 else 0.0

    # Yaw
    yaw_beta = tail_efficiency * vertical_tail_sideforce_slope * vertical_tail_volume_ratio
    yaw_damping = -2 * tail_efficiency * vertical_tail_volume_ratio * vertical_tail_sideforce_slope
    yaw_roll_coupling = 0.1 * roll_damping  # Cn_p < 0 (adverse yaw)
    yaw_aileron = 0.05 * roll_aileron       # Pioneer: Cn_da > 0
    yaw_rudder = -tail_efficiency * vertical_tail_volume_ratio * vertical_tail_sideforce_slope * rudder_effectiveness  # Pioneer: Cn_dr < 0

    inertia = compute_aircraft_inertia(ac)

    # Export in Pioneer convention: Cl_da<0, Cl_dr<0, Cn_da>0, Cn_dr<0
    ac["stability_derivatives"] = {
        "CY_beta": ensure_real(sideforce_beta),
        "CY_dr": ensure_real(sideforce_rudder),
        "Cl_beta": ensure_real(roll_beta),
        "Cl_p": ensure_real(roll_damping),
        "Cl_r": ensure_real(roll_yaw_coupling),
        "Cl_da": ensure_real(-roll_aileron),
        "Cl_dr": ensure_real(-roll_rudder),
        "Cn_beta": ensure_real(yaw_beta),
        "Cn_p": ensure_real(yaw_roll_coupling),
        "Cn_r": ensure_real(yaw_damping),
        "Cn_da": ensure_real(yaw_aileron),
        "Cn_dr": ensure_real(yaw_rudder),
        "CL_adot": ensure_real(lift_alpha_dot),
        "CL_q": ensure_real(lift_pitch_rate),
        "Cm_adot": ensure_real(moment_alpha_dot),
        "Cm_q": ensure_real(moment_pitch_rate),
        "I_xx": inertia["I_xx"],
        "I_yy": inertia["I_yy"],
        "I_zz": inertia["I_zz"],
        "I_xz": inertia["I_xz"],
    }


def _build_loading_states(ac: dict, set_inputs: dict) -> List[Tuple[str, dict]]:
    """
    Build required electric loading states.
    Returns list of (state_name, component_weights_override).
    Override contains payload and battery terms; base weights come from ac["weight"]["component_weights"].
    """
    return [
        (
            "payload_both_battery_full",
            {
                "water_bottle_payload": ensure_real(WATER_BOTTLE_MASS_KG),
                "beacon_payload": ensure_real(BEACON_MASS_KG),
            },
        ),
        (
            "payload_beacon_only_battery_full",
            {
                "water_bottle_payload": 0.0,
                "beacon_payload": ensure_real(BEACON_MASS_KG),
            },
        ),
        (
            "payload_empty_battery_full",
            {
                "water_bottle_payload": 0.0,
                "beacon_payload": 0.0,
            },
        ),
    ]


def _evaluate_one_loading_state(
    state_name: str,
    override: dict,
    base_weights: dict,
    locations: dict,
    neutral_point: float,
    wing_leading_edge: float,
    mean_chord: float,
    sm_lower: float,
    sm_upper: float,
) -> dict:
    """Evaluate one loading state: CG, static margin, pass/fail."""
    weights = dict(base_weights)
    weights.update(override)
    cg_m, total_weight = compute_cg_from_weights(weights, locations)
    if total_weight <= 0 or mean_chord <= 0:
        cg_frac = 0.25
        static_margin = 0.0
    else:
        cg_frac = (cg_m - wing_leading_edge) / mean_chord
        # Positions are in wing-MAC fractions from wing LE; allow range beyond [0,1].
        cg_frac = max(-2.0, min(20.0, ensure_real(cg_frac)))
        static_margin = ensure_real(neutral_point - cg_frac)
    passed = sm_lower <= static_margin <= sm_upper
    return {
        "payload_on": (override.get("water_bottle_payload", 0) + override.get("beacon_payload", 0)) > 0,
        "water_bottle_on": override.get("water_bottle_payload", 0) > 0,
        "beacon_on": override.get("beacon_payload", 0) > 0,
        "battery_full": True,
        "total_weight": total_weight,
        "cg_location": cg_m,
        "neutral_point": neutral_point,
        "static_margin": static_margin,
        "pass": passed,
    }


def run_stability_module(ac: dict, set_inputs: dict) -> None:
    """Compute neutral point, static margin, and trim derivatives."""
    inp = ac["inputs"]
    geom = ac["geometry"]
    airfoil = ac["airfoil"]
    weight = ac["weight"]
    stability = ac["stability"]

    wing_area = max(1e-10, ensure_real(inp["S_w"]))
    horizontal_tail_area = ensure_real(inp["S_t"])
    aspect_ratio = inp["AR"]
    horizontal_tail_ar = inp["AR_t"]
    horizontal_tail_arm = geom["l_t"]
    mean_chord = geom["c_bar"]
    horizontal_tail_volume_ratio = geom["V_H"]

    downwash_factor = set_inputs["aerodynamics"]["downwash_factor"]
    oswald_efficiency = set_inputs["aerodynamics"]["oswald_efficiency"]
    elevator_effectiveness = set_inputs["aerodynamics"]["elevator_effectiveness"]

    airfoil_lift_slope = airfoil["a0_per_rad"]
    moment_at_ac = airfoil["Cm_ac"]

    # Nondimensional positions measured from wing LE, normalised by c_bar.
    # h_ac_w = 0.25 (quarter-chord); h_ac_t = h_ac_w + l_t/c_bar.
    h_ac_w = 0.25
    h_ac_t = h_ac_w + horizontal_tail_arm / mean_chord if mean_chord > 0 else h_ac_w

    tail_lift_slope = airfoil_lift_slope / (1 + airfoil_lift_slope / (math.pi * max(0.01, horizontal_tail_ar) * oswald_efficiency))
    wing_lift_slope = airfoil_lift_slope / (1 + airfoil_lift_slope / (math.pi * max(0.01, aspect_ratio) * oswald_efficiency))

    lift_ratio = (
        (tail_lift_slope / wing_lift_slope) * (1 - downwash_factor)
        if abs(wing_lift_slope) >= 1e-10
        else 0.0
    )
    tail_factor = (horizontal_tail_area / wing_area) * lift_ratio

    # Neutral point: h_n = (h_ac_w + h_ac_t * tail_factor) / (1 + tail_factor)
    denominator = ensure_real(1.0 + tail_factor)
    if denominator > 1e-10:
        neutral_point = ensure_real((h_ac_w + h_ac_t * tail_factor) / denominator)
    else:
        neutral_point = h_ac_w

    # All NP/CG/SM in fractions of c_bar measured from wing LE.
    # h_wing is the wing AC, so LE = h_wing - 0.25*c_bar.
    wing_leading_edge = inp["h_wing"] - 0.25 * mean_chord
    cg_location = (ensure_real(weight["CG_location"]) - wing_leading_edge) / mean_chord if mean_chord > 0 else h_ac_w
    cg_location = max(-2.0, min(20.0, ensure_real(cg_location)))

    static_margin = ensure_real(neutral_point - cg_location)

    total_lift_slope = wing_lift_slope + tail_lift_slope * (horizontal_tail_area / wing_area) * (1 - downwash_factor)
    moment_slope = total_lift_slope * (cg_location - neutral_point)
    elevator_lift_effectiveness = tail_lift_slope * (horizontal_tail_area / wing_area) * elevator_effectiveness
    elevator_moment_effectiveness = -tail_lift_slope * horizontal_tail_volume_ratio * elevator_effectiveness
    tail_incidence = ac["inputs"]["incidence_angle"]
    moment_coefficient_0 = moment_at_ac + horizontal_tail_volume_ratio * tail_lift_slope * tail_incidence

    stability["neutral_point"] = ensure_real(neutral_point)
    stability["Cm_alpha"] = moment_slope
    stability["CL_alpha"] = total_lift_slope
    stability["Cm_delta_e"] = elevator_moment_effectiveness
    stability["CL_delta_e"] = elevator_lift_effectiveness
    stability["Cm_0"] = moment_coefficient_0
    stability["a_w"] = wing_lift_slope
    stability["a_t"] = tail_lift_slope

    # Multi-state loading evaluation
    sm_lower = set_inputs["mission"]["static_margin_lower"]
    sm_upper = set_inputs["mission"]["static_margin_upper"]
    locations = _get_component_locations(inp)
    base_weights = ac["weight"]["component_weights"]

    loading_states: Dict[str, dict] = {}
    for state_name, override in _build_loading_states(ac, set_inputs):
        state_result = _evaluate_one_loading_state(
            state_name,
            override,
            base_weights,
            locations,
            neutral_point,
            wing_leading_edge,
            mean_chord,
            sm_lower,
            sm_upper,
        )
        loading_states[state_name] = state_result

    sm_values = [s["static_margin"] for s in loading_states.values()]
    sm_min = min(sm_values) if sm_values else 0.0
    sm_max = max(sm_values) if sm_values else 0.0
    all_pass = all(s["pass"] for s in loading_states.values())
    worst = min(loading_states.items(), key=lambda x: x[1]["static_margin"]) if loading_states else ("", {})

    stability["loading_states"] = loading_states
    stability["static_margin"] = sm_min  # conservative: nominal = min across states
    stability["static_margin_min"] = sm_min
    stability["static_margin_max"] = sm_max
    stability["static_margin_all_states_pass"] = all_pass
    stability["worst_state_name"] = worst[0]
