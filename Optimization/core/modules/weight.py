"""Weight module — Niccolai equations with iterative convergence."""

import math

from utils import ensure_real
from config.inputs import (
    WATER_BOTTLE_MASS_KG,
    BEACON_MASS_KG,
    BATTERY_1_MASS_KG,
    BATTERY_2_MASS_KG,
    BATTERY_3_MASS_KG,
)

# Empirical scaling factors applied to each Niccolai structural term
NICCOLAI_CORRECTION = {
    "wing": 2.00,
    "fuselage": 1.25,
    "tails": 0.70,
    "controls": 0.10,
    "propulsion_installation": 0.55,
}

# Niccolai equations use imperial units
KG_TO_LB = 1 / 0.453592
M_TO_FT = 1 / 0.3048
M2_TO_FT2 = M_TO_FT ** 2
MS_TO_KTS = 1.94384


def _to_lb(kg: float) -> float:
    return kg * KG_TO_LB


def _to_ft(m: float) -> float:
    return m * M_TO_FT


def _to_ft2(m2: float) -> float:
    return m2 * M2_TO_FT2


def _to_kts(ms: float) -> float:
    return ms * MS_TO_KTS


def _safe_pow(base, exponent):
    """Return base**exponent, or 0 if base <= 0 (avoids math domain error for fractional exp)."""
    base = ensure_real(base)
    if base <= 0:
        return 0.0
    return base ** exponent


def run_weight_module(ac: dict, set_inputs: dict, max_iter: int = 20, tol: float = 0.01) -> None:
    """Compute total weight and component weights via Niccolai equations."""
    inp = ac["inputs"]
    geom = ac["geometry"]
    airfoil = ac["airfoil"]
    engine = inp.get("engine", {})
    weight_out = ac["weight"]

    load_factor = set_inputs["mission"]["ultimate_load_factor"]
    equivalent_airspeed_kts = _to_kts(set_inputs["mission"]["required_max_speed_ms"])
    avionics_weight_kg = set_inputs["weight"]["avionics_weight_kg"]
    landing_gear_front_mass_kg = set_inputs["weight"]["landing_gear_front_mass_kg"]
    landing_gear_rear_mass_kg = set_inputs["weight"]["landing_gear_rear_mass_kg"]
    water_bottle_payload_kg = WATER_BOTTLE_MASS_KG
    beacon_payload_kg = BEACON_MASS_KG

    wing_area_ft2 = _to_ft2(ensure_real(inp["S_w"]))
    aspect_ratio = ensure_real(inp["AR"])
    sweep_rad = ensure_real(inp["sweep"])
    taper_ratio = inp["taper_ratio"]
    thickness_ratio = max(0.01, ensure_real(airfoil.get("t_c", 0.12)))

    fuselage_length_ft = _to_ft(inp["l_f"])
    fuselage_width_ft = _to_ft(inp["W_f"])
    fuselage_depth_ft = _to_ft(inp["D_f"])

    horizontal_tail_area_ft2 = _to_ft2(inp["S_t"])
    vertical_tail_area_ft2 = _to_ft2(inp["S_v"])
    horizontal_tail_span_ft = _to_ft(geom["b_t"])
    vertical_tail_span_ft = _to_ft(geom["b_v"])

    wing_location = inp["h_wing"]   # wing AC position [m]
    tail_location = inp["h_tail"]   # horizontal-tail AC position [m]
    horizontal_tail_arm_ft = _to_ft(tail_location - wing_location)

    horizontal_tail_chord = geom["c_t"]
    # Root thickness [in] = chord [m → ft] × 12 × t/c
    horizontal_tail_root_chord_in = _to_ft(ensure_real(horizontal_tail_chord)) * 12 * thickness_ratio
    vertical_tail_chord = ensure_real(geom.get("c_v", horizontal_tail_chord))
    vertical_tail_root_chord_in = (
        _to_ft(vertical_tail_chord) * 12 * thickness_ratio if vertical_tail_chord > 0 else 0.01
    )

    engine_weight_kg = ensure_real(engine.get("weight_kg", 0.0))
    engine_weight_lb = _to_lb(engine_weight_kg)
    install_engine_weight_lb = max(0.01, engine_weight_lb)  # floor avoids zero in Niccolai formula
    num_engines = 1
    battery_1_weight_kg = BATTERY_1_MASS_KG
    battery_2_weight_kg = BATTERY_2_MASS_KG
    battery_3_weight_kg = BATTERY_3_MASS_KG
    battery_total_weight_kg = battery_1_weight_kg + battery_2_weight_kg + battery_3_weight_kg
    battery_weight_lb = _to_lb(battery_total_weight_kg)
    avionics_weight_lb = _to_lb(avionics_weight_kg)
    landing_gear_front_lb = _to_lb(landing_gear_front_mass_kg)
    landing_gear_rear_lb = _to_lb(landing_gear_rear_mass_kg)
    water_bottle_payload_lb = _to_lb(water_bottle_payload_kg)
    beacon_payload_lb = _to_lb(beacon_payload_kg)

    total_weight_lb = _to_lb(10.0)

    for _ in range(max_iter):
        weight_prev = total_weight_lb

        weight_term = max(1e-10, total_weight_lb * load_factor / 1e5)
        aspect_term = (
            aspect_ratio / max(0.01, math.cos(sweep_rad))
            if abs(sweep_rad) < math.pi / 2 - 0.01
            else aspect_ratio
        )
        area_term = max(1e-10, wing_area_ft2 / 100)
        taper_term = max(1e-10, (1 + taper_ratio) / (2 * thickness_ratio))

        wing_weight_lb = NICCOLAI_CORRECTION["wing"] * 96.948 * (
            _safe_pow(weight_term, 0.65)
            * _safe_pow(aspect_term, 0.57)
            * _safe_pow(area_term, 0.61)
            * _safe_pow(taper_term, 0.36)
            * _safe_pow(1 + equivalent_airspeed_kts / 500, 0.5)
        ) ** 0.993

        fuselage_length_term = max(1e-10, fuselage_length_ft / 10)
        fuselage_cross_section_term = max(1e-10, (fuselage_width_ft + fuselage_depth_ft) / 10)

        fuselage_weight_lb = NICCOLAI_CORRECTION["fuselage"] * 200 * (
            _safe_pow(weight_term, 0.286)
            * _safe_pow(fuselage_length_term, 0.857)
            * fuselage_cross_section_term
            * _safe_pow(equivalent_airspeed_kts / 100, 0.338)
        ) ** 1.1

        if horizontal_tail_root_chord_in > 0:
            horizontal_tail_area_term = max(1e-10, horizontal_tail_area_ft2 / 100)
            horizontal_tail_arm_term = max(1e-10, horizontal_tail_arm_ft / 10)
            horizontal_tail_span_term = max(1e-10, horizontal_tail_span_ft / horizontal_tail_root_chord_in)
            horizontal_tail_weight_raw = 127 * (
                _safe_pow(weight_term, 0.87)
                * _safe_pow(horizontal_tail_area_term, 1.2)
                * _safe_pow(horizontal_tail_arm_term, 0.483)
                * _safe_pow(horizontal_tail_span_term, 0.5)
            ) ** 0.458
        else:
            horizontal_tail_weight_raw = 0.1
        horizontal_tail_weight_lb = NICCOLAI_CORRECTION["tails"] * horizontal_tail_weight_raw

        if vertical_tail_root_chord_in > 0:
            vertical_tail_area_term = max(1e-10, 0.5 * vertical_tail_area_ft2 / 100)
            vertical_tail_span_term = max(1e-10, 0.5 * vertical_tail_span_ft / vertical_tail_root_chord_in)
            vertical_tail_weight_raw = 2 * 98.5 * (
                _safe_pow(weight_term, 0.87)
                * _safe_pow(vertical_tail_area_term, 1.2)
                * _safe_pow(vertical_tail_span_term, 0.5)
            ) ** 0.458
        else:
            vertical_tail_weight_raw = 0.1
        vertical_tail_weight_lb = NICCOLAI_CORRECTION["tails"] * vertical_tail_weight_raw

        propulsion_install_weight_lb = (
            NICCOLAI_CORRECTION["propulsion_installation"]
            * 2.575
            * _safe_pow(install_engine_weight_lb, 0.922)
            * num_engines
        )
        surface_controls_weight_lb = (
            NICCOLAI_CORRECTION["controls"] * 1.066 * _safe_pow(max(0.01, total_weight_lb), 0.626)
        )

        total_weight_lb = (
            wing_weight_lb
            + fuselage_weight_lb
            + horizontal_tail_weight_lb
            + vertical_tail_weight_lb
            + propulsion_install_weight_lb
            + engine_weight_lb
            + surface_controls_weight_lb
            + landing_gear_front_lb
            + landing_gear_rear_lb
            + water_bottle_payload_lb
            + beacon_payload_lb
            + avionics_weight_lb
            + battery_weight_lb
        )

        if (
            weight_prev > 0
            and abs(total_weight_lb - weight_prev) / weight_prev < tol
        ):
            break

    weight_out["total_weight"] = ensure_real(total_weight_lb / KG_TO_LB)
    component_weights = {
        "wing": ensure_real(wing_weight_lb / KG_TO_LB),
        "fuselage": ensure_real(fuselage_weight_lb / KG_TO_LB),
        "horizontal_tail": ensure_real(horizontal_tail_weight_lb / KG_TO_LB),
        "vertical_tail": ensure_real(vertical_tail_weight_lb / KG_TO_LB),
        "propulsion": ensure_real(propulsion_install_weight_lb / KG_TO_LB),
        "engine": engine_weight_kg,
        "landing_gear_front": landing_gear_front_mass_kg,
        "landing_gear_rear": landing_gear_rear_mass_kg,
        "surface_controls": ensure_real(surface_controls_weight_lb / KG_TO_LB),
        "avionics": avionics_weight_kg,
        "water_bottle_payload": water_bottle_payload_kg,
        "beacon_payload": beacon_payload_kg,
        "battery_1": battery_1_weight_kg,
        "battery_2": battery_2_weight_kg,
        "battery_3": battery_3_weight_kg,
    }
    weight_out["component_weights"] = component_weights
    weight_out["component_aggregates"] = {
        "total_payload_kg": water_bottle_payload_kg + beacon_payload_kg,
        "total_battery_kg": battery_total_weight_kg,
    }

    battery_kg = ensure_real(component_weights["battery_1"] + component_weights["battery_2"] + component_weights["battery_3"])
    payload_kg = ensure_real(component_weights["water_bottle_payload"] + component_weights["beacon_payload"])
    weight_out["weight_breakdown"] = {
        "Wing": ensure_real(component_weights["wing"]),
        "Fuselage": ensure_real(component_weights["fuselage"]),
        "Tails": ensure_real(component_weights["horizontal_tail"]) + ensure_real(component_weights["vertical_tail"]),
        "Controls": ensure_real(component_weights["surface_controls"]),
        "Propulsion Install": ensure_real(component_weights["propulsion"]),
        "Landing Gear": ensure_real(component_weights["landing_gear_front"] + component_weights["landing_gear_rear"]),
        "Payload": payload_kg,
        "Engine": engine_weight_kg,
        "Avionics": ensure_real(component_weights["avionics"]),
        "Battery + System": battery_kg,
    }


def _get_component_locations(inp: dict) -> dict:
    """Return component name -> x location (m) for CG calculation."""
    return {
        "wing": inp["h_wing"],
        "fuselage": inp["h_fuselage"],
        "horizontal_tail": inp["h_tail"],
        "vertical_tail": inp["h_vertical_tail"],
        "propulsion": inp["h_engine"],
        "engine": inp["h_engine"],
        "landing_gear_front": inp["h_landing_gear_front"],
        "landing_gear_rear": inp["h_landing_gear_rear"],
        # Controls weight placed at wing AC; aileron actuators are wing-associated.
        "surface_controls": inp["h_wing"],
        "avionics": inp.get("h_avionics", inp["h_water_bottle"]),
        "water_bottle_payload": inp["h_water_bottle"],
        "beacon_payload": inp["h_beacon"],
        "battery_1": inp["h_battery_1"],
        "battery_2": inp["h_battery_2"],
        "battery_3": inp["h_battery_3"],
    }


def compute_cg_from_weights(component_weights: dict, locations: dict) -> tuple:
    """
    Compute CG from arbitrary component weights. Returns (cg_location_m, total_weight_kg).
    Reusable for loading-state evaluation.
    """
    total_weight = 0.0
    moment = 0.0
    for component_name, component_weight in component_weights.items():
        weight_real = ensure_real(component_weight)
        if weight_real > 0 and component_name in locations:
            total_weight += weight_real
            moment += weight_real * locations[component_name]
    if total_weight <= 0:
        return 0.0, 0.0
    return ensure_real(moment / total_weight), ensure_real(total_weight)


def compute_cg(ac: dict) -> None:
    """Compute center of gravity from component weights and locations."""
    weight = ac["weight"]
    component_weights = weight["component_weights"]
    total_weight = ensure_real(weight["total_weight"])

    if total_weight <= 0:
        ac["weight"]["CG_location"] = 0.0
        return

    locations = _get_component_locations(ac["inputs"])
    cg_m, _ = compute_cg_from_weights(component_weights, locations)
    ac["weight"]["CG_location"] = cg_m
