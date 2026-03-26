"""Performance module — stall/max speed and segment mission evaluation."""

import math
from typing import Tuple

from utils import ensure_real
from config.constants import (
    MISSION_TIME_LIMIT_S,
    PHASE2_USE_BUFFER_ZONE,
    PHASE2_BUFFER_MIN_COMPLETION_FRACTION,
    PHASE2_BUFFER_MIN_TIME_MARGIN_S,
)
from config.inputs import (
    WATER_BOTTLE_MASS_KG,
    BEACON_MASS_KG,
    TOTAL_BATTERY_MASS_KG,
)

# Realistic elevator deflection limit for trim feasibility
MAX_ELEVATOR_DEFLECTION_DEG = 25
MAX_ELEVATOR_DEFLECTION_RAD = math.radians(MAX_ELEVATOR_DEFLECTION_DEG)


def is_valid_flight_condition(
    V: float,
    CL_required: float,
    CL_max: float,
    P_required: float,
    P_available: float,
    delta_e: float,
    V_stall: float,
) -> bool:
    """Return True if the velocity point is inside the valid aerodynamic and trim envelope."""
    return (
        CL_required <= CL_max
        and V >= V_stall
        and P_required <= P_available
        and abs(delta_e) <= MAX_ELEVATOR_DEFLECTION_RAD
    )


def run_performance(ac: dict, set_inputs: dict) -> None:
    """Extract stall speed, max speed, max-range velocity, and total range.

    Max-range velocity maximises eta_prop × L/D for the electric mission evaluator.
    """
    perf = ac["performance"]
    velocity_vector = perf["velocity_vector"]
    req = ac["requirements"]

    weight = ensure_real(ac["weight"]["total_weight"]) * set_inputs["environment"]["gravity_ms2"]
    density = set_inputs["environment"]["density_kgm3"]
    reference_area = ensure_real(ac["geometry"]["S_ref"])
    airfoil = ac["airfoil"]

    max_lift_coefficient = ensure_real(airfoil["CL_max"])
    dynamic_pressure_stall = (
        weight / (reference_area * max_lift_coefficient)
        if reference_area > 0 and max_lift_coefficient > 0
        else 1e6
    )
    stall_speed = math.sqrt(max(0.0, 2 * dynamic_pressure_stall / density)) if density > 0 else 0.0
    perf["stall_speed"] = ensure_real(stall_speed)

    power_available = perf["PA"]
    power_required = perf["PR"]
    max_speed = 0.0
    for i, velocity in enumerate(velocity_vector):
        if i < len(power_available) and i < len(power_required):
            pa = ensure_real(power_available[i])
            pr = ensure_real(power_required[i])
            if pa >= pr:
                max_speed = velocity
    perf["max_speed"] = max_speed

    # Find velocity that maximises eta_prop * L/D within the valid flight envelope.
    rho = density
    S = reference_area
    delta_e_list = perf.get("delta_e", [0.0] * len(velocity_vector))
    cl_list = perf.get("CL", [0.0] * len(velocity_vector))
    cd_list = perf.get("CD_total", [0.0] * len(velocity_vector))
    eta_list = perf.get("eta_prop", [0.0] * len(velocity_vector))

    perf["range"] = [0.0] * len(velocity_vector)

    best_range_factor = -float("inf")
    max_range_velocity = velocity_vector[0] if velocity_vector else 0.0
    valid_count = 0
    for i, velocity in enumerate(velocity_vector):
        if i >= len(power_required) or i >= len(power_available) or i >= len(delta_e_list):
            continue
        pr = ensure_real(power_required[i])
        pa = ensure_real(power_available[i])
        delta_e = ensure_real(delta_e_list[i])
        if velocity <= 0 or S <= 0 or rho <= 0:
            continue
        CL_required = 2.0 * weight / (rho * velocity * velocity * S)
        if max_lift_coefficient <= 0:
            continue

        cl_i = ensure_real(cl_list[i]) if i < len(cl_list) else 0.0
        cd_i = ensure_real(cd_list[i]) if i < len(cd_list) else 0.0
        eta_i = ensure_real(eta_list[i]) if i < len(eta_list) else 0.0

        # range factor = eta_prop * L/D (dimensionless; proportional to range)
        range_factor = eta_i * cl_i / cd_i if cd_i > 0 else 0.0
        perf["range"][i] = range_factor

        if not is_valid_flight_condition(
            velocity, CL_required, max_lift_coefficient, pr, pa, delta_e, stall_speed
        ):
            continue
        valid_count += 1
        if range_factor > best_range_factor and pr > 0:
            best_range_factor = range_factor
            max_range_velocity = velocity

    if valid_count == 0:  # fallback: no valid envelope points
        for i, velocity in enumerate(velocity_vector):
            if i < len(power_required) and velocity > 0:
                range_factor = ensure_real(perf["range"][i])
                pr = ensure_real(power_required[i])
                if range_factor > best_range_factor and pr > 0:
                    best_range_factor = range_factor
                    max_range_velocity = velocity
    perf["max_range_velocity"] = max_range_velocity

    mission_result = _compute_mission_result(ac, set_inputs)
    ac["mission_result"] = mission_result
    perf["total_range"] = ensure_real(mission_result["distance_completed_m"])
    _store_thrust_by_phase(ac)


def _compute_thrust_from_power(power_available: float, velocity_ms: float) -> float:
    """Thrust [N] = PA [W] / V [m/s]."""
    if velocity_ms <= 0:
        return 0.0
    return ensure_real(power_available / velocity_ms)


def _store_thrust_by_phase(ac: dict) -> None:
    """Store thrust_outbound and thrust_inbound in ac['propulsion'] using existing PA and velocities."""
    perf = ac["performance"]
    req = ac["requirements"]
    velocity_vector = perf["velocity_vector"]
    power_available = perf["PA"]

    velocity_outbound = min(
        req.get("outbound_velocity_constraint_ms", perf["max_range_velocity"]),
        req.get("required_max_speed_ms", perf["max_range_velocity"]),
    )
    velocity_max_range = perf["max_range_velocity"]

    index_outbound, v_out = _find_velocity_index(velocity_vector, velocity_outbound)
    index_range, v_in = _find_velocity_index(velocity_vector, velocity_max_range)

    pa_out = ensure_real(power_available[index_outbound]) if index_outbound < len(power_available) else 0.0
    pa_in = ensure_real(power_available[index_range]) if index_range < len(power_available) else 0.0

    thrust_outbound = _compute_thrust_from_power(pa_out, v_out)
    thrust_inbound = _compute_thrust_from_power(pa_in, v_in)

    ac.setdefault("propulsion", {})["thrust_outbound"] = thrust_outbound
    ac["propulsion"]["thrust_inbound"] = thrust_inbound


def _find_velocity_index(velocity_vector: list, target_velocity: float) -> Tuple[int, float]:
    """Find index and value for target velocity in velocity vector."""
    for i, velocity in enumerate(velocity_vector):
        if velocity >= target_velocity or i == len(velocity_vector) - 1:
            return i, velocity
    return len(velocity_vector) - 1, velocity_vector[-1]


def _payload_mass_for_state(payload_state: str) -> float:
    if payload_state == "both":
        return ensure_real(WATER_BOTTLE_MASS_KG + BEACON_MASS_KG)
    if payload_state == "beacon_only":
        return ensure_real(BEACON_MASS_KG)
    if payload_state == "empty":
        return 0.0
    raise ValueError(f"Unknown payload_state '{payload_state}'")


def _validate_payload_state_progression(segments: list) -> None:
    if not segments:
        raise ValueError("Mission segments list is empty.")

    states = [seg.get("payload_state") for seg in segments]
    allowed = {
        ("both", "both"),
        ("both", "beacon_only"),
        ("beacon_only", "beacon_only"),
        ("beacon_only", "empty"),
        ("empty", "empty"),
    }
    if states[0] != "both":
        raise ValueError("First mission segment payload_state must be 'both'.")
    if states[-1] != "empty":
        raise ValueError("Last mission segment payload_state must be 'empty'.")

    water_delivery_idx = None
    beacon_delivery_idx = None
    for i in range(len(states) - 1):
        cur_state = states[i]
        next_state = states[i + 1]
        if (cur_state, next_state) not in allowed:
            raise ValueError(
                f"Illegal payload_state transition at segment {i} ('{cur_state}' -> '{next_state}')."
            )
        delivered = segments[i].get("payload_delivered")
        if delivered == "water_bottle":
            water_delivery_idx = i
            if next_state != "beacon_only":
                raise ValueError(
                    f"Segment {i} delivers water bottle but next payload_state is '{next_state}'."
                )
        if delivered == "beacon":
            beacon_delivery_idx = i
            if next_state != "empty":
                raise ValueError(
                    f"Segment {i} delivers beacon but next payload_state is '{next_state}'."
                )
    if water_delivery_idx is not None and beacon_delivery_idx is not None and water_delivery_idx >= beacon_delivery_idx:
        raise ValueError("water_bottle delivery must occur before beacon delivery.")


def _segment_drag_and_power_required(
    ac: dict, set_inputs: dict, segment_mass_kg: float, velocity_ms: float
) -> Tuple[float, float]:
    rho = ensure_real(set_inputs["environment"]["density_kgm3"])
    g = ensure_real(set_inputs["environment"]["gravity_ms2"])
    wing_area = max(1e-10, ensure_real(ac["geometry"]["S_ref"]))
    ar = max(0.01, ensure_real(ac["inputs"]["AR"]))
    oswald = max(0.1, ensure_real(set_inputs["aerodynamics"].get("oswald_efficiency", 0.85)))
    q = 0.5 * rho * velocity_ms * velocity_ms
    weight_n = segment_mass_kg * g
    cl_req = 2.0 * weight_n / max(1e-10, q * wing_area)
    cd0 = ensure_real(set_inputs["aerodynamics"].get("CD_misc", 0.0005)) + ensure_real(
        set_inputs["aerodynamics"].get("CD_LP", 0.0010)
    )
    induced_k = 1.0 / (math.pi * ar * oswald)
    cd_total = max(1e-9, cd0 + induced_k * cl_req * cl_req)
    drag_force_n = q * wing_area * cd_total
    power_required_w = drag_force_n * velocity_ms
    return drag_force_n, power_required_w


def _resolve_max_range_velocity_for_mass(ac: dict, set_inputs: dict, segment_mass_kg: float) -> float:
    perf = ac["performance"]
    velocity_vector = perf["velocity_vector"]
    eta_prop = perf.get("eta_prop", [])
    pa_list = perf.get("PA", [])
    delta_e_list = perf.get("delta_e", [])
    best_v = velocity_vector[0] if velocity_vector else 0.0
    best_score = -float("inf")
    for i, velocity in enumerate(velocity_vector):
        if i >= len(eta_prop) or i >= len(pa_list):
            continue
        if i < len(delta_e_list) and abs(ensure_real(delta_e_list[i])) > MAX_ELEVATOR_DEFLECTION_RAD:
            continue
        drag_force_n, pr_w = _segment_drag_and_power_required(ac, set_inputs, segment_mass_kg, velocity)
        pa_w = ensure_real(pa_list[i])
        if pa_w < pr_w:
            continue
        eta = max(1e-10, ensure_real(eta_prop[i]))
        ld = (segment_mass_kg * ensure_real(set_inputs["environment"]["gravity_ms2"])) / max(1e-9, drag_force_n)
        score = eta * ld
        if score > best_score:
            best_score = score
            best_v = velocity
    return best_v


def _compute_mission_result(ac: dict, set_inputs: dict) -> dict:
    mission_cfg = set_inputs["mission"]
    segments = mission_cfg.get("segments", [])
    _validate_payload_state_progression(segments)

    engine = ac["inputs"].get("engine", {})
    assert engine.get("type") == "electric", "Only electric propulsion is supported."

    perf = ac["performance"]
    velocity_vector = perf["velocity_vector"]
    pa_list = perf.get("PA", [])
    eta_prop_list = perf.get("eta_prop", [])
    mission_time_limit_s = ensure_real(mission_cfg.get("mission_time_limit_s", MISSION_TIME_LIMIT_S))
    battery_mass_kg = ensure_real(ac["inputs"].get("battery_mass_kg", TOTAL_BATTERY_MASS_KG))
    specific_energy_Whkg = ensure_real(engine.get("battery_specific_energy_Whkg", 250.0))
    motor_efficiency = max(1e-10, ensure_real(engine.get("motor_efficiency", 0.90)))
    energy_total_j = battery_mass_kg * specific_energy_Whkg * 3600.0
    energy_remaining_j = energy_total_j

    total_weight_kg = ensure_real(ac["weight"]["total_weight"])
    base_mass_without_payload_kg = max(
        0.0,
        total_weight_kg - ensure_real(WATER_BOTTLE_MASS_KG + BEACON_MASS_KG),
    )

    segment_results = []
    distance_completed_m = 0.0
    mission_time_s = 0.0
    energy_used_j = 0.0

    for segment in segments:
        payload_state = segment["payload_state"]
        payload_mass_kg = _payload_mass_for_state(payload_state)
        segment_mass_kg = base_mass_without_payload_kg + payload_mass_kg
        requested_v = segment.get("velocity_ms", "max_range")
        if requested_v == "max_range":
            velocity = _resolve_max_range_velocity_for_mass(ac, set_inputs, segment_mass_kg)
        else:
            velocity = float(requested_v)
        if not velocity_vector or velocity <= 0:
            break
        idx, velocity = _find_velocity_index(velocity_vector, velocity)
        if idx >= len(pa_list) or idx >= len(eta_prop_list):
            break

        distance_required_m = ensure_real(segment.get("distance_m", 0.0))
        eta_prop = max(1e-10, ensure_real(eta_prop_list[idx]))
        pa_w = ensure_real(pa_list[idx])
        drag_force_n, pr_w = _segment_drag_and_power_required(ac, set_inputs, segment_mass_kg, velocity)
        if pa_w < pr_w:
            segment_results.append(
                {
                    "name": segment.get("name", ""),
                    "payload_state_before": payload_state,
                    "aircraft_mass_kg": segment_mass_kg,
                    "distance_required_m": distance_required_m,
                    "distance_completed_m": 0.0,
                    "time_s": 0.0,
                    "energy_used_J": 0.0,
                    "complete": False,
                }
            )
            break

        energy_multiplier = ensure_real(segment.get("energy_multiplier", 1.0))
        per_meter_energy_j = drag_force_n / (eta_prop * motor_efficiency)
        segment_energy_nominal_j = per_meter_energy_j * distance_required_m
        segment_energy_j = segment_energy_nominal_j * energy_multiplier
        segment_time_s = distance_required_m / max(1e-9, velocity)

        if energy_remaining_j >= segment_energy_j:
            energy_remaining_j -= segment_energy_j
            distance_completed = distance_required_m
            time_used = segment_time_s
            energy_used = segment_energy_j
            complete = True
        else:
            # Energy-clamping convention with partial-segment completion.
            max_distance = energy_remaining_j / max(1e-10, (per_meter_energy_j * energy_multiplier))
            distance_completed = max(0.0, min(distance_required_m, max_distance))
            time_used = distance_completed / max(1e-9, velocity)
            energy_used = energy_remaining_j
            energy_remaining_j = 0.0
            complete = False

        distance_completed_m += distance_completed
        mission_time_s += time_used
        energy_used_j += energy_used
        segment_results.append(
            {
                "name": segment.get("name", ""),
                "stage_index": len(segment_results) + 1,
                "payload_state_before": payload_state,
                "aircraft_mass_kg": segment_mass_kg,
                "distance_required_m": distance_required_m,
                "distance_completed_m": distance_completed,
                "time_s": time_used,
                "energy_used_J": energy_used,
                "complete": complete,
            }
        )
        if not complete:
            break

    mission_distance_required_m = float(sum(ensure_real(seg.get("distance_m", 0.0)) for seg in segments))
    completion_fraction = (
        min(1.0, max(0.0, distance_completed_m / mission_distance_required_m))
        if mission_distance_required_m > 0
        else 0.0
    )
    energy_remaining_j = max(0.0, energy_remaining_j)
    energy_margin_fraction = (
        energy_remaining_j / energy_total_j if energy_total_j > 0 else 0.0
    )
    time_margin_s = mission_time_limit_s - mission_time_s
    energy_margin_norm = min(1.0, max(0.0, energy_margin_fraction))
    time_margin_norm = min(1.0, max(0.0, time_margin_s / mission_time_limit_s if mission_time_limit_s > 0 else 0.0))
    normalized_time_deficit = max(0.0, -time_margin_s) / mission_time_limit_s if mission_time_limit_s > 0 else 0.0

    mission_distance_pass = completion_fraction >= 1.0 - 1e-9
    mission_time_pass = time_margin_s >= 0.0
    mission_energy_pass = True  # always true under clamping convention
    mission_feasible_strict = mission_distance_pass and mission_time_pass
    mission_buffer_pass = (
        completion_fraction >= PHASE2_BUFFER_MIN_COMPLETION_FRACTION
        and time_margin_s >= PHASE2_BUFFER_MIN_TIME_MARGIN_S
    )
    phase2_admissible = mission_feasible_strict or (PHASE2_USE_BUFFER_ZONE and mission_buffer_pass)
    buffer_deficit = max(0.0, 1.0 - completion_fraction) + normalized_time_deficit
    if mission_feasible_strict:
        buffer_deficit = 0.0

    return {
        "segment_results": segment_results,
        "mission_distance_required_m": mission_distance_required_m,
        "distance_completed_m": distance_completed_m,
        "completion_fraction": completion_fraction,
        "mission_time_limit_s": mission_time_limit_s,
        "mission_time_s": mission_time_s,
        "time_margin_s": time_margin_s,
        "energy_total_J": energy_total_j,
        "energy_used_J": energy_used_j,
        "energy_remaining_J": energy_remaining_j,
        "energy_margin_fraction": energy_margin_fraction,
        "energy_margin_norm": energy_margin_norm,
        "time_margin_norm": time_margin_norm,
        "normalized_time_deficit": normalized_time_deficit,
        "mission_distance_pass": mission_distance_pass,
        "mission_time_pass": mission_time_pass,
        "mission_energy_pass": mission_energy_pass,
        "mission_feasible_strict": mission_feasible_strict,
        "mission_buffer_pass": mission_buffer_pass,
        "phase2_admissible": phase2_admissible,
        "buffer_deficit": buffer_deficit,
    }
