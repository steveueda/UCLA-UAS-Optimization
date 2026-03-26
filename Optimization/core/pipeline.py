"""Analysis pipeline — execute full analysis for a single aircraft."""

import copy
import math

from .aircraft import empty_ac, init_velocity_arrays
from config.inputs import (
    SET_INPUTS,
    CONTINUOUS_VARIABLES,
    FIXED_MOTOR,
    PROPELLER_BLADE_OPTIONS,
    AIRFOILS,
    VELOCITY_BUFFER_MS,
    COMPONENT_LOCATION_CONFIG,
)
from config.constants import (
    SWEEP_LIMIT_RAD,
    MTOW_LIMIT_KG,
    WINGSPAN_MIN_M,
    WINGSPAN_MAX_M,
    FUSELAGE_DIAM_MIN_M,
    FUSELAGE_DIAM_MAX_M,
    TAKEOFF_POWER_SPEED_FACTOR,
)

# Hard bound on horizontal tail incidence to prevent physically absurd trim angles.
# ±3° matches the initial sampling range in CONTINUOUS_VARIABLES.
_MAX_INCIDENCE_RAD = math.radians(3.0)
from .modules.geometry import compute_geometry
from .modules.weight import run_weight_module, compute_cg
from .modules.stability import run_stability_module, compute_stability_derivatives
from .modules.propulsion import run_propulsion
from .modules.drag import run_drag
from .modules.aero_trim import run_aero_trim
from .modules.performance import run_performance
from utils import ensure_real, sanitize_to_real
from utils.coeff_validation import evaluate_stability_gates, evaluate_stability_warnings

# Numeric scalar fields to sanitize (complex → real); excludes lookup-table dicts.
_INP_SCALAR_KEYS = frozenset((
    "S_w", "AR", "taper_ratio", "sweep", "S_t_ratio", "AR_t", "incidence_angle",
    "S_v_ratio", "AR_v", "l_f", "W_f", "D_f", "battery_mass_kg",
    "S_t", "S_v",
    "h_wing", "h_tail", "h_engine", "h_fuselage",
    "h_water_bottle", "h_beacon",
    "h_battery_1", "h_battery_2", "h_battery_3",
    "h_avionics", "h_vertical_tail",
    "h_landing_gear_front", "h_landing_gear_rear",
))


def _sanitize_inp_scalars(inp: dict) -> None:
    """Convert complex → real for numeric scalar fields in inp. Skips lookup-table dicts."""
    for key in _INP_SCALAR_KEYS:
        val = inp.get(key)
        if val is not None and isinstance(val, complex):
            inp[key] = val.real


def _clamp_inputs_to_valid_bounds(inp: dict, set_inputs: dict) -> None:
    """Clamp design variables to physically valid bounds."""
    constraints = set_inputs.get("constraints", {})
    taper_ratio_min = constraints.get("taper_ratio_min", 0.01)
    fuselage_length_min = constraints.get("fuselage_length_min_m", 0.1)

    inp["S_w"] = max(0.01, ensure_real(inp.get("S_w", 0.65)))
    min_ar = set_inputs.get("mission", {}).get("min_aspect_ratio", 4.0)
    inp["AR"] = max(min_ar, ensure_real(inp.get("AR", 8.0)))
    inp["S_t_ratio"] = max(0.05, min(0.30, ensure_real(inp.get("S_t_ratio", 0.14))))
    inp["AR_t"] = max(2.0, min(8.0, ensure_real(inp.get("AR_t", 4.5))))
    inp["S_v_ratio"] = max(0.02, min(0.15, ensure_real(inp.get("S_v_ratio", 0.065))))
    inp["AR_v"] = max(0.5, min(4.0, ensure_real(inp.get("AR_v", 1.6))))
    # l_tail_frac removed: tail arm is now derived from actual positions in geometry.py
    sweep = ensure_real(inp.get("sweep", 0.0))
    inp["sweep"] = max(-SWEEP_LIMIT_RAD, min(SWEEP_LIMIT_RAD, sweep))
    min_cs = constraints.get("fuselage_min_cross_section_m", FUSELAGE_DIAM_MIN_M)
    max_cs = constraints.get("fuselage_max_cross_section_m", FUSELAGE_DIAM_MAX_M)
    inp["W_f"] = max(min_cs, min(max_cs, ensure_real(inp.get("W_f", 0.121))))
    inp["D_f"] = max(min_cs, min(max_cs, ensure_real(inp.get("D_f", 0.121))))
    inp["l_f"] = max(fuselage_length_min, ensure_real(inp.get("l_f", 1.7)))
    inp["taper_ratio"] = max(taper_ratio_min, min(0.99, ensure_real(inp.get("taper_ratio", 0.65))))
    # Tail incidence: hard clamp at ±3° regardless of CE distribution drift.
    inp["incidence_angle"] = max(-_MAX_INCIDENCE_RAD, min(_MAX_INCIDENCE_RAD, ensure_real(inp.get("incidence_angle", 0.0))))


def sample_aircraft(rng=None, ranges=None, location_config=None, discrete_probs=None):
    """Sample one randomized aircraft configuration."""
    import numpy as np

    rng = rng or np.random.default_rng()
    variables = ranges if ranges is not None else CONTINUOUS_VARIABLES
    loc_cfg = location_config if location_config is not None else COMPONENT_LOCATION_CONFIG
    # sanitize_to_real is not called here; caller sanitizes the ranges dict once before
    # the sampling loop to avoid per-call overhead across millions of samples.

    inp = {}
    for group_name, group in variables.items():
        for var_name, spec in group.items():
            if not spec:
                continue
            center = spec.get("center", 0)
            delta = spec.get("delta", 0)
            shape = spec.get("shape", "uniform")

            if shape == "uniform":
                low, high = center - delta, center + delta
                inp[var_name] = float(rng.uniform(low, high))
            elif shape == "normal":
                x = rng.normal(center, delta)
                inp[var_name] = float(np.clip(x, center - 3 * delta, center + 3 * delta))
            else:
                inp[var_name] = center

    # Derive S_t and S_v from ratios; tail arm is computed from positions in geometry.py.
    wing_area = ensure_real(inp.get("S_w", 0.65))
    fuselage_length = ensure_real(inp.get("l_f", 1.0))
    horizontal_tail_ratio = ensure_real(inp.get("S_t_ratio", 0.14))
    vertical_tail_ratio = ensure_real(inp.get("S_v_ratio", 0.065))
    inp["S_t"] = horizontal_tail_ratio * wing_area
    inp["S_v"] = vertical_tail_ratio * wing_area

    fuselage_length = inp.get("l_f", 1.0)
    wing_frac_lo, wing_frac_hi = loc_cfg["wing_frac"]
    tail_frac_lo, tail_frac_hi = loc_cfg["tail_frac"]
    min_wing_tail_gap = loc_cfg["min_wing_tail_gap_frac"] * fuselage_length
    water_bottle_frac_lo, water_bottle_frac_hi = loc_cfg["water_bottle_frac"]
    beacon_frac_lo, beacon_frac_hi = loc_cfg["beacon_frac"]
    battery_1_frac_lo, battery_1_frac_hi = loc_cfg["battery_1_frac"]
    battery_2_frac_lo, battery_2_frac_hi = loc_cfg["battery_2_frac"]
    battery_3_frac_lo, battery_3_frac_hi = loc_cfg["battery_3_frac"]
    avionics_frac_lo, avionics_frac_hi = loc_cfg["avionics_frac"]
    vertical_tail_frac_lo, vertical_tail_frac_hi = loc_cfg["vertical_tail_frac"]

    wing_location = fuselage_length * float(rng.uniform(wing_frac_lo, wing_frac_hi))
    tail_location = fuselage_length * float(rng.uniform(tail_frac_lo, tail_frac_hi))
    tail_location = max(tail_location, wing_location + min_wing_tail_gap)
    tail_location = min(tail_location, fuselage_length * 0.98)

    inp["h_engine"] = loc_cfg["h_engine_m"]
    inp["h_wing"] = wing_location
    inp["h_tail"] = tail_location
    inp["h_water_bottle"] = fuselage_length * float(rng.uniform(water_bottle_frac_lo, water_bottle_frac_hi))
    inp["h_beacon"] = fuselage_length * float(rng.uniform(beacon_frac_lo, beacon_frac_hi))
    inp["h_battery_1"] = fuselage_length * float(rng.uniform(battery_1_frac_lo, battery_1_frac_hi))
    inp["h_battery_2"] = fuselage_length * float(rng.uniform(battery_2_frac_lo, battery_2_frac_hi))
    inp["h_battery_3"] = fuselage_length * float(rng.uniform(battery_3_frac_lo, battery_3_frac_hi))
    inp["h_avionics"] = fuselage_length * float(rng.uniform(avionics_frac_lo, avionics_frac_hi))
    inp["h_vertical_tail"] = fuselage_length * float(rng.uniform(vertical_tail_frac_lo, vertical_tail_frac_hi))
    inp["h_vertical_tail"] = max(inp["h_vertical_tail"], wing_location + min_wing_tail_gap * 0.5)
    inp["h_fuselage"] = 0.5 * fuselage_length
    # Fixed landing-gear stations: forward and aft halves of fuselage.
    inp["h_landing_gear_front"] = fuselage_length * float(loc_cfg["landing_gear_front_x_frac"])
    inp["h_landing_gear_rear"] = fuselage_length * float(loc_cfg["landing_gear_rear_x_frac"])

    # Store indices rather than full lookup-table objects to keep IPC pickle size small.
    # run_pipeline resolves indices back to full objects inside the worker.
    if discrete_probs:
        num_blades_probs = discrete_probs.get("num_blades", {})
        prob_2, prob_3 = num_blades_probs.get(2, 0.5), num_blades_probs.get(3, 0.5)
        num_blades = int(rng.choice([2, 3], p=[prob_2, prob_3]))
        blade_options = PROPELLER_BLADE_OPTIONS[num_blades]
        blade_probs = discrete_probs.get("blade_angle", {}).get(num_blades)
        blade_idx = int(rng.choice(len(blade_options), p=blade_probs)) if blade_probs else int(rng.integers(len(blade_options)))
        airfoil_probs = discrete_probs.get("airfoil")
        airfoil_idx = int(rng.choice(len(AIRFOILS), p=airfoil_probs)) if airfoil_probs else int(rng.integers(len(AIRFOILS)))
    else:
        num_blades   = int(rng.choice([2, 3]))
        blade_idx    = int(rng.integers(len(PROPELLER_BLADE_OPTIONS[num_blades])))
        airfoil_idx  = int(rng.integers(len(AIRFOILS)))

    inp["num_blades"]   = num_blades
    inp["blade_idx"]    = blade_idx
    inp["airfoil_idx"]  = airfoil_idx

    # Keep full objects under legacy keys for direct callers (serial path, tests).
    # run_pipeline overwrites from indices, so there is no inconsistency.
    inp["engine"]            = FIXED_MOTOR
    inp["blade_angle"]       = PROPELLER_BLADE_OPTIONS[num_blades][blade_idx]
    inp["airfoil_selection"] = AIRFOILS[airfoil_idx]
    inp["battery_mass_kg"] = ensure_real(SET_INPUTS["propulsion"]["battery_mass_kg"])
    # Compatibility aliases (derived, not source-of-truth)
    inp["h_payload"] = 0.5 * (inp["h_water_bottle"] + inp["h_beacon"])
    inp["h_battery"] = (inp["h_battery_1"] + inp["h_battery_2"] + inp["h_battery_3"]) / 3.0

    return inp


def build_velocity_vector(set_inputs: dict) -> list:
    """Velocity vector from 1 m/s to (required max speed + buffer). Use ceil so max_speed can reach required."""
    max_velocity = set_inputs["mission"]["required_max_speed_ms"] + VELOCITY_BUFFER_MS
    return list(range(1, int(math.ceil(max_velocity)) + 1, 1))


def run_velocity_sweep(ac: dict, velocity_vector: list, set_inputs: dict) -> None:
    """Run aero_trim, drag, propulsion for each velocity. Populates ac aero, drag, propulsion, performance PR/PA."""
    weight = ensure_real(ac["weight"]["total_weight"]) * set_inputs["environment"]["gravity_ms2"]
    density = set_inputs["environment"]["density_kgm3"]
    reference_area = ensure_real(ac["geometry"]["S_ref"])
    n = len(velocity_vector)

    ac["performance"]["PR"] = [0.0] * n
    ac["performance"]["PA"] = [0.0] * n

    for i, velocity in enumerate(velocity_vector):
        run_aero_trim(ac, velocity, i, set_inputs)
        run_drag(ac, velocity, i, set_inputs)
        propeller_efficiency, power_available = run_propulsion(ac, velocity, set_inputs)
        ac["propulsion"]["eta_prop"][i] = ensure_real(propeller_efficiency)
        ac["propulsion"]["PA"][i] = ensure_real(power_available)

        total_drag_coefficient = ensure_real(ac["drag"]["CD_total"][i])
        dynamic_pressure = 0.5 * density * velocity * velocity
        drag_force = dynamic_pressure * reference_area * total_drag_coefficient if reference_area > 0 else 0
        ac["performance"]["PR"][i] = ensure_real(drag_force * velocity)
        ac["performance"]["PA"][i] = power_available


def _set_early_fail_flags(ac: dict, set_inputs: dict) -> None:
    """Set flags for early-rejected aircraft (before velocity sweep)."""
    stab = ac["stability"]
    static_margin_pass = stab.get("static_margin_all_states_pass", True)

    ac["hard_constraint_result"] = {
        "mtow_pass": False,
        "wingspan_pass": False,
        "fuselage_diam_pass": False,
        "static_margin_pass": static_margin_pass,
        "stability_gates_pass": False,
        "trim_feasible": False,
        "cruise_power_pass": False,
        "takeoff_pass": False,
        "hard_constraints_pass": False,
    }
    ac["flags"] = {"hard_constraints_pass": False, "overall_pass": False}


def _check_early_rejection(ac: dict, set_inputs: dict) -> bool:
    """Cheap checks before expensive velocity sweep. Returns True if should reject early."""
    stab = ac["stability"]

    hc = ac.get("hard_constraint_result", {})
    return not (
        hc.get("wingspan_pass", False)
        and hc.get("fuselage_diam_pass", False)
        and hc.get("mtow_pass", False)
        and stab.get("static_margin_all_states_pass", True)
    )


def run_pipeline(ac: dict) -> None:
    """Execute full analysis pipeline for aircraft ac."""
    set_inputs = SET_INPUTS

    inp = ac["inputs"]

    # Resolve integer indices to full lookup-table objects (parallel path).
    if "airfoil_idx" in inp:
        inp["blade_angle"]       = PROPELLER_BLADE_OPTIONS[inp["num_blades"]][inp["blade_idx"]]
        inp["airfoil_selection"] = AIRFOILS[inp["airfoil_idx"]]
    inp["engine"] = FIXED_MOTOR
    assert inp["engine"]["type"] == "electric", "Only electric propulsion is supported"
    inp["battery_mass_kg"] = ensure_real(set_inputs["propulsion"]["battery_mass_kg"])
    if "h_payload" not in inp:
        inp["h_payload"] = 0.5 * (ensure_real(inp["h_water_bottle"]) + ensure_real(inp["h_beacon"]))
    if "h_battery" not in inp:
        inp["h_battery"] = (
            ensure_real(inp["h_battery_1"])
            + ensure_real(inp["h_battery_2"])
            + ensure_real(inp["h_battery_3"])
        ) / 3.0

    # Sanitize numeric scalars only; skip lookup-table dicts which never hold complex values.
    _sanitize_inp_scalars(inp)
    _clamp_inputs_to_valid_bounds(inp, set_inputs)

    airfoil_selection = inp.get("airfoil_selection", AIRFOILS[0])
    ac["airfoil"] = {
        "CL_max": airfoil_selection["CL_max"],
        "CL_vs_CD": airfoil_selection["CL_vs_CD"],
        "Cm_ac": airfoil_selection["Cm_ac"],
        "t_c": airfoil_selection["t_c"],
        "a0_per_rad": airfoil_selection["a0_per_rad"],
    }

    compute_geometry(ac)
    run_weight_module(ac, set_inputs)
    compute_cg(ac)

    geom = ac["geometry"]
    wingspan = ensure_real(geom.get("b", 0.0))
    fuselage_diam = ensure_real(inp.get("D_f", 0.0))
    mtow_pass = ensure_real(ac["weight"]["total_weight"]) <= MTOW_LIMIT_KG
    wingspan_pass = WINGSPAN_MIN_M <= wingspan <= WINGSPAN_MAX_M
    fuselage_diam_pass = FUSELAGE_DIAM_MIN_M <= fuselage_diam <= FUSELAGE_DIAM_MAX_M

    ac["hard_constraint_result"] = {
        "mtow_pass": mtow_pass,
        "wingspan_pass": wingspan_pass,
        "fuselage_diam_pass": fuselage_diam_pass,
    }

    run_stability_module(ac, set_inputs)

    ac["requirements"] = {
        "mission_distance_required_m": sum(seg.get("distance_m", 0.0) for seg in set_inputs["mission"].get("segments", [])),
        "required_stall_speed_ms": set_inputs["mission"].get("required_stall_speed_ms"),
        "required_max_speed_ms": set_inputs["mission"].get("required_max_speed_ms"),
        "static_margin_lower": set_inputs["mission"]["static_margin_lower"],
        "static_margin_upper": set_inputs["mission"]["static_margin_upper"],
        "outbound_velocity_constraint_ms": set_inputs["mission"].get("outbound_velocity_constraint_ms"),
        "mission_time_limit_s": set_inputs["mission"].get("mission_time_limit_s"),
        "min_aspect_ratio": set_inputs["mission"].get("min_aspect_ratio", 4.0),
    }

    if _check_early_rejection(ac, set_inputs):  # skip sweep if stability already fails
        _set_early_fail_flags(ac, set_inputs)
        ac["results"] = ac
        return

    velocity_vector = build_velocity_vector(set_inputs)
    ac["performance"]["velocity_vector"] = velocity_vector
    n = len(velocity_vector)

    ac["aero"] = init_velocity_arrays(n)
    ac["trim"] = {"delta_e": [0.0] * n, "alpha_trim": [0.0] * n}
    ac["drag"] = init_velocity_arrays(n)
    ac["propulsion"] = {"eta_prop": [0.0] * n, "PA": [0.0] * n}

    ac["performance"]["range"] = [0.0] * n
    run_velocity_sweep(ac, velocity_vector, set_inputs)

    ac["performance"]["CL"] = [ensure_real(x) for x in ac["aero"]["CL"]]
    ac["performance"]["delta_e"] = [ensure_real(x) for x in ac["trim"]["delta_e"]]
    ac["performance"]["CL_w"] = [ensure_real(x) for x in ac["aero"]["CL_w"]]
    ac["performance"]["CL_t"] = [ensure_real(x) for x in ac["aero"]["CL_t"]]
    ac["performance"]["CD_0"] = [ensure_real(x) for x in ac["drag"]["CD_0"]]
    ac["performance"]["CDi_w"] = [ensure_real(x) for x in ac["drag"]["CDi_w"]]
    ac["performance"]["CDi_t"] = [ensure_real(x) for x in ac["drag"]["CDi_t"]]
    ac["performance"]["CD_airfoil"] = [ensure_real(x) for x in ac["drag"]["CD_airfoil"]]
    ac["performance"]["CD_total"] = [ensure_real(x) for x in ac["drag"]["CD_total"]]
    ac["performance"]["eta_prop"] = [ensure_real(x) for x in ac["propulsion"]["eta_prop"]]

    if "PR" not in ac["performance"]:
        ac["performance"]["PR"] = [0.0] * n
    if "PA" not in ac["performance"]:
        ac["performance"]["PA"] = ac["propulsion"]["PA"]

    sanitize_to_real(ac["performance"])
    sanitize_to_real(ac["drag"])
    sanitize_to_real(ac["propulsion"])

    run_performance(ac, set_inputs)

    compute_stability_derivatives(ac, set_inputs)

    stability_pass, stability_failures = evaluate_stability_gates(ac)
    ac["stability_failures"] = stability_failures
    ac["stability_warnings"] = evaluate_stability_warnings(ac)

    sanitize_to_real(ac.get("performance", {}))
    sanitize_to_real(ac.get("weight", {}))
    sanitize_to_real(ac.get("stability", {}))
    sanitize_to_real(ac.get("geometry", {}))
    sanitize_to_real(ac.get("drag", {}))
    sanitize_to_real(ac.get("aero", {}))
    sanitize_to_real(ac.get("trim", {}))
    sanitize_to_real(ac.get("propulsion", {}))
    sanitize_to_real(ac.get("stability_derivatives", {}))

    perf = ac["performance"]
    stab = ac["stability"]

    stall_speed = ensure_real(perf["stall_speed"])
    max_speed = ensure_real(perf["max_speed"])
    static_margin_all_states_pass = stab.get("static_margin_all_states_pass", True)

    mission_result = ac.get("mission_result", {})
    mission_distance_pass = bool(mission_result.get("mission_distance_pass", False))
    mission_time_pass = bool(mission_result.get("mission_time_pass", False))
    mission_energy_pass = bool(mission_result.get("mission_energy_pass", True))
    mission_feasible_strict = bool(mission_result.get("mission_feasible_strict", False))
    mission_buffer_pass = bool(mission_result.get("mission_buffer_pass", False))
    phase2_admissible = bool(mission_result.get("phase2_admissible", False))
    buffer_deficit = ensure_real(mission_result.get("buffer_deficit", 1.0))

    trim_feasible = True
    for delta_e in perf.get("delta_e", []):
        if abs(ensure_real(delta_e)) > math.radians(25):
            trim_feasible = False
            break

    takeoff_v = TAKEOFF_POWER_SPEED_FACTOR * stall_speed
    takeoff_idx, _ = _find_takeoff_index(perf.get("velocity_vector", []), takeoff_v)
    pa_list = perf.get("PA", [])
    pr_list = perf.get("PR", [])
    takeoff_pass = (
        takeoff_idx is not None
        and takeoff_idx < len(pa_list)
        and takeoff_idx < len(pr_list)
        and ensure_real(pa_list[takeoff_idx]) >= ensure_real(pr_list[takeoff_idx])
    )
    cruise_power_pass = not any(
        ensure_real(pa) < ensure_real(pr)
        for pa, pr in zip(pa_list, pr_list)
    )
    static_margin_pass = static_margin_all_states_pass

    hard_constraint_result = ac.get("hard_constraint_result", {})
    hard_constraint_result.update(
        {
            "static_margin_pass": static_margin_pass,
            "stability_gates_pass": stability_pass,
            "trim_feasible": trim_feasible,
            "cruise_power_pass": cruise_power_pass,
            "takeoff_pass": takeoff_pass,
        }
    )
    hard_constraints_pass = (
        hard_constraint_result.get("mtow_pass", False)
        and hard_constraint_result.get("wingspan_pass", False)
        and hard_constraint_result.get("fuselage_diam_pass", False)
        and hard_constraint_result.get("static_margin_pass", False)
        and hard_constraint_result.get("stability_gates_pass", False)
        and hard_constraint_result.get("trim_feasible", False)
        and hard_constraint_result.get("cruise_power_pass", False)
        and hard_constraint_result.get("takeoff_pass", False)
    )
    hard_constraint_result["hard_constraints_pass"] = hard_constraints_pass
    ac["hard_constraint_result"] = hard_constraint_result

    ac["flags"] = {
        "stall_pass": stall_speed <= ensure_real(ac["requirements"].get("required_stall_speed_ms", float("inf"))),
        "speed_pass": max_speed >= ensure_real(ac["requirements"].get("required_max_speed_ms", 0.0)),
        "static_margin_pass": static_margin_pass,
        "stability_pass": stability_pass,
        "mtow_pass": hard_constraint_result["mtow_pass"],
        "wingspan_pass": hard_constraint_result["wingspan_pass"],
        "fuselage_diam_pass": hard_constraint_result["fuselage_diam_pass"],
        "trim_feasible": trim_feasible,
        "cruise_power_pass": cruise_power_pass,
        "takeoff_pass": takeoff_pass,
        "mission_distance_pass": mission_distance_pass,
        "mission_time_pass": mission_time_pass,
        "mission_energy_pass": mission_energy_pass,
        "mission_feasible_strict": mission_feasible_strict,
        "mission_buffer_pass": mission_buffer_pass,
        "phase2_admissible": phase2_admissible,
        "buffer_deficit": buffer_deficit,
        "hard_constraints_pass": hard_constraints_pass,
        "overall_pass": hard_constraints_pass,
    }

    ac["results"] = copy.deepcopy(ac)


def mark_failed_aircraft(ac: dict) -> None:
    """Mark aircraft as failed (early exit/exception). Individual flags=None = unevaluated; only overall_pass=False."""
    ac["hard_constraint_result"] = {
        "mtow_pass": False,
        "wingspan_pass": False,
        "fuselage_diam_pass": False,
        "static_margin_pass": False,
        "stability_gates_pass": False,
        "trim_feasible": False,
        "cruise_power_pass": False,
        "takeoff_pass": False,
        "hard_constraints_pass": False,
    }
    ac["flags"] = {"hard_constraints_pass": False, "overall_pass": False}
    ac["results"] = copy.deepcopy(ac)


def _worker_warmup(_dummy: int) -> int:
    """No-op for ProcessPoolExecutor warm-up; forces worker spawn before first real tasks."""
    return 1


_HEAVY_INP_KEYS = ("engine", "blade_angle", "airfoil_selection")


def evaluate_batch_worker(args: tuple) -> list:
    """Evaluate a batch of candidates. Returns list of (passed: bool, data). Top-level for pickling."""
    batch_inputs, record_failed = args
    results = []
    for inp in batch_inputs:
        # Drop heavy lookup-table objects; worker resolves them from indices in run_pipeline.
        for _k in _HEAVY_INP_KEYS:
            inp.pop(_k, None)
        ac = empty_ac()
        ac["inputs"] = inp
        try:
            run_pipeline(ac)
        except TypeError as e:
            if "complex" in str(e):
                for key in ("inputs", "weight", "geometry", "stability", "performance", "drag", "aero", "trim", "propulsion"):
                    if key in ac:
                        sanitize_to_real(ac[key])
                try:
                    run_pipeline(ac)
                except Exception:
                    mark_failed_aircraft(ac)
            else:
                mark_failed_aircraft(ac)
        except Exception:
            mark_failed_aircraft(ac)

        passed = ac.get("flags", {}).get("hard_constraints_pass", False)
        ac.pop("results", None)  # strip deepcopy before IPC return to reduce memory
        if passed:
            results.append((True, ac))
        else:
            results.append((False, ac if record_failed else {"flags": ac.get("flags", {})}))
    return results


def evaluate_candidate_worker(candidate_inputs: dict) -> dict:
    """Evaluate one candidate aircraft. Never raises; returns failed aircraft on exception."""
    ac = empty_ac()
    ac["inputs"] = copy.deepcopy(candidate_inputs)
    try:
        run_pipeline(ac)
        return ac
    except TypeError as e:
        if "complex" in str(e):
            for key in (
                "inputs",
                "weight",
                "geometry",
                "stability",
                "performance",
                "drag",
                "aero",
                "trim",
                "propulsion",
            ):
                if key in ac:
                    sanitize_to_real(ac[key])
            try:
                run_pipeline(ac)
                return ac
            except Exception:
                mark_failed_aircraft(ac)
                return ac
        else:
            mark_failed_aircraft(ac)
            return ac
    except Exception:
        mark_failed_aircraft(ac)
        return ac


def _find_takeoff_index(velocity_vector: list, target_velocity: float):
    if not velocity_vector:
        return None, None
    for i, velocity in enumerate(velocity_vector):
        if velocity >= target_velocity or i == len(velocity_vector) - 1:
            return i, velocity
    return None, None
