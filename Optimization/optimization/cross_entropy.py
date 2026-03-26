"""Cross-entropy updates with phase-aware mission ranking."""

import copy
import numpy as np

from utils import ensure_real
from config.constants import (
    DEFAULT_MIN_PASSING_THRESHOLD,
    DEFAULT_ELITE_FRACTION,
    DEFAULT_MIN_STD_FRACTION,
    DEFAULT_ALPHA,
    DEFAULT_DISCRETE_MIN_PROB,
    EPSILON,
    MIN_WEIGHT_KG,
    CE_BOUNDARY_PROXIMITY_FRACTION,
    CE_BOUNDARY_MIN_DELTA_FRACTION,
    PHASE2_USE_BUFFER_ZONE,
)
from config.constants import SWEEP_LIMIT_RAD

# Bounds for CE update — must match pipeline _clamp_inputs_to_valid_bounds and
# CONTINUOUS_VARIABLES sampling ranges in config/inputs.py.
# (min, max) prevents the distribution from collapsing outside physically valid regions.
CE_VAR_BOUNDS = {
    "S_w": (0.07, 0.27),
    "AR": (3.0, 25.0),
    "taper_ratio": (0.25, 0.99),
    "sweep": (-SWEEP_LIMIT_RAD, SWEEP_LIMIT_RAD),
    "S_t_ratio": (0.05, 0.30),
    "AR_t": (2.0, 8.0),
    "incidence_angle": (-0.2, 0.2),
    "S_v_ratio": (0.02, 0.15),
    "AR_v": (0.5, 4.0),
    "l_f": (0.5, 4.0),
    "W_f": (0.1143, 0.127),
    "D_f": (0.1143, 0.127),
}


def _mission(ac: dict) -> dict:
    return ac.get("mission_result", {})


def _phase_filter(aircraft_list, phase: int):
    if phase == 1:
        return [ac for ac in aircraft_list if ac.get("flags", {}).get("hard_constraints_pass", False)]
    if phase == 2:
        return [
            ac
            for ac in aircraft_list
            if ac.get("flags", {}).get("hard_constraints_pass", False)
            and _mission(ac).get("phase2_admissible", False)
        ]
    return [
        ac
        for ac in aircraft_list
        if ac.get("flags", {}).get("hard_constraints_pass", False)
        and _mission(ac).get("mission_feasible_strict", False)
    ]


def _phase1_sort_key(ac):
    m = _mission(ac)
    return (
        -ensure_real(m.get("completion_fraction", 0.0)),
        -ensure_real(m.get("energy_margin_fraction", 0.0)),
        -ensure_real(m.get("time_margin_norm", 0.0)),
    )


def _phase2_tiers(aircraft_list):
    tier1 = [ac for ac in aircraft_list if _mission(ac).get("mission_feasible_strict", False)]
    tier2 = [
        ac
        for ac in aircraft_list
        if not _mission(ac).get("mission_feasible_strict", False)
        and (PHASE2_USE_BUFFER_ZONE and _mission(ac).get("mission_buffer_pass", False))
    ]
    tier1_sorted = sorted(
        tier1,
        key=lambda ac: -min(
            ensure_real(_mission(ac).get("energy_margin_norm", 0.0)),
            ensure_real(_mission(ac).get("time_margin_norm", 0.0)),
        ),
    )
    tier2_sorted = sorted(tier2, key=lambda ac: ensure_real(_mission(ac).get("buffer_deficit", 1e9)))
    return tier1_sorted, tier2_sorted


def _phase3_sort_key(ac):
    m = _mission(ac)
    return (
        -ensure_real(m.get("energy_margin_norm", 0.0)),
        -ensure_real(m.get("time_margin_norm", 0.0)),
    )


def _ce_fitness(ac, phase: int) -> float:
    m = _mission(ac)
    if phase == 1:
        return (
            0.55 * ensure_real(m.get("completion_fraction", 0.0))
            + 0.25 * ensure_real(m.get("energy_margin_fraction", 0.0))
            + 0.20 * ensure_real(m.get("time_margin_norm", 0.0))
        )
    if phase == 2:
        if m.get("mission_feasible_strict", False):
            return min(
                ensure_real(m.get("energy_margin_norm", 0.0)),
                ensure_real(m.get("time_margin_norm", 0.0)),
            )
        return 1e-6 / (1.0 + ensure_real(m.get("buffer_deficit", 1e9)))
    return (
        0.55 * ensure_real(m.get("energy_margin_norm", 0.0))
        + 0.45 * ensure_real(m.get("time_margin_norm", 0.0))
    )


def update_distributions_cross_entropy(
    aircraft_list,
    old_ranges,
    old_location_config,
    base_ranges,
    base_location_config,
    min_passing_threshold=DEFAULT_MIN_PASSING_THRESHOLD,
    elite_fraction=DEFAULT_ELITE_FRACTION,
    min_std_fraction=DEFAULT_MIN_STD_FRACTION,
    alpha=DEFAULT_ALPHA,
    discrete_min_prob=DEFAULT_DISCRETE_MIN_PROB,
    phase=1,
    phase_config=None,
):
    from config.inputs import PROPELLER_BLADE_OPTIONS, AIRFOILS

    iteration_stats = {
        "n_generated": None,
        "n_passing": len(aircraft_list),
        "n_elite": None,
        "phase": phase,
        "updated_params": {},
    }

    admissible = _phase_filter(aircraft_list, phase)
    iteration_stats["n_phase_admissible"] = len(admissible)
    iteration_stats["n_strict_feasible"] = sum(1 for ac in aircraft_list if _mission(ac).get("mission_feasible_strict", False))
    iteration_stats["n_buffer_only"] = sum(
        1 for ac in aircraft_list
        if _mission(ac).get("phase2_admissible", False) and not _mission(ac).get("mission_feasible_strict", False)
    )
    completion_vals = [ensure_real(_mission(ac).get("completion_fraction", 0.0)) for ac in aircraft_list]
    energy_vals = [ensure_real(_mission(ac).get("energy_margin_fraction", 0.0)) for ac in aircraft_list]
    time_vals = [ensure_real(_mission(ac).get("time_margin_s", 0.0)) for ac in aircraft_list]
    iteration_stats["median_completion_fraction"] = float(np.median(completion_vals)) if completion_vals else 0.0
    iteration_stats["median_energy_margin_fraction"] = float(np.median(energy_vals)) if energy_vals else 0.0
    iteration_stats["median_time_margin_s"] = float(np.median(time_vals)) if time_vals else 0.0

    if not admissible:
        return old_ranges, old_location_config, None, iteration_stats

    if len(admissible) < min_passing_threshold:
        iteration_stats["skipped_update"] = True
        iteration_stats["reason"] = f"Fewer than {min_passing_threshold} passing aircraft"
        return old_ranges, old_location_config, None, iteration_stats

    if phase == 2:
        tier1_sorted, tier2_sorted = _phase2_tiers(admissible)
        n_elite = max(1, int(np.ceil(len(admissible) * elite_fraction)))
        elite = tier1_sorted[:n_elite]
        if len(elite) < n_elite:
            elite.extend(tier2_sorted[: n_elite - len(elite)])
        iteration_stats["buffer_zone_active"] = any(
            not _mission(ac).get("mission_feasible_strict", False) for ac in elite
        )
    elif phase == 1:
        admissible_sorted = sorted(admissible, key=_phase1_sort_key)
        n_elite = max(1, int(np.ceil(len(admissible_sorted) * elite_fraction)))
        elite = admissible_sorted[:n_elite]
        iteration_stats["buffer_zone_active"] = False
    else:
        admissible_sorted = sorted(admissible, key=_phase3_sort_key)
        n_elite = max(1, int(np.ceil(len(admissible_sorted) * elite_fraction)))
        elite = admissible_sorted[:n_elite]
        iteration_stats["buffer_zone_active"] = False

    iteration_stats["n_elite"] = n_elite

    fitness = np.array([max(EPSILON, _ce_fitness(ac, phase)) for ac in elite], dtype=float)
    weights_normalized = fitness / max(EPSILON, fitness.sum())

    new_ranges = _update_continuous_vars(
        elite, old_ranges, base_ranges, weights_normalized, min_std_fraction, alpha, iteration_stats
    )
    discrete_probs = _update_discrete_probs(
        elite, weights_normalized, PROPELLER_BLADE_OPTIONS, AIRFOILS, discrete_min_prob
    )
    new_location_config = _update_location_config(
        elite, old_location_config, base_location_config, weights_normalized,
        min_std_fraction, alpha
    )

    return new_ranges, new_location_config, discrete_probs, iteration_stats


def _update_continuous_vars(passing, old_ranges, base_ranges, weights_normalized, min_std_fraction, alpha, stats):
    """Update continuous variable distributions from elite aircraft."""
    var_values = {}
    for ac in passing:
        for var_name, val in ac.get("inputs", {}).items():
            if var_name in ("engine", "blade_angle", "airfoil_selection", "num_blades"):
                continue
            if isinstance(val, (int, float)):
                var_values.setdefault(var_name, []).append(val)

    new_ranges = copy.deepcopy(old_ranges)
    for group_name, group in new_ranges.items():
        for var_name, spec in group.items():
            if not spec or "center" not in spec or "delta" not in spec:
                continue
            if var_name == "battery_mass_kg":
                continue
            old_center = old_ranges[group_name][var_name]["center"]
            old_delta = old_ranges[group_name][var_name]["delta"]
            orig_delta = base_ranges.get(group_name, {}).get(var_name, {}).get("delta", old_delta)

            if var_name not in var_values:
                continue
            vals = np.array([ensure_real(v) for v in var_values[var_name]])
            w = weights_normalized

            weighted_mean = float(np.sum(w * vals))
            weighted_var = float(np.sum(w * (vals - weighted_mean) ** 2))
            sigma = float(np.sqrt(max(weighted_var, EPSILON)))
            sigma = max(ensure_real(sigma), min_std_fraction * ensure_real(orig_delta))

            new_center = ensure_real(alpha * weighted_mean + (1 - alpha) * ensure_real(old_center))
            new_delta = ensure_real(alpha * sigma + (1 - alpha) * ensure_real(old_delta))

            # Clamp center/delta so sampled values never hit zero or out-of-bounds
            # (sample_aircraft uses center ± 3*delta for normal; pipeline clamps, but
            # CE should not produce degenerate distributions when ranges narrow)
            bounds = CE_VAR_BOUNDS.get(var_name)
            if bounds:
                lo, hi = bounds
                span = max(1e-12, ensure_real(hi) - ensure_real(lo))
                new_center = max(lo, min(hi, new_center))
                # Max delta so center ± 3*delta stays in [lo, hi]
                max_delta_low = max(1e-8, (new_center - lo) / 3.0) if new_center > lo else 1e-8
                max_delta_hi = max(1e-8, (hi - new_center) / 3.0) if hi > new_center else 1e-8
                # When center is near a bound, enforce minimum delta to keep exploration
                dist_from_lo = max(0.0, new_center - lo)
                dist_from_hi = max(0.0, hi - new_center)
                near_bound = (
                    dist_from_lo < CE_BOUNDARY_PROXIMITY_FRACTION * span
                    or dist_from_hi < CE_BOUNDARY_PROXIMITY_FRACTION * span
                )
                min_delta = (
                    max(1e-8, CE_BOUNDARY_MIN_DELTA_FRACTION * span)
                    if near_bound
                    else 1e-8
                )
                new_delta = max(min_delta, min(new_delta, max_delta_low, max_delta_hi))
                new_delta = min(new_delta, max_delta_low, max_delta_hi)

            spec["center"] = new_center
            spec["delta"] = new_delta
            spec["shape"] = "normal"
            stats["updated_params"][f"{group_name}.{var_name}"] = {"center": new_center, "delta": new_delta}

    return new_ranges


def _update_discrete_probs(passing, weights_normalized, blade_options, airfoils, discrete_min_prob):
    """Update discrete variable probabilities from passing aircraft."""
    num_blades_probs = {2: 0.0, 3: 0.0}
    blade_angle_probs = {2: np.zeros(len(blade_options[2])), 3: np.zeros(len(blade_options[3]))}
    airfoil_probs = np.zeros(len(airfoils))

    for i, ac in enumerate(passing):
        inp = ac.get("inputs", {})
        weight = weights_normalized[i]
        num_blades = inp.get("num_blades", 3)
        if num_blades in (2, 3):
            num_blades_probs[num_blades] += weight
        blade_deg = inp.get("blade_angle", {}).get("angle_deg")
        # Only update the blade-angle distribution for the blade count this aircraft actually uses.
        # Previously the inner loop ran over both (2, 3), cross-contaminating distributions.
        if num_blades in (2, 3):
            for j, opt in enumerate(blade_options[num_blades]):
                if opt.get("angle_deg") == blade_deg:
                    blade_angle_probs[num_blades][j] += weight
                    break
        airfoil_name = inp.get("airfoil_selection", {}).get("name", "") if isinstance(inp.get("airfoil_selection"), dict) else ""
        for k, airf in enumerate(airfoils):
            if airf.get("name") == airfoil_name:
                airfoil_probs[k] += weight
                break

    def apply_min_floor(probs, floor=discrete_min_prob):
        probs = np.maximum(np.array(probs, dtype=float), floor)
        return (probs / probs.sum()).tolist()

    nb_sum = num_blades_probs[2] + num_blades_probs[3]
    if nb_sum > 0:
        prob_2 = max(discrete_min_prob, num_blades_probs[2] / nb_sum)
        prob_3 = max(discrete_min_prob, num_blades_probs[3] / nb_sum)
        num_blades_probs = {2: prob_2 / (prob_2 + prob_3), 3: prob_3 / (prob_2 + prob_3)}
    else:
        num_blades_probs = {2: 0.5, 3: 0.5}

    return {
        "num_blades": num_blades_probs,
        "blade_angle": {nb: apply_min_floor(blade_angle_probs[nb]) for nb in (2, 3)},
        "airfoil": apply_min_floor(airfoil_probs),
    }


def _update_location_config(passing, old_loc, base_loc, weights_normalized, min_std_fraction, alpha):
    """Update location config (fractions of l_f) with weighted mean and std."""
    frac_keys = [
        ("wing_frac", "h_wing"),
        ("tail_frac", "h_tail"),
        ("water_bottle_frac", "h_water_bottle"),
        ("beacon_frac", "h_beacon"),
        ("battery_1_frac", "h_battery_1"),
        ("battery_2_frac", "h_battery_2"),
        ("battery_3_frac", "h_battery_3"),
        ("avionics_frac", "h_avionics"),
        ("vertical_tail_frac", "h_vertical_tail"),
    ]
    new_loc = copy.deepcopy(old_loc)
    for key, h_key in frac_keys:
        frac_vals = []
        for ac in passing:
            fuselage_length = ensure_real(ac.get("inputs", {}).get("l_f", 1.0))
            if fuselage_length > 0:
                frac_vals.append(ensure_real(ac["inputs"].get(h_key, 0)) / fuselage_length)
        if not frac_vals:
            continue
        frac_vals = np.array([ensure_real(f) for f in frac_vals])
        weighted_mean_frac = float(np.sum(weights_normalized * frac_vals))
        sigma_frac = float(np.sqrt(max(float(np.sum(weights_normalized * (frac_vals - weighted_mean_frac) ** 2)), EPSILON)))
        base_lo, base_hi = ensure_real(base_loc[key][0]), ensure_real(base_loc[key][1])
        orig_span = (base_hi - base_lo) / 2
        sigma_frac = max(ensure_real(sigma_frac), min_std_fraction * orig_span)
        old_lo, old_hi = ensure_real(old_loc[key][0]), ensure_real(old_loc[key][1])
        old_center = (old_lo + old_hi) / 2
        old_half_span = (old_hi - old_lo) / 2
        new_center = ensure_real(alpha * weighted_mean_frac + (1 - alpha) * old_center)
        new_half_span = ensure_real(alpha * sigma_frac + (1 - alpha) * old_half_span)
        new_lo = max(base_lo, new_center - new_half_span)
        new_hi = min(base_hi, new_center + new_half_span)
        if new_hi > new_lo:
            new_loc[key] = (float(new_lo), float(new_hi))

    if "tail_frac" in new_loc and "wing_frac" in new_loc:
        min_gap = ensure_real(new_loc.get("min_wing_tail_gap_frac", 0.1))
        tail_lo = ensure_real(new_loc["tail_frac"][0])
        wing_hi = ensure_real(new_loc["wing_frac"][1])
        if tail_lo <= wing_hi:
            tail_hi = ensure_real(new_loc["tail_frac"][1])
            new_loc["tail_frac"] = (wing_hi + min_gap, max(tail_hi, wing_hi + min_gap + 0.02))

    return new_loc
