"""I/O and serialization utilities."""

import json
import pickle
import numpy as np
from pathlib import Path


def to_serializable(obj):
    """Convert numpy types for JSON serialization."""
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    return obj


def simplify_aircraft(ac):
    """Extract inputs and requirement values for compact logging."""
    inp = ac.get("inputs", {})
    flags = ac.get("flags", {})
    req = ac.get("requirements", {})
    perf = ac.get("performance", {})
    stab = ac.get("stability", {})

    inputs = {}
    for key, val in inp.items():
        if key in ("engine", "blade_angle", "airfoil_selection"):
            continue
        if isinstance(val, (int, float)):
            inputs[key] = float(val) if isinstance(val, (np.floating, np.integer)) else val

    eng = inp.get("engine", {})
    if eng:
        inputs["engine"] = eng.get("model", eng.get("type", "?"))
        inputs["shaft_power_W"] = eng.get("shaft_power_W")
    blade = inp.get("blade_angle", {})
    if blade:
        inputs["blade_angle_deg"] = blade.get("angle_deg")
    inputs["num_blades"] = inp.get("num_blades")
    airf = inp.get("airfoil_selection", {})
    inputs["airfoil"] = airf.get("name", "?") if isinstance(airf, dict) else "?"

    mission = ac.get("mission_result", {})
    hard = ac.get("hard_constraint_result", {})
    summary = {
        "stall_speed": {
            "achieved_ms": perf.get("stall_speed"),
            "required_ms": req.get("required_stall_speed_ms"),
            "pass": flags.get("stall_pass"),
        },
        "max_speed": {
            "achieved_ms": perf.get("max_speed"),
            "required_ms": req.get("required_max_speed_ms"),
            "pass": flags.get("speed_pass"),
        },
        "static_margin": {
            "achieved": stab.get("static_margin"),
            "required": [req.get("static_margin_lower"), req.get("static_margin_upper")],
            "pass": flags.get("static_margin_pass"),
        },
        "hard_constraints_pass": hard.get("hard_constraints_pass", flags.get("hard_constraints_pass")),
        "mission_result": {
            "completion_fraction": mission.get("completion_fraction"),
            "energy_margin_fraction": mission.get("energy_margin_fraction"),
            "time_margin_s": mission.get("time_margin_s"),
            "mission_feasible_strict": mission.get("mission_feasible_strict"),
            "phase2_admissible": mission.get("phase2_admissible"),
        },
    }
    return to_serializable({"inputs": inputs, "requirements": summary})


def save_run_results(output_dir, run_id, passing, rejected, top_k_save=0, failure_counts=None):
    """Save passing and rejected aircraft to JSON. Uses compact format for large lists.
    top_k_save: if >0, only save top K passing. failure_counts: when rejected not stored, save summary."""
    run_dir = Path(output_dir) / f"run_{run_id}"
    run_dir.mkdir(exist_ok=True)
    to_save = passing[:top_k_save] if top_k_save > 0 else passing
    indent = 2 if len(to_save) <= 50 else None
    with open(run_dir / "passing.json", "w") as f:
        json.dump([simplify_aircraft(ac) for ac in to_save], f, indent=indent)
    if rejected:
        with open(run_dir / "rejected.json", "w") as f:
            json.dump([simplify_aircraft(ac) for ac in rejected[:50]], f, indent=2)
    elif failure_counts:
        with open(run_dir / "rejected_summary.json", "w") as f:
            json.dump(failure_counts, f, indent=2)
    return run_dir


def save_updated_ranges(run_dir, current_ranges, location_config, iter_stats):
    """Save CE-updated ranges to JSON."""
    flattened = {}
    for group_name, group in current_ranges.items():
        for var_name, spec in group.items():
            if "center" in spec and "delta" in spec:
                flattened[f"{group_name}.{var_name}"] = {
                    "center": spec["center"],
                    "delta": spec["delta"],
                    "shape": spec.get("shape", "normal"),
                }
    flattened["location_config"] = location_config
    flattened["iteration_stats"] = to_serializable(iter_stats)
    with open(run_dir / "updated_ranges.json", "w") as f:
        json.dump(flattened, f, indent=2)


def save_checkpoint(checkpoint_dir, run_id, current_ranges, current_location_config,
                    discrete_probs, best_overall, passing_weights_by_iteration, rng,
                    current_phase=1, runs_since_last_transition=0,
                    phase1_transition_run=None, phase2_transition_run=None,
                    recent_phase2_buffer_activity=None,
                    iteration_stats_history=None):
    """Save lightweight checkpoint for resume. Uses pickle for complex state."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "run_id": run_id,
        "current_ranges": current_ranges,
        "current_location_config": current_location_config,
        "discrete_probs": discrete_probs,
        "best_overall": best_overall,
        "passing_weights_by_iteration": passing_weights_by_iteration,
        "rng_state": rng.bit_generator.state,
        "current_phase": current_phase,
        "runs_since_last_transition": runs_since_last_transition,
        "phase1_transition_run": phase1_transition_run,
        "phase2_transition_run": phase2_transition_run,
        "recent_phase2_buffer_activity": recent_phase2_buffer_activity or [],
        "iteration_stats_history": iteration_stats_history or [],
    }
    with open(checkpoint_dir / "checkpoint.pkl", "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(checkpoint_dir / "checkpoint_meta.json", "w") as f:
        json.dump({"run_id": run_id}, f, indent=2)


def load_checkpoint(checkpoint_path):
    """Load checkpoint. Returns dict with run_id, current_ranges, etc., and rng_state for RNG restore."""
    checkpoint_path = Path(checkpoint_path)
    with open(checkpoint_path / "checkpoint.pkl", "rb") as f:
        return pickle.load(f)
