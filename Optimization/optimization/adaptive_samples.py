"""Adaptive sample size based on design space shrinkage."""

import numpy as np

from utils import ensure_real

# Keys in location_config that define continuous ranges (lo, hi)
_LOCATION_FRAC_KEYS = [
    "wing_frac",
    "tail_frac",
    "water_bottle_frac",
    "beacon_frac",
    "battery_1_frac",
    "battery_2_frac",
    "battery_3_frac",
    "avionics_frac",
    "vertical_tail_frac",
]


def _range_width_from_spec(spec):
    """Compute effective range width for a variable spec (center, delta, shape)."""
    if not spec or "delta" not in spec:
        return None
    center = ensure_real(spec.get("center", 0))
    delta = ensure_real(spec.get("delta", 0))
    shape = spec.get("shape", "uniform")
    if shape == "uniform":
        return 2.0 * delta
    if shape == "normal":
        return 6.0 * delta
    return 2.0 * delta


def _get_var_width(ranges, group_name, var_name, spec=None):
    """Get range width for a single variable in ranges."""
    if spec is None:
        spec = ranges.get(group_name, {}).get(var_name, {})
    if spec and "center" in spec and "delta" in spec:
        return _range_width_from_spec(spec)
    return None


def _collect_shrink_ratios(
    base_ranges,
    base_location_config,
    current_ranges,
    current_location_config,
):
    """Collect shrink_ratio = current_width/initial_width for each continuous variable."""
    ratios = []
    for group_name, group in base_ranges.items():
        for var_name, base_spec in group.items():
            if not base_spec or "center" not in base_spec or "delta" not in base_spec:
                continue
            init_width = _get_var_width(base_ranges, group_name, var_name, base_spec)
            curr_spec = current_ranges.get(group_name, {}).get(var_name, {})
            curr_width = _get_var_width(current_ranges, group_name, var_name, curr_spec)
            if init_width is not None and init_width > 0 and curr_width is not None and curr_width > 0:
                ratios.append(curr_width / init_width)
    for key in _LOCATION_FRAC_KEYS:
        base_val = base_location_config.get(key)
        curr_val = current_location_config.get(key)
        if isinstance(base_val, (list, tuple)) and len(base_val) >= 2:
            base_lo, base_hi = ensure_real(base_val[0]), ensure_real(base_val[1])
            init_width = base_hi - base_lo
            if init_width > 0 and isinstance(curr_val, (list, tuple)) and len(curr_val) >= 2:
                curr_lo, curr_hi = ensure_real(curr_val[0]), ensure_real(curr_val[1])
                curr_width = curr_hi - curr_lo
                if curr_width > 0:
                    ratios.append(curr_width / init_width)
    return np.array(ratios) if ratios else np.array([1.0])


def compute_global_shrink_factor(
    base_ranges,
    base_location_config,
    current_ranges,
    current_location_config,
):
    """
    Compute global shrink factor: mean of (current_width / initial_width) over all
    continuous variables. Returns 1.0 when ranges match initial, smaller as they shrink.
    """
    ratios = _collect_shrink_ratios(
        base_ranges,
        base_location_config,
        current_ranges,
        current_location_config,
    )
    return float(np.mean(ratios))


def compute_adaptive_sample_size(
    base_ranges,
    base_location_config,
    current_ranges,
    current_location_config,
    max_samples,
    min_samples,
    run_id=1,
    n_runs=1,
    run_decay_per_iter=0.15,
    run_decay_min=0.01,
):
    """
    Compute sample count that decreases as design space shrinks and over iterations.

    Combines:
      1. Shrink factor: how much ranges have narrowed vs initial
      2. Run decay: gradual reduction each run so later iterations use fewer samples

    effective_shrink = shrink_factor * run_decay
    samples = min_samples + (max_samples - min_samples) * effective_shrink
    """
    shrink_factor = compute_global_shrink_factor(
        base_ranges,
        base_location_config,
        current_ranges,
        current_location_config,
    )
    run_decay = max(run_decay_min, 1.0 - run_decay_per_iter * (run_id - 1))
    effective_shrink = shrink_factor * run_decay
    min_s, max_s = min(min_samples, max_samples), max(min_samples, max_samples)
    raw = min_s + (max_s - min_s) * effective_shrink
    samples = int(np.round(np.clip(raw, min_s, max_s)))
    return max(samples, min_samples)
