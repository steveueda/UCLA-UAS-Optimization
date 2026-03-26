"""
Monte Carlo Aircraft Design Optimizer — Main entry point.

Pipeline: sample design variables → generate aircraft → evaluate constraints →
compute performance → store results → update distributions.
"""

# Use non-interactive backend before any matplotlib import. Avoids tkinter
# "main thread is not in main loop" errors when running with ProcessPoolExecutor.
import matplotlib
matplotlib.use("Agg")

import argparse
import copy
import gc
import json
import os
import sys
import time
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt

from core.aircraft import empty_ac
from core.pipeline import sample_aircraft, run_pipeline, evaluate_candidate_worker, evaluate_batch_worker, _worker_warmup
from core.modules.stability import compute_stability_derivatives
from config.inputs import SET_INPUTS, PHASE_CONFIGS
from utils import ensure_real, sanitize_to_real
from config.inputs import get_ranges_copy, get_location_config_copy
from optimization import update_distributions_cross_entropy, compute_adaptive_sample_size
from utils import to_serializable, simplify_aircraft, save_run_results, save_updated_ranges, save_checkpoint, load_checkpoint
from output_packaging import package_best_aircraft
from plotting import (
    plot_design_convergence,
    build_performance_tables,
    plot_best_aircraft_performance,
    plot_weight_breakdown,
)
from config.constants import (
    DEFAULT_MIN_PASSING_THRESHOLD,
    DEFAULT_ELITE_FRACTION,
    DEFAULT_MIN_STD_FRACTION,
    DEFAULT_ALPHA,
    ALPHA_MIN_FIRST_RUN,
    DEFAULT_DISCRETE_MIN_PROB,
    DEFAULT_MIN_SAMPLES,
    DEFAULT_RUN_DECAY_PER_ITER,
    RUN_DECAY_MIN,
    DEFAULT_HISTOGRAM_BINS,
    HISTOGRAM_MARGIN_FRACTION,
    HISTOGRAM_MIN_MARGIN_KG,
    CONVERGE_IMPROVEMENT_THRESHOLD,
    CONVERGE_PLATEAU_RUNS,
    CONVERGE_SHRINK_THRESHOLD,
    PHASE1_MIN_FEASIBLE_FRACTION,
    PHASE1_MIN_ELITE_COMPLETION_FRACTION,
    PHASE1_MIN_RUNS,
    PHASE1_MAX_SHRINK_BEFORE_TRANSITION,
    PHASE2_MIN_FEASIBLE_FRACTION,
    PHASE2_STABLE_RUNS,
    PHASE2_MIN_RUNS,
    PHASE2_MIN_ELITE_ENERGY_MARGIN,
    PHASE_TRANSITION_WIDEN_FACTOR,
    PHASE_TRANSITION_CONSERVATIVE_RUNS,
)
from optimization.adaptive_samples import compute_global_shrink_factor

# Default workers: use most cores for large runs; min(6, cpu_count) for backward compat
_DEFAULT_MAX_WORKERS = min(max(1, (os.cpu_count() or 4) - 1), 32)

PROGRESS_BAR_WIDTH = 32

# Use Unicode block chars when stdout supports UTF-8; fallback to ASCII
_PROGRESS_FILL = "█"
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    _PROGRESS_FILL = "="

_progress_use_ascii = False  # set True if Unicode write fails


def _fmt_time(seconds):
    """Format seconds as H:MM:SS (hours only when >= 1 h)."""
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sc = divmod(rem, 60)
    return f"{h}:{m:02d}:{sc:02d}" if h else f"{m}:{sc:02d}"


def _progress_bar(completed, total, passing, prefix="  ", elapsed_s=None):
    """Print a single-line progress bar with elapsed time and ETA."""
    global _progress_use_ascii
    if total <= 0:
        return
    pct = completed / total
    # Update once per chunk (chunk_size-aligned) or at 1% intervals, whichever
    # is coarser.  This makes the first tick appear after one batch rather than
    # two, and avoids thousands of no-op calls on small chunk sizes.
    step = max(1, total // 100)
    if completed < total and completed % step != 0:
        return
    filled = int(PROGRESS_BAR_WIDTH * pct)
    empty = PROGRESS_BAR_WIDTH - filled
    fill_ch = "=" if _progress_use_ascii else _PROGRESS_FILL
    if filled > 0 and filled < PROGRESS_BAR_WIDTH:
        bar = fill_ch * (filled - 1) + ">" + " " * empty
    else:
        bar = fill_ch * filled + " " * empty
    total_str = f"{total:,}" if total >= 1000 else str(total)
    completed_str = f"{completed:,}" if completed >= 1000 else str(completed)
    msg = f"{prefix}[{bar}] {pct*100:5.1f}% ({completed_str}/{total_str})  passing: {passing}"
    if elapsed_s is not None:
        elapsed_str = _fmt_time(elapsed_s)
        if completed > 0 and completed < total:
            eta_s = elapsed_s * (total - completed) / completed
            eta_str = _fmt_time(eta_s)
            msg += f"  |  {elapsed_str} elapsed  ETA {eta_str}"
        else:
            msg += f"  |  {elapsed_str} elapsed"
    try:
        sys.stdout.write(f"\r{msg}")
        sys.stdout.flush()
    except UnicodeEncodeError:
        _progress_use_ascii = True
        _progress_bar(completed, total, passing, prefix, elapsed_s)


def _check_converged(
    phase_best_metric_history,
    base_ranges,
    base_location_config,
    current_ranges,
    current_location_config,
):
    """Return (converged, reason). In Phase 3 convergence uses mission-margin plateau."""
    if len(phase_best_metric_history) < CONVERGE_PLATEAU_RUNS:
        return False, None

    shrink = compute_global_shrink_factor(
        base_ranges, base_location_config, current_ranges, current_location_config
    )
    if shrink < CONVERGE_SHRINK_THRESHOLD:
        return True, f"design space shrunk to {shrink:.1%} of initial"

    best_metrics = [m for m in phase_best_metric_history if m is not None]
    if len(best_metrics) < CONVERGE_PLATEAU_RUNS:
        return False, None

    recent = best_metrics[-CONVERGE_PLATEAU_RUNS:]
    best_recent = max(recent)
    prev_best = (
        max(best_metrics[:-CONVERGE_PLATEAU_RUNS])
        if len(best_metrics) > CONVERGE_PLATEAU_RUNS
        else best_recent
    )
    improvement = (best_recent - prev_best) / max(1e-12, abs(prev_best))
    if improvement < CONVERGE_IMPROVEMENT_THRESHOLD:
        return True, f"mission margin plateaued (improvement {improvement:.2%} over last {CONVERGE_PLATEAU_RUNS} runs)"

    return False, None


def _rank_aircraft(ac, phase):
    """Phase-aware rank key. Lower tuple is better."""
    mission = ac.get("mission_result", {})
    if phase == 1:
        return (
            -ensure_real(mission.get("completion_fraction", 0.0)),
            -ensure_real(mission.get("energy_margin_fraction", 0.0)),
            -ensure_real(mission.get("time_margin_norm", 0.0)),
        )
    if phase == 2:
        strict = bool(mission.get("mission_feasible_strict", False))
        if strict:
            return (
                0,
                -min(
                    ensure_real(mission.get("energy_margin_norm", 0.0)),
                    ensure_real(mission.get("time_margin_norm", 0.0)),
                ),
            )
        return (1, ensure_real(mission.get("buffer_deficit", 1e9)))
    return (
        -ensure_real(mission.get("energy_margin_norm", 0.0)),
        -ensure_real(mission.get("time_margin_norm", 0.0)),
    )


def _phase_metric_for_convergence(ac):
    mission = ac.get("mission_result", {})
    return min(
        ensure_real(mission.get("energy_margin_norm", 0.0)),
        ensure_real(mission.get("time_margin_norm", 0.0)),
    )


def _phase_filter(ac, phase):
    flags = ac.get("flags", {})
    mission = ac.get("mission_result", {})
    if not flags.get("hard_constraints_pass", False):
        return False
    if phase == 1:
        return True
    if phase == 2:
        return mission.get("phase2_admissible", False)
    return mission.get("mission_feasible_strict", False)


def _check_phase_transition(
    current_phase,
    run_in_phase,
    all_aircraft,
    elite,
    base_ranges,
    base_location_config,
    current_ranges,
    current_location_config,
    recent_phase2_buffer_activity,
):
    if current_phase == 1:
        if run_in_phase < PHASE1_MIN_RUNS:
            return False
        hard_pool = [ac for ac in all_aircraft if ac.get("flags", {}).get("hard_constraints_pass", False)]
        if not hard_pool:
            return False
        strict_frac = sum(1 for ac in hard_pool if ac.get("mission_result", {}).get("mission_feasible_strict", False)) / len(hard_pool)
        elite_completion = [ensure_real(ac.get("mission_result", {}).get("completion_fraction", 0.0)) for ac in elite]
        elite_completion_med = float(np.median(elite_completion)) if elite_completion else 0.0
        shrink = compute_global_shrink_factor(base_ranges, base_location_config, current_ranges, current_location_config)
        return (
            strict_frac >= PHASE1_MIN_FEASIBLE_FRACTION
            and elite_completion_med >= PHASE1_MIN_ELITE_COMPLETION_FRACTION
            and shrink <= PHASE1_MAX_SHRINK_BEFORE_TRANSITION
        )
    if current_phase == 2:
        if run_in_phase < PHASE2_MIN_RUNS:
            return False
        if len(recent_phase2_buffer_activity) < PHASE2_STABLE_RUNS:
            return False
        strict_vals = [ac for ac in all_aircraft if ac.get("mission_result", {}).get("mission_feasible_strict", False)]
        strict_frac = len(strict_vals) / max(1, len(all_aircraft))
        if strict_frac < PHASE2_MIN_FEASIBLE_FRACTION:
            return False
        tier1_energy = [
            ensure_real(ac.get("mission_result", {}).get("energy_margin_fraction", 0.0))
            for ac in elite
            if ac.get("mission_result", {}).get("mission_feasible_strict", False)
        ]
        med_tier1_energy = float(np.median(tier1_energy)) if tier1_energy else 0.0
        no_buffer_recently = not any(recent_phase2_buffer_activity[-PHASE2_STABLE_RUNS:])
        return med_tier1_energy >= PHASE2_MIN_ELITE_ENERGY_MARGIN and no_buffer_recently
    return False


def _build_pioneer_coeffs_text(ac):
    """Build Pioneer-style multiline coefficient block from existing ac data. Placeholder 0.0 if missing."""
    stab = ac.get("stability", {})
    sd = ac.get("stability_derivatives", {})

    def v(ac_key, default=0.0):
        val = sd.get(ac_key, stab.get(ac_key) if ac_key in stab else default)
        return ensure_real(val) if val is not None else default

    lines = [
        ("CL0", 0.0, "% []"),
        ("CL_a", v("CL_alpha"), "% [/rad]"),
        ("CL_adot", v("CL_adot"), "% [/rad]"),
        ("CL_q", v("CL_q"), "% [/rad]"),
        ("CL_de", v("CL_delta_e"), "% [/rad]"),
        "",
        ("CD0", 0.0, "% []"),
        ("CD_a", 0.0, "% [/rad]"),
        ("CD_de", 0.0, "% [/rad]"),
        "",
        ("Cm0", v("Cm_0"), "% []"),
        ("Cm_a", v("Cm_alpha"), "% [/rad]"),
        ("Cm_adot", v("Cm_adot"), "% [/rad]"),
        ("Cm_q", v("Cm_q"), "% [/rad]"),
        ("Cm_de", v("Cm_delta_e"), "% [/rad]"),
        "",
        ("CY_beta", v("CY_beta"), "% [/rad]"),
        ("CY_dr", v("CY_dr"), "% [/rad]"),
        "",
        ("Cl_beta", v("Cl_beta"), "% [/rad]"),
        ("Cl_p", v("Cl_p"), "% [/rad]"),
        ("Cl_r", v("Cl_r"), "% [/rad]"),
        ("Cl_da", v("Cl_da"), "% [/rad]"),
        ("Cl_dr", v("Cl_dr"), "% [/rad]"),
        "",
        ("Cn_beta", v("Cn_beta"), "% [/rad]"),
        ("Cn_p", v("Cn_p"), "% [/rad]"),
        ("Cn_r", v("Cn_r"), "% [/rad]"),
        ("Cn_da", v("Cn_da"), "% [/rad]"),
        ("Cn_dr", v("Cn_dr"), "% [/rad]"),
        "",
        ("I_xx", v("I_xx"), "% [consistent units]"),
        ("I_yy", v("I_yy"), "% [consistent units]"),
        ("I_zz", v("I_zz"), "% [consistent units]"),
        ("I_xz", v("I_xz"), "% [consistent units]"),
    ]
    out = []
    for item in lines:
        if item == "":
            out.append("")
        else:
            name, val, comment = item
            out.append(f"{name:8} = {val:10.5g};              {comment}")
    return "\n".join(out)


def _build_pioneer_aircraft_block(ac):
    """Build Pioneer-style aircraft parameter block from existing ac data. Placeholder 0.0 if missing."""
    weight_data = ac.get("weight", {})
    geom = ac.get("geometry", {})
    sd = ac.get("stability_derivatives", {})
    prop = ac.get("propulsion", {})

    weight = ensure_real(weight_data.get("total_weight", 0.0))
    i_xx = ensure_real(sd.get("I_xx", 0.0))
    i_yy = ensure_real(sd.get("I_yy", 0.0))
    i_zz = ensure_real(sd.get("I_zz", 0.0))
    i_xz = ensure_real(sd.get("I_xz", 0.0))
    bw = ensure_real(geom.get("b", 0.0))
    cbar = ensure_real(geom.get("c_bar", 0.0))
    sw = ensure_real(geom.get("S_ref", ac.get("inputs", {}).get("S_w", 0.0)))
    thrust_outbound = ensure_real(prop.get("thrust_outbound", 0.0))
    thrust_inbound = ensure_real(prop.get("thrust_inbound", 0.0))

    lines = [
        ("weight", weight, "% [lbsf]"),
        ("I_xx", i_xx, "% [slug-ft^2]"),
        ("I_yy", i_yy, "% [slug-ft^2]"),
        ("I_zz", i_zz, "% [slug-ft^2]"),
        ("I_xz", i_xz, "% [slug-ft^2]"),
        "",
        ("bw", bw, "% [ft]"),
        ("cbar", cbar, "% [ft]"),
        ("Sw", sw, "% [ft^2]"),
        "",
        ("thrust_outbound", thrust_outbound, "% [N] outbound phase"),
        ("thrust_inbound", thrust_inbound, "% [N] inbound phase"),
    ]
    out = []
    for item in lines:
        if item == "":
            out.append("")
        else:
            name, val, comment = item
            out.append(f"{name:10} = {val:10.5g};     {comment}")
    return "\n".join(out)


def run_monte_carlo(
    n_samples,
    rng,
    ranges,
    location_config=None,
    discrete_probs=None,
    verbose=True,
    use_parallel=False,
    max_workers=None,
    executor=None,
    record_failed=True,
    chunk_size=100,
    phase=1,
):
    """Run one Monte Carlo iteration. Returns (passing, rejected, chronological_weights, failure_counts).
    When use_parallel and executor provided, reuses pool. record_failed=False: don't store rejected."""
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        return _run_monte_carlo_impl(
            n_samples, rng, ranges, location_config, discrete_probs,
            verbose, use_parallel, max_workers, executor,
            record_failed, chunk_size, phase,
        )
    finally:
        if gc_was_enabled:
            gc.enable()


def _run_monte_carlo_impl(
    n_samples, rng, ranges, location_config, discrete_probs,
    verbose, use_parallel, max_workers, executor,
    record_failed, chunk_size, phase,
):
    """Inner implementation of Monte Carlo run."""
    passing = []
    rejected = []
    n_rejected = 0  # count of failed aircraft (distinct from failure_counts which counts per-requirement)
    failure_counts = {
        "mtow_fail": 0,
        "wingspan_fail": 0,
        "fuselage_diameter_fail": 0,
        "static_margin_fail": 0,
        "stability_fail": 0,
        "trim_fail": 0,
        "cruise_power_fail": 0,
        "takeoff_fail": 0,
        "mission_distance_fail": 0,
        "mission_time_fail": 0,
        "mission_energy_fail": 0,
    }

    def _count_failure(flags):
        for key, name in [
            ("mtow_pass", "mtow_fail"),
            ("wingspan_pass", "wingspan_fail"),
            ("fuselage_diam_pass", "fuselage_diameter_fail"),
            ("static_margin_pass", "static_margin_fail"),
            ("stability_pass", "stability_fail"),
            ("trim_feasible", "trim_fail"),
            ("cruise_power_pass", "cruise_power_fail"),
            ("takeoff_pass", "takeoff_fail"),
            ("mission_distance_pass", "mission_distance_fail"),
            ("mission_time_pass", "mission_time_fail"),
            ("mission_energy_pass", "mission_energy_fail"),
        ]:
            if flags.get(key) is False:
                failure_counts[name] += 1

    # Sanitize ranges once here so sample_aircraft does not need to do it on every call.
    if ranges is not None:
        sanitize_to_real(ranges)
    if location_config is not None:
        sanitize_to_real(location_config)

    t0 = time.perf_counter()   # stopwatch for this iteration

    if use_parallel and executor is not None:
        from concurrent.futures import wait as _futures_wait, FIRST_COMPLETED

        # Sliding-window submission: keep at most MAX_INFLIGHT batches in-flight.
        # As soon as any batch completes we process its results (updating the
        # progress bar) and immediately sample + submit the next batch.
        # This means the progress bar starts within seconds of run start rather
        # than after the entire sampling + submission phase completes.
        # Memory is bounded to MAX_INFLIGHT * chunk_size candidates at any time.
        chunk_size = max(1, chunk_size)
        # Keep exactly max_workers batches in-flight — enough to saturate all
        # workers with zero idle time, without the 2× overhead that doubles the
        # silent seeding phase before the progress bar appears.
        MAX_INFLIGHT = max(max_workers, 4) if max_workers else 8

        def _sample_batch(start, end):
            return [
                copy.copy(sample_aircraft(rng, ranges=ranges, location_config=location_config,
                                          discrete_probs=discrete_probs))
                for _ in range(end - start)
            ]

        # Build the list of (start, end) chunk boundaries.
        all_chunks = [(s, min(s + chunk_size, n_samples))
                      for s in range(0, n_samples, chunk_size)]
        chunk_iter = iter(all_chunks)

        passing_with_idx = []
        pending = {}   # future -> (start, end)
        completed = 0

        # Show immediate feedback so the terminal is not silent during seeding.
        if verbose:
            n_seed = min(MAX_INFLIGHT, len(all_chunks))
            sys.stdout.write(f"\r  Seeding {n_seed} worker batches...")
            sys.stdout.flush()

        # Seed the window with the first MAX_INFLIGHT batches.
        import itertools
        for start, end in itertools.islice(chunk_iter, MAX_INFLIGHT):
            batch = _sample_batch(start, end)
            fut = executor.submit(evaluate_batch_worker, (batch, record_failed))
            pending[fut] = (start, end)

        while pending:
            done, _ = _futures_wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                start, end = pending.pop(fut)

                # Immediately refill the window with the next batch.
                try:
                    ns, ne = next(chunk_iter)
                    nb = _sample_batch(ns, ne)
                    new_fut = executor.submit(evaluate_batch_worker, (nb, record_failed))
                    pending[new_fut] = (ns, ne)
                except StopIteration:
                    pass

                # Process the completed batch.
                try:
                    batch_results = fut.result()
                except Exception as e:
                    if verbose:
                        print(f"\n  Batch {start}-{end}: Worker crash — {e}")
                    for _ in range(end - start):
                        n_rejected += 1
                        _count_failure({"overall_pass": False})
                    completed += end - start
                    if verbose:
                        _progress_bar(completed, n_samples, len(passing_with_idx),
                                      elapsed_s=time.perf_counter() - t0)
                    continue

                for i, (passed, data) in enumerate(batch_results):
                    idx = start + i
                    completed += 1
                    if passed and _phase_filter(data, phase):
                        passing_with_idx.append((idx, data))
                    else:
                        n_rejected += 1
                        _count_failure(data.get("flags", {}))
                        if record_failed:
                            rejected.append(data)

                    if verbose:
                        _progress_bar(completed, n_samples, len(passing_with_idx),
                                      elapsed_s=time.perf_counter() - t0)

        passing_with_idx.sort(key=lambda x: x[0])
        passing = [r for _, r in passing_with_idx]
        if verbose:
            print()
    else:
        # Serial path: sample and evaluate one at a time — no pre-built list needed.
        for k in range(n_samples):
            candidate_inputs = sample_aircraft(rng, ranges=ranges, location_config=location_config,
                                               discrete_probs=discrete_probs)
            ac = empty_ac()
            ac["inputs"] = copy.copy(candidate_inputs)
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
                        n_rejected += 1
                        _mark_failed(ac)
                        _count_failure(ac.get("flags", {}))
                        if record_failed:
                            rejected.append(ac)
                        continue
                else:
                    raise
            except Exception as e:
                n_rejected += 1
                _mark_failed(ac)
                _count_failure(ac.get("flags", {}))
                if record_failed:
                    rejected.append(ac)
                if verbose:
                    print(f"  Aircraft {k+1}: Error — {e}")
                continue

            if _phase_filter(ac, phase):
                passing.append(ac["results"] if "results" in ac else ac)
            else:
                n_rejected += 1
                _count_failure(ac.get("flags", {}))
                if record_failed:
                    rejected.append(ac["results"] if "results" in ac else ac)

            if verbose:
                _progress_bar(k + 1, n_samples, len(passing),
                              elapsed_s=time.perf_counter() - t0)

    elapsed_total = time.perf_counter() - t0
    if verbose:
        print(f"  Done in {_fmt_time(elapsed_total)}")
    chronological_weights = [ensure_real(ac.get("weight", {}).get("total_weight", 0.0)) for ac in passing]
    passing.sort(key=lambda ac: _rank_aircraft(ac, phase))
    for ac in passing:
        ac["phase_rank"] = _rank_aircraft(ac, phase)
    failure_counts["_n_rejected"] = n_rejected
    return passing, rejected, chronological_weights, failure_counts


def _mark_failed(ac):
    """Mark aircraft as failed (early exit/exception). Individual flags=None = unevaluated; only overall_pass=False."""
    ac["flags"] = {
        "hard_constraints_pass": False,
        "overall_pass": False,
    }
    ac["results"] = copy.deepcopy(ac)


def plot_weight_histogram(passing, output_dir, run_id, n_bins=DEFAULT_HISTOGRAM_BINS):
    """Generate histogram of passing aircraft weights."""
    fig, ax = plt.subplots(figsize=(10, 6))
    weights = [ensure_real(ac["weight"]["total_weight"]) for ac in passing]

    if not weights:
        ax.set_title(f"Run {run_id}: No passing aircraft")
        ax.set_xlabel("Weight (kg)")
        ax.set_ylabel("Count")
        fig.savefig(output_dir / f"histogram_run{run_id}.png", dpi=100, bbox_inches="tight")
        plt.close()
        return

    weight_min, weight_max = min(weights), max(weights)
    margin = max(HISTOGRAM_MARGIN_FRACTION * (weight_max - weight_min), HISTOGRAM_MIN_MARGIN_KG)
    bins = np.linspace(weight_min - margin, weight_max + margin, n_bins + 1)

    ax.hist(weights, bins=bins, alpha=0.8, color="steelblue", edgecolor="white", label="Passing")
    ax.axvline(np.median(weights), color="darkorange", linestyle="--", linewidth=2, label="Median")
    ax.axvline(weights[0], color="green", linestyle=":", linewidth=1.5, label="Best (min)")
    ax.set_xlabel("Weight (kg)")
    ax.set_ylabel("Count")
    ax.set_title(f"Run {run_id}: Weight distribution ({len(passing)} passing)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(output_dir / f"histogram_run{run_id}.png", dpi=100, bbox_inches="tight")
    plt.close()


def _ensure_weight_breakdown(ac):
    """Add weight_breakdown with standard labels if missing (from component_weights)."""
    weight = ac.get("weight", {})
    if "weight_breakdown" in weight:
        return
    comp = weight.get("component_weights", {})
    engine = ac.get("inputs", {}).get("engine", {})
    engine_weight = ensure_real(engine.get("weight_kg", 0.0))
    battery_weight = (
        ensure_real(comp.get("battery_1", 0))
        + ensure_real(comp.get("battery_2", 0))
        + ensure_real(comp.get("battery_3", 0))
    )
    payload_weight = ensure_real(comp.get("water_bottle_payload", 0)) + ensure_real(comp.get("beacon_payload", 0))
    landing_gear_weight = ensure_real(comp.get("landing_gear_front", 0)) + ensure_real(comp.get("landing_gear_rear", 0))
    weight["weight_breakdown"] = {
        "Wing": ensure_real(comp.get("wing", 0)),
        "Fuselage": ensure_real(comp.get("fuselage", 0)),
        "Tails": ensure_real(comp.get("horizontal_tail", 0)) + ensure_real(comp.get("vertical_tail", 0)),
        "Controls": ensure_real(comp.get("surface_controls", 0)),
        "Propulsion Install": ensure_real(comp.get("propulsion", 0)),
        "Landing Gear": landing_gear_weight,
        "Payload": payload_weight,
        "Engine": engine_weight,
        "Avionics": ensure_real(comp.get("avionics", 0)),
        "Battery + System": battery_weight,
    }


def _print_final_summary(best_overall, output_dir):
    """Print final summary and save best aircraft."""
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    if not best_overall:
        print("No passing aircraft found in any run.")
        return

    mission = best_overall.get("mission_result", {})
    print("Best design across all runs (mission-ranked):")
    print(f"  Completion: {100.0 * ensure_real(mission.get('completion_fraction', 0.0)):.1f}%")
    print(f"  Energy margin: {100.0 * ensure_real(mission.get('energy_margin_fraction', 0.0)):.1f}%")
    print(f"  Time margin: {ensure_real(mission.get('time_margin_s', 0.0)):.1f} s")
    print(f"  Weight (reference only): {best_overall['weight']['total_weight']:.3f} kg")
    print(f"  Stall: {best_overall['performance']['stall_speed']:.2f} m/s")
    print(f"  Max speed: {best_overall['performance']['max_speed']:.2f} m/s")
    print(f"  Static margin: {best_overall['stability']['static_margin']:.3f}")

    geom = best_overall.get("geometry", {})
    inp = best_overall.get("inputs", {})
    weight = best_overall.get("weight", {})
    wing_area = ensure_real(inp.get("S_w", 1.0))
    horizontal_tail_area = ensure_real(inp.get("S_t", 0))
    vertical_tail_area = ensure_real(inp.get("S_v", 0))
    horizontal_tail_ratio = horizontal_tail_area / wing_area if wing_area > 0 else 0
    vertical_tail_ratio = vertical_tail_area / wing_area if wing_area > 0 else 0
    print(f"\n  Tail summary:")
    print(f"    l_tail: {ensure_real(geom.get('l_tail', 0)):.4f} m")
    print(f"    S_t/S_w: {horizontal_tail_ratio:.4f}")
    print(f"    S_v/S_w: {vertical_tail_ratio:.4f}")
    print(f"    AR_t: {ensure_real(inp.get('AR_t', 0)):.2f}")
    print(f"    AR_v: {ensure_real(inp.get('AR_v', 0)):.2f}")
    print(f"    b_t, c_t: {ensure_real(geom.get('b_t', 0)):.4f} m, {ensure_real(geom.get('c_t', 0)):.4f} m")
    print(f"    b_v, c_v: {ensure_real(geom.get('b_v', 0)):.4f} m, {ensure_real(geom.get('c_v', 0)):.4f} m")
    print(f"    V_H: {ensure_real(geom.get('V_H', 0)):.4f}")
    print(f"    V_V: {ensure_real(geom.get('V_V', 0)):.4f}")

    _ensure_weight_breakdown(best_overall)

    if "stability_derivatives" not in best_overall:
        compute_stability_derivatives(best_overall, SET_INPUTS)

    packaged = package_best_aircraft(best_overall)
    with open(output_dir / "best_aircraft.json", "w") as f:
        json.dump(to_serializable(packaged), f, indent=2)

    df_outbound, df_inbound = build_performance_tables(best_overall)
    if df_outbound is not None:
        csv_outbound = output_dir / "best_aircraft_performance_outbound.csv"
        csv_inbound = output_dir / "best_aircraft_performance_inbound.csv"
        df_outbound.to_csv(csv_outbound, index=False)
        df_inbound.to_csv(csv_inbound, index=False)
        print(f"\nPerformance summary saved to: {csv_outbound}, {csv_inbound}")
        print("\n--- Outbound (with payload) ---")
        print(df_outbound.to_string(index=False))
        print("\n--- Inbound (no payload) ---")
        print(df_inbound.to_string(index=False))

    plot_best_aircraft_performance(best_overall, output_dir=output_dir)
    plot_weight_breakdown(best_overall, output_dir=output_dir)
    print(f"\nAll charts saved to: {output_dir}")
    print("  (histogram_run*.png, outbound_*.png, inbound_*.png, weight_breakdown.png, convergence_*.png)")


def main():
    parser = argparse.ArgumentParser(
        description="Monte Carlo Aircraft Design Optimizer — iterative with adaptive narrowing"
    )
    parser.add_argument(
        "-r",
        "--n-runs",
        type=int,
        default=3,
        help="Number of runs (ignored if --converge); max runs when --converge",
    )
    parser.add_argument(
        "-n",
        "--n-samples",
        type=int,
        default=500,
        help="Initial samples per run (scales down as design space shrinks)",
    )
    parser.add_argument(
        "--converge",
        action="store_true",
        help="Stop automatically when converged (plateau or design space shrunk); -r is max runs",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("-o", "--output-dir", type=str, default="results", help="Output directory")
    parser.add_argument("--n-bins", type=int, default=DEFAULT_HISTOGRAM_BINS, help="Histogram bins")
    parser.add_argument(
        "--min-passing",
        type=int,
        default=DEFAULT_MIN_PASSING_THRESHOLD,
        help="Min passing aircraft to update distributions",
    )
    parser.add_argument(
        "--elite-fraction",
        type=float,
        default=DEFAULT_ELITE_FRACTION,
        help="Top fraction of passing aircraft to form elite set (default 0.2)",
    )
    parser.add_argument(
        "--min-std-fraction",
        type=float,
        default=DEFAULT_MIN_STD_FRACTION,
        help="Variance floor as fraction of original std",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Smoothing factor for distribution updates (ramps from 0.5 at run 1 to this value at last run)",
    )
    parser.add_argument(
        "--discrete-min-prob",
        type=float,
        default=DEFAULT_DISCRETE_MIN_PROB,
        help="Minimum probability floor for discrete options",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=DEFAULT_MIN_SAMPLES,
        help="Minimum aircraft per run when design space is narrow",
    )
    parser.add_argument(
        "--run-decay",
        type=float,
        default=DEFAULT_RUN_DECAY_PER_ITER,
        help="Sample count decay per run (0.15 = run 2: 85%%, run 3: 70%%, ...)",
    )
    parser.add_argument(
        "--run-decay-min",
        type=float,
        default=RUN_DECAY_MIN,
        help="Floor for run decay (lower = last runs use fewer samples; 0.01 → ~1%% of range)",
    )
    parser.add_argument("--no-update", action="store_true", help="Disable distribution updates")
    parser.add_argument(
        "--no-histogram",
        action="store_true",
        help="Skip per-run weight histograms (faster for long runs)",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        dest="use_parallel",
        help="Use process-based parallel evaluation of candidates",
    )
    parser.add_argument(
        "--no-parallel",
        action="store_false",
        dest="use_parallel",
        help="Use sequential evaluation (default, for debugging)",
    )
    parser.set_defaults(use_parallel=False)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=_DEFAULT_MAX_WORKERS,
        help="Max worker processes (default: cpu_count-1, capped at 32)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100,
        help="Batch size for parallel evaluation (default: 100)",
    )
    parser.add_argument(
        "--no-record-failed",
        action="store_true",
        help="Do not store failed aircraft; only update failure counters (saves memory for huge runs)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        metavar="N",
        help="Save checkpoint every N runs (0=disabled)",
    )
    parser.add_argument(
        "--top-k-save",
        type=int,
        default=0,
        metavar="K",
        help="Only save top K passing per run (0=save all)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="PATH",
        help="Resume from checkpoint (path to checkpoint dir)",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoint"

    base_ranges = get_ranges_copy()
    base_location_config = get_location_config_copy()
    current_ranges = copy.deepcopy(base_ranges)
    current_location_config = copy.deepcopy(base_location_config)
    discrete_probs = None
    best_overall = None
    passing_weights_by_iteration = []
    phase_best_metric_history = []
    current_phase = 1
    runs_since_transition = 0
    phase1_transition_run = None
    phase2_transition_run = None
    recent_phase2_buffer_activity = []
    iteration_stats_history = []

    if args.resume:
        ckpt_path = Path(args.resume)
        if not ckpt_path.exists():
            print(f"Checkpoint path not found: {ckpt_path}")
            return 1
        ckpt = load_checkpoint(ckpt_path)
        run_id_start = ckpt["run_id"]
        current_ranges = ckpt["current_ranges"]
        current_location_config = ckpt["current_location_config"]
        discrete_probs = ckpt.get("discrete_probs")
        best_overall = ckpt.get("best_overall")
        passing_weights_by_iteration = ckpt.get("passing_weights_by_iteration", [])
        current_phase = ckpt.get("current_phase", 1)
        runs_since_transition = ckpt.get("runs_since_last_transition", 0)
        phase1_transition_run = ckpt.get("phase1_transition_run")
        phase2_transition_run = ckpt.get("phase2_transition_run")
        recent_phase2_buffer_activity = ckpt.get("recent_phase2_buffer_activity", [])
        iteration_stats_history = ckpt.get("iteration_stats_history", [])
        if "rng_state" in ckpt:
            rng.bit_generator.state = ckpt["rng_state"]
        print(f"Resumed from checkpoint: run_id={run_id_start}")
    else:
        run_id_start = 0

    n_workers = args.max_workers

    from contextlib import nullcontext
    from concurrent.futures import ProcessPoolExecutor

    executor_cm = (
        ProcessPoolExecutor(max_workers=n_workers) if args.use_parallel
        else nullcontext(None)
    )

    with executor_cm as executor:
        if args.use_parallel and executor is not None:
            # Warm up workers so they spawn before first real run (avoids per-run startup delay)
            list(executor.map(_worker_warmup, range(n_workers), chunksize=1))
            print(f"  Worker pool ready ({n_workers} workers)")

        max_runs = args.n_runs
        run_id = run_id_start
        converged = False

        while run_id < max_runs:
            run_id += 1
            runs_since_transition += 1
            phase_cfg = PHASE_CONFIGS[current_phase]
            n_samples = compute_adaptive_sample_size(
                base_ranges,
                base_location_config,
                current_ranges,
                current_location_config,
                max_samples=args.n_samples,
                min_samples=args.min_samples,
                run_id=run_id,
                n_runs=max_runs,
                run_decay_per_iter=args.run_decay,
                run_decay_min=args.run_decay_min,
            )
            print(f"\n{'='*60}")
            run_label = f"Run {run_id}/{max_runs}" if not args.converge else f"Run {run_id} (max {max_runs})"
            print(f"{run_label} — phase {current_phase} — samples: {n_samples}")
            if args.use_parallel:
                print(f"  Parallel mode: {n_workers} workers")
            if not args.no_update and run_id > 1:
                print("  Using updated distributions from previous run")

            passing, rejected, chronological_weights, failure_counts = run_monte_carlo(
                n_samples,
                rng,
                current_ranges,
                location_config=current_location_config,
                discrete_probs=discrete_probs,
                verbose=True,
                use_parallel=args.use_parallel,
                max_workers=args.max_workers,
                executor=executor if args.use_parallel else None,
                record_failed=not args.no_record_failed,
                chunk_size=args.chunk_size,
                phase=current_phase,
            )
            gc.collect()

            if not args.no_histogram:
                plot_weight_histogram(passing, output_dir, run_id, n_bins=args.n_bins)
            run_dir = save_run_results(
                output_dir, run_id, passing, rejected,
                top_k_save=args.top_k_save, failure_counts=failure_counts,
            )

            n_rejected = failure_counts.get("_n_rejected", len(rejected))
            print(f"\n  Run {run_id}: {len(passing)} passing, {n_rejected} rejected")
            if failure_counts or rejected:
                print(
                    "  Failures by category: "
                    f"A(mtow={failure_counts.get('mtow_fail', 0)}, wing={failure_counts.get('wingspan_fail', 0)}, "
                    f"fuselage={failure_counts.get('fuselage_diameter_fail', 0)}, sm={failure_counts.get('static_margin_fail', 0)}, "
                    f"stability={failure_counts.get('stability_fail', 0)}), "
                    f"B(trim={failure_counts.get('trim_fail', 0)}, cruise_power={failure_counts.get('cruise_power_fail', 0)}, "
                    f"takeoff={failure_counts.get('takeoff_fail', 0)}), "
                    f"C(distance={failure_counts.get('mission_distance_fail', 0)}, time={failure_counts.get('mission_time_fail', 0)})"
                )

            if passing:
                best = passing[0]
                passing_weights_by_iteration.append(chronological_weights)
                best_metric = _phase_metric_for_convergence(best)
                phase_best_metric_history.append(best_metric)
                if best_overall is None or _rank_aircraft(best, current_phase) < _rank_aircraft(best_overall, current_phase):
                    best_overall = best
                    best_overall["found_in_phase"] = current_phase
                print(
                    f"  Best this run: completion={100*best['mission_result']['completion_fraction']:.1f}% "
                    f"energy_margin={100*best['mission_result']['energy_margin_fraction']:.1f}% "
                    f"time_margin={best['mission_result']['time_margin_s']:.1f}s"
                )
            else:
                passing_weights_by_iteration.append([])
                phase_best_metric_history.append(None)

            if not args.no_update and passing:
                progress = (run_id - 1) / max(1, args.n_runs - 1)
                alpha_effective = ALPHA_MIN_FIRST_RUN + (args.alpha - ALPHA_MIN_FIRST_RUN) * progress
                current_ranges, current_location_config, discrete_probs, iter_stats = update_distributions_cross_entropy(
                    passing + rejected,
                    current_ranges,
                    current_location_config,
                    base_ranges,
                    base_location_config,
                    min_passing_threshold=args.min_passing,
                    elite_fraction=args.elite_fraction,
                    min_std_fraction=args.min_std_fraction,
                    alpha=alpha_effective,
                    discrete_min_prob=args.discrete_min_prob,
                    phase=current_phase,
                    phase_config=phase_cfg,
                )
                sanitize_to_real(current_ranges)
                sanitize_to_real(current_location_config)
                iter_stats["n_generated"] = n_samples
                if iter_stats.get("skipped_update"):
                    print(f"  Skipped distribution update: {iter_stats.get('reason', '')}")
                else:
                    print(
                        f"  CE update: elite={iter_stats.get('n_elite', 0)}, "
                        f"strict={iter_stats.get('n_strict_feasible', 0)}, "
                        f"buffer_only={iter_stats.get('n_buffer_only', 0)}"
                    )
                save_updated_ranges(run_dir, current_ranges, current_location_config, iter_stats)
                if current_phase == 2:
                    recent_phase2_buffer_activity.append(bool(iter_stats.get("buffer_zone_active", False)))
                    if len(recent_phase2_buffer_activity) > max(PHASE2_STABLE_RUNS * 3, 10):
                        recent_phase2_buffer_activity = recent_phase2_buffer_activity[-max(PHASE2_STABLE_RUNS * 3, 10):]
            else:
                iter_stats = {
                    "phase": current_phase,
                    "n_strict_feasible": sum(1 for ac in (passing + rejected) if ac.get("mission_result", {}).get("mission_feasible_strict", False)),
                    "n_buffer_only": sum(
                        1 for ac in (passing + rejected)
                        if ac.get("mission_result", {}).get("phase2_admissible", False)
                        and not ac.get("mission_result", {}).get("mission_feasible_strict", False)
                    ),
                    "buffer_zone_active": False,
                    "median_completion_fraction": float(np.median([ac.get("mission_result", {}).get("completion_fraction", 0.0) for ac in (passing + rejected)])) if (passing + rejected) else 0.0,
                    "median_energy_margin_fraction": float(np.median([ac.get("mission_result", {}).get("energy_margin_fraction", 0.0) for ac in (passing + rejected)])) if (passing + rejected) else 0.0,
                    "median_time_margin_s": float(np.median([ac.get("mission_result", {}).get("time_margin_s", 0.0) for ac in (passing + rejected)])) if (passing + rejected) else 0.0,
                }
            iteration_stats_history.append(iter_stats)

            transition = _check_phase_transition(
                current_phase=current_phase,
                run_in_phase=runs_since_transition,
                all_aircraft=passing + rejected,
                elite=passing[: max(1, int(len(passing) * phase_cfg.get("elite_fraction", DEFAULT_ELITE_FRACTION)))],
                base_ranges=base_ranges,
                base_location_config=base_location_config,
                current_ranges=current_ranges,
                current_location_config=current_location_config,
                recent_phase2_buffer_activity=recent_phase2_buffer_activity,
            )
            if transition and current_phase < 3:
                current_phase += 1
                runs_since_transition = 0
                if current_phase == 2:
                    phase1_transition_run = run_id
                elif current_phase == 3:
                    phase2_transition_run = run_id
                widen_factor = PHASE_TRANSITION_WIDEN_FACTOR if current_phase == 2 else 1.1
                for group_name, group in current_ranges.items():
                    for var_name, spec in group.items():
                        base_spec = base_ranges.get(group_name, {}).get(var_name, {})
                        if "delta" in spec and "delta" in base_spec:
                            spec["delta"] = min(spec["delta"] * widen_factor, base_spec["delta"])
                print(f"  Transitioned to phase {current_phase}; widened deltas by factor {widen_factor:.2f}")

            if args.converge and run_id >= CONVERGE_PLATEAU_RUNS:
                converged, reason = _check_converged(
                    phase_best_metric_history,
                    base_ranges,
                    base_location_config,
                    current_ranges,
                    current_location_config,
                )
                if converged:
                    print(f"\n  Converged: {reason}")
                    break

            if args.checkpoint_every > 0 and run_id % args.checkpoint_every == 0:
                save_checkpoint(
                    checkpoint_dir, run_id, current_ranges, current_location_config,
                    discrete_probs, best_overall, passing_weights_by_iteration, rng,
                    current_phase=current_phase,
                    runs_since_last_transition=runs_since_transition,
                    phase1_transition_run=phase1_transition_run,
                    phase2_transition_run=phase2_transition_run,
                    recent_phase2_buffer_activity=recent_phase2_buffer_activity,
                    iteration_stats_history=iteration_stats_history,
                )
                print(f"  Checkpoint saved (run {run_id})")

        _print_final_summary(best_overall, output_dir)
        plot_design_convergence(
            passing_weights_by_iteration,
            output_dir=output_dir,
            iteration_stats_history=iteration_stats_history,
            phase1_transition_run=phase1_transition_run,
            phase2_transition_run=phase2_transition_run,
        )
        if args.use_parallel:
            print("  Shutting down worker pool...")
    return 0


if __name__ == "__main__":
    exit(main())
