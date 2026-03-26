"""Performance plots for the best aircraft."""

import copy
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

from config.inputs import SET_INPUTS, WATER_BOTTLE_MASS_KG, BEACON_MASS_KG
from core.aircraft import init_velocity_arrays
from core.pipeline import run_velocity_sweep


def _run_sweep_with_weight(ac, velocity_array, set_inputs, weight_override_kg=None):
    """Run velocity sweep, optionally with overridden weight (for inbound)."""
    ac_copy = copy.deepcopy(ac)
    if weight_override_kg is not None:
        ac_copy["weight"] = dict(ac_copy["weight"])
        ac_copy["weight"]["total_weight"] = weight_override_kg

    n = len(velocity_array)
    ac_copy["aero"] = init_velocity_arrays(n)
    ac_copy["trim"] = {"delta_e": [0.0] * n, "alpha_trim": [0.0] * n}
    ac_copy["drag"] = init_velocity_arrays(n)
    ac_copy["propulsion"] = {"eta_prop": [0.0] * n, "PA": [0.0] * n}
    ac_copy["performance"] = dict(ac.get("performance", {}))
    run_velocity_sweep(ac_copy, velocity_array.tolist(), set_inputs)
    return ac_copy


def _plot_power_drag_charts(
    velocity,
    drag_total,
    drag_parasite,
    drag_induced,
    power_required,
    power_available,
    markers,
    title_suffix,
    output_dir: Optional[Path] = None,
    filename_prefix: str = "",
):
    """Generate Drag vs Velocity and Power vs Velocity charts.

    markers: list of (latex_label, velocity_value) tuples drawn on both charts.
    Callers are responsible for passing the correct conditions per leg:
        outbound → stall, cruise, max speed
        inbound  → stall, max range, max speed
    """
    plt.style.use("default")

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(velocity, drag_total, color="#2563eb", linewidth=2.5, label="Total Drag")
    ax1.plot(velocity, drag_parasite, color="#60a5fa", linewidth=1.5, label="Parasite Drag")
    ax1.plot(velocity, drag_induced, color="#93c5fd", linewidth=1.5, label="Induced Drag")

    for v_label, v_val in markers:
        if velocity[0] <= v_val <= velocity[-1]:
            d_val = np.interp(v_val, velocity, drag_total)
            ax1.axvline(v_val, color="gray", linestyle="-", linewidth=0.5)
            ax1.plot(v_val, d_val, "o", color="white", markeredgecolor="black", markersize=6)
            ax1.text(v_val, d_val, f"  {v_label}", fontsize=9, verticalalignment="center")

    ax1.set_xlabel("Velocity (m/s)")
    ax1.set_ylabel("Drag (N)")
    ax1.set_title(f"Drag vs Velocity — {title_suffix}")
    ax1.legend()
    ax1.grid(True)
    plt.tight_layout()
    if output_dir is not None:
        fig1.savefig(output_dir / f"{filename_prefix}drag_vs_velocity.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.fill_between(
        velocity,
        power_required,
        power_available,
        where=(power_available >= power_required),
        alpha=0.2,
        color="#3b82f6",
    )
    ax2.plot(velocity, power_required, color="#2563eb", linewidth=2.5, label="Power Required")
    ax2.plot(velocity, power_available, color="#1d4ed8", linewidth=2.5, label="Power Available")

    for v_label, v_val in markers:
        if velocity[0] <= v_val <= velocity[-1]:
            p_val = np.interp(v_val, velocity, power_required)
            ax2.axvline(v_val, color="gray", linestyle="-", linewidth=0.5)
            ax2.plot(v_val, p_val, "o", color="white", markeredgecolor="black", markersize=6)
            ax2.text(v_val, p_val, f"  {v_label}", fontsize=9, verticalalignment="center")

    ax2.set_xlabel("Velocity (m/s)")
    ax2.set_ylabel("Power (W)")
    ax2.set_title(f"Power vs Velocity — {title_suffix}")
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    if output_dir is not None:
        fig2.savefig(output_dir / f"{filename_prefix}power_vs_velocity.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)


def plot_outbound_performance(best_aircraft, output_dir=None):
    """Generate Drag and Power vs Velocity charts for outbound leg (with payload).

    Markers shown: stall speed, cruise speed (mission outbound constraint), max speed.
    """
    if best_aircraft is None:
        return

    set_inputs = SET_INPUTS
    perf = best_aircraft["performance"]
    req = best_aircraft.get("requirements", {})

    stall_speed = perf["stall_speed"]
    max_speed = perf["max_speed"]
    cruise_speed = req.get("outbound_velocity_constraint_ms",
                           set_inputs["mission"]["outbound_velocity_constraint_ms"])

    velocity_min = max(0.1, 0.7 * stall_speed)
    velocity_max = max(1.2 * max_speed, velocity_min + 5)
    velocity = np.linspace(velocity_min, velocity_max, 200)

    ac = _run_sweep_with_weight(best_aircraft, velocity, set_inputs, weight_override_kg=None)

    density = set_inputs["environment"]["density_kgm3"]
    reference_area = ac["geometry"]["S_ref"]
    horizontal_tail_area = ac["inputs"]["S_t"]
    wing_area = ac["inputs"]["S_w"]

    parasite_drag_coef = np.array(ac["drag"]["CD_0"])
    induced_drag_wing = np.array(ac["drag"]["CDi_w"])
    induced_drag_tail = np.array(ac["drag"]["CDi_t"])
    induced_drag_total = induced_drag_wing + (horizontal_tail_area / wing_area) * induced_drag_tail
    total_drag_coef = np.array(ac["drag"]["CD_total"])

    dynamic_pressure = 0.5 * density * velocity ** 2
    drag_parasite = dynamic_pressure * reference_area * parasite_drag_coef
    drag_induced = dynamic_pressure * reference_area * induced_drag_total
    drag_total = dynamic_pressure * reference_area * total_drag_coef

    power_required = drag_total * velocity
    power_available = np.array(ac["propulsion"]["PA"])

    markers = [
        (r"$v_{stall}$",  stall_speed),
        (r"$v_{cruise}$", cruise_speed),
        (r"$v_{max}$",    max_speed),
    ]

    _plot_power_drag_charts(
        velocity,
        drag_total,
        drag_parasite,
        drag_induced,
        power_required,
        power_available,
        markers,
        "Outbound (with payload)",
        output_dir=output_dir,
        filename_prefix="outbound_",
    )


def plot_inbound_performance(best_aircraft, output_dir=None):
    """Generate Drag and Power vs Velocity charts for inbound leg (no payload)."""
    if best_aircraft is None:
        return

    set_inputs = SET_INPUTS
    payload_weight_kg = WATER_BOTTLE_MASS_KG + BEACON_MASS_KG
    total_weight_kg = best_aircraft["weight"]["total_weight"]
    inbound_weight_kg = max(total_weight_kg - payload_weight_kg, 0.1)

    perf = best_aircraft["performance"]
    stall_speed_full = perf["stall_speed"]
    max_speed = perf["max_speed"]
    max_range_velocity = perf["max_range_velocity"]

    velocity_min = max(0.1, 0.7 * stall_speed_full * 0.85)
    velocity_max = max(1.2 * max_speed, velocity_min + 5)
    velocity = np.linspace(velocity_min, velocity_max, 200)

    ac = _run_sweep_with_weight(
        best_aircraft, velocity, set_inputs, weight_override_kg=inbound_weight_kg
    )

    density = set_inputs["environment"]["density_kgm3"]
    reference_area = ac["geometry"]["S_ref"]
    horizontal_tail_area = ac["inputs"]["S_t"]
    wing_area = ac["inputs"]["S_w"]

    parasite_drag_coef = np.array(ac["drag"]["CD_0"])
    induced_drag_wing = np.array(ac["drag"]["CDi_w"])
    induced_drag_tail = np.array(ac["drag"]["CDi_t"])
    induced_drag_total = induced_drag_wing + (horizontal_tail_area / wing_area) * induced_drag_tail
    total_drag_coef = np.array(ac["drag"]["CD_total"])

    dynamic_pressure = 0.5 * density * velocity ** 2
    drag_parasite = dynamic_pressure * reference_area * parasite_drag_coef
    drag_induced = dynamic_pressure * reference_area * induced_drag_total
    drag_total = dynamic_pressure * reference_area * total_drag_coef

    power_required = drag_total * velocity
    power_available = np.array(ac["propulsion"]["PA"])

    max_lift = best_aircraft["airfoil"]["CL_max"]
    stall_speed_inbound = np.sqrt(
        2 * (inbound_weight_kg * set_inputs["environment"]["gravity_ms2"])
        / (density * reference_area * max_lift)
    ) if reference_area > 0 and max_lift > 0 else stall_speed_full

    max_speed_inbound = 0.0
    for i in range(len(velocity) - 1, -1, -1):
        if power_available[i] >= power_required[i]:
            max_speed_inbound = velocity[i]
            break

    markers = [
        (r"$v_{stall}$", stall_speed_inbound),
        (r"$v_{range}$", max_range_velocity),
        (r"$v_{max}$",   max_speed_inbound),
    ]

    _plot_power_drag_charts(
        velocity,
        drag_total,
        drag_parasite,
        drag_induced,
        power_required,
        power_available,
        markers,
        "Inbound (no payload)",
        output_dir=output_dir,
        filename_prefix="inbound_",
    )


def plot_best_aircraft_performance(best_aircraft, output_dir=None):
    """Generate outbound and inbound performance charts (Drag and Power vs Velocity)."""
    plot_outbound_performance(best_aircraft, output_dir=output_dir)
    plot_inbound_performance(best_aircraft, output_dir=output_dir)
