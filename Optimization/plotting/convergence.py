"""Design convergence visualization for mission-based optimization."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_design_convergence(
    passing_weights_by_iteration,
    output_dir: Optional[Path] = None,
    iteration_stats_history=None,
    phase1_transition_run=None,
    phase2_transition_run=None,
):
    """Produce mission-focused convergence plots."""
    if not passing_weights_by_iteration and not iteration_stats_history:
        return
    stats = iteration_stats_history or []
    iteration_indices = list(range(1, len(stats) + 1))
    completion = [s.get("median_completion_fraction", np.nan) for s in stats]
    energy = [s.get("median_energy_margin_fraction", np.nan) for s in stats]
    time_margin = [s.get("median_time_margin_s", np.nan) for s in stats]
    strict_counts = [s.get("n_strict_feasible", 0) for s in stats]
    buffer_counts = [s.get("n_buffer_only", 0) for s in stats]

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(iteration_indices, completion, linewidth=2, label="Median completion fraction")
    ax1.plot(iteration_indices, energy, linewidth=2, label="Median energy margin fraction")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Fraction")
    ax1.set_title("Mission Progress Convergence")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    for transition in (phase1_transition_run, phase2_transition_run):
        if transition:
            ax1.axvline(transition, linestyle="--", color="k", alpha=0.5)
    plt.tight_layout()
    if output_dir is not None:
        fig1.savefig(output_dir / "convergence_mission_progress.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(iteration_indices, time_margin, linewidth=2, label="Median time margin (s)")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Seconds")
    ax2.set_title("Mission Time Margin Convergence")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    for transition in (phase1_transition_run, phase2_transition_run):
        if transition:
            ax2.axvline(transition, linestyle="--", color="k", alpha=0.5)
    plt.tight_layout()
    if output_dir is not None:
        fig2.savefig(output_dir / "convergence_time_margin.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(10, 6))
    ax3.plot(iteration_indices, strict_counts, linewidth=2, label="Strict-feasible count")
    ax3.plot(iteration_indices, buffer_counts, linewidth=2, label="Buffer-only count")
    ax3.set_xlabel("Iteration")
    ax3.set_ylabel("Count")
    ax3.set_title("Strict vs Buffer Counts")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    for transition in (phase1_transition_run, phase2_transition_run):
        if transition:
            ax3.axvline(transition, linestyle="--", color="k", alpha=0.5)
    plt.tight_layout()
    if output_dir is not None:
        fig3.savefig(output_dir / "convergence_feasibility_counts.png", dpi=150, bbox_inches="tight")
    plt.close(fig3)
