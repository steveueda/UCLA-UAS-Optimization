"""Weight breakdown pie chart for the best aircraft design."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

from utils import ensure_real

COMPONENT_LABELS = [
    "Payload",
    "Structure (Wing + Fuselage + Tails)",
    "Landing Gear",
    "Energy Storage (Battery)",
    "Propulsion System (Motor + Install)",
    "Avionics",
    "Controls",
]


def _extract_component_weights(best_aircraft):
    """Extract weight values for pie chart from best aircraft object."""
    comp = best_aircraft.get("weight", {}).get("component_weights", {})
    payload = ensure_real(comp.get("water_bottle_payload", 0)) + ensure_real(comp.get("beacon_payload", 0))
    structure = (
        ensure_real(comp.get("wing", 0))
        + ensure_real(comp.get("fuselage", 0))
        + ensure_real(comp.get("horizontal_tail", 0))
        + ensure_real(comp.get("vertical_tail", 0))
    )
    landing_gear = ensure_real(comp.get("landing_gear_front", 0)) + ensure_real(comp.get("landing_gear_rear", 0))
    energy = (
        ensure_real(comp.get("battery_1", 0))
        + ensure_real(comp.get("battery_2", 0))
        + ensure_real(comp.get("battery_3", 0))
    )
    propulsion = ensure_real(comp.get("propulsion", 0))
    avionics = ensure_real(comp.get("avionics", 0))
    controls = ensure_real(comp.get("surface_controls", 0))
    return [payload, structure, landing_gear, energy, propulsion, avionics, controls]


def plot_weight_breakdown(best_aircraft, output_dir: Optional[Path] = None):
    """Generate pie chart of component weight breakdown for the best aircraft."""
    if best_aircraft is None:
        return

    values = _extract_component_weights(best_aircraft)
    total = sum(values)
    if total <= 0:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    wedges, texts, autotexts = ax.pie(
        values,
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.set_aspect("equal")
    ax.legend(
        wedges,
        COMPONENT_LABELS,
        title="Components",
        loc="center left",
        bbox_to_anchor=(1, 0.5),
    )
    ax.set_title("Aircraft Weight Breakdown (Best Design)")
    plt.tight_layout(pad=2.0)
    if output_dir is not None:
        fig.savefig(output_dir / "weight_breakdown.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
