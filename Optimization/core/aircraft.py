"""Aircraft data structure — hierarchical container for all aircraft data."""

from typing import Any, Dict, List


def empty_ac() -> Dict[str, Any]:
    """Create empty aircraft structure with all mandatory branches."""
    return {
        "inputs": {},
        "geometry": {},
        "propulsion": {},
        "airfoil": {},
        "weight": {},
        "aero": {},
        "drag": {},
        "trim": {},
        "stability": {},
        "performance": {},
        "mission_result": {},
        "hard_constraint_result": {},
        "phase_rank": None,
        "requirements": {},
        "results": {},
        "flags": {},
    }


def init_velocity_arrays(n: int) -> Dict[str, List[float]]:
    """Initialize per-velocity arrays of length n for aero, drag, propulsion."""
    return {
        "CL": [0.0] * n,
        "CL_w": [0.0] * n,
        "CL_t": [0.0] * n,
        "Cm_ac": [0.0] * n,
        "alpha_trim": [0.0] * n,
        "delta_e": [0.0] * n,
        "CD_airfoil": [0.0] * n,
        "CDi_w": [0.0] * n,
        "CDi_t": [0.0] * n,
        "CD_0": [0.0] * n,
        "CD_total": [0.0] * n,
        "PR": [0.0] * n,
        "eta_prop": [0.0] * n,
        "PA": [0.0] * n,
        "range": [0.0] * n,
    }
