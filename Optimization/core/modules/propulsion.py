"""Propulsion module — propeller efficiency and power available."""

from utils import ensure_real


def _interpolate_propeller_efficiency(advance_ratio: float, eta_vs_J: list) -> float:
    """Linear interpolation on (J, eta) curve."""
    advance_ratio = ensure_real(advance_ratio)
    if not eta_vs_J or advance_ratio <= eta_vs_J[0][0]:
        return eta_vs_J[0][1] if eta_vs_J else 0.0
    if advance_ratio >= eta_vs_J[-1][0]:
        return eta_vs_J[-1][1]

    for i in range(len(eta_vs_J) - 1):
        j0, e0 = eta_vs_J[i]
        j1, e1 = eta_vs_J[i + 1]
        if j0 <= advance_ratio <= j1:
            t = (advance_ratio - j0) / (j1 - j0) if j1 != j0 else 0
            return e0 + t * (e1 - e0)
    return 0.0


def run_propulsion(ac: dict, velocity: float, set_inputs: dict) -> tuple:
    """Compute propeller efficiency and power available at given velocity. Returns (eta_prop, PA)."""
    inp = ac["inputs"]
    engine = inp.get("engine", {})
    blade_angle = inp.get("blade_angle", {})
    blade_diameter = ensure_real(set_inputs["propulsion"]["blade_diameter_m"])

    shaft_power = engine.get("shaft_power_W", 500.0)
    prop_rpm = engine.get("Prop_RPM", 7000)

    revolutions_per_second = ensure_real(prop_rpm) / 60.0
    advance_ratio = (
        velocity / (revolutions_per_second * blade_diameter)
        if revolutions_per_second > 0 and blade_diameter > 0
        else 0.0
    )

    eta_vs_J = blade_angle.get("eta_vs_J", [(0, 0), (1, 0.7)])
    propeller_efficiency = _interpolate_propeller_efficiency(advance_ratio, eta_vs_J)

    power_available = shaft_power * propeller_efficiency
    return propeller_efficiency, power_available
