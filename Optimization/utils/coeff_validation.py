"""Stability gates for optimization pipeline.

Hard gates must pass for aircraft to count as passing candidates.
Thresholds are adjustable via STABILITY_GATE_THRESHOLDS.
"""

from utils import ensure_real

# Hard gate thresholds. Format: (min_abs_value, sign_check).
# Cm_a threshold: |Cm_alpha|_min = SM_min(0.05) × CL_alpha_min(4.0) = 0.20 /rad
# so the gate is consistent with the documented static margin requirement.
STABILITY_GATE_THRESHOLDS = {
    "CL_a":   (4.0, ">0"),
    "CL_de":  (0.20, ">0"),
    "Cm_a":   (0.20, "<0"),   # = SM_min(0.05) × CL_alpha_min(4.0); see note above
    "Cm_de":  (0.20, "<0"),
    "Cn_beta":(0.05, ">0"),
    "Cl_da":  (0.01, None),
    "Cm_q":   (8.0, "<0"),     # pitch damping — dynamic stability
    "Cl_p":   (0.4, "<0"),     # roll damping — dynamic stability
}

# Optional checks — logged as warnings, do not affect overall_pass.
# Cn_r and Cn_dr: useful for quality but autopilot does not use the rudder.
STABILITY_WARNINGS = {
    "Cn_r":  (0.08, "<0"),     # yaw damping
    "Cn_dr": (0.01, None),     # rudder authority — unused by controller, flag for info
}


def _get_coeff(ac: dict, stab_key: str | None, sd_key: str | None) -> float:
    """Get coefficient from stability or stability_derivatives."""
    stab = ac.get("stability", {})
    sd = ac.get("stability_derivatives", {})
    v = sd.get(sd_key) if sd_key else None
    if v is None and stab_key:
        v = stab.get(stab_key)
    return ensure_real(v, 0.0)


def _coeff_sources_extended() -> dict:
    """Map validation key -> (stability_key, stability_derivatives_key)."""
    base = {
        "CL_a": ("CL_alpha", None),
        "CL_de": ("CL_delta_e", None),
        "Cm_a": ("Cm_alpha", None),
        "Cm_de": ("Cm_delta_e", None),
        "Cn_beta": (None, "Cn_beta"),
        "Cl_da": (None, "Cl_da"),
        "Cn_dr": (None, "Cn_dr"),
    }
    base.update({
        "Cm_q": (None, "Cm_q"),
        "Cl_p": (None, "Cl_p"),
        "Cn_r": (None, "Cn_r"),
    })
    return base


def _check_gate(key: str, val: float, min_abs: float, sign_req: str | None) -> str | None:
    """Return failure message or None if pass."""
    if sign_req == ">0":
        if val <= 0:
            return f"{key}={val:.4g} must be positive (e.g. {key} >= {min_abs})"
        if abs(val) < min_abs:
            return f"{key}={val:.4g} below min {min_abs}"
    elif sign_req == "<0":
        if val >= 0:
            return f"{key}={val:.4g} must be negative for static stability (|{key}| >= {min_abs})"
        if abs(val) < min_abs:
            return f"{key}={val:.4g} |value| below min {min_abs} for adequate stability/control"
    else:
        if abs(val) < min_abs:
            return f"{key}={val:.4g} magnitude too small for meaningful control authority (min {min_abs})"
    return None


def evaluate_stability_gates(ac: dict) -> tuple[bool, list[str]]:
    """
    Evaluate hard stability gates. Aircraft must pass all for overall_pass.
    Returns (pass, list of failure reasons).
    """
    failures = []
    sources = _coeff_sources_extended()

    for key, (min_abs, sign_req) in STABILITY_GATE_THRESHOLDS.items():
        stab_key, sd_key = sources[key]
        val = _get_coeff(ac, stab_key, sd_key)
        msg = _check_gate(key, val, min_abs, sign_req)
        if msg:
            failures.append(msg)

    return (len(failures) == 0, failures)


def evaluate_stability_warnings(ac: dict) -> list[str]:
    """Evaluate optional quality checks. Returns list of warnings; does not affect pass."""
    warnings = []
    sources = _coeff_sources_extended()

    for key, (min_abs, sign_req) in STABILITY_WARNINGS.items():
        stab_key, sd_key = sources[key]
        val = _get_coeff(ac, stab_key, sd_key)
        msg = _check_gate(key, val, min_abs, sign_req)
        if msg:
            warnings.append(msg)

    return warnings


def validate_coefficients_for_sim(ac: dict) -> tuple[bool, list[str]]:
    """Alias for evaluate_stability_gates. Kept for backward compatibility."""
    return evaluate_stability_gates(ac)
