"""Coupled aero-trim solve — solves L = W and Cm_cg = 0 for alpha_trim and delta_e."""

from utils import ensure_real


def run_aero_trim(ac: dict, velocity: float, index: int, set_inputs: dict) -> None:
    """Solve coupled trim: L = W and Cm_cg = 0. Outputs stored in ac.aero and ac.trim."""
    import math

    weight = ensure_real(ac["weight"]["total_weight"]) * set_inputs["environment"]["gravity_ms2"]
    density = set_inputs["environment"]["density_kgm3"]
    reference_area = ac["geometry"]["S_ref"]

    dynamic_pressure = 0.5 * density * velocity * velocity
    lift_coefficient = (
        weight / (dynamic_pressure * reference_area)
        if dynamic_pressure > 0 and reference_area > 0
        else 0.0
    )

    stability = ac["stability"]
    moment_coefficient_0 = stability["Cm_0"]
    moment_slope = stability["Cm_alpha"]
    moment_elevator_derivative = stability["Cm_delta_e"]
    lift_slope = stability["CL_alpha"]
    lift_elevator_derivative = stability["CL_delta_e"]
    wing_lift_slope = stability["a_w"]
    tail_lift_slope = stability["a_t"]

    moment_at_ac = ac["airfoil"]["Cm_ac"]
    downwash_factor = set_inputs["aerodynamics"]["downwash_factor"]
    elevator_effectiveness = set_inputs["aerodynamics"]["elevator_effectiveness"]
    tail_incidence = ac["inputs"]["incidence_angle"]

    denominator = lift_slope * moment_elevator_derivative - moment_slope * lift_elevator_derivative
    if abs(denominator) < 1e-10:
        elevator_deflection = 0.0
        trim_angle_of_attack = lift_coefficient / lift_slope if lift_slope != 0 else 0.0
    else:
        elevator_deflection = -(moment_coefficient_0 * lift_slope + moment_slope * lift_coefficient) / denominator
        trim_angle_of_attack = (
            (lift_coefficient - lift_elevator_derivative * elevator_deflection) / lift_slope
            if lift_slope != 0
            else 0.0
        )

    wing_lift_coefficient = wing_lift_slope * trim_angle_of_attack
    tail_angle_of_attack = (
        (1 - downwash_factor) * trim_angle_of_attack
        - tail_incidence
        + elevator_effectiveness * elevator_deflection
    )
    tail_lift_coefficient = tail_lift_slope * tail_angle_of_attack

    ac["aero"]["CL"][index] = ensure_real(lift_coefficient)
    ac["aero"]["CL_w"][index] = ensure_real(wing_lift_coefficient)
    ac["aero"]["CL_t"][index] = ensure_real(tail_lift_coefficient)
    ac["aero"]["Cm_ac"][index] = moment_at_ac
    ac["aero"]["alpha_trim"][index] = trim_angle_of_attack
    ac["trim"]["delta_e"][index] = elevator_deflection
    ac["trim"]["alpha_trim"][index] = trim_angle_of_attack
