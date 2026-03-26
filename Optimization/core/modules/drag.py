"""Drag module — airfoil profile, induced, and parasite drag."""

import math

from utils import ensure_real


def _interpolate_airfoil_drag(lift_coefficient: float, cl_vs_cd: list) -> float:
    """Interpolate excess CD above minimum from CL vs CD curve."""
    if not cl_vs_cd:
        return 0.01

    lift_coefficient = ensure_real(lift_coefficient)
    lift_values = [point[0] for point in cl_vs_cd]
    drag_values = [point[1] for point in cl_vs_cd]
    min_drag = min(drag_values)
    min_drag_lift = lift_values[drag_values.index(min_drag)]

    if lift_coefficient <= lift_values[0]:
        return max(0, drag_values[0] - min_drag) if lift_values[0] != min_drag_lift else 0
    if lift_coefficient >= lift_values[-1]:
        return max(0, drag_values[-1] - min_drag) if lift_values[-1] != min_drag_lift else 0

    for i in range(len(lift_values) - 1):
        if lift_values[i] <= lift_coefficient <= lift_values[i + 1]:
            denominator = lift_values[i + 1] - lift_values[i]
            t = (lift_coefficient - lift_values[i]) / denominator if denominator != 0 else 0
            interpolated_drag = drag_values[i] + t * (drag_values[i + 1] - drag_values[i])
            return max(0, interpolated_drag - min_drag)
    return 0.0


def _compute_parasite_drag(ac: dict, velocity: float, set_inputs: dict) -> float:
    """Compute parasite drag (CD0) at velocity using flat-plate + form factor method."""
    inp = ac["inputs"]
    geom = ac["geometry"]
    airfoil = ac["airfoil"]

    wing_area = max(1e-10, ensure_real(inp["S_w"]))
    horizontal_tail_area = ensure_real(inp["S_t"])
    vertical_tail_area = ensure_real(inp["S_v"])
    aspect_ratio = max(0.01, ensure_real(inp["AR"]))
    horizontal_tail_ar = max(0.01, ensure_real(inp["AR_t"]))
    vertical_tail_ar = max(0.01, ensure_real(inp["AR_v"]))
    reference_area = max(1e-10, ensure_real(geom["S_ref"]))

    density = set_inputs["environment"]["density_kgm3"]
    viscosity = set_inputs["environment"].get("mu_Pas", 1.789e-5)
    speed_of_sound = set_inputs["environment"].get("speed_of_sound_ms", 340.3)
    interference_factor = set_inputs["aerodynamics"].get("Q", 1.05)
    misc_drag = set_inputs["aerodynamics"].get("CD_misc", 0.0005)
    leakage_protuberance_drag = set_inputs["aerodynamics"].get("CD_LP", 0.0010)

    thickness_ratio = airfoil["t_c"]
    max_thickness_location = 0.3
    fuselage_length = inp["l_f"]
    fuselage_width = inp["W_f"]
    fuselage_depth = inp["D_f"]
    sweep_rad = inp.get("sweep", 0.0)

    mach_number = velocity / speed_of_sound if ensure_real(speed_of_sound) > 0 else 0.0
    mach_safe = max(mach_number, 0.01)

    wing_chord_ref = (
        math.sqrt(max(0.001, wing_area / aspect_ratio))
        if aspect_ratio > 0 and wing_area > 0
        else 0.1
    )
    horizontal_tail_chord_ref = (
        math.sqrt(max(0.001, horizontal_tail_area / horizontal_tail_ar))
        if horizontal_tail_ar > 0 and horizontal_tail_area > 0
        else 0.1
    )
    vertical_tail_chord_ref = (
        math.sqrt(max(0.001, vertical_tail_area / vertical_tail_ar))
        if vertical_tail_ar > 0 and vertical_tail_area > 0
        else 0.1
    )
    fuselage_fineness = (
        fuselage_length / max(fuselage_width, fuselage_depth, 0.01)
        if max(fuselage_width, fuselage_depth, 0.01) > 0
        else 10.0
    )

    components = [
        {
            "type": "wing",
            "wetted_area": 2 * wing_area * (1 + 0.5 * thickness_ratio),
            "length_ref": wing_chord_ref,
            "thickness_ratio": thickness_ratio,
            "x_max_thickness": max_thickness_location,
            "sweep": sweep_rad,
        },
        {
            "type": "wing",
            "wetted_area": 2 * horizontal_tail_area * (1 + 0.5 * thickness_ratio),
            "length_ref": horizontal_tail_chord_ref,
            "thickness_ratio": thickness_ratio,
            "x_max_thickness": max_thickness_location,
            "sweep": 0.0,
        },
        {
            "type": "wing",
            "wetted_area": 2 * vertical_tail_area * (1 + 0.5 * thickness_ratio),
            "length_ref": vertical_tail_chord_ref,
            "thickness_ratio": thickness_ratio,
            "x_max_thickness": max_thickness_location,
            "sweep": 0.0,
        },
        {
            "type": "fuselage",
            "wetted_area": fuselage_length * (fuselage_width + fuselage_depth) * 2,
            "length_ref": fuselage_length,
            "fineness": fuselage_fineness,
        },
    ]

    parasite_drag_sum = 0.0
    for comp in components:
        reynolds = (
            density * velocity * comp["length_ref"] / viscosity
            if ensure_real(viscosity) > 0
            else 1e6
        )
        reynolds_safe = max(ensure_real(reynolds), 1e4)
        log10_re = math.log10(reynolds_safe) if reynolds_safe > 0 else 1.0
        skin_friction = 0.455 / (
            (log10_re ** 2.58) * ((1 + 0.144 * mach_number * mach_number) ** 0.65)
        )

        if comp["type"] == "wing":
            # Raymer eq. 12.30: FF = [1 + 0.6/xm*(t/c) + 100*(t/c)^4] * 1.34 * M^0.18 * (cos Λ)^0.28
            # Only cos(Λ) carries the 0.28 exponent; 1.34 and M^0.18 are direct multipliers.
            cos_sweep = max(0.01, abs(math.cos(comp["sweep"])))
            form_factor = (
                (1 + (0.6 / comp["x_max_thickness"]) * comp["thickness_ratio"] + 100 * (comp["thickness_ratio"] ** 4))
                * 1.34 * (mach_safe ** 0.18) * (cos_sweep ** 0.28)
            )
        else:
            # Raymer eq. 12.31: FF = 1 + 60/f^3 + f/400  where f = fineness ratio l/d.
            # Clamp fineness to ≥1 so 60/f^3 stays finite and physically meaningful.
            f = max(1.0, comp["fineness"])
            form_factor = 1.0 + 60.0 / (f ** 3) + f / 400.0

        parasite_drag_sum += skin_friction * form_factor * interference_factor * (comp["wetted_area"] / reference_area)

    return parasite_drag_sum + misc_drag + leakage_protuberance_drag


def run_drag(ac: dict, velocity: float, index: int, set_inputs: dict) -> None:
    """Compute CD_airfoil, CDi_w, CDi_t, CD_0, CD_total at velocity index."""
    inp = ac["inputs"]
    geom = ac["geometry"]
    airfoil = ac["airfoil"]
    drag = ac["drag"]

    wing_area = max(1e-10, ensure_real(inp["S_w"]))
    horizontal_tail_area = ensure_real(inp["S_t"])
    aspect_ratio = max(0.01, ensure_real(inp["AR"]))
    horizontal_tail_ar = max(0.01, ensure_real(inp["AR_t"]))
    reference_area = max(1e-10, ensure_real(geom["S_ref"]))

    wing_lift_coefficient = ensure_real(ac["aero"]["CL_w"][index])
    tail_lift_coefficient = (
        ensure_real(ac["aero"]["CL_t"][index]) if index < len(ac["aero"]["CL_t"]) else 0.0
    )
    oswald_efficiency = ensure_real(set_inputs["aerodynamics"]["oswald_efficiency"])

    total_lift_coefficient = ac["aero"]["CL"][index]
    airfoil_drag = _interpolate_airfoil_drag(total_lift_coefficient, airfoil["CL_vs_CD"])

    induced_drag_wing = (
        (wing_lift_coefficient ** 2) / (math.pi * aspect_ratio * oswald_efficiency)
        if aspect_ratio > 0 and oswald_efficiency > 0
        else 0.0
    )
    induced_drag_tail = (
        (tail_lift_coefficient ** 2) / (math.pi * horizontal_tail_ar * oswald_efficiency)
        if horizontal_tail_ar > 0 and oswald_efficiency > 0
        else 0.0
    )

    parasite_drag = _compute_parasite_drag(ac, velocity, set_inputs)
    induced_drag_total = induced_drag_wing + (horizontal_tail_area / wing_area) * induced_drag_tail
    total_drag = ensure_real(parasite_drag + induced_drag_total + airfoil_drag)

    drag["CD_airfoil"][index] = airfoil_drag
    drag["CDi_w"][index] = induced_drag_wing
    drag["CDi_t"][index] = induced_drag_tail
    drag["CD_0"][index] = parasite_drag
    drag["CD_total"][index] = total_drag
