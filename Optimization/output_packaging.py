"""Output packaging — reorganize best aircraft JSON for simulation handoff and readability."""

from utils import ensure_real

from core.modules.stability import compute_aircraft_inertia

# Unit conversions for Pioneer sim (imperial)
KG_TO_LB = 1 / 0.453592
M_TO_FT = 1 / 0.3048
M2_TO_FT2 = M_TO_FT ** 2
KGM2_TO_SLUGFT2 = 0.737562  # kg*m^2 to slug*ft^2
N_TO_LBF = 0.224809  # N to lbf


def build_dynamics_file_inputs(ac):
    """Build dynamics/aircraft constants for Pioneer sim. Inertia from single source (kg*m^2); MATLAB block uses imperial."""
    weight_data = ac.get("weight", {})
    geom = ac.get("geometry", {})
    sd = ac.get("stability_derivatives", {})
    prop = ac.get("propulsion", {})

    inertia = compute_aircraft_inertia(ac)
    i_xx = inertia["I_xx"]
    i_yy = inertia["I_yy"]
    i_zz = inertia["I_zz"]
    i_xz = inertia["I_xz"]

    weight_kg = ensure_real(weight_data.get("total_weight", 0.0))
    bw_m = ensure_real(geom.get("b", 0.0))
    cbar_m = ensure_real(geom.get("c_bar", 0.0))
    sw_m2 = ensure_real(geom.get("S_ref", ac.get("inputs", {}).get("S_w", 0.0)))
    thrust_outbound_N = ensure_real(prop.get("thrust_outbound", 0.0))
    thrust_inbound_N = ensure_real(prop.get("thrust_inbound", 0.0))

    out = {
        "weight": {"value": weight_kg * KG_TO_LB, "unit": "lbsf"},
        "I_xx": {"value": i_xx, "unit": "kg-m^2"},
        "I_yy": {"value": i_yy, "unit": "kg-m^2"},
        "I_zz": {"value": i_zz, "unit": "kg-m^2"},
        "I_xz": {"value": i_xz, "unit": "kg-m^2"},
        "bw": {"value": bw_m * M_TO_FT, "unit": "ft"},
        "cbar": {"value": cbar_m * M_TO_FT, "unit": "ft"},
        "Sw": {"value": sw_m2 * M2_TO_FT2, "unit": "ft^2"},
        "thrust_outbound": {"value": thrust_outbound_N * N_TO_LBF, "unit": "lbf"},
        "thrust_inbound": {"value": thrust_inbound_N * N_TO_LBF, "unit": "lbf"},
    }
    out["matlab_dynamics_block"] = _format_matlab_dynamics(out, inertia_si=(i_xx, i_yy, i_zz, i_xz))
    return out


def _format_matlab_dynamics(dyn, inertia_si=None):
    """Format dynamics block for MATLAB paste into sim constants file. Inertia converted to slug-ft^2 for Pioneer."""
    i_xx, i_yy, i_zz, i_xz = inertia_si or (dyn["I_xx"]["value"], dyn["I_yy"]["value"], dyn["I_zz"]["value"], dyn["I_xz"]["value"])
    i_xx_sf = i_xx * KGM2_TO_SLUGFT2
    i_yy_sf = i_yy * KGM2_TO_SLUGFT2
    i_zz_sf = i_zz * KGM2_TO_SLUGFT2
    i_xz_sf = i_xz * KGM2_TO_SLUGFT2
    lines = [
        f"weight     = {dyn['weight']['value']:10.5g};     % [{dyn['weight']['unit']}]",
        f"I_xx       = {i_xx_sf:10.5g};     % [slug-ft^2]",
        f"I_yy       = {i_yy_sf:10.5g};     % [slug-ft^2]",
        f"I_zz       = {i_zz_sf:10.5g};     % [slug-ft^2]",
        f"I_xz       = {i_xz_sf:10.5g};     % [slug-ft^2]",
        "",
        f"bw         = {dyn['bw']['value']:10.5g};     % [{dyn['bw']['unit']}]",
        f"cbar       = {dyn['cbar']['value']:10.5g};     % [{dyn['cbar']['unit']}]",
        f"Sw         = {dyn['Sw']['value']:10.5g};     % [{dyn['Sw']['unit']}]",
        "",
        f"thrust_outbound = {dyn['thrust_outbound']['value']:10.5g};     % [{dyn['thrust_outbound']['unit']}] outbound",
        f"thrust_inbound  = {dyn['thrust_inbound']['value']:10.5g};     % [{dyn['thrust_inbound']['unit']}] inbound",
    ]
    return "\n".join(lines)


def estimate_sim_lift_offset(ac):
    """CL0 from tail incidence: CL = CL0 + CL_a*alpha, CL0 = -(S_t/S_w)*a_t*incidence at alpha=0."""
    inp = ac.get("inputs", {})
    stab = ac.get("stability", {})
    geom = ac.get("geometry", {})
    s_t = ensure_real(inp.get("S_t", 0))
    s_w = ensure_real(inp.get("S_w", 1.0))
    a_t = ensure_real(stab.get("a_t", 0))
    inc = ensure_real(inp.get("incidence_angle", 0))
    if s_w <= 0:
        return 0.0
    return -(s_t / s_w) * a_t * inc


def estimate_sim_drag_coeffs(ac):
    """Estimate CD0, CD_a, CD_de from velocity sweep and drag polar.
    CD0: parasite drag at cruise (near max_range_velocity).
    CD_a: dCD/dalpha from polar CD = CD0 + CL^2/(pi*e*AR) => CD_a = 2*CL*CL_a/(pi*e*AR).
    CD_de: elevator-induced drag; 2*CL*CL_de/(pi*e*AR) or 0.01 fallback.
    """
    import math
    perf = ac.get("performance", {})
    stab = ac.get("stability", {})
    inp = ac.get("inputs", {})
    oswald = 0.85

    cl_a = ensure_real(stab.get("CL_alpha", 5.0))
    cl_de = ensure_real(stab.get("CL_delta_e", 0.2))
    ar = ensure_real(inp.get("AR", 8.0))

    cd_0_list = perf.get("CD_0", [])
    vel_vec = perf.get("velocity_vector", [])
    cl_list = perf.get("CL", [])
    v_max_range = ensure_real(perf.get("max_range_velocity", 15.0))

    idx_cruise = len(vel_vec) // 2 if vel_vec else 0
    cd0 = 0.03
    if vel_vec and cd_0_list:
        for i, v in enumerate(vel_vec):
            if v >= v_max_range or i == len(vel_vec) - 1:
                idx_cruise = min(i, len(cd_0_list) - 1)
                break
        cd0 = ensure_real(cd_0_list[idx_cruise]) if idx_cruise < len(cd_0_list) else 0.03
        cd0 = max(0.005, cd0)

    cl_cruise = 0.5
    if cl_list and idx_cruise < len(cl_list):
        cl_cruise = ensure_real(cl_list[idx_cruise])
        cl_cruise = max(0.2, min(1.2, cl_cruise))

    if ar > 0 and oswald > 0:
        cd_a = 2.0 * cl_cruise * cl_a / (math.pi * oswald * ar)
        cd_de = 2.0 * cl_cruise * cl_de / (math.pi * oswald * ar)
        cd_de = max(0.005, min(0.05, cd_de))
    else:
        cd_a = 0.1
        cd_de = 0.01

    return cd0, cd_a, cd_de


def build_coefficients_file_inputs(ac):
    """Build coefficient block for get_coeffs.m / Pioneer coefficient file."""
    stab = ac.get("stability", {})
    sd = ac.get("stability_derivatives", {})
    geom = ac.get("geometry", {})

    def v(ac_key, default=0.0):
        val = sd.get(ac_key, stab.get(ac_key) if ac_key in stab else default)
        return ensure_real(val) if val is not None else default

    cl0 = estimate_sim_lift_offset(ac)
    cd0, cd_a, cd_de = estimate_sim_drag_coeffs(ac)

    bw_ft = ensure_real(geom.get("b", 0)) * M_TO_FT
    cbar_ft = ensure_real(geom.get("c_bar", 0)) * M_TO_FT

    coeffs = {
        "cbar": cbar_ft,
        "bw": bw_ft,
        "CL0": cl0,
        "CL_a": v("CL_alpha"),
        "CL_adot": v("CL_adot"),
        "CL_q": v("CL_q"),
        "CL_de": v("CL_delta_e"),
        "CD0": cd0,
        "CD_a": cd_a,
        "CD_de": cd_de,
        "Cm0": v("Cm_0"),
        "Cm_a": v("Cm_alpha"),
        "Cm_adot": v("Cm_adot"),
        "Cm_q": v("Cm_q"),
        "Cm_de": v("Cm_delta_e"),
        "CY_beta": v("CY_beta"),
        "CY_dr": v("CY_dr"),
        "Cl_beta": v("Cl_beta"),
        "Cl_p": v("Cl_p"),
        "Cl_r": v("Cl_r"),
        "Cl_da": v("Cl_da"),
        "Cl_dr": v("Cl_dr"),
        "Cn_beta": v("Cn_beta"),
        "Cn_p": v("Cn_p"),
        "Cn_r": v("Cn_r"),
        "Cn_da": v("Cn_da"),
        "Cn_dr": v("Cn_dr"),
    }
    coeffs["coefficient_notes"] = (
        "CL0 from tail incidence; CD0 from parasite drag at cruise; "
        "CD_a, CD_de from drag polar dCD/dCL = 2*CL/(pi*e*AR)."
    )
    coeffs["matlab_coefficients_block"] = _format_matlab_coeffs(coeffs)
    return coeffs


def _format_matlab_coeffs(coeffs):
    """Format coefficient block for MATLAB paste into get_coeffs.m."""
    lines = [
        f"cbar    = {coeffs['cbar']:10.5g};     % [ft]",
        f"bw      = {coeffs['bw']:10.5g};     % [ft]",
        "",
        f"CL0     = {coeffs['CL0']:10.5g};     % []",
        f"CL_a    = {coeffs['CL_a']:10.5g};     % [/rad]",
        f"CL_adot = {coeffs['CL_adot']:10.5g};     % [/rad]",
        f"CL_q    = {coeffs['CL_q']:10.5g};     % [/rad]",
        f"CL_de   = {coeffs['CL_de']:10.5g};     % [/rad]",
        "",
        f"CD0     = {coeffs['CD0']:10.5g};     % []",
        f"CD_a    = {coeffs['CD_a']:10.5g};     % [/rad]",
        f"CD_de   = {coeffs['CD_de']:10.5g};     % [/rad]",
        "",
        f"Cm0     = {coeffs['Cm0']:10.5g};     % []",
        f"Cm_a    = {coeffs['Cm_a']:10.5g};     % [/rad]",
        f"Cm_adot = {coeffs['Cm_adot']:10.5g};     % [/rad]",
        f"Cm_q    = {coeffs['Cm_q']:10.5g};     % [/rad]",
        f"Cm_de   = {coeffs['Cm_de']:10.5g};     % [/rad]",
        "",
        f"CY_beta = {coeffs['CY_beta']:10.5g};     % [/rad]",
        f"CY_dr   = {coeffs['CY_dr']:10.5g};     % [/rad]",
        "",
        f"Cl_beta = {coeffs['Cl_beta']:10.5g};     % [/rad]",
        f"Cl_p    = {coeffs['Cl_p']:10.5g};     % [/rad]",
        f"Cl_r    = {coeffs['Cl_r']:10.5g};     % [/rad]",
        f"Cl_da   = {coeffs['Cl_da']:10.5g};     % [/rad]",
        f"Cl_dr   = {coeffs['Cl_dr']:10.5g};     % [/rad]",
        "",
        f"Cn_beta = {coeffs['Cn_beta']:10.5g};     % [/rad]",
        f"Cn_p    = {coeffs['Cn_p']:10.5g};     % [/rad]",
        f"Cn_r    = {coeffs['Cn_r']:10.5g};     % [/rad]",
        f"Cn_da   = {coeffs['Cn_da']:10.5g};     % [/rad]",
        f"Cn_dr   = {coeffs['Cn_dr']:10.5g};     % [/rad]",
    ]
    return "\n".join(lines)


def build_aircraft_basic_info(ac):
    """Build compact aircraft definition: key inputs + geometry, no large arrays."""
    inp = ac.get("inputs", {})
    geom = ac.get("geometry", {})
    engine = inp.get("engine", {})
    blade = inp.get("blade_angle", {})
    airfoil = ac.get("airfoil", {})

    blade_summary = {}
    if blade:
        eta_vs_J = blade.get("eta_vs_J", [])
        j_vals = [p[0] for p in eta_vs_J] if eta_vs_J else []
        eta_vals = [p[1] for p in eta_vs_J] if eta_vs_J else []
        blade_summary = {
            "angle_deg": ensure_real(blade.get("angle_deg", 0)),
            "J_range": [min(j_vals), max(j_vals)] if j_vals else [0, 0],
            "eta_max": max(eta_vals) if eta_vals else 0,
            "n_points": len(eta_vs_J),
        }

    airfoil_summary = {}
    if airfoil:
        cl_cd = airfoil.get("CL_vs_CD", [])
        cd_vals = [p[1] for p in cl_cd] if cl_cd else []
        airfoil_name = inp.get("airfoil_selection", {}).get("name", "") if isinstance(inp.get("airfoil_selection"), dict) else ""
        airfoil_summary = {
            "name": airfoil_name or airfoil.get("name", ""),
            "CL_max": ensure_real(airfoil.get("CL_max", 0)),
            "Cm_ac": ensure_real(airfoil.get("Cm_ac", 0)),
            "t_c": ensure_real(airfoil.get("t_c", 0)),
            "a0_per_rad": ensure_real(airfoil.get("a0_per_rad", 0)),
            "min_CD": min(cd_vals) if cd_vals else 0,
        }

    engine_summary = {
        "type": engine.get("type", ""),
        "model": engine.get("model", ""),
        "shaft_power_W": ensure_real(engine.get("shaft_power_W", 0)),
        "weight_kg": ensure_real(engine.get("weight_kg", 0)),
        "Prop_RPM": ensure_real(engine.get("Prop_RPM", 0)),
    } if engine else {}
    comp = ac.get("weight", {}).get("component_weights", {})

    inputs_compact = {
        "S_w": ensure_real(inp.get("S_w", 0)),
        "AR": ensure_real(inp.get("AR", 0)),
        "taper_ratio": ensure_real(inp.get("taper_ratio", 0)),
        "sweep": ensure_real(inp.get("sweep", 0)),
        "S_t_ratio": ensure_real(inp.get("S_t_ratio", 0)),
        "AR_t": ensure_real(inp.get("AR_t", 0)),
        # l_tail_frac removed as design variable: tail arm now derived from positions
        "incidence_angle": ensure_real(inp.get("incidence_angle", 0)),
        "S_v_ratio": ensure_real(inp.get("S_v_ratio", 0)),
        "AR_v": ensure_real(inp.get("AR_v", 0)),
        "l_f": ensure_real(inp.get("l_f", 0)),
        "W_f": ensure_real(inp.get("W_f", 0)),
        "D_f": ensure_real(inp.get("D_f", 0)),
        "battery_mass_kg": ensure_real(inp.get("battery_mass_kg", 0)),
        "battery_1_mass_kg": ensure_real(comp.get("battery_1", 0)),
        "battery_2_mass_kg": ensure_real(comp.get("battery_2", 0)),
        "battery_3_mass_kg": ensure_real(comp.get("battery_3", 0)),
        "S_t": ensure_real(inp.get("S_t", 0)),
        "S_v": ensure_real(inp.get("S_v", 0)),
        # l_tail now comes from geom (canonical geometric arm), reported below in geometry_compact
        "h_engine": ensure_real(inp.get("h_engine", 0)),
        "h_wing": ensure_real(inp.get("h_wing", 0)),
        "h_tail": ensure_real(inp.get("h_tail", 0)),
        "h_water_bottle": ensure_real(inp.get("h_water_bottle", 0)),
        "h_beacon": ensure_real(inp.get("h_beacon", 0)),
        "h_battery_1": ensure_real(inp.get("h_battery_1", 0)),
        "h_battery_2": ensure_real(inp.get("h_battery_2", 0)),
        "h_battery_3": ensure_real(inp.get("h_battery_3", 0)),
        "h_landing_gear_front": ensure_real(inp.get("h_landing_gear_front", 0)),
        "h_landing_gear_rear": ensure_real(inp.get("h_landing_gear_rear", 0)),
        "h_payload": ensure_real(inp.get("h_payload", 0)),
        "h_battery": ensure_real(inp.get("h_battery", 0)),
        "h_avionics": ensure_real(inp.get("h_avionics", 0)),
        "h_vertical_tail": ensure_real(inp.get("h_vertical_tail", 0)),
        "h_fuselage": ensure_real(inp.get("h_fuselage", 0)),
        "engine": engine_summary,
        "num_blades": ensure_real(inp.get("num_blades", 0)),
        "blade_angle_summary": blade_summary,
        "airfoil_summary": airfoil_summary,
    }

    geometry_compact = {
        "b": ensure_real(geom.get("b", 0)),
        "c_bar": ensure_real(geom.get("c_bar", 0)),
        "S_ref": ensure_real(geom.get("S_ref", 0)),
        "b_t": ensure_real(geom.get("b_t", 0)),
        "c_t": ensure_real(geom.get("c_t", 0)),
        "b_v": ensure_real(geom.get("b_v", 0)),
        "c_v": ensure_real(geom.get("c_v", 0)),
        "l_t": ensure_real(geom.get("l_t", 0)),
        "l_v": ensure_real(geom.get("l_v", 0)),
        "l_tail": ensure_real(geom.get("l_tail", 0)),
        "V_H": ensure_real(geom.get("V_H", 0)),
        "V_V": ensure_real(geom.get("V_V", 0)),
    }

    perf = ac.get("performance", {})
    stab = ac.get("stability", {})
    weight_data = ac.get("weight", {})
    aircraft_summary = {
        "total_weight_kg": ensure_real(weight_data.get("total_weight", 0)),
        "static_margin": ensure_real(stab.get("static_margin", 0)),
        "static_margin_min": ensure_real(stab.get("static_margin_min", 0)),
        "static_margin_max": ensure_real(stab.get("static_margin_max", 0)),
        "static_margin_all_states_pass": stab.get("static_margin_all_states_pass", True),
        "worst_state_name": stab.get("worst_state_name", ""),
        "stall_speed_m_s": ensure_real(perf.get("stall_speed", 0)),
        "max_speed_m_s": ensure_real(perf.get("max_speed", 0)),
        "max_range_velocity_m_s": ensure_real(perf.get("max_range_velocity", 0)),
        "total_range_m": ensure_real(perf.get("total_range", 0)),
    }

    return {
        "inputs": inputs_compact,
        "geometry": geometry_compact,
        "aircraft_summary": aircraft_summary,
    }


def build_velocity_sweep(ac):
    """Gather velocity sweep data in one merged structure."""
    perf = ac.get("performance", {})
    aero = ac.get("aero", {})
    trim = ac.get("trim", {})
    drag = ac.get("drag", {})

    return {
        "velocity_vector": perf.get("velocity_vector", []),
        "PR": perf.get("PR", []),
        "PA": perf.get("PA", []),
        "CL": perf.get("CL", aero.get("CL", [])),
        "delta_e": perf.get("delta_e", trim.get("delta_e", [])),
        "CL_w": perf.get("CL_w", aero.get("CL_w", [])),
        "CL_t": perf.get("CL_t", aero.get("CL_t", [])),
        "CD_0": perf.get("CD_0", drag.get("CD_0", [])),
        "CDi_w": perf.get("CDi_w", drag.get("CDi_w", [])),
        "CDi_t": perf.get("CDi_t", drag.get("CDi_t", [])),
        "CD_airfoil": perf.get("CD_airfoil", drag.get("CD_airfoil", [])),
        "CD_total": perf.get("CD_total", drag.get("CD_total", [])),
        "eta_prop": perf.get("eta_prop", []),
        "range": perf.get("range", []),
        "stall_speed": ensure_real(perf.get("stall_speed", 0)),
        "max_speed": ensure_real(perf.get("max_speed", 0)),
        "max_range_velocity": ensure_real(perf.get("max_range_velocity", 0)),
        "total_range": ensure_real(perf.get("total_range", 0)),
    }


def build_requirements_and_flags(ac):
    """Build requirements, flags, and stability summary."""
    req = ac.get("requirements", {})
    flags = ac.get("flags", {})
    stab = ac.get("stability", {})

    stability_summary = {
        "static_margin": ensure_real(stab.get("static_margin", 0)),
        "static_margin_min": ensure_real(stab.get("static_margin_min", 0)),
        "static_margin_max": ensure_real(stab.get("static_margin_max", 0)),
        "static_margin_all_states_pass": stab.get("static_margin_all_states_pass", True),
        "worst_state_name": stab.get("worst_state_name", ""),
        "neutral_point": ensure_real(stab.get("neutral_point", 0)),
        "CL_alpha": ensure_real(stab.get("CL_alpha", 0)),
        "Cm_alpha": ensure_real(stab.get("Cm_alpha", 0)),
    }

    return {
        "requirements": req,
        "flags": flags,
        "hard_constraint_result": ac.get("hard_constraint_result", {}),
        "mission_result": ac.get("mission_result", {}),
        "stability_summary": stability_summary,
    }


def build_raw_details(ac):
    """Collect full original sections for completeness."""
    return {
        "inputs": ac.get("inputs", {}),
        "geometry": ac.get("geometry", {}),
        "propulsion": ac.get("propulsion", {}),
        "airfoil": ac.get("airfoil", {}),
        "weight": ac.get("weight", {}),
        "aero": ac.get("aero", {}),
        "drag": ac.get("drag", {}),
        "trim": ac.get("trim", {}),
        "stability": ac.get("stability", {}),
        "performance": ac.get("performance", {}),
        "requirements": ac.get("requirements", {}),
        "flags": ac.get("flags", {}),
        "stability_derivatives": ac.get("stability_derivatives", {}),
        "stability_failures": ac.get("stability_failures", []),
        "stability_warnings": ac.get("stability_warnings", []),
        "mission_result": ac.get("mission_result", {}),
        "hard_constraint_result": ac.get("hard_constraint_result", {}),
        "phase_found": ac.get("found_in_phase"),
    }


def _validate_inertia_consistency(packaged):
    """Raise if dynamics inertias and raw_details.stability_derivatives inertias differ."""
    dyn = packaged["dynamics_file_inputs"]
    sd = packaged["raw_details"].get("stability_derivatives", {})
    for key in ("I_xx", "I_yy", "I_zz", "I_xz"):
        v_dyn = ensure_real(dyn.get(key, {}).get("value", 0))
        v_sd = ensure_real(sd.get(key, 0))
        if abs(v_dyn - v_sd) > 1e-9:
            raise ValueError(
                f"Inertia mismatch detected: {key} dynamics={v_dyn} vs stability_derivatives={v_sd}. "
                "Exported dynamics inertias and stability inertias must match."
            )


def package_best_aircraft(ac):
    """Build reorganized JSON structure for best aircraft output."""
    inertia = compute_aircraft_inertia(ac)
    raw = build_raw_details(ac)
    sd = raw.get("stability_derivatives", {})
    sd_updated = dict(sd)
    for key in ("I_xx", "I_yy", "I_zz", "I_xz"):
        sd_updated[key] = inertia[key]
    raw_updated = dict(raw)
    raw_updated["stability_derivatives"] = sd_updated

    packaged = {
        "dynamics_file_inputs": build_dynamics_file_inputs(ac),
        "coefficients_file_inputs": build_coefficients_file_inputs(ac),
        "aircraft_basic_info": build_aircraft_basic_info(ac),
        "velocity_sweep": build_velocity_sweep(ac),
        "requirements_and_flags": build_requirements_and_flags(ac),
        "raw_details": raw_updated,
    }
    _validate_inertia_consistency(packaged)
    return packaged
