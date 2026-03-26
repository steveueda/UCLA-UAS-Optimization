"""
Inputs module — configuration for Monte Carlo aircraft optimizer.
Fixed inputs, design variable distributions, engines, airfoils.
"""

import copy
import numpy as np
from config.constants import MISSION_TIME_LIMIT_S, TAKEOFF_ENERGY_MULTIPLIER

# Landing gear components (fixed masses and fixed fuselage stations)
LANDING_GEAR_FRONT_MASS_KG = 0.200
LANDING_GEAR_REAR_MASS_KG = 0.400

# Fixed landing-gear station fractions along fuselage length.
# Front gear is in the forward half; rear gear is in the aft half.
LANDING_GEAR_FRONT_X_FRAC = 0.22
LANDING_GEAR_REAR_X_FRAC = 0.78

# Three separate battery components
BATTERY_1_MASS_KG = 0.2463
BATTERY_2_MASS_KG = 0.2463
BATTERY_3_MASS_KG = 0.2463
TOTAL_BATTERY_MASS_KG = BATTERY_1_MASS_KG + BATTERY_2_MASS_KG + BATTERY_3_MASS_KG

# Competition payloads (confirmed by rules)
WATER_BOTTLE_MASS_KG = 0.340
BEACON_MASS_KG = 0.210
TOTAL_PAYLOAD_MASS_KG = WATER_BOTTLE_MASS_KG + BEACON_MASS_KG

SET_INPUTS = {
    "mission": {
        # Compatibility alias for legacy weight model; represents max loaded mission state.
        "payload_weight_kg": TOTAL_PAYLOAD_MASS_KG,
        "payload_dimensions_in": (8, 5, 4),
        "outbound_velocity_constraint_ms": 80 * 0.44704,
        # Retained as informational diagnostics (not hard gates in refactored optimizer).
        "required_range_m": 29 * 1609.344,
        "required_stall_speed_ms": 40 * 0.44704,
        "required_max_speed_ms": 80 * 0.44704,
        "mission_time_limit_s": MISSION_TIME_LIMIT_S,
        "segments": [
            {
                "name": "takeoff",
                "distance_m": 805,
                "velocity_ms": "max_range",
                "payload_state": "both",
                "energy_multiplier": TAKEOFF_ENERGY_MULTIPLIER,
                "mission_role": "takeoff_and_transit",
            },
            {
                "name": "lap_block",
                "distance_m": 32_190,
                "velocity_ms": "max_range",
                "payload_state": "both",
                "mission_role": "scored_laps",
            },
            {
                "name": "mapping_lap",
                "distance_m": 3_220,
                "velocity_ms": "max_range",
                "payload_state": "both",
                "mission_role": "vision_mapping",
            },
            {
                "name": "payload_area_1_search",
                "distance_m": 3_220,
                "velocity_ms": "max_range",
                "payload_state": "both",
                "mission_role": "payload_area_search",
            },
            {
                "name": "water_bottle_delivery",
                "distance_m": 1_610,
                "velocity_ms": "max_range",
                "payload_state": "both",
                "mission_role": "payload_delivery",
                "payload_delivered": "water_bottle",
            },
            {
                "name": "payload_area_2_search",
                "distance_m": 3_220,
                "velocity_ms": "max_range",
                "payload_state": "beacon_only",
                "mission_role": "payload_area_search",
            },
            {
                "name": "beacon_delivery",
                "distance_m": 1_610,
                "velocity_ms": "max_range",
                "payload_state": "beacon_only",
                "mission_role": "payload_delivery",
                "payload_delivered": "beacon",
            },
            {
                "name": "landing",
                "distance_m": 805,
                "velocity_ms": "max_range",
                "payload_state": "empty",
                "mission_role": "landing",
            },
        ],
        "static_margin_lower": 0.05,
        "static_margin_upper": 0.20,
        "ultimate_load_factor": 5.7,
        "min_aspect_ratio": 4.0,
    },
    "environment": {
        "altitude_ft": 100.0,
        "density_kgm3": 1.225,
        "temperature_K": 288.15,
        "gravity_ms2": 9.81,
        "speed_of_sound_ms": 340.3,
        "mu_Pas": 1.789e-5,
    },
    "propulsion": {
        "blade_diameter_m": 0.6,
        # Compatibility alias for modules expecting one battery total.
        "battery_mass_kg": TOTAL_BATTERY_MASS_KG,
    },
    "aerodynamics": {
        "downwash_factor": 0.30,
        "oswald_efficiency": 0.85,
        "elevator_effectiveness": 0.5,
        "Q": 1.05,
        "CD_misc": 0.0005,
        "CD_LP": 0.0010,
        "d_eps_d_alpha": 0.4,
        "tail_efficiency": 0.95,
        "rudder_effectiveness": 0.5,
        "dihedral_rad": 0.0,
        "aileron_area_ratio": 0.24,
        "aileron_span_ratio": 0.50,
        "CL_delta_a": 1.0,
    },
    "weight": {
        "avionics_weight_kg": 0.29581,
        "landing_gear_front_mass_kg": LANDING_GEAR_FRONT_MASS_KG,
        "landing_gear_rear_mass_kg": LANDING_GEAR_REAR_MASS_KG,
    },
    "constraints": {
        "fuselage_min_cross_section_m": 0.1143,
        "fuselage_max_cross_section_m": 0.127,
        "fuselage_length_min_m": 0.7,
        "taper_ratio_min": 0.25,
    },
}

VELOCITY_BUFFER_MS = 20 * 0.44704

# Component location fractions of fuselage length.
# Static-margin aware: CG must stay forward of neutral point in all loading states.
# - Keep variable mass (payload, battery, avionics) in the forward zone so when
#   present they help CG stay forward; when absent the empty airframe CG stays acceptable.
# - Wing forward (heavy) helps empty CG.  Tail aft gives a long arm (NP aft = margin).
# - tail_frac lo ensures tail > wing + gap for most samples.
# - vertical_tail_frac placed in the aft section (0.55–0.92) matching where the fin
#   physically sits on the fuselage; earlier (0.12–0.58) was physically inconsistent.
COMPONENT_LOCATION_CONFIG = {
    "h_engine_m": 0.1,
    "wing_frac": (0.10, 0.48),       # wing forward bias; avoids wing > 0.5 (CG aft)
    "tail_frac": (0.45, 0.95),       # tail aft; lo > wing_hi + gap for most samples
    "min_wing_tail_gap_frac": 0.10,
    "water_bottle_frac": (0.05, 0.45),  # variable payload location
    "beacon_frac": (0.05, 0.45),        # variable payload location
    "battery_1_frac": (0.05, 0.45),
    "battery_2_frac": (0.05, 0.45),
    "battery_3_frac": (0.05, 0.45),
    "avionics_frac": (0.05, 0.45),   # avionics forward helps empty SM
    "vertical_tail_frac": (0.55, 0.92),  # fin CG in aft/tail region (physically correct)
    "landing_gear_front_x_frac": LANDING_GEAR_FRONT_X_FRAC,
    "landing_gear_rear_x_frac": LANDING_GEAR_REAR_X_FRAC,
}

# Design variable distributions (continuous).
# Three constraint layers must stay consistent:
#   1. Sampling range (center ± delta for uniform; center ± 3*delta for normal)
#   2. Hard clamps in core/pipeline.py _clamp_inputs_to_valid_bounds
#   3. CE distribution bounds in optimization/cross_entropy.py CE_VAR_BOUNDS
CONTINUOUS_VARIABLES = {
    "wing": {
        # [0.07, 0.27] m²
        "S_w": {"shape": "uniform", "center": 0.17, "delta": 0.10, "units": "m²"},
        # 3σ ≈ [−2, 22], clamped to [4, 22] by mission min_aspect_ratio — compact to sailplane
        "AR": {"shape": "normal", "center": 10.0, "delta": 4.0, "units": "—"},
        # [0.25, 0.99] — fills the full allowed range from rectangular to near-triangular
        "taper_ratio": {"shape": "uniform", "center": 0.62, "delta": 0.37, "units": "—"},
        # [−60°, +60°] symmetric sweep exploration; pipeline hard-clamps at ±89°
        "sweep": {"shape": "uniform", "center": 0.0, "delta": 1.05, "units": "rad"},
    },
    "horizontal_tail": {
        # [0.05, 0.30] — from lightly-loaded tail to large stabilising surface
        "S_t_ratio": {"shape": "uniform", "center": 0.175, "delta": 0.125, "units": "—"},
        # [2.0, 8.0] — from stubby stabiliser to high-efficiency slender tail
        "AR_t": {"shape": "uniform", "center": 5.0, "delta": 3.0, "units": "—"},
        # l_tail_frac removed: aerodynamic tail arm derived from actual component
        # positions (h_tail, h_wing) in geometry.py — not sampled independently.
        # Tail incidence: ±3° = ±0.0524 rad; hard pipeline clamp prevents CE drift.
        "incidence_angle": {"shape": "uniform", "center": 0.0, "delta": 0.052, "units": "rad"},
    },
    "vertical_tail": {
        # [0.02, 0.15] — from minimal yaw damper to large keel fin
        "S_v_ratio": {"shape": "uniform", "center": 0.085, "delta": 0.065, "units": "—"},
        # [0.50, 4.00] — from dorsal-fin style to tall slender fin
        "AR_v": {"shape": "uniform", "center": 2.25, "delta": 1.75, "units": "—"},
    },
    "fuselage": {
        # [0.70, 3.00] m — short stubby pod to long tail-boom design
        "l_f": {"shape": "uniform", "center": 1.85, "delta": 1.15, "units": "m"},
        # 4.5-5.0 in packaging envelope
        "W_f": {"shape": "uniform", "center": 0.121, "delta": 0.00635, "units": "m"},
        "D_f": {"shape": "uniform", "center": 0.121, "delta": 0.00635, "units": "m"},
    },
}


def get_ranges_copy():
    """Return a deep copy of CONTINUOUS_VARIABLES for mutable use."""
    return copy.deepcopy(CONTINUOUS_VARIABLES)


def get_location_config_copy():
    """Return a deep copy of COMPONENT_LOCATION_CONFIG for mutable use."""
    return copy.deepcopy(COMPONENT_LOCATION_CONFIG)

PROP_BLADE_CONFIGS = {
    "2_blade": {
        "num_blades": 2,
        "blade_angles": [
            {"angle_deg": 15, "eta_vs_J": [(0.0, 0.0), (0.2, 0.42), (0.4, 0.7), (0.6, 0.8), (0.8, 0.0)]},
            {"angle_deg": 20, "eta_vs_J": [(0.0, 0.0), (0.25, 0.40), (0.5, 0.70), (0.75, 0.8), (1.0, 0.6), (1.05, 0)]},
            {"angle_deg": 25, "eta_vs_J": [(0.0, 0.0), (0.3, 0.3), (0.6, 0.7), (0.9, 0.8), (1.1, 0.85), (1.3, 0.0)]},
            {"angle_deg": 30, "eta_vs_J": [(0.0, 0.0), (0.35, 0.30), (0.7, 0.65), (1.0, 0.83), (1.25, 0.85), (1.5, 0.50), (1.55, 0)]},
            {"angle_deg": 35, "eta_vs_J": [(0.0, 0.0), (0.4, 0.38), (0.8, 0.57), (1.1, 0.8), (1.4, 0.85), (1.6, 0.83), (1.8, 0.33), (1.83, 0)]},
            {"angle_deg": 40, "eta_vs_J": [(0.0, 0.0), (0.45, 0.22), (0.9, 0.52), (1.2, 0.7), (1.5, 0.82), (1.7, 0.87), (2.0, 0.73), (2.2, 0.0)]},
            {"angle_deg": 45, "eta_vs_J": [(0.0, 0.0), (0.5, 0.25), (1.0, 0.47), (1.3, 0.62), (1.6, 0.77), (1.8, 0.83), (2.0, 0.84), (2.2, 0.8), (2.4, 0.67), (2.6, 0.0)]},
        ],
    },
    "3_blade": {
        "num_blades": 3,
        "blade_angles": [
            {"angle_deg": 15, "eta_vs_J": [(0.0, 0.0), (0.2, 0.42), (0.4, 0.7), (0.6, 0.8), (0.8, 0.4), (0.82, 0)]},
            {"angle_deg": 20, "eta_vs_J": [(0.0, 0.0), (0.25, 0.40), (0.5, 0.68), (0.75, 0.82), (1.0, 0.6), (1.05, 0)]},
            {"angle_deg": 25, "eta_vs_J": [(0.0, 0.0), (0.3, 0.35), (0.6, 0.68), (0.9, 0.85), (1.1, 0.85), (1.2, 0.7), (1.3, 0)]},
            {"angle_deg": 30, "eta_vs_J": [(0.0, 0.0), (0.35, 0.30), (0.7, 0.65), (1.0, 0.82), (1.25, 0.85), (1.5, 0.63), (1.55, 0)]},
            {"angle_deg": 35, "eta_vs_J": [(0.0, 0.0), (0.4, 0.3), (0.8, 0.57), (1.1, 0.77), (1.4, 0.66), (1.6, 0.50), (1.8, 0.33)]},
            {"angle_deg": 40, "eta_vs_J": [(0.0, 0.0), (0.45, 0.35), (0.9, 0.52), (1.2, 0.62), (1.5, 0.83), (1.7, 0.85), (2.0, 0.73), (2.2, 0.0)]},
            {"angle_deg": 45, "eta_vs_J": [(0.0, 0.0), (0.5, 0.25), (1.0, 0.47), (1.3, 0.63), (1.6, 0.77), (1.8, 0.82), (2.0, 0.83), (2.2, 0.8), (2.4, 0.7), (2.6, 0.3), (2.65, 0)]},
        ],
    },
}

PROPELLER_BLADE_OPTIONS = {
    2: PROP_BLADE_CONFIGS["2_blade"]["blade_angles"],
    3: PROP_BLADE_CONFIGS["3_blade"]["blade_angles"],
}

FIXED_MOTOR = {
    "type": "electric",
    "model": "Cobra C-4120/18",
    "shaft_power_W": 1200.0,  
    "motor_efficiency": 0.90,  # estimated; not explicitly listed by Cobra
    "weight_kg": 0.290,
    "Prop_RPM": 9486,        
    "battery_specific_energy_Whkg": 250.0,
}

PHASE_CONFIGS = {
    1: {
        "hard_mission_filter": False,
        "buffer_zone_active": False,
        "ranking_priority": [
            ("completion_fraction", "desc"),
            ("energy_margin_fraction", "desc"),
            ("time_margin_norm", "desc"),
        ],
        "fitness_weights": {
            "completion_fraction": 0.55,
            "energy_margin_fraction": 0.25,
            "time_margin_norm": 0.20,
        },
        "elite_fraction": 0.20,
    },
    2: {
        "hard_mission_filter": True,
        "buffer_zone_active": True,
        "tier1_ranking_priority": [("min_margin_norm", "desc")],
        "tier1_fitness_weights": {
            "energy_margin_norm": 0.50,
            "time_margin_norm": 0.50,
        },
        "tier2_ranking_priority": [("buffer_deficit", "asc")],
        "elite_fraction": 0.15,
    },
    3: {
        "hard_mission_filter": True,
        "buffer_zone_active": False,
        "ranking_priority": [
            ("energy_margin_norm", "desc"),
            ("time_margin_norm", "desc"),
        ],
        "fitness_weights": {
            "energy_margin_norm": 0.55,
            "time_margin_norm": 0.45,
        },
        "elite_fraction": 0.10,
    },
}

def make_airfoil_curve(CL0=0.0, k=0.02, cl_max=1.4):
    """Generate lift-dependent airfoil drag curve (no CD0)."""
    lift_coefficients = np.linspace(-0.6, cl_max, 40)
    drag_coefficients = k * (lift_coefficients - CL0) ** 2
    return list(zip(lift_coefficients.tolist(), drag_coefficients.tolist()))


AIRFOILS = [

    # --- BASELINES (keep for reference) ---
    {"name": "NACA4412",
     "CL_max": 1.5,
     "CL_vs_CD": make_airfoil_curve(CL0=0.22, k=0.022, cl_max=1.5),
     "Cm_ac": -0.08, "t_c": 0.12, "a0_per_rad": 2 * np.pi},

    {"name": "NACA6412",
     "CL_max": 1.6,
     "CL_vs_CD": make_airfoil_curve(CL0=0.40, k=0.022, cl_max=1.6),
     "Cm_ac": -0.10, "t_c": 0.12, "a0_per_rad": 2 * np.pi},

    # --- HIGH VALUE ADDITIONS ---

    # Best match to your cruise CL band (0.5–0.9)
    {"name": "SD7037",
     "CL_max": 1.35,
     "CL_vs_CD": make_airfoil_curve(CL0=0.50, k=0.018, cl_max=1.35),
     "Cm_ac": -0.05, "t_c": 0.09, "a0_per_rad": 2 * np.pi},

    # Balanced performance, slightly better than NACA in cruise
    {"name": "MH32",
     "CL_max": 1.45,
     "CL_vs_CD": make_airfoil_curve(CL0=0.45, k=0.019, cl_max=1.45),
     "Cm_ac": -0.06, "t_c": 0.08, "a0_per_rad": 2 * np.pi},

    # High lift safety margin (if stall is binding)
    {"name": "S1223",
     "CL_max": 2.0,
     "CL_vs_CD": make_airfoil_curve(CL0=0.80, k=0.030, cl_max=2.0),
     "Cm_ac": -0.12, "t_c": 0.12, "a0_per_rad": 2 * np.pi},

    # Slight upgrade over NACA 4412 (more forward camber)
    {"name": "NACA4415",
     "CL_max": 1.6,
     "CL_vs_CD": make_airfoil_curve(CL0=0.30, k=0.021, cl_max=1.6),
     "Cm_ac": -0.09, "t_c": 0.15, "a0_per_rad": 2 * np.pi},

    # Efficient in mid CL, slightly more aggressive camber
    {"name": "NACA2415",
     "CL_max": 1.5,
     "CL_vs_CD": make_airfoil_curve(CL0=0.20, k=0.021, cl_max=1.5),
     "Cm_ac": -0.07, "t_c": 0.15, "a0_per_rad": 2 * np.pi},
]