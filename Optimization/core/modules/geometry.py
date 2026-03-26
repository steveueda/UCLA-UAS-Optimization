"""Geometry module — derive wing, tail, and volume coefficients from inputs."""

import math

from utils import ensure_real


def compute_geometry(ac: dict) -> None:
    """
    Compute derived geometry from ac.inputs. Populates ac.geometry.

    Convention: h_wing and h_tail are both AC (quarter-chord) positions in the
    fuselage frame [m], so the tail arm is the direct AC-to-AC distance:
        l_t = h_tail - h_wing
    No chord corrections needed. Same convention used throughout stability, weight,
    and derivative modules.
    """
    inp = ac["inputs"]
    geom = ac["geometry"]

    wing_area = ensure_real(inp["S_w"])
    aspect_ratio = ensure_real(inp["AR"])
    horizontal_tail_area = ensure_real(inp["S_t"])
    horizontal_tail_aspect_ratio = ensure_real(inp["AR_t"])
    vertical_tail_area = ensure_real(inp["S_v"])
    vertical_tail_aspect_ratio = ensure_real(inp["AR_v"])

    wing_span = ensure_real(math.sqrt(max(0.01, wing_area * aspect_ratio)))
    mean_chord = wing_area / wing_span if wing_span > 0 else 0.0
    geom["b"] = wing_span
    geom["c_bar"] = mean_chord
    geom["S_ref"] = wing_area

    horizontal_tail_span = (
        ensure_real(math.sqrt(max(0.01, horizontal_tail_area * horizontal_tail_aspect_ratio)))
        if horizontal_tail_aspect_ratio > 0
        else 0.0
    )
    horizontal_tail_chord = (
        horizontal_tail_area / horizontal_tail_span if horizontal_tail_span > 0 else 0.0
    )
    geom["b_t"] = horizontal_tail_span
    geom["c_t"] = horizontal_tail_chord

    # Vertical tail: span and chord from area and aspect ratio
    vertical_tail_span = (
        ensure_real(math.sqrt(max(0.01, vertical_tail_area * vertical_tail_aspect_ratio)))
        if vertical_tail_aspect_ratio > 0
        else 0.0
    )
    vertical_tail_chord = (
        vertical_tail_area / vertical_tail_span if vertical_tail_span > 0 else 0.0
    )
    geom["b_v"] = vertical_tail_span
    geom["c_v"] = vertical_tail_chord

    h_wing_pos = ensure_real(inp["h_wing"])
    h_tail_pos = ensure_real(inp["h_tail"])
    l_tail_ac = h_tail_pos - h_wing_pos
    # Enforce a physical minimum (prevents zero/negative arms for extreme samples)
    l_tail_ac = max(0.01, l_tail_ac)

    geom["l_t"] = l_tail_ac           # horizontal tail arm (used by stability, V_H, Cm_q …)
    geom["l_v"] = l_tail_ac           # vertical tail arm — assumes same fuselage station as H-tail
    geom["l_tail"] = l_tail_ac        # canonical alias exposed to pipeline and outputs

    # Volume coefficients: V_H = (S_t * l_t) / (S_w * c_bar), V_V = (S_v * l_v) / (S_w * b)
    denom_vh = max(wing_area, 1e-10) * max(mean_chord, 1e-10)
    geom["V_H"] = (
        (horizontal_tail_area * l_tail_ac) / denom_vh
        if denom_vh > 0
        else 0.0
    )
    denom_vv = max(wing_area, 1e-10) * max(wing_span, 1e-10)
    geom["V_V"] = (
        (vertical_tail_area * l_tail_ac) / denom_vv
        if denom_vv > 0
        else 0.0
    )
