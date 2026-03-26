# UAS Optimizer Refactor — Implementation Plan
## Authoritative Blueprint for Cursor Implementation

**Status:** Pre-implementation  
**Scope:** Refactor of existing Monte Carlo optimizer for UAS club competition mission  
**Source:** Derived from `STAGED_OPTIMIZATION_PLAN.md`  
**Date:** March 2026

---

## 1. Executive Summary

### 1.1 Current Optimizer Behavior

The existing codebase is a Monte Carlo design optimizer that narrows and refines
continuous variable distributions iteration to iteration using a Cross-Entropy (CE)
update rule. Each iteration samples `n` aircraft, runs all analysis modules
in the fixed order:

```
geometry → weight → stability → aero-trim → drag → propulsion → performance
```

Each aircraft is classified as passing or failing via a binary `overall_pass` flag
(legacy name — deprecated in the refactor; see Section 1.3, change #1).
Passing aircraft are sorted by total aircraft weight, and the lightest elite fraction
drives the CE update. The optimizer converges when best weight plateaus or when
design space width falls below 2 % of initial.

The current objective is weight minimization. All constraints are binary and
enforced uniformly regardless of type. There is no distinction between packaging
constraints, physics constraints, and mission success constraints.

### 1.2 New Staged Optimization Goal

The optimizer must be repurposed for a UAS club competition aircraft subject to:
- Explicit geometric packaging constraints
- A fixed propulsion system (motor, battery count, battery mass all fixed)
- A mission scored on completion margin

**Weight is not an optimization objective.** Once an aircraft passes the maximum
allowable weight constraint, its exact weight has no further effect on ranking,
elite selection, or convergence.

The tail boom is treated as an ordinary structural component whose contribution
is included directly in `total_weight`. There is no separate tail boom penalty
term in this architecture.

Three constraint categories govern admissibility and ranking (detailed in Section 3):
- **Category A:** Hard aircraft constraints — always enforced as hard gates
- **Category B:** Basic flight viability — always enforced as hard gates
- **Category C:** Mission success — phase-dependent (soft → hard → strict)

The optimizer proceeds through three phases:
1. **Phase 1 — Hard requirement discovery:** Categories A + B hard; Category C soft only
2. **Phase 2 — Mission feasibility enforcement:** All categories enforced; Phase 2 uses hard-tiered ranking with an optional buffer zone
3. **Phase 3 — Margin maximization:** All categories enforced; strict feasibility required; buffer zone off; maximize mission margin

### 1.3 Key Architectural Changes Required

| # | Change | Files |
|---|---|---|
| 1 | Replace flat `overall_pass` with `hard_constraints_pass` (Category A + B only); add structured constraint categories | `pipeline.py`, `aircraft.py`, `main.py` |
| 2 | Remove `optimization_cost` entirely; weight is never a ranking term | `pipeline.py`, `cross_entropy.py`, `main.py` |
| 3 | Redesign mission evaluation as ordered segment list | `performance.py`, `inputs.py` |
| 4 | Add MTOW, wingspan, fuselage diameter as early hard gates | `pipeline.py`, `constants.py` |
| 5 | Add `PhaseConfig` and thread it through optimizer loop | `inputs.py`, `main.py`, `cross_entropy.py` |
| 6 | Define two payload mass constants (`WATER_BOTTLE_MASS_KG`, `BEACON_MASS_KG`); model three payload states across segments | `inputs.py`, `stability.py`, `performance.py` |
| 7 | Fix motor and battery as non-sampled constants | `inputs.py`, `cross_entropy.py` |
| 8 | Implement Phase 2 hard-tiered ranking with buffer zone | `main.py`, `cross_entropy.py` |
| 9 | Implement fraction-based phase transition logic | `main.py`, `constants.py` |
| 10 | Update CE update, failure counting, convergence, and output | `cross_entropy.py`, `main.py`, `plotting/` |

---

## 2. Current-State Conflicts

This section identifies the specific code locations that conflict with the new
design intent. These are the authoritative references for what must change.

### 2.1 Weight used as sole ranking objective

**`core/pipeline.py`, lines 271–273**
```python
ac["weight"]["optimization_cost"] = ensure_real(ac["weight"]["total_weight"])
```
`optimization_cost` is computed inside the physics pipeline and used as the ranking
score everywhere downstream. This conflates the analysis layer with the objective
layer. The new architecture has no weight-based objective. Once an aircraft satisfies
the maximum allowable weight constraint, its exact weight is irrelevant to ranking.
`optimization_cost` must be removed from the pipeline entirely.

The tail boom is an ordinary structural component whose contribution is included
directly in `total_weight`. MTOW feasibility is checked on `total_weight`. There is
no separate tail boom penalty term in the new architecture.

**`optimization/cross_entropy.py`, lines 55–57 and 102–107**  
`_get_optimization_cost` returns the weight-based score everywhere; the elite is
sorted by ascending weight; CE fitness is `1/weight`. Every distribution update
pulls toward lower weight regardless of mission performance. This function must be
replaced with `_rank_aircraft(ac, phase)`.

**`main.py`, lines 456 and 839–841**  
Passing aircraft are sorted by weight; `best_overall` is updated whenever a lighter
aircraft appears. Both locations must be replaced with phase-aware mission metric
ranking that does not use weight.

### 2.2 Mission modeled as a single scalar range with no segment structure

**`core/modules/performance.py`, lines 166–339**  
`_compute_two_phase_range` returns a single float: total range in meters. There is
no concept of ordered segments, total mission time, time margin, energy margin, or
mission completion fraction. This function must be replaced with
`_compute_mission_result(ac, set_inputs)`.

**`config/inputs.py`, lines 13–15**
```python
"required_range_m": 30 * 1852,
"required_stall_speed_ms": 40 * 0.44704,
"required_max_speed_ms": 80 * 0.44704,
```
These flat parameters must be replaced with a `"segments"` list and a
`"mission_time_limit_s"`. All segments use the max-range (max L/D) velocity,
resolved per aircraft at runtime. Stall speed and max speed should be demoted to
informational fields, not independent hard gates.

### 2.3 All constraints treated identically — no category distinction

**`core/pipeline.py`, lines 352–364**
```python
range_pass = total_range >= req["required_range_m"]
stall_pass = stall_speed <= req["required_stall_speed_ms"]
speed_pass = max_speed >= req["required_max_speed_ms"]
...
overall_pass = range_pass and stall_pass and speed_pass and static_margin_pass and stability_pass
```
Every criterion carries equal weight and every rejection is permanent. There is no
mechanism to let Phase 1 pass aircraft that fail mission criteria while Phase 2
rejects the same aircraft. `overall_pass` is deprecated and replaced by
`hard_constraints_pass`, which covers Category A + B only. Phase logic in `main.py`
applies Category C on top of `hard_constraints_pass`.

**`main.py`, lines 297–301 and 822–834**  
Failure categories are fixed as `range`, `stall`, `speed`, `static_margin`,
`stability`. These must be refactored into three named categories: A, B, and C.

### 2.4 Payload mass hardcoded in multiple locations — and wrong payload model

**`config/inputs.py`, line 11**
```python
"payload_weight_kg": 4.5 * 0.45359237,
```
`4.5 * 0.45359237 ≈ 2.04 kg`. This is a single scalar that does not reflect the
real competition mission. The actual competition carries **two separate payloads**:
a water bottle (0.340 kg) delivered first, and a beacon (0.210 kg) delivered second.
Aircraft mass changes after each delivery. A single `payload_weight_kg` scalar cannot
represent this. The new architecture must define two named payload mass constants and
track payload state as it changes across mission segments.

**`core/modules/stability.py`, lines 169 and 176–186**  
Pulls `payload_kg` from `set_inputs["mission"]["payload_weight_kg"]` — single-value
pattern that cannot represent the three loading states required: both payloads on
board, beacon only, and no payload. Stability must be evaluated across all three states.

**`core/modules/performance.py`, lines 268 and 333**  
Uses a single `payload_weight_N` in range calculations. With two payloads dropped at
different points in the mission, each segment must determine its current payload mass
from the segment's `payload_state` field rather than from a single global payload weight.

### 2.5 No packaging constraints for the new aircraft class

**`config/inputs.py`, lines 114–119**
```python
"W_f": {"shape": "uniform", "center": 0.38, "delta": 0.16, "units": "m"},
"D_f": {"shape": "uniform", "center": 0.38, "delta": 0.16, "units": "m"},
```
Fuselage diameter range is 0.22–0.54 m. Competition constraint is 4.5–5.0 in
(0.1143–0.127 m). The current floor is already larger than the allowed maximum.
Wing area range (0.05–1.25 m²) is far too wide for the 36–54 in wingspan envelope.

**`core/pipeline.py`, `_check_early_rejection`, lines 220–227**  
Early rejection only checks `static_margin_all_states_pass`. MTOW, wingspan, and
fuselage diameter are never checked. All three must be added as Category A gates.

### 2.6 Motor and battery treated as sampled design variables

**`config/inputs.py`, lines 171–283**  
Eighteen electric motor options are randomly sampled. The motor is fixed. Remove
motor sampling; define `FIXED_MOTOR` as a constant.

**`config/inputs.py`, lines 123–126**  
`battery_mass_kg` is a continuous design variable. Battery count and mass are fixed.
Move `battery_mass_kg` to a fixed constant in `SET_INPUTS["propulsion"]`.

---

## 3. Final Architecture — Constraint Categories and Phases

### 3.1 Constraint Category Definitions

**Category A — Hard Aircraft Constraints**  
Physical or regulatory limits on the airframe. Checked before the velocity sweep.
Failure is permanent across all phases.

| Constraint | Limit | Check location |
|---|---|---|
| MTOW | ≤ 15 lb (6.804 kg) | After `run_weight_module`; checked on `total_weight` |
| Wingspan | 36–54 in (0.914–1.372 m) | After `compute_geometry` |
| Fuselage diameter | 4.5–5.0 in (0.1143–0.127 m) | At input clamping stage |
| Static margin | Within `[sm_lower, sm_upper]` all states | Existing gate |
| Stability derivatives | Sign/magnitude gates | Existing gate (`coeff_validation.py`) |

MTOW is checked on `total_weight`. The tail boom is an ordinary structural component
whose contribution is included directly in `total_weight`. There is no separate tail
boom penalty term.

An aircraft that passes the MTOW check is equal to any other MTOW-passing aircraft
on this dimension. Weight has no further effect on ranking.

**Category B — Basic Flight Viability Constraints**  
Physics conditions for flight. Not competition rules — requirements for the velocity
sweep to produce meaningful results. Always enforced as hard gates.

| Constraint | Limit |
|---|---|
| Trim feasibility | Elevator deflection within physical limit at cruise |
| Cruise power feasibility | PA ≥ PR at cruise velocity of each mission segment |
| Takeoff feasibility | `takeoff_pass`: PA(1.2 × V_stall) ≥ PR(1.2 × V_stall) |

`takeoff_pass` is a low-speed power-feasibility check. It ensures the aircraft can
reasonably accelerate and sustain flight near takeoff speed without requiring a full
takeoff roll or climb simulation. The factor 1.2 × V_stall is a standard airworthiness
margin above stall. This is an optimizer-friendly abstraction, not a dynamic takeoff
model — the optimizer does not simulate the takeoff roll or climbout in detail.

**Category C — Mission Success Constraints**  
Competition-defined requirements. Transition from soft to hard across phases.

| Constraint | Measure |
|---|---|
| All segments completed | `completion_fraction == 1.0` |
| Mission time within limit | `time_margin_s >= 0` |
| Battery energy sufficient | Captured through `completion_fraction` under the clamping convention (see note) |

**Note on battery energy under the clamping convention:** The energy-clamping
convention (Section 4.3) ensures `energy_remaining_J >= 0` always. When energy runs
out mid-segment, the evaluator computes the partial distance flown with the remaining
energy, accumulates it, sets `energy_remaining_J = 0`, and stops. Energy insufficiency
manifests as `completion_fraction < 1.0` — it is not an independent feasibility signal.
Strict mission feasibility is therefore fully determined by `mission_distance_pass`
AND `mission_time_pass`. `mission_energy_pass` is retained in the schema for
compatibility but is not an independent discriminator under the default clamping
implementation.

### 3.2 Phase Structure

#### Phase 1 — Hard Requirement Discovery

**Gate:** Hard-reject Category A or B failures. Category C is not enforced as a gate.

**Admissible aircraft:** Any aircraft that passes all Category A and B constraints,
regardless of mission completion. Full mission completion is not required in Phase 1.
The mission time limit is not enforced as a hard constraint in Phase 1.

**Authoritative ranking (lexicographic, no weight term):**
1. Higher `completion_fraction` (primary)
2. Higher `energy_margin_fraction` (secondary)
3. Higher `time_margin_norm` (tertiary) — `clip(time_margin_s / mission_time_limit_s, 0, 1)`

Weight does not appear in Phase 1 ranking.

**Phase 1 metric conventions for incomplete missions:**

Phase 1 is a progress-based ranking stage, not a feasibility gate. The three ranking
metrics are defined for every admissible aircraft, whether or not the mission completes.

- `completion_fraction = distance_completed_m / mission_distance_required_m`  
  Includes partial-segment distance when energy runs out mid-segment. Always in [0, 1].

- `energy_margin_fraction = energy_remaining_J / energy_total_J`  
  Computed using energy remaining after the evaluator stops. Under the **energy-clamping
  convention** (see Section 4.3), `energy_remaining_J` is never negative: when energy
  runs out mid-segment, the partial distance is computed from the available energy and
  `energy_remaining_J` is set to 0. Therefore `energy_margin_fraction >= 0` always.

- `time_margin_s = mission_time_limit_s - mission_time_s`  
  Computed from accumulated segment time even for incomplete missions. May be negative
  for slow aircraft. Stored as a raw diagnostic metric.  
  The canonical Phase 1 ranking signal is the normalized form:
  `time_margin_norm = clip(time_margin_s / mission_time_limit_s, 0, 1)`
  Negative `time_margin_s` maps to `time_margin_norm = 0` (worst-ranked on this axis)
  rather than being treated as a hard rejection.

These metrics are always defined and always usable as ranking signals in Phase 1,
even for aircraft that complete only a fraction of the mission. This is required to
give the CE update a smooth, continuous gradient toward the feasible region. All-or-
nothing scoring would cause the elite to fluctuate randomly in early iterations when
most aircraft are incomplete.

**Purpose:** Allow CE distributions to converge toward aerodynamically and geometrically
viable airframe shapes without prematurely killing promising designs that might
complete the mission with minor tuning.

---

#### Phase 2 — Mission Feasibility Enforcement (with Optional Buffer Zone)

**Gate:** Hard-reject Category A or B failures.  
For Category C, Phase 2 uses two sub-populations:

**Strictly feasible** (Tier 1):
```
mission_feasible_strict = (
    mission_distance_pass     # completion_fraction == 1.0
    AND mission_time_pass     # time_margin_s >= 0
    # mission_energy_pass omitted: always True under clamping; energy shortfall
    # is already captured by mission_distance_pass (completion_fraction < 1.0)
)
```

**Buffer-admissible** (Tier 2, if enabled):
```
mission_buffer_pass = (
    completion_fraction >= 0.85   # PHASE2_BUFFER_MIN_COMPLETION_FRACTION
    AND time_margin_s   >= -10.0  # PHASE2_BUFFER_MIN_TIME_MARGIN_S
)
```
Energy margin is not a separate buffer gate: under the clamping convention,
`energy_margin_fraction >= 0` always, so an energy threshold adds no filtering power.
Energy shortfall is already captured by reduced `completion_fraction`.
These provisional thresholds must be calibrated from initial diagnostic runs.

**Phase 2 admissibility:**
```
phase2_admissible = (
    mission_feasible_strict
    OR (PHASE2_USE_BUFFER_ZONE AND mission_buffer_pass)
)
```

**Ranking (hard-tiered — Tier 1 always outranks Tier 2 — no weight term):**

**Canonical margin normalizations (used in Phase 2 and Phase 3):**
```
energy_margin_norm   = clip(energy_margin_fraction, 0, 1)
                     # energy_margin_fraction >= 0 always under clamping

time_margin_norm     = clip(time_margin_s / mission_time_limit_s, 0, 1)
                     # mission_time_limit_s = 2400 s (40 minutes)
                     # negative time_margin_s → 0; values above 2400 s → 1

normalized_time_deficit = max(0, -time_margin_s) / mission_time_limit_s
                        # positive when time is over the 40-minute limit; 0 otherwise
```

- **Tier 1 — Strictly feasible aircraft:**  
  Authoritative ranking rule: `min(energy_margin_norm, time_margin_norm)` descending.
  This is the true ranking criterion for all Tier 1 aircraft.

- **Tier 2 — Buffer-admissible-only aircraft (fallback guidance):**  
  Rank by `buffer_deficit` ascending:
  ```
  buffer_deficit = max(0, 1 − completion_fraction)
                 + normalized_time_deficit
  ```
  (The energy term drops out because `energy_margin_fraction >= 0` always under the
  clamping convention — energy shortfall is already captured in `completion_fraction`.)  
  Smaller `buffer_deficit` = closer to strict feasibility.

**Tiering invariant:** No Tier 2 aircraft may outrank any Tier 1 aircraft under
any circumstance. The elite pool is filled first from Tier 1, then from Tier 2
only if Tier 1 is insufficient.

**Purpose:** Enforce mission completion as a hard requirement while providing
starvation protection through the buffer zone during the early Phase 2 iterations.

---

#### Phase 3 — Margin Maximization

**Gate:** Hard-reject Category A or B failures. Hard-reject any aircraft with
`mission_feasible_strict = False`. Buffer zone is inactive.

**Authoritative ranking (normalized, no weight term, no buffer tier):**
1. Higher `energy_margin_norm` = `clip(energy_margin_fraction, 0, 1)` (primary)
2. Higher `time_margin_norm` = `clip(time_margin_s / mission_time_limit_s, 0, 1)` (secondary)

Normalized metrics are used for consistency with the Phase 2 Tier 1 rule and to avoid
scale mismatch between energy fraction (dimensionless) and raw time in seconds.
Weight does not appear in Phase 3 ranking.

**Purpose:** Refine the design space toward the aircraft with the greatest mission
robustness, measured purely by margin.

---

## 4. Mission Model — Segment-Based Design

### 4.0 Mission Authority Note

> This mission definition replaces the earlier simplified outbound/return placeholder
> model and is the authoritative mission structure for the optimizer refactor. All
> segment schemas, evaluation logic, and payload state definitions in this document
> are based on the real competition sequence below.

### 4.1 Why the Current Model Must Change

`_compute_two_phase_range` returns a single float (total km flown). It assumes
exactly two flight legs, hardcodes the midpoint distance, discards `energy_remaining`
rather than storing it as a margin, and does not compute mission time. It cannot
represent partial completion, time margin, energy reserve, or multiple payload drops.
It must be replaced entirely.

### 4.2 Real Competition Mission Structure

The competition mission is an 8-segment sequence. Segment distances below are
estimated from competition specifications and are subject to update when the
official course is confirmed.

**Payload masses (fixed by competition rules):**
- Water bottle: `WATER_BOTTLE_MASS_KG = 0.340 kg`
- Beacon: `BEACON_MASS_KG = 0.210 kg`

**Payload state evolves across the mission:**
- `"both"` — both payloads on board (total payload = 0.550 kg)
- `"beacon_only"` — water bottle delivered; only beacon remains (0.210 kg)
- `"empty"` — both payloads delivered; no payload carried (0 kg)

**Authoritative segment sequence:**

| # | Segment name | Est. distance | Payload state | Mission role |
|---|---|---|---|---|
| 1 | `takeoff` | 0.5 mi (≈ 805 m) | `both` | Depart and climb to cruise altitude |
| 2 | `lap_block` | 20 mi (≈ 32,190 m) | `both` | Up to 10 competition laps; maximizes score |
| 3 | `mapping_lap` | 2 mi (≈ 3,220 m) | `both` | Wide-area vision mapping pass |
| 4 | `payload_area_1_search` | 2 mi (≈ 3,220 m) | `both` | Fly to 1st payload area; mapping lap to identify mannequin waypoint |
| 5 | `water_bottle_delivery` | 1 mi (≈ 1,610 m) | `both` | Fly to mannequin waypoint; deliver water bottle (state → `beacon_only`) |
| 6 | `payload_area_2_search` | 2 mi (≈ 3,220 m) | `beacon_only` | Fly to 2nd payload area; mapping lap to identify tent waypoint |
| 7 | `beacon_delivery` | 1 mi (≈ 1,610 m) | `beacon_only` | Fly to tent waypoint; deliver beacon (state → `empty`) |
| 8 | `landing` | 0.5 mi (≈ 805 m) | `empty` | Return and land |

**Total estimated mission distance:** ≈ 29 mi (≈ 46,680 m)

Notes:
- `lap_block` distance (20 mi) represents the maximum-score case of 10 full laps. The
  actual lap count is variable; using the maximum is the appropriate optimization target
  since completing more laps increases competition score.
- Payload delivery occurs at the **end** of the delivery segment. The segment is flown
  with the current payload on board; the delivered payload is removed from aircraft mass
  before the **next** segment begins.
- All distances are provisional estimates from competition documents and must be updated
  when the official course dimensions are confirmed.

**Segment configuration in `SET_INPUTS["mission"]["segments"]`:**

All segments cruise at the **max-range velocity** (the velocity that maximizes
`L/D`, minimising energy per unit distance). This is an architectural decision:
the mission is energy-constrained, and flying at max L/D is the energy-optimal
strategy for every segment.

**Important: max-range velocity is not a single mission-wide constant.** It depends
on aircraft weight, and aircraft weight changes after each payload delivery. A loaded
aircraft (both payloads, 0.550 kg) has a higher max-range velocity than the same
airframe after both drops (0 kg payload). Treating them the same would make segment
energy budgets internally inconsistent.

The `"max_range"` token in `velocity_ms` means: **resolve the energy-optimal
(max-L/D) cruise velocity for this segment's specific loading state** — i.e., using
the aircraft mass as determined by that segment's `payload_state`. This must be
computed separately per segment, not cached once at the start of the mission.

**Takeoff modeling philosophy.** The optimizer does not perform a detailed dynamic
takeoff simulation (no takeoff roll, ground effect, or climb angle calculation).
Takeoff is retained as its own mission segment evaluated at max-range velocity.
An optional `energy_multiplier` field captures the additional energy cost of
acceleration and initial climbout. For the takeoff segment, `energy_multiplier =
1.2` is recommended — this scales the nominal segment energy by 20 % to account
for takeoff inefficiency. All other cruise-like segments carry `energy_multiplier =
1.0` (no scaling). This abstraction is intentionally simple: it gives the design
space a stable, optimizer-friendly takeoff representation without requiring a
high-fidelity model. Takeoff feasibility is handled separately by the `takeoff_pass`
Category B constraint (Section 3.1).

```python
SET_INPUTS["mission"]["segments"] = [
    {
        "name":              "takeoff",
        "distance_m":        805,           # est. 0.5 mi — update when confirmed
        "velocity_ms":       "max_range",   # max L/D velocity — resolved per aircraft at runtime
        "payload_state":     "both",        # water bottle + beacon on board
        "energy_multiplier": 1.2,           # recommended: +20 % for acceleration/climbout inefficiency
        "mission_role":      "takeoff_and_transit",
    },
    {
        "name":          "lap_block",
        "distance_m":    32_190,        # est. 20 mi (10 laps) — max-score target
        "velocity_ms":   "max_range",   # max L/D velocity
        "payload_state": "both",
        "mission_role":  "scored_laps",
    },
    {
        "name":          "mapping_lap",
        "distance_m":    3_220,         # est. 2 mi
        "velocity_ms":   "max_range",   # max L/D velocity
        "payload_state": "both",
        "mission_role":  "vision_mapping",
    },
    {
        "name":          "payload_area_1_search",
        "distance_m":    3_220,         # est. 2 mi — transit + mapping lap
        "velocity_ms":   "max_range",   # max L/D velocity
        "payload_state": "both",
        "mission_role":  "payload_area_search",
    },
    {
        "name":          "water_bottle_delivery",
        "distance_m":    1_610,         # est. 1 mi — fly to mannequin waypoint
        "velocity_ms":   "max_range",   # max L/D velocity
        "payload_state": "both",        # water bottle delivered at end of this segment
        "mission_role":  "payload_delivery",
        "payload_delivered": "water_bottle",   # triggers state → "beacon_only" after completion
    },
    {
        "name":          "payload_area_2_search",
        "distance_m":    3_220,         # est. 2 mi — transit + mapping lap
        "velocity_ms":   "max_range",   # max L/D velocity (lighter aircraft → slightly faster)
        "payload_state": "beacon_only", # water bottle already dropped
        "mission_role":  "payload_area_search",
    },
    {
        "name":          "beacon_delivery",
        "distance_m":    1_610,         # est. 1 mi — fly to tent waypoint
        "velocity_ms":   "max_range",   # max L/D velocity
        "payload_state": "beacon_only", # beacon delivered at end of this segment
        "mission_role":  "payload_delivery",
        "payload_delivered": "beacon",  # triggers state → "empty" after completion
    },
    {
        "name":          "landing",
        "distance_m":    805,           # est. 0.5 mi
        "velocity_ms":   "max_range",   # max L/D velocity
        "payload_state": "empty",       # both payloads already delivered
        "mission_role":  "landing",
    },
]
SET_INPUTS["mission"]["mission_time_limit_s"] = 2400   # 40 minutes — confirmed competition limit
```

When mission structure changes (updated distances, added segments), only this list
changes. The evaluator code is unchanged.

### 4.3 Segment Evaluator Algorithm — `_compute_mission_result`

Before the segment loop, call `_validate_payload_state_progression(segments)` (Section
4.5). If validation fails, raise an error immediately. Do not begin simulation on a
misconfigured segment list.

Replace `_compute_two_phase_range` with `_compute_mission_result(ac, set_inputs)`.
For each segment in order:

1. **Determine this segment's payload state** from `segment["payload_state"]`
   (`"both"`, `"beacon_only"`, or `"empty"`).
2. **Determine this segment's aircraft mass** from the payload state:
   - `"both"`: structural + battery + `WATER_BOTTLE_MASS_KG` + `BEACON_MASS_KG`
   - `"beacon_only"`: structural + battery + `BEACON_MASS_KG`
   - `"empty"`: structural + battery only
3. **Resolve this segment's max-range velocity** using the segment's aircraft mass
   from step 2. Scan the velocity sweep arrays to find the velocity that maximises
   `L/D` (range efficiency) at this specific loading. This is a per-segment
   computation — not a lookup of a single stored `ac["performance"]["max_range_velocity"]`
   which would be wrong after payload drops. Each segment must use the energy-optimal
   speed for its own mass.
4. **Look up drag and efficiency** at the resolved segment velocity from velocity sweep arrays.
5. **Check PA ≥ PR** at this velocity. If not, segment is infeasible; distance = 0; stop.
6. **Read `energy_multiplier`** = `segment.get("energy_multiplier", 1.0)` — defaults to 1.0
   for all segments; the takeoff segment uses 1.2.
7. **Compute energy consumed:**
   `E_nominal = F_drag × distance / (eta_prop × motor_efficiency)`
   `E = E_nominal × energy_multiplier`
   This scales takeoff energy by 20 % to approximate acceleration and climbout
   inefficiency. It is not a dynamic takeoff simulation.
8. **Compute time:** `t = distance / velocity`
9. **If `energy_remaining >= E`:** mark segment complete, subtract E, accumulate distance
   and time into mission cumulative totals. If the segment has `"payload_delivered"`,
   log the delivery — the next segment's `payload_state` in the config list already
   reflects the updated state. Proceed to the next segment.
10. **If `energy_remaining < E`** (insufficient energy for the full segment):
   - Compute `partial_distance = energy_remaining * velocity / (F_drag / (eta_prop * motor_efficiency))`
     — the maximum distance that can be flown with the remaining energy.
   - Compute `partial_time = partial_distance / velocity`.
   - Accumulate `partial_distance` and `partial_time` into mission cumulative totals.
   - Set `energy_remaining_J = 0`. **Do not allow negative energy.** The partial
     distance logic absorbs the energy deficit rather than letting energy go negative.
   - Mark this segment incomplete.
   - Stop. No further segments are evaluated.
   
   This is the **energy-clamping convention**. It gives `completion_fraction` a
   continuous value between segment boundaries, ensuring the CE update receives a
   smooth gradient signal even when no aircraft fully completes the mission.

After all segments, compute the full `MissionResult` dict (Section 10.2).

**Payload state transitions are encoded in the segment list itself.** The evaluator
does not manage state transitions — it reads `payload_state` from each segment
definition. This means the configuration list is the single place to update if payload
delivery order changes.

**Payload-state validation is required before simulation.** Because the evaluator
trusts the segment list's `payload_state` values without checking their internal
consistency, a misconfigured list will produce silently wrong per-segment masses and
energy budgets. See Section 4.5 for the required validation rules.

### 4.4 Payload Mass Definitions and Handling

```python
# ── PAYLOAD CONFIGURATION ──────────────────────────────────────────────────────
# Competition payloads — confirmed by competition rules.
WATER_BOTTLE_MASS_KG = 0.340   # water bottle, delivered first (to mannequin)
BEACON_MASS_KG       = 0.210   # beacon, delivered second (to tent)

# Convenience total (max loaded state):
TOTAL_PAYLOAD_MASS_KG = WATER_BOTTLE_MASS_KG + BEACON_MASS_KG   # = 0.550 kg
```

Payload mass affects:
- **Aircraft weight per segment** — used in drag and energy calculations. Determined
  by each segment's `payload_state`.
- **Static margin** — `stability.py` must evaluate loading states for all three
  payload states: `"both"`, `"beacon_only"`, `"empty"`.
- **MTOW feasibility** — the MTOW check must use the maximum loaded weight, which
  occurs during the `"both"` payload state (takeoff through water bottle delivery).

No module should hardcode payload mass. All payload values must reference
`WATER_BOTTLE_MASS_KG` and `BEACON_MASS_KG` from `config/inputs.py`.

### 4.5 Payload-State Progression Validation

Because payload-state transitions are encoded in the segment config rather than
managed by the evaluator, a misconfigured segment list will silently produce wrong
aircraft masses and energy budgets. The configuration must be validated before
any mission simulation runs.

**Allowed payload-state progression (monotonically decreasing payload):**

| Transition | Allowed? |
|---|---|
| `"both"` → `"both"` | Yes — no drop yet |
| `"both"` → `"beacon_only"` | Yes — water bottle delivered |
| `"beacon_only"` → `"beacon_only"` | Yes — no drop yet |
| `"beacon_only"` → `"empty"` | Yes — beacon delivered |
| `"empty"` → `"empty"` | Yes — mission complete |
| Any state → heavier state | **No — always an error** |

**Required validator invariants:**
1. The first segment must have `payload_state == "both"`.
2. The last segment must have `payload_state == "empty"`.
3. Each consecutive pair of segment states must follow an allowed transition. Any
   illegal regression (e.g., `"empty"` → `"beacon_only"`) must raise an error
   immediately — not be silently ignored.
4. Each segment with `"payload_delivered": "water_bottle"` must be immediately
   followed by a segment with `payload_state == "beacon_only"`.
5. Each segment with `"payload_delivered": "beacon"` must be immediately followed
   by a segment with `payload_state == "empty"`.
6. The water bottle delivery segment must appear before the beacon delivery segment.

**Implementation:** Add a `_validate_payload_state_progression(segments)` function
that is called in `_compute_mission_result` before the segment loop begins (and
optionally also at config load time in `inputs.py`). If any invariant is violated,
raise a `ValueError` with a descriptive message identifying the offending segment.

### 4.6 Mission Metrics Reference

`completion_fraction` is computed over the total real competition mission distance
(estimated ≈ 46,680 m). A value of 1.0 means all 8 segments were completed. Values
below 1.0 include partial-segment progress when energy runs out mid-segment.

**Energy-clamping convention (Section 4.3, step 9):** `energy_remaining_J` is
clamped to a minimum of 0. An aircraft that runs out of energy mid-segment has
`energy_remaining_J = 0` and `completion_fraction < 1.0`. Consequently,
`energy_margin_fraction >= 0` always. An energy deficit is reflected in incomplete
mission distance, not in negative energy. `mission_energy_pass` is True whenever
`energy_remaining_J >= 0`, which is always — strict mission feasibility for energy
is therefore captured by `mission_distance_pass` (completion_fraction == 1.0).

**Canonical margin normalizations** (defined authoritatively in Section 6.1; repeated
here for reference). `mission_time_limit_s = 2400` (40 minutes, confirmed competition limit):
```
energy_margin_norm      = clip(energy_margin_fraction, 0, 1)
time_margin_norm        = clip(time_margin_s / mission_time_limit_s, 0, 1)
normalized_time_deficit = max(0, -time_margin_s) / mission_time_limit_s
buffer_deficit          = max(0, 1 - completion_fraction) + normalized_time_deficit
```

| Metric | Definition | Phase 1 role | Phase 2 role | Phase 3 role |
|---|---|---|---|---|
| `completion_fraction` | `distance_completed / total_mission_distance` ∈ [0, 1]; includes partial-segment progress | Primary ranking; defined for all aircraft including incomplete missions | Strict gate (= 1.0); in `buffer_deficit` for Tier 2 | Strict gate |
| `energy_margin_fraction` | `energy_remaining_J / energy_total_J`; always ≥ 0 under clamping convention | Secondary ranking; defined for all aircraft; 0.0 for energy-depleted incomplete missions | Tier 1: `energy_margin_norm` in min-rule | Primary ranking |
| `time_margin_s` | `time_limit − total_time_s`; can be negative | Tertiary ranking; defined for all aircraft; negative values are valid ranking signals in Phase 1 | Tier 1: `time_margin_norm` in min-rule; Tier 2: via `normalized_time_deficit` in `buffer_deficit` | Secondary ranking |
| `energy_margin_norm` | `clip(energy_margin_fraction, 0, 1)` | — | Tier 1 authoritative min-rule input | Phase 3 primary |
| `time_margin_norm` | `clip(time_margin_s / mission_time_limit_s, 0, 1)` | — | Tier 1 authoritative min-rule input | Phase 3 secondary |
| `normalized_time_deficit` | `max(0, -time_margin_s) / mission_time_limit_s` | — | Tier 2 `buffer_deficit` component | — |
| `mission_feasible_strict` | `completion_fraction == 1.0 AND time_margin_s >= 0` (energy pass implied by completion under clamping) | Informational | Tier 1 gate | Hard gate |
| `mission_buffer_pass` | Buffer threshold check (completion ≥ 0.85, time ≥ −10 s); no separate energy gate under clamping | Not used | Tier 2 gate (if enabled) | Not used |
| `buffer_deficit` | `max(0, 1−completion_fraction) + normalized_time_deficit` | Not used | Tier 2 ranking | Not used |

Aircraft total weight does not appear in this table.

---

## 5. Optimization Strategy — CE Behavior by Phase

### 5.1 CE Loop Structure

The existing `while run_id < max_runs` loop in `main.py` is preserved. A
`current_phase` integer (1, 2, or 3) is added to the loop state and passed to
`run_monte_carlo` and `update_distributions_cross_entropy`.

### 5.2 Phase-Aware Pre-Filtering (before CE update)

Before ranking and elite selection, each iteration's aircraft population is filtered.
Category A + B pass (`hard_constraints_pass`) is always required; Category C
enforcement is phase-dependent on top of that.

| Phase | Filter applied |
|---|---|
| 1 | `hard_constraints_pass == True` (Category A + B pass; Category C not enforced) |
| 2 | `hard_constraints_pass == True` AND `phase2_admissible == True` (strict or buffer-admissible on Category C) |
| 3 | `hard_constraints_pass == True` AND `mission_feasible_strict == True` (strictly feasible on Category C) |

**Important:** Phase 2 and Phase 3 filters are conjunctions — an aircraft that
passes `phase2_admissible` or `mission_feasible_strict` but fails a Category A or B
constraint is still rejected. `hard_constraints_pass` is always required.

The `pipeline.py` computes all booleans unconditionally. The filter is applied
by `main.py` / `cross_entropy.py` based on `current_phase`.

### 5.3 `iteration_stats` — Required Diagnostics

Each iteration must record:
- `n_strict_feasible` — count of strictly mission-feasible aircraft
- `n_buffer_only` — count of aircraft admissible only via buffer
- `n_phase2_admissible` — total admissible in Phase 2
- `median_completion_fraction`
- `median_energy_margin_fraction`
- `median_time_margin_s`
- `buffer_zone_active` — whether any Tier 2 aircraft were in the elite this iteration
- Category A failure subcounts: `mtow_fail`, `wingspan_fail`, `fuselage_diameter_fail`, `static_margin_fail`, `stability_fail`
- Category B failure subcounts: `trim_fail`, `cruise_power_fail`, `takeoff_fail`
- Category C failure subcounts: `mission_distance_fail`, `mission_time_fail`
  (`mission_energy_fail` is always 0 under the clamping convention — energy shortfall is
  counted through `mission_distance_fail`; retain the field for compatibility if needed)

### 5.4 Fixed Propulsion Variables

The following variables must be removed from the CE update entirely:
- Motor selection (fixed → `FIXED_MOTOR` assigned to every aircraft at sample time)
- `battery_mass_kg` (fixed → constant in `SET_INPUTS["propulsion"]`)

Disable discrete probability update for motor selection. Disable continuous variable
update for `battery_mass_kg`.

---

## 6. Ranking Logic

### 6.1 Authoritative Ranking Rules — No Weight Term Anywhere

The `_rank_aircraft(ac, phase)` function in `main.py` maps an aircraft and phase to
a scalar rank value (lower = better, ascending sort). **Weight must not appear in
this function in any phase.**

#### Phase 1 Ranking

**Operational framing:** Phase 1 is not asking "did the aircraft succeed?" Phase 1
asks "how far did the aircraft get, and how efficiently did it use energy and time?"
Every aircraft that passes Category A and B constraints is admissible and gets a
ranking regardless of mission completeness. Full mission completion is not required.
The time limit is not a hard gate.

`completion_fraction` dominates because mission progress is the primary signal the
CE update needs in early iterations. `energy_margin_fraction` and `time_margin_norm`
distinguish between aircraft with similar progress — a design that reached the same
distance with more energy remaining is more promising. All three ranking signals are
always defined under the clamping convention (Section 3.2, Section 4.3).

Raw `time_margin_s` is stored as a diagnostic metric; the ranking signal is the
normalized form `time_margin_norm = clip(time_margin_s / mission_time_limit_s, 0, 1)`,
so that overdue designs (negative raw margin) map to 0 rather than negative rank values.

Lexicographic priority (most important first):
1. Higher `completion_fraction` (always in [0, 1]; partial progress counted)
2. Higher `energy_margin_fraction` (always ≥ 0 under clamping; 0 for depleted aircraft)
3. Higher `time_margin_norm` = `clip(time_margin_s / mission_time_limit_s, 0, 1)`

#### Phase 2 Ranking — Hard-Tiered

Phase 2 ranking is tiered first. Any scalar approximation applies only within a tier.
No scalar approximation may cause a Tier 2 aircraft to outrank a Tier 1 aircraft.

**Tier assignment:**
- Tier 1: `mission_feasible_strict == True`
- Tier 2: `mission_buffer_pass == True` AND `mission_feasible_strict == False`

**Canonical margin normalizations** (defined here; used identically everywhere in Phase 2 and Phase 3):
```
energy_margin_norm      = clip(energy_margin_fraction, 0, 1)
time_margin_norm        = clip(time_margin_s / mission_time_limit_s, 0, 1)
                        # mission_time_limit_s = 2400 s (40 minutes)
normalized_time_deficit = max(0, -time_margin_s) / mission_time_limit_s
```
`energy_margin_fraction >= 0` always under the clamping convention, so
`energy_margin_norm = energy_margin_fraction` for all feasible and partially-feasible
aircraft. `time_margin_norm` maps the full range (−∞, 2400 s] to [0, 1].

**Tier 1 authoritative ranking rule:**  
`min(energy_margin_norm, time_margin_norm)` descending. This is the true ranking
criterion for all strictly feasible aircraft in Phase 2. No other rule takes
precedence within Tier 1.

Use `min(energy_margin_norm, time_margin_norm)` directly as the Tier 1 fitness
score wherever possible. If a scalar surrogate is used instead for CE update
convenience, it **must be explicitly validated** to preserve the ordering produced
by the min-rule on sampled Tier 1 aircraft. A naive equal-weight average of
`energy_margin_norm` and `time_margin_norm` is **not automatically acceptable** — it
can produce a different ordering than the min-rule for aircraft whose margins are far
apart. Validation is required before the surrogate is trusted.

**Tier 2 ranking:**  
`buffer_deficit` ascending (smaller = closer to strict feasibility):
```
buffer_deficit = max(0, 1 − completion_fraction) + normalized_time_deficit
```
The energy term is omitted because `energy_margin_fraction >= 0` always — energy
shortfall is already captured by reduced `completion_fraction`.

**Implementation pattern:**
```python
rank = tier_offset + within_tier_score
# tier_offset for Tier 1: 0
# tier_offset for Tier 2: LARGE_CONSTANT > max possible within_tier_score
```

This guarantees every Tier 1 aircraft has a strictly better rank than every Tier 2
aircraft, regardless of individual metric values. No scalar fitness may cross this
tier boundary.

**Verification test (Step 7):** A Tier 1 aircraft with barely positive margins must
rank above a Tier 2 aircraft with near-perfect partial completion.

#### Phase 3 Ranking

Lexicographic priority (normalized, consistent with Phase 2 Tier 1 canonical normalizations):
1. Higher `energy_margin_norm` = `clip(energy_margin_fraction, 0, 1)` (primary)
2. Higher `time_margin_norm` = `clip(time_margin_s / mission_time_limit_s, 0, 1)` (secondary)

Normalization keeps Phase 3 ranking internally consistent with Phase 2 Tier 1 and the
CE fitness weights, and avoids comparison of dimensionally incompatible quantities
(energy fraction vs raw seconds). No weight term. No buffer tier.

### 6.2 CE Scalar Approximations — Relationship to Authoritative Rules

Each phase may use a scalar surrogate for CE update convenience. The surrogate is
**subordinate to the authoritative ranking rule** in every phase. It must:
- Be validated to preserve the within-tier ordering induced by the authoritative rule
- Be applied only within a single tier
- Never be applied across tier boundaries (Phase 2 especially)
- Not include a weight term

**Phase 2 Tier 1 — default implementation rule:**  
The authoritative Tier 1 rule is `min(energy_margin_norm, time_margin_norm)`.
**The default implementation must use this min-rule directly as the Phase 2 Tier 1
fitness — not a weighted average.** A weighted scalar surrogate is optional and
non-default. It must not be used unless there is a deliberate later decision to
introduce it, accompanied by explicit validation.

A generic weighted average (even 0.5/0.5) is not a valid default substitute for
the min-rule. When one margin is large and the other is small, a weighted average
produces a different ranking order than the min-rule. Defaulting to the direct
min-rule avoids this failure mode entirely.

If a weighted scalar surrogate is introduced later (via `tier1_fitness_weights`),
it must be explicitly validated to preserve the ordering produced by the min-rule on
representative sampled Tier 1 aircraft before being trusted.

The `PhaseConfig["fitness_weights"]` and `tier1_fitness_weights` exist to support
a potential future surrogate. During initial implementation, ignore `tier1_fitness_weights`
and compute Phase 2 Tier 1 fitness directly as `min(energy_margin_norm, time_margin_norm)`.

If the optimizer narrows toward a counterintuitive region, the first diagnostic step
is to verify that Phase 2 Tier 1 fitness is correctly implementing the min-rule, not
a surrogate that violates the authoritative ordering.

### 6.3 `PhaseConfig` Structure

```python
PHASE_CONFIGS = {
    1: {
        "hard_mission_filter":  False,
        "buffer_zone_active":   False,

        # Authoritative ranking (lexicographic, no weight term):
        # 1. completion_fraction      (descending)
        # 2. energy_margin_fraction   (descending)
        # 3. time_margin_norm         (descending) — clip(time_margin_s / mission_time_limit_s, 0, 1)
        "ranking_priority": [
            ("completion_fraction",    "desc"),
            ("energy_margin_fraction", "desc"),
            ("time_margin_norm",       "desc"),
        ],

        # CE-update scalar approximation. Not the authoritative rule.
        # Must preserve ranking_priority ordering. No weight term.
        "fitness_weights": {
            "completion_fraction":    0.55,
            "energy_margin_fraction": 0.25,
            "time_margin_norm":       0.20,
        },
        "elite_fraction": 0.20,
    },

    2: {
        "hard_mission_filter":  True,
        "buffer_zone_active":   True,   # controlled by PHASE2_USE_BUFFER_ZONE

        # Tier 1 — authoritative ranking rule (no weight term):
        # min(energy_margin_norm, time_margin_norm)  descending
        # This is the true ranking criterion for all Tier 1 aircraft.
        "tier1_ranking_priority": [
            ("min_margin_norm", "desc"),
        ],

        # Tier 1 CE fitness — DEFAULT: use min(energy_margin_norm, time_margin_norm) directly.
        # Do NOT use a weighted average by default. The direct min-rule is the required
        # default implementation. A weighted surrogate is optional, non-default, and must
        # be explicitly validated against min-rule ordering before use.
        # tier1_fitness_weights below are provided for a potential future surrogate ONLY.
        # During initial implementation, ignore these weights and use the min-rule directly.
        # This dict is NOT the authoritative ranking rule. It must NEVER cross tier boundaries.
        "tier1_fitness_weights": {
            "energy_margin_norm": 0.50,   # future surrogate only — do not use by default
            "time_margin_norm":   0.50,   # must be validated against min-rule before use
        },

        # Tier 2 ranking (no weight term):
        # buffer_deficit ascending
        "tier2_ranking_priority": [
            ("buffer_deficit", "asc"),
        ],

        "elite_fraction": 0.15,
    },

    3: {
        "hard_mission_filter":  True,
        "buffer_zone_active":   False,  # buffer explicitly off in Phase 3

        # Authoritative ranking (no weight term):
        # 1. energy_margin_norm   (descending) — clip(energy_margin_fraction, 0, 1)
        # 2. time_margin_norm     (descending) — clip(time_margin_s / mission_time_limit_s, 0, 1)
        "ranking_priority": [
            ("energy_margin_norm", "desc"),
            ("time_margin_norm",   "desc"),
        ],

        # CE-update scalar approximation. Not the authoritative rule.
        # Must preserve ranking_priority ordering. No weight term.
        "fitness_weights": {
            "energy_margin_norm": 0.55,
            "time_margin_norm":   0.45,
        },
        "elite_fraction": 0.10,
    },
}
```

All numeric values are provisional. They must be calibrated from initial runs.

---

## 7. Phase 2 Buffer Zone — Detailed Specification

### 7.1 Purpose

The buffer zone is a robustness mechanism, not a relaxation of final mission
requirements. It prevents CE update starvation in the early iterations of Phase 2,
when the strictly feasible aircraft density may be too low for reliable distribution
statistics. It does not persist into Phase 3.

### 7.2 When the Buffer Applies

Only in Phase 2, and only when `PHASE2_USE_BUFFER_ZONE = True`.

### 7.3 Definitions

**Strict feasibility:**
```
mission_feasible_strict = (
    mission_distance_pass     # completion_fraction == 1.0
    AND mission_time_pass     # time_margin_s >= 0
    # mission_energy_pass omitted: always True under clamping; energy shortfall
    # is captured by mission_distance_pass (completion_fraction < 1.0)
)
```

**Buffer admissibility:**
```
mission_buffer_pass = (
    completion_fraction >= PHASE2_BUFFER_MIN_COMPLETION_FRACTION   # 0.85
    AND time_margin_s   >= PHASE2_BUFFER_MIN_TIME_MARGIN_S         # -10.0
)
```
Energy margin is not included as a separate buffer gate. Under the energy-clamping
convention, `energy_margin_fraction >= 0` always — an energy shortfall causes the
evaluator to stop early, reducing `completion_fraction`. The completion threshold
already screens for energy insufficiency. Adding an energy condition would be
redundant and logically inconsistent with the clamping design.

Provisional threshold values (must be calibrated from diagnostic runs):
- `PHASE2_BUFFER_MIN_COMPLETION_FRACTION = 0.85`
- `PHASE2_BUFFER_MIN_TIME_MARGIN_S = -10.0`

**Phase 2 admissibility:**
```
phase2_admissible = (
    mission_feasible_strict
    OR (PHASE2_USE_BUFFER_ZONE AND mission_buffer_pass)
)
```

**`buffer_deficit` (Tier 2 ranking score):**
```
normalized_time_deficit = max(0, -time_margin_s) / mission_time_limit_s

buffer_deficit = max(0, 1 − completion_fraction)
               + normalized_time_deficit
```
The energy term is omitted because `energy_margin_fraction >= 0` always under the
energy-clamping convention — energy shortfall is already captured by reduced
`completion_fraction`. `buffer_deficit = 0.0` for strict-feasible aircraft.
Smaller = closer to strict feasibility. Used only for ranking within Tier 2.

### 7.4 Tiering Invariant

No Tier 2 aircraft may outrank any Tier 1 aircraft, under any circumstance. The
elite pool is filled first from Tier 1 (by `min(energy_margin_norm, time_margin_norm)`
descending), then from Tier 2 (by `buffer_deficit` ascending) only if Tier 1 is
insufficient to fill the elite.

Phase 2 ranking is tiered first. Any scalar approximation applies only within
a tier, never across tier boundaries.

### 7.5 What the Buffer Does Not Do

- It does not relax competition requirements
- It does not allow buffer aircraft to outrank strictly feasible aircraft
- It does not persist into Phase 3

### 7.6 Phase 3 Exclusion

Phase 3 admits only `mission_feasible_strict` aircraft. The buffer zone is
explicitly inactive. The `PhaseConfig[3]["buffer_zone_active"] = False` enforces
this. Final design selection is driven entirely by genuine mission performance.

---

## 8. Constraint Enforcement Table

| Category | Constraint | Phase 1 | Phase 2 | Phase 3 |
|---|---|---|---|---|
| **A** | MTOW ≤ 15 lb (checked on `total_weight`) | Hard reject | Hard reject | Hard reject |
| A | Wingspan ∈ [36, 54] in | Hard reject | Hard reject | Hard reject |
| A | Fuselage diameter ∈ [4.5, 5.0] in | Hard reject | Hard reject | Hard reject |
| A | Static margin bounds (all states) | Hard reject | Hard reject | Hard reject |
| A | Stability derivative gates | Hard reject | Hard reject | Hard reject |
| **B** | Trim feasible at cruise | Hard reject | Hard reject | Hard reject |
| B | PA >= PR at each segment velocity | Hard reject | Hard reject | Hard reject |
| B | `takeoff_pass`: PA(1.2 * V_stall) >= PR(1.2 * V_stall) | Hard reject | Hard reject | Hard reject |
| **C** | All segments completed | Soft score | Strict → Tier 1; Buffer → Tier 2 (if enabled) | Strict only |
| C | Mission time within limit | Soft score | Strict → Tier 1; Buffer → Tier 2 (if enabled) | Strict only |
| C | Battery energy sufficient | Folded into completion under clamping | Folded into completion under clamping | Folded into completion under clamping |

**Table notes:**
- Category A is never a ranking criterion. It only gates admission. An aircraft that passes MTOW is equal to any other MTOW-passing aircraft on that dimension.
- In Phase 2, "Strict → Tier 1" means `mission_distance_pass AND mission_time_pass` both hold. "Buffer → Tier 2" means a near-feasible aircraft passing buffer thresholds is Tier 2 admissible but always ranks below Tier 1.
- In Phase 3, only `mission_feasible_strict` aircraft are admitted. Buffer zone is inactive.
- **Battery energy row:** Under the energy-clamping convention, energy insufficiency causes the evaluator to stop early and register incomplete mission distance. `mission_energy_pass` is always True under clamping and is therefore not shown as an independent gate — energy failure is captured by the "All segments completed" row.

---

## 9. File-by-File Implementation Changes

### 9.1 `main.py`

**Current:** Entry point, Monte Carlo loop, checkpoint management, failure counting,
convergence checking, result output.

**Changes required:**

- Add `current_phase` integer (1/2/3) to loop state. Pass it to `run_monte_carlo`
  and `update_distributions_cross_entropy`.
- Load the applicable `PhaseConfig` from `PHASE_CONFIGS[current_phase]` and thread
  it through the optimizer loop.
- Add `_check_phase_transition(stats, current_phase)` function separate from
  `_check_converged`. Transitions are driven by passing fraction thresholds
  (Section 11), not by any weight criterion.
- At each phase transition, call distribution widening (Section 12.2).
- Replace `_get_optimization_cost` with `_rank_aircraft(ac, phase)` implementing
  the phase-aware authoritative ranking with no weight term.
- Track `best_overall` by phase ranking (mission margin). A heavier aircraft with
  better mission margin is the better aircraft.
- Remove weight plateau from `_check_converged`. In Phase 3, convergence is detected
  by mission margin plateau or design space shrinkage.
- Update `_print_final_summary` to report mission margins, segment results, and
  completion fraction. Do not report "best weight" as a primary metric.
- Update `failure_counts` to use Category A/B/C subcategories (see Section 5.3).
- Apply Phase 2 hard tiering: fill elite from Tier 1 first; use Tier 2 only if
  Tier 1 is insufficient.

**What stays unchanged:** Parallel/serial execution, checkpoint I/O structure
(extend schema — see Section 10.6), output directory management, progress bar.

---

### 9.2 `core/pipeline.py`

**Current:** Samples aircraft, runs full analysis pipeline, sets binary `overall_pass`.

**Changes required:**

- **Remove `optimization_cost` entirely.** The pipeline must not compute or store
  any quantity implying weight is a ranking score. Weight is stored in
  `ac["weight"]["total_weight"]` for reporting and MTOW feasibility only.
- Add Category A early-rejection checks:
  - After `compute_geometry`: check wingspan → set `ac["flags"]["wingspan_pass"]`
  - After `run_weight_module`: check `total_weight <= MTOW_LIMIT_KG` → set `ac["flags"]["mtow_pass"]`
  - At input clamping: enforce fuselage diameter bounds via `_clamp_inputs_to_valid_bounds`
- Add Category B early-rejection checks:
  - PA >= PR at each segment cruise velocity → set `ac["flags"]["cruise_power_pass"]`
  - Takeoff feasibility → set `ac["flags"]["takeoff_pass"]`:
    ```
    takeoff_pass = PA(1.2 * V_stall) >= PR(1.2 * V_stall)
    ```
    This is evaluated at 1.2 × the stall speed. It is a raw Boolean, computed
    unconditionally, stored alongside the other Category B flags. Failure is a
    Category B rejection in every phase. It does not simulate a takeoff roll or
    climbout — it is a simple low-speed power-feasibility check.
- Extend `ac["flags"]` with: `mtow_pass`, `wingspan_pass`, `fuselage_diam_pass`,
  `trim_feasible`, `cruise_power_pass`, `takeoff_pass`
- **Deprecate `overall_pass`; introduce `hard_constraints_pass`.**
  `hard_constraints_pass` is the new preferred flag meaning "passes all Category A
  and Category B constraints." `overall_pass` is the legacy name — it must not be
  used as the preferred flag anywhere in the new code. Category C is never part of
  `hard_constraints_pass`. The pipeline is phase-blind: it computes all raw booleans
  unconditionally.
- Compute raw Category C booleans and store in `ac["mission_result"]`:
  `mission_distance_pass`, `mission_time_pass`, `mission_energy_pass`,
  `mission_feasible_strict`, `mission_buffer_pass`, `phase2_admissible`,
  `buffer_deficit`. Do not gate `hard_constraints_pass` on any of these.
- Remove `speed_pass` and `stall_pass` from `hard_constraints_pass`. Keep them as
  informational metrics.
- Update `_clamp_inputs_to_valid_bounds`: change `fuselage_min_cross_section_m`
  from 0.22 m to 0.1143 m; add upper clamp at 0.127 m.

**What stays unchanged:** Velocity sweep infrastructure, module call order
(geometry → weight → stability → aero-trim → drag → propulsion → performance),
static margin early rejection, `sample_aircraft` structure.

---

### 9.3 `core/aircraft.py`

**Current:** Defines `empty_ac()` dictionary template and `init_velocity_arrays()`.

**Changes required:**

- Add new top-level keys to `empty_ac()`:
  - `"mission_result"`: placeholder for `MissionResult` dict (Section 10.2)
  - `"hard_constraint_result"`: placeholder for `HardConstraintResult` dict (Section 10.1)
  - `"phase_rank"`: placeholder for rank value assigned by `_rank_aircraft` in `main.py`
- Remove the `optimization_cost` key. Do not include any weight-based score field.
  Aircraft weight is stored under `ac["weight"]["total_weight"]` and is used only
  to evaluate `mtow_pass`.

**What stays unchanged:** `init_velocity_arrays()`, all other existing keys.

---

### 9.4 `config/inputs.py`

**Current:** Defines `SET_INPUTS`, `CONTINUOUS_VARIABLES`, `COMPONENT_LOCATION_CONFIG`,
`ENGINES`, `PROPELLER_BLADE_OPTIONS`, `AIRFOILS`.

**Changes required:**

**Fixed motor:**
```python
FIXED_MOTOR = {
    "name": "...",   # confirmed motor name
    ...              # motor parameters
}
# Remove ENGINES list or mark it unused.
# sample_aircraft must assign FIXED_MOTOR unconditionally.
```

**Fixed battery:**
```python
# In SET_INPUTS["propulsion"]:
"battery_mass_kg": 2.5,   # FIXED — not a design variable
```
Remove `battery_mass_kg` from `CONTINUOUS_VARIABLES["fuel_battery"]`.

**Payload constants (two payloads, confirmed by competition rules):**
```python
# ── PAYLOAD CONFIGURATION ──────────────────────────────────────────────────
# Competition payloads — confirmed by competition rules.
WATER_BOTTLE_MASS_KG = 0.340   # payload 1: water bottle delivered to mannequin
BEACON_MASS_KG       = 0.210   # payload 2: beacon delivered to tent
TOTAL_PAYLOAD_MASS_KG = WATER_BOTTLE_MASS_KG + BEACON_MASS_KG   # = 0.550 kg (max loaded)
```
No module should hardcode payload mass. All references must use these named constants.

**Segment-based mission (real competition sequence — 8 segments):**
All segments use `"max_range"` velocity (max L/D — resolved per aircraft at runtime).
The takeoff segment carries `"energy_multiplier": 1.2`; all others default to 1.0.

```python
SET_INPUTS["mission"]["segments"] = [
    {"name": "takeoff",               "distance_m":   805,   "velocity_ms": "max_range",  "payload_state": "both",        "energy_multiplier": 1.2,  "mission_role": "takeoff_and_transit"},
    {"name": "lap_block",             "distance_m": 32_190,  "velocity_ms": "max_range",  "payload_state": "both",        "mission_role": "scored_laps"},
    {"name": "mapping_lap",           "distance_m":  3_220,  "velocity_ms": "max_range",  "payload_state": "both",        "mission_role": "vision_mapping"},
    {"name": "payload_area_1_search", "distance_m":  3_220,  "velocity_ms": "max_range",  "payload_state": "both",        "mission_role": "payload_area_search"},
    {"name": "water_bottle_delivery", "distance_m":  1_610,  "velocity_ms": "max_range",  "payload_state": "both",        "mission_role": "payload_delivery",   "payload_delivered": "water_bottle"},
    {"name": "payload_area_2_search", "distance_m":  3_220,  "velocity_ms": "max_range",  "payload_state": "beacon_only", "mission_role": "payload_area_search"},
    {"name": "beacon_delivery",       "distance_m":  1_610,  "velocity_ms": "max_range",  "payload_state": "beacon_only", "mission_role": "payload_delivery",   "payload_delivered": "beacon"},
    {"name": "landing",               "distance_m":    805,  "velocity_ms": "max_range",  "payload_state": "empty",       "mission_role": "landing"},
]
SET_INPUTS["mission"]["mission_time_limit_s"] = 2400   # 40 minutes — confirmed competition limit
```
`payload_state` values: `"both"` (0.550 kg), `"beacon_only"` (0.210 kg), `"empty"` (0 kg).
Distances are estimated from competition documents; update when official course is confirmed.

Remove `required_range_m`, `required_stall_speed_ms`, `required_max_speed_ms` as
hard-gate parameters.

**Geometry ranges:**
- `D_f`, `W_f`: center ≈ 0.121 m, small delta
- `S_w`: range 0.07–0.27 m²

**Phase configuration:**  
Add `PHASE_CONFIGS` (see Section 6.3). No weight-penalty term in any phase config.

**What stays unchanged:** `AIRFOILS`, `COMPONENT_LOCATION_CONFIG`,
`get_ranges_copy`, `get_location_config_copy`.

---

### 9.5 `core/modules/performance.py`

**Current:** Computes stall speed, max speed, max-range velocity, and total range via
a two-phase Breguet mission model (two legs, single payload on/off transition).

**Changes required:**

- Replace `_compute_two_phase_range` with `_compute_mission_result(ac, set_inputs)`
  implementing the 8-segment evaluator algorithm (Section 4.3).
- **Call `_validate_payload_state_progression(segments)` before the segment loop.**
  Raise a `ValueError` on any illegal payload-state transition. Do not proceed to
  simulation on an invalid segment list (Section 4.5).
- For each segment, resolve aircraft mass from `segment["payload_state"]`:
  - `"both"` → structural + battery + `WATER_BOTTLE_MASS_KG` + `BEACON_MASS_KG`
  - `"beacon_only"` → structural + battery + `BEACON_MASS_KG`
  - `"empty"` → structural + battery
  This replaces the old `payload_on` boolean with a three-state model.
- **Resolve max-range velocity per segment using the segment's own aircraft mass.**
  The `"max_range"` token must not resolve to a single stored `ac["performance"]["max_range_velocity"]`
  — that value is pre-computed at the aircraft's default loading state, which is
  different from the lighter states after payload drops. For each segment, scan the
  velocity sweep arrays to find the velocity that maximises `L/D` under this segment's
  effective mass. This is a per-segment computation, not a mission-wide constant.
- Support the optional `energy_multiplier` segment field:
  `E = E_nominal * segment.get("energy_multiplier", 1.0)`
  The takeoff segment uses 1.2; all other segments default to 1.0. This is not a
  dynamic takeoff simulation — it is a simple scalar applied to the nominal segment
  energy to approximate takeoff inefficiency.
- Return the full `MissionResult` dict (Section 10.2) including per-segment results
  (with `payload_state_before` recorded per segment), cumulative totals, all feasibility
  booleans (`mission_feasible_strict`, `mission_buffer_pass`, `buffer_deficit`), and
  margin scalars.
- Do not enforce phase gates inside this function. The pipeline computes all raw
  values unconditionally. Phase enforcement is in `main.py`.
- Annotate the gas engine path: `# TODO: extend to segment-based model if gas engine re-enabled`

**What stays unchanged:** `is_valid_flight_condition`, `_find_velocity_index`,
`_store_thrust_by_phase`, stall speed and max speed computation, velocity sweep.

---

### 9.6 `core/modules/propulsion.py`

No internal logic changes. Only the data source changes: `inp["engine"]` receives
`FIXED_MOTOR` at sample time instead of a randomly sampled motor.

**What stays unchanged:** Propeller efficiency interpolation, power available computation.

---

### 9.7 `core/modules/stability.py`

**Current:** Evaluates static margin and loading states using a single
`payload_weight_kg` value. This no longer reflects the competition aircraft, which
carries two payloads and drops them sequentially.

**Changes required:**

- Update loading state evaluation to reflect the three payload states in the real
  mission:
  1. **Both payloads on board** (`WATER_BOTTLE_MASS_KG + BEACON_MASS_KG = 0.550 kg`) —
     maximum loaded weight; used from takeoff through water bottle delivery
  2. **Beacon only** (`BEACON_MASS_KG = 0.210 kg`) — after water bottle delivery;
     used for payload area 2 search and beacon delivery
  3. **Empty** (0 kg) — after beacon delivery; used for landing
- Static margin must be within `[sm_lower, sm_upper]` for all three loading states.
- Update references from `set_inputs["mission"]["payload_weight_kg"]` (single value)
  to use `WATER_BOTTLE_MASS_KG` and `BEACON_MASS_KG` from `config/inputs.py` to
  construct the three loading mass values.

**What stays unchanged:** Neutral point calculation, static margin equations, stability
derivative computations. Only the loading state mass values change.

---

### 9.8 `core/modules/aero_trim.py`

No functional changes required. Computes `alpha_trim` and `delta_e` per velocity
point; trim feasibility is evaluated downstream in the pipeline.

**What stays unchanged:** Everything.

---

### 9.9 `optimization/cross_entropy.py`

**Current:** Elite selection by weight, CE distribution update, discrete probability
update, location config update.

**Changes required:**

- Accept `phase` (int) and `PhaseConfig` (dict) arguments.
- Replace `_get_optimization_cost` and all weight-based ranking with
  `_rank_aircraft(ac, phase)`. Weight must not appear.
- Apply phase-aware pre-filtering before ranking:
  - Phase 1: filter on `hard_constraints_pass` (Category A + B; Category C not enforced)
  - Phase 2: filter on `hard_constraints_pass AND phase2_admissible`; apply hard tiering
    (Tier 1 filled first, then Tier 2 only if needed). Authoritative Tier 1 ranking:
    `min(energy_margin_norm, time_margin_norm)` descending. Any CE scalar surrogate
    (`tier1_fitness_weights`) is an approximation only — must be validated to preserve
    the ordering produced by `min(energy_margin_norm, time_margin_norm)`, must not
    cross tier boundaries, and must never override the authoritative ranking rule.
  - Phase 3: filter on `hard_constraints_pass AND mission_feasible_strict`
- Disable motor discrete probability update when motor is fixed.
- Disable `battery_mass_kg` continuous distribution update when battery is fixed.
- Apply distribution widening at phase transitions (Section 12.2).
- Update `iteration_stats` with all metrics specified in Section 5.3.

**What stays unchanged:** `_update_continuous_vars` structure, `_update_location_config`,
boundary proximity clamping, min-delta logic. `CE_VAR_BOUNDS` structure (values
must be updated for new geometry ranges).

---

### 9.10 `optimization/adaptive_samples.py`

Consider adding a `post_transition_boost` multiplier that temporarily increases
sample count for a few iterations after the Phase 1→2 transition, compensating for
the lower strictly-feasible yield per sample until distributions adapt.

**What stays unchanged:** `_collect_shrink_ratios`, `compute_adaptive_sample_size`.

---

### 9.11 `config/constants.py`

**Changes required:**

Add hard constraint limits:
```python
MTOW_LIMIT_KG         = 6.804      # 15 lb
WINGSPAN_MIN_M        = 0.914      # 36 in
WINGSPAN_MAX_M        = 1.372      # 54 in
FUSELAGE_DIAM_MIN_M   = 0.1143     # 4.5 in
FUSELAGE_DIAM_MAX_M   = 0.127      # 5.0 in
```

Add mission time limit:
```python
MISSION_TIME_LIMIT_S  = 2400       # 40 minutes — confirmed competition limit
```

Add takeoff abstraction constants:
```python
TAKEOFF_POWER_SPEED_FACTOR = 1.2   # speed multiplier for takeoff_pass check: PA(1.2*V_stall) >= PR(1.2*V_stall)
TAKEOFF_ENERGY_MULTIPLIER  = 1.2   # segment energy scaling for takeoff segment (provisional)
```

Add Phase 2 buffer-zone constants (all provisional; calibrate from diagnostic runs):
```python
PHASE2_USE_BUFFER_ZONE                 = True
PHASE2_BUFFER_MIN_COMPLETION_FRACTION  = 0.85    # provisional
PHASE2_BUFFER_MIN_TIME_MARGIN_S        = -10.0   # provisional
# PHASE2_BUFFER_MIN_ENERGY_MARGIN_FRACTION removed: redundant under the energy-clamping
# convention (energy_margin_fraction >= 0 always; energy shortfall is captured by
# completion_fraction). No separate energy buffer gate is needed.
```

Add phase-transition constants (all provisional; see Section 11):
```python
PHASE1_MIN_FEASIBLE_FRACTION          = 0.05   # provisional — Section 11.1 criterion 1
PHASE1_MIN_ELITE_COMPLETION_FRACTION  = 0.90   # provisional — Section 11.1 criterion 2
PHASE1_MIN_RUNS                       = 5      # provisional — Section 11.1 criterion 3
PHASE1_MAX_SHRINK_BEFORE_TRANSITION   = 0.70   # provisional — Section 11.1 criterion 4 (optional gate)

PHASE2_MIN_FEASIBLE_FRACTION          = 0.10   # provisional — Section 11.2 criterion 1
PHASE2_STABLE_RUNS                    = 3      # provisional — Section 11.2 criteria 1 and 4
PHASE2_MIN_RUNS                       = 5      # provisional — Section 11.2 criterion 3
PHASE2_MIN_ELITE_ENERGY_MARGIN        = 0.08   # provisional — Section 11.2 criterion 2 (8 % reserve)

PHASE_TRANSITION_WIDEN_FACTOR         = 1.3    # provisional (Phase 1→2)
PHASE_TRANSITION_CONSERVATIVE_RUNS    = 3      # provisional
PHASE_ROLLBACK_SKIP_THRESHOLD         = 5      # provisional
```

Update `CONVERGE_IMPROVEMENT_THRESHOLD`: in Phase 3, convergence checks mission
margin plateau, not weight plateau.

---

### 9.12 `plotting/` directory

- `convergence.py`: plot `completion_fraction` and mission margin vs iteration; add
  vertical lines at phase transition run numbers; add strict-feasible count, buffer-only
  count, and `buffer_zone_active` flag per iteration; remove weight-convergence plot
  as primary output.
- `performance.py` (plotting): add per-segment energy/time budget table; report
  mission margins as primary performance summary.

---

### 9.13 `output_packaging.py`

- Include `mission_result` dict (per-segment results and cumulative totals).
- Include the phase at which the best aircraft was found.
- Include constraint category summary (which categories the best aircraft satisfies).
- Report total aircraft weight alongside MTOW limit for reference only. Do not
  present weight as a ranking output. The aircraft's rank was determined by mission
  margin, not weight.

---

## 10. Data Model Definitions

### 10.1 `HardConstraintResult` — `ac["hard_constraint_result"]`

Populated unconditionally by `pipeline.py`. Weight is checked only for MTOW
feasibility; the exact weight value does not influence ranking.

```
{
  # Category A — Hard Aircraft Constraints
  "mtow_pass":              bool,   # total_weight_kg <= MTOW_LIMIT_KG
                                    # Tail boom is an ordinary structural component
                                    # included directly in total_weight. No separate penalty.
  "wingspan_pass":          bool,   # WINGSPAN_MIN_M <= b <= WINGSPAN_MAX_M
  "fuselage_diam_pass":     bool,   # FUSELAGE_DIAM_MIN_M <= D_f <= FUSELAGE_DIAM_MAX_M
  "static_margin_pass":     bool,   # all loading states within [sm_lower, sm_upper]
  "stability_gates_pass":   bool,   # derivative sign/magnitude gates pass

  # Category B — Basic Flight Viability Constraints
  "trim_feasible":          bool,   # elevator deflection within limit at cruise
  "cruise_power_pass":      bool,   # PA >= PR at each segment's cruise velocity
  "takeoff_pass":           bool,   # PA(1.2*V_stall) >= PR(1.2*V_stall); low-speed power check

  # Summary
  "hard_constraints_pass":  bool,   # AND of all above (Category A + B)
                                    # Replaces legacy `overall_pass`. Category C is never included here.
}
```

### 10.2 `MissionResult` — `ac["mission_result"]`

Computed unconditionally by `performance.py`. Phase enforcement applied by `main.py`.

```
{
  # Per-segment results (one entry per segment in SET_INPUTS["mission"]["segments"])
  "segment_results": [
    {
      "name":                 str,    # segment name (e.g., "lap_block", "water_bottle_delivery")
      "payload_state_before": str,    # "both" | "beacon_only" | "empty" — payload state during segment
      "aircraft_mass_kg":     float,  # effective aircraft mass during segment (structural + battery + payload)
      "distance_required_m":  float,
      "distance_completed_m": float,
      "time_s":               float,
      "energy_used_J":        float,
      "complete":             bool,
    },
    ...
  ],

  # Cumulative totals
  "mission_distance_required_m":  float,
  "distance_completed_m":         float,
  "completion_fraction":          float,   # in [0, 1]
  "mission_time_limit_s":         float,   # 2400 s (40 minutes) — confirmed competition limit
  "mission_time_s":               float,
  "time_margin_s":                float,   # positive = within limit
  "energy_total_J":               float,
  "energy_used_J":                float,
  "energy_remaining_J":           float,   # NEVER negative (clamped at 0 by evaluator);
                                           # partial-segment distance absorbs energy deficit
  "energy_margin_fraction":       float,   # energy_remaining_J / energy_total_J; always >= 0

  # Raw feasibility booleans (phase-blind; phase logic in main.py)
  "mission_distance_pass":        bool,    # completion_fraction == 1.0
  "mission_time_pass":            bool,    # time_margin_s >= 0
  "mission_energy_pass":          bool,    # energy_remaining_J >= 0; ALWAYS True under clamping.
                                           # Retained for schema compatibility only. Not an
                                           # independent discriminator — energy failure is fully
                                           # captured by mission_distance_pass.
  "mission_feasible_strict":      bool,    # mission_distance_pass AND mission_time_pass
                                           # (mission_energy_pass is always True under clamping
                                           # and therefore not included as an independent gate)

  # Phase 2 buffer fields
  "mission_buffer_pass":          bool,    # passes buffer thresholds (Section 7.3)
  "phase2_admissible":            bool,    # strict OR (buffer enabled AND buffer_pass)
  "buffer_deficit":               float,   # 0.0 for strict-feasible; > 0 for buffer-only
}
```

### 10.3 Checkpoint Schema Extension

Add these fields to the existing checkpoint schema:

```python
{
  "current_phase":                int,
  "runs_since_last_transition":   int,
  "phase1_transition_run":        int or None,
  "phase2_transition_run":        int or None,
  "consecutive_skipped_updates":  int,
  "buffer_zone_active":           bool,
}
```

---

## 11. Phase Transition Logic

> All threshold values are provisional. Calibrate after initial diagnostic runs.
> All thresholds are named constants in `config/constants.py`.
> Use **passing fraction** (not absolute count) throughout; fractions remain
> meaningful as total sample count decreases during narrowing.

### 11.1 Phase 1 → Phase 2 Transition

All of the following must be satisfied simultaneously:

1. **Minimum strictly-feasible fraction:**  
   Fraction of Category A+B-passing aircraft with `mission_feasible_strict = True`  
   must exceed `PHASE1_MIN_FEASIBLE_FRACTION` (provisional: 0.05 = 5 %).  
   _Rationale:_ Below ~5 %, Phase 2's Tier 1 is too sparse for the CE update.

2. **Minimum elite completion fraction:**  
   Median `completion_fraction` of the Phase 1 elite must exceed
   `PHASE1_MIN_ELITE_COMPLETION_FRACTION` (provisional: 0.90).  
   _Rationale:_ The elite should already be pointing toward near-complete missions.

3. **Minimum iterations:**  
   At least `PHASE1_MIN_RUNS` iterations (provisional: 5) completed.

4. **Optional — design space shrinkage:**  
   Global shrink factor below `PHASE1_MAX_SHRINK_BEFORE_TRANSITION` (provisional: 0.70).

### 11.2 Phase 2 → Phase 3 Transition

All of the following must be satisfied:

1. **Sustained strictly-feasible fraction:**  
   Fraction of total samples with `mission_feasible_strict = True` must exceed
   `PHASE2_MIN_FEASIBLE_FRACTION` (provisional: 0.10 = 10 %) for at least
   `PHASE2_STABLE_RUNS` consecutive iterations (provisional: 3).

2. **Minimum median Tier 1 energy margin:**  
   Median `energy_margin_fraction` of Tier 1 in the Phase 2 elite exceeds
   `PHASE2_MIN_ELITE_ENERGY_MARGIN` (provisional: 0.08 = 8 % reserve).

3. **Minimum iterations:**  
   At least `PHASE2_MIN_RUNS` iterations (provisional: 5) in Phase 2.

4. **Buffer zone no longer relied upon:**  
   The last `PHASE2_STABLE_RUNS` iterations must have had `buffer_zone_active = False`
   — the elite was filled entirely from Tier 1 without using Tier 2 aircraft.

---

## 12. Elite Selection and Narrowing Behavior

### 12.1 Elite Selection Summary

| Phase | Pre-filter | Authoritative ranking criterion |
|---|---|---|
| 1 | `hard_constraints_pass` (Category A + B) | Lexicographic: `completion_fraction` → `energy_margin_fraction` → `time_margin_norm` |
| 2 | `hard_constraints_pass` AND `phase2_admissible` | Tier 1: `min(energy_margin_norm, time_margin_norm)` desc; Tier 2: `buffer_deficit` asc |
| 3 | `hard_constraints_pass` AND `mission_feasible_strict` | Lexicographic: `energy_margin_norm` → `time_margin_norm` |

These are the **authoritative ranking rules**. CE scalar surrogates are subordinate
to these rules. They must be validated to preserve within-tier ordering and must
never cross tier boundaries. For Phase 2 Tier 1, use `min(energy_margin_norm,
time_margin_norm)` directly; if a weighted surrogate is used, validate it against
the min-rule ordering before trusting it.

`elite_fraction` decreases across phases: Phase 1 = 0.20, Phase 2 = 0.15,
Phase 3 = 0.10. Tunable via `PHASE_CONFIGS`.

### 12.2 Distribution Widening at Phase Transitions

```
new_delta = min(current_delta * PHASE_TRANSITION_WIDEN_FACTOR, base_delta)
```

`PHASE_TRANSITION_WIDEN_FACTOR` = 1.3 at Phase 1→2 (provisional); 1.1 at
Phase 2→3. Does not exceed the original base width. Distribution center is unchanged.

After widening, run `PHASE_TRANSITION_CONSERVATIVE_RUNS` iterations (provisional: 3)
with a reduced update weight `alpha`, preventing over-correction after seeing a
different elite subset.

### 12.3 Preventing Premature Collapse

1. **Skip CE update when passing pool is too small (Phase 3):** If strictly feasible
   count is below `min_passing_threshold`, skip the CE update. Log the `skipped_update`
   flag in `iteration_stats`.

2. **Track consecutive skipped updates:** If `_check_converged` sees
   `PHASE_ROLLBACK_SKIP_THRESHOLD` consecutive skips (provisional: 5), either roll
   back to the previous phase with widened distributions or trigger forced widening
   and reset the conservative run counter.

3. **Monitor buffer zone reliance in Phase 2:** If `buffer_zone_active = True` for
   many consecutive iterations, Phase 2 was entered too early or distributions need
   widening. Log `buffer_zone_active` in `iteration_stats` for diagnostic visibility.

---

## 13. Implementation Order

Steps are ordered to minimize rework and reduce the chance of breaking the optimizer.
Complete and validate each step before proceeding to the next.

**Step 1 — Geometry and packaging constraints**  
Add MTOW, wingspan, and fuselage diameter hard gates to `pipeline.py` as Category A
early rejection. The tail boom is an ordinary structural component; verify `total_weight`
includes all structural contributions. Update `_clamp_inputs_to_valid_bounds`
(fuselage bounds). Update `config/inputs.py` sampling ranges (`D_f`, `W_f`, `S_w`).
Update `CE_VAR_BOUNDS`. Run a diagnostic sample of ~10,000 aircraft to measure
the Category A+B passing rate. If below ~5 %, adjust ranges before proceeding.

**Step 2 — Define two payload constants and update all references**  
Define `WATER_BOTTLE_MASS_KG = 0.340` and `BEACON_MASS_KG = 0.210` (and
`TOTAL_PAYLOAD_MASS_KG = 0.550`) in `config/inputs.py`. Remove the old single
`PAYLOAD_MASS_KG_TBD` / `payload_weight_kg` scalar. Update `stability.py` to evaluate
loading states for all three payload states: both payloads, beacon only, empty.
Update `performance.py` to accept `payload_state` per segment. Verify that loading
state results for the `"both"` state match the expected fully-loaded aircraft
behavior before proceeding.

**Step 3 — Fix motor and battery**  
Define `FIXED_MOTOR`. Modify `sample_aircraft` to assign it unconditionally. Set
`battery_mass_kg` as a constant in `SET_INPUTS["propulsion"]`. Disable CE updates for
both variables.

**Step 4 — Segment-based mission redesign**  
Define the 8-segment `SET_INPUTS["mission"]["segments"]` list (Section 4.2) and
`mission_time_limit_s` in `inputs.py`. Implement `_validate_payload_state_progression`
(Section 4.5) and call it at the start of `_compute_mission_result` — raise on any
invalid payload-state transition. Replace `_compute_two_phase_range` with
`_compute_mission_result` in `performance.py`. For each segment: (a) determine
aircraft mass from `payload_state`, (b) resolve the max-range velocity for that
segment's loading state by scanning the velocity sweep arrays for maximum L/D at the
segment's effective mass — do not use a single pre-computed `max_range_velocity` as
it will be wrong after payload drops. Compute the full `MissionResult` including
per-segment `payload_state_before`, cumulative totals, `mission_feasible_strict`,
`mission_buffer_pass`, and `buffer_deficit`. Validate against hand calculations for
a point design — check per-segment velocity, energy, and time under each loading
state independently, then verify cumulative totals and feasibility flags.

**Step 5 — Data model extension**  
Add `"mission_result"` and `"hard_constraint_result"` keys to `empty_ac()` in
`aircraft.py`. Update `pipeline.py` to populate them. Remove `optimization_cost`
from the pipeline. Introduce `hard_constraints_pass` as the Category A+B-only flag
(deprecating `overall_pass`). Store raw Category C booleans in `ac["mission_result"]`.

**Step 6 — Phase config and ranking function**  
Add `PHASE_CONFIGS` to `inputs.py`. Add all constants to `constants.py` (including
buffer zone and transition constants). Implement `_rank_aircraft(ac, phase)` in
`main.py` using lexicographic mission-metric priority — no weight term. Implement
Phase 2 tiered ranking (`tier_offset` approach). Test: a Tier 1 aircraft with barely
positive margins must rank above a Tier 2 aircraft with high partial completion.

**Step 7 — Phase-aware CE update**  
Modify `cross_entropy.py` to accept `phase` and `PhaseConfig`. Implement
phase-specific pre-filtering (Phase 2: `hard_constraints_pass AND phase2_admissible`;
Phase 3: `hard_constraints_pass AND mission_feasible_strict`). Implement Phase 2
buffer zone with hard tiering. Test tiering invariant explicitly (Section 6.1
verification test: Tier 1 barely positive margins must beat Tier 2 near-perfect
partial completion). Implement Tier 1 fitness using `min(energy_margin_norm,
time_margin_norm)` directly. If a weighted scalar surrogate is used instead, validate
that it preserves the min-rule ordering on a representative set of Tier 1 aircraft
before proceeding — do not assume a 0.5/0.5 average is equivalent.

**Step 8 — Phase transition logic**  
Implement `_check_phase_transition` in `main.py` using fraction-based thresholds.
Implement distribution widening at transitions. Implement rollback mechanism.
Add phase and buffer state to checkpoint schema. Run end-to-end multi-phase test.

**Step 9 — Failure counting and reporting**  
Update `failure_counts` to Category A/B/C subcategories. Add `n_strict_feasible`,
`n_buffer_only`, `buffer_zone_active` to `iteration_stats`. Update
`_print_final_summary` to report mission margins and segment results — not weight.
Update `plotting/convergence.py`.

**Step 10 — Convergence update for Phase 3**  
Update `_check_converged` to check mission margin plateau in Phase 3 instead of
weight plateau.

---

## 14. Out of Scope for Initial Refactor

Do not modify these modules unless a specific, identified failure requires it.
Changes here risk breaking validated physics independently of the optimization logic.

| Module | Status | Condition for exception |
|---|---|---|
| `core/modules/weight.py` | Do not modify | Only if Step 1 diagnostic reveals systematic weight error at new geometry scale. Verify at Step 1 that `total_weight` includes all structural mass including tail. |
| `core/modules/drag.py` | Do not modify | Only if Step 1 point design comparison shows systematic drag error |
| `core/modules/geometry.py` | Do not modify | Only if fuselage diameter scale change produces geometrically inconsistent derived values |
| `core/modules/aero_trim.py` | Do not modify | No known conflict |
| `core/modules/stability.py` — equations | Do not modify | Only change: confirm `payload_kg` source |
| `utils/` directory | Do not modify | Except adding new checkpoint fields (Section 10.3) |
| Gas engine path in `performance.py` | Leave in place | Add `# TODO: extend to segment-based model if re-enabled` |
| `config/inputs.py` — `AIRFOILS` list | Do not modify | Appropriate for small UAVs |
| Propeller efficiency interpolation in `propulsion.py` | Do not modify | Only data source changes |
| `plotting/weight_breakdown.py`, `plotting/summary.py` | Do not modify | Update `convergence.py` only |

---

## 15. Risks and Failure Modes

### 15.1 Category A passing rate too low after geometry update

**Risk:** Updated sampling distributions produce fewer than ~5 % Category A+B passing
aircraft, leaving too few for reliable CE updates.

**Mitigation:** Run diagnostic sample of ~10,000 aircraft after Step 1. If rate is
below ~5 %, adjust sampling ranges. Verify the weight model produces plausible
weights at the new fuselage scale (MTOW is particularly critical).

---

### 15.2 Phase 2 starvation — strictly feasible density too low

**Risk:** At Phase 1→2 transition, strictly feasible fraction is too low for Tier 1
to drive meaningful CE updates. Optimizer relies entirely on Tier 2, which may converge
near but not inside the strictly feasible zone.

**Mitigation (primary):** Buffer zone guides CE update while always ranking below Tier 1.  
**Mitigation (secondary):** Phase 1→2 transition gate (`PHASE1_MIN_FEASIBLE_FRACTION`)
prevents early transition.  
**Mitigation (tertiary):** Distribution widening at transition expands the search space.

---

### 15.3 Buffer-only aircraft incorrectly outranking strictly feasible aircraft

**Risk:** Incorrect tiering invariant implementation in `cross_entropy.py` could rank
a Tier 2 aircraft above a Tier 1 aircraft, pulling distributions away from the
mission-feasible region.

**Mitigation:** `_rank_aircraft` must use `tier_offset` larger than any possible
within-tier score. Explicitly test in Step 7: a Tier 1 aircraft with barely positive
margins must rank above a Tier 2 aircraft with near-perfect partial completion.

---

### 15.4 Incomplete structural weight accounting

**Risk:** If any structural component's mass is excluded from `total_weight` before
the MTOW check, the feasibility check is based on an incomplete weight figure.

**Mitigation:** At Step 1, verify that `total_weight` in `weight.py` includes all
structural contributions including the tail structure. Confirm on a representative
point design before running optimization.

---

### 15.5 Inconsistent phase logic spread across files

**Risk:** Phase-dependent behavior implemented inconsistently across `pipeline.py`,
`cross_entropy.py`, and `main.py` causes phases to disagree on admissibility.

**Mitigation:** Establish the rule that `pipeline.py` is phase-blind — it computes
all metrics unconditionally. All phase-dependent filtering and ranking happen in
`main.py` and `cross_entropy.py`. `PhaseConfig` is the single shared data structure
both read. `hard_constraints_pass` (Category A+B only) is the single flag that
gates admissibility for all phases; `overall_pass` is the deprecated legacy name
and must not appear in new code as the preferred field.

---

### 15.6 Mission logic hardcoded in the wrong layer

**Risk:** Segment distances, time limits, or velocities embedded in `performance.py`
as literals become invisible to phase logic.

**Mitigation:** All mission parameters come from `set_inputs["mission"]`.
`_compute_mission_result` only uses these values; it does not define them.

---

### 15.7 Narrowing too aggressively after phase transitions

**Risk:** Phase 1 distributions narrow to an aerodynamically efficient but
mission-infeasible region. Phase 2 strict filter finds no aircraft; CE update
skipped; optimizer stalls.

**Mitigation:** Distribution widening at transition (Section 12.2) and Phase 2 buffer
zone (Section 7) together address this. Rollback mechanism (Section 12.3) is the fallback.

---

### 15.8 Incorrect payload mass or delivery sequence affecting all feasibility checks

**Risk:** If either `WATER_BOTTLE_MASS_KG` or `BEACON_MASS_KG` is wrong, or if the
delivery order in the segment list does not match the actual competition sequence,
then MTOW, static margin across loading states, and per-segment energy budgets are
all simultaneously wrong. The optimizer will converge toward a design tuned for the
wrong payload profile.

A secondary risk: if `payload_state` values in the segment list are inconsistent
with the actual delivery sequence (e.g., a segment after water bottle delivery still
lists `"both"`), the evaluator will compute the wrong aircraft mass for that segment.

**Mitigation:**
- `WATER_BOTTLE_MASS_KG = 0.340` and `BEACON_MASS_KG = 0.210` are named constants
  in `config/inputs.py`. No module hardcodes payload mass.
- The segment list (Section 4.2) encodes the full delivery sequence. Validate that
  `payload_state` transitions in the list match the competition delivery order before
  running the optimizer.
- At Step 4, verify per-segment energy calculations against hand calculations using
  the correct payload mass for each segment.
- Consider marking the payload mass constants with `# confirmed — competition rules`
  or `# TBD — update when confirmed`, depending on status at implementation time.
  If masses are still uncertain, annotate accordingly and note that Phase 3 margin
  results are directional only until masses are confirmed.

---

### 15.9 Fuselage geometry model scale mismatch

**Risk:** Weight and drag equations calibrated for 0.22–0.54 m fuselage produce
unrealistic results at the new 0.1143–0.127 m scale.

**Mitigation:** After Step 1, run the pipeline on a representative point design and
compare against hand calculations. If systematically wrong, flag `weight.py` and
`drag.py` for scale-correction as a separate task (out of scope for this refactor).

---

### 15.10 Phase 3 entering before buffer zone reliance is resolved

**Risk:** If Phase 2 completed largely on buffer-only guidance, Phase 3 distributions
may not reflect a well-converged strictly-feasible region. Phase 3 may converge
slowly or collapse.

**Mitigation:** Phase 2→3 transition requires `buffer_zone_active = False` for the
last `PHASE2_STABLE_RUNS` iterations (Section 11.2, criterion 4). Phase 3 begins
only when the optimizer is genuinely navigating the strictly-feasible region.

---

### 15.11 Discontinuous Phase 1 progress signal from missing partial-segment completion

**Risk:** If the mission evaluator counts distance only at full segment boundaries
(segment either complete or zero), `completion_fraction` jumps in discrete steps as
the optimizer improves. In Phase 1, where most aircraft are incomplete, many designs
will share the same `completion_fraction` level, and the ranking becomes flat. The CE
update loses its gradient signal and the optimizer stalls or wanders.

A second risk: if energy margin or time margin is only defined for fully-completed
missions, Phase 1 ranking metrics are undefined or arbitrary for incomplete aircraft,
making elite selection noisy.

**Mitigation:** The evaluator must implement partial-segment completion (Section 4.3,
step 9): when energy runs out mid-segment, compute the partial distance flown with
the remaining energy and accumulate it into `distance_completed_m`. Set
`energy_remaining_J = 0` (clamped). This makes `completion_fraction`, `energy_margin_fraction`,
and `time_margin_s` continuously defined for every aircraft, providing a smooth
ranking gradient to the CE update across all Phase 1 iterations.

---

### 15.12 Payload-state config error producing silent mass errors

**Risk:** The mission evaluator reads `payload_state` from the segment list without
checking internal consistency. A segment list with an illegal state regression
(e.g., `"beacon_only"` followed by `"both"`) causes the evaluator to compute the
wrong aircraft mass for every affected segment. The resulting energy budgets are
wrong, the optimizer converges toward the wrong design, and no error is raised.

**Mitigation:** `_validate_payload_state_progression(segments)` must be called
before the segment loop in `_compute_mission_result`. Any illegal transition
(heavier state after lighter, or delivery segment not followed by the correct
subsequent state) must raise a `ValueError` immediately. The validation rules are
defined in Section 4.5. Optionally, also validate at config load time in `inputs.py`.

---

### 15.13 Phase 2 Tier 1 CE surrogate violating the intended ordering

**Risk:** If Phase 2 Tier 1 CE fitness is implemented as a generic weighted average
of `energy_margin_norm` and `time_margin_norm` instead of the authoritative
`min(energy_margin_norm, time_margin_norm)`, the distributions can be updated in a
direction that is inconsistent with the true ranking rule. When one margin is large
and the other is small, the weighted average assigns higher fitness to that aircraft
than the min-rule would, pulling distributions toward designs with lopsided margins
rather than balanced surplus on both dimensions.

**Mitigation:** The default implementation must use `min(energy_margin_norm,
time_margin_norm)` directly as Phase 2 Tier 1 fitness (Section 6.2). A weighted
surrogate must not be used by default. If one is introduced later, it must be
explicitly validated to preserve min-rule ordering on representative sampled Tier 1
aircraft before being trusted. See Step 7 in Section 13.

---

### 15.14 Per-segment max-range velocity not recomputed after payload drops

**Risk:** If the mission evaluator resolves max-range velocity once (at the aircraft's
initial fully-loaded state) and reuses it for all segments, segments flown after
payload drops will use the wrong cruise velocity. A lighter aircraft has a lower
optimal cruise speed. Using the fully-loaded speed for post-drop segments
overestimates drag and energy consumption, producing pessimistic mission results
for later segments and biasing the optimizer away from designs that perform well
in the lighter phase of the mission.

**Mitigation:** The `"max_range"` velocity token must be resolved per segment using
that segment's effective aircraft mass (Section 4.3, step 3). The velocity sweep
must be scanned for maximum L/D at each segment's loading state independently.
The pre-computed `ac["performance"]["max_range_velocity"]` must not be used as a
mission-wide constant in `_compute_mission_result`.

---

## 16. Final Recommendation

Proceed with implementation in the order described in Section 13.

**Weight is not an objective.** Weight matters only as a hard maximum feasibility
constraint (Category A). An aircraft that passes the MTOW gate is equal to any other
MTOW-passing aircraft on that dimension. All ranking, narrowing, and convergence logic
must be built on mission margin metrics exclusively.

**The tail boom's only consequence is structural weight.** A larger tail arm or tail
area increases structural weight, which may cause an MTOW failure. That is the only
mechanism through which tail geometry affects the optimization outcome. There is no
separate tail boom penalty term in this architecture.

**The Phase 2 buffer zone is a robustness mechanism, not a relaxation of requirements.**
The buffer zone prevents optimizer starvation during Phase 2 startup. Strictly feasible
aircraft always outrank buffer-only aircraft. Phase 3 does not use the buffer zone.
The final design selected from Phase 3 must be strictly feasible.

**Validate the design space before any phase logic is introduced.** If the initial
diagnostic sampling (Step 1) produces fewer than ~2–5 % passing aircraft on Category
A+B constraints alone, no phase logic will help — fix sampling ranges or the weight
model first.

**The mission redesign in `performance.py` (Step 4) is the highest-risk single change.**
It touches `pipeline.py`, `main.py`, `cross_entropy.py`, and all downstream output.
Implement in isolation and validate against hand calculations before integrating with
phase logic.

**Payload confirmation is a hard dependency for Phase 3.** All energy margin results
produced with unconfirmed payload are directionally useful but not binding on the
physical design.

**The A/B/C constraint taxonomy is the architectural foundation.** When any ambiguity
arises during implementation, return to Section 3.1 as the resolution authority.
