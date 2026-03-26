"""Named constants for the Monte Carlo aircraft optimizer."""

import math

DEFAULT_MIN_PASSING_THRESHOLD = 5
# When center is within this fraction of (hi-lo) from a bound, enforce min delta
CE_BOUNDARY_PROXIMITY_FRACTION = 0.25
# Min delta = this fraction of span when near bound (keeps exploration, avoids collapse)
CE_BOUNDARY_MIN_DELTA_FRACTION = 0.02
DEFAULT_ELITE_FRACTION = 0.15
DEFAULT_MIN_STD_FRACTION = 0.02
DEFAULT_ALPHA = 0.05
ALPHA_MIN_FIRST_RUN = 0.05
DEFAULT_DISCRETE_MIN_PROB = 0.06

EPSILON = 1e-12
MIN_WEIGHT_KG = 1e-6

MIN_SWEEP_RAD = 0.01
SWEEP_LIMIT_RAD = math.pi / 2 - MIN_SWEEP_RAD

# Adaptive sample size: samples = min_samples + (max_samples - min_samples) * shrink * run_decay
# run_decay decreases 10%/run until it hits RUN_DECAY_MIN, then CE shrink_factor takes over.
DEFAULT_MIN_SAMPLES = 20000
DEFAULT_RUN_DECAY_PER_ITER = 0.10
RUN_DECAY_MIN = 0.01

# In the refactored optimizer this threshold applies to mission-margin progress,
# not weight progress.
CONVERGE_IMPROVEMENT_THRESHOLD = 0.005
CONVERGE_PLATEAU_RUNS = 14
CONVERGE_SHRINK_THRESHOLD = 0.02  # Stop if design space shrinks below 2% of initial

DEFAULT_HISTOGRAM_BINS = 20
HISTOGRAM_MARGIN_FRACTION = 0.1
HISTOGRAM_MIN_MARGIN_KG = 0.5

# Category A hard aircraft constraints
MTOW_LIMIT_KG = 6.804
WINGSPAN_MIN_M = 0.914
WINGSPAN_MAX_M = 1.372
FUSELAGE_DIAM_MIN_M = 0.1143
FUSELAGE_DIAM_MAX_M = 0.127

# Mission / takeoff abstraction
MISSION_TIME_LIMIT_S = 2400
TAKEOFF_POWER_SPEED_FACTOR = 1.2
TAKEOFF_ENERGY_MULTIPLIER = 1.2

# Phase 2 buffer zone (provisional values)
PHASE2_USE_BUFFER_ZONE = True
PHASE2_BUFFER_MIN_COMPLETION_FRACTION = 0.85
PHASE2_BUFFER_MIN_TIME_MARGIN_S = -10.0

# Phase transition controls (provisional values)
PHASE1_MIN_FEASIBLE_FRACTION = 0.05
PHASE1_MIN_ELITE_COMPLETION_FRACTION = 0.90
PHASE1_MIN_RUNS = 5
PHASE1_MAX_SHRINK_BEFORE_TRANSITION = 0.70

PHASE2_MIN_FEASIBLE_FRACTION = 0.10
PHASE2_STABLE_RUNS = 3
PHASE2_MIN_RUNS = 5
PHASE2_MIN_ELITE_ENERGY_MARGIN = 0.08

PHASE_TRANSITION_WIDEN_FACTOR = 1.3
PHASE_TRANSITION_CONSERVATIVE_RUNS = 3
PHASE_ROLLBACK_SKIP_THRESHOLD = 5
