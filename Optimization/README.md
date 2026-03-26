# UAS Optimization (Monte Carlo + Cross-Entropy)

Refactored fixed-wing optimizer for a competition-style UAS mission.

## Quick Start

```bash
pip install -r requirements.txt
python main.py -r 20 -n 200000 -o results --converge
```

Parallel large-run example:

```bash
python main.py --parallel -r 300 -n 5000000 --chunk-size 10000 --max-workers 15 --checkpoint-every 5 --no-histogram --no-record-failed -o results_final2 --top-k-save 100
```

Resume from checkpoint:

```bash
python main.py --resume "C:\path\to\results\checkpoint" -o results_resumed -r 100 -n 3000000 --parallel --chunk-size 5000 --max-workers 15 --checkpoint-every 5 --no-histogram --no-record-failed
```

## Main CLI Options

- `-r`, `--n-runs`: total runs (or max runs with `--converge`)
- `-n`, `--n-samples`: initial sample count per run
- `--converge`: stop on convergence criteria
- `--seed`: RNG seed
- `-o`, `--output-dir`: output directory
- `--parallel`, `--max-workers`, `--chunk-size`: parallel evaluation settings
- `--checkpoint-every`, `--resume`: checkpoint workflow
- `--no-update`: disable CE distribution updates
- `--no-record-failed`: reduce memory usage for large runs
- `--no-histogram`: skip per-run histogram generation
- `--top-k-save`: cap saved passing samples per run

## Project Layout

```text
Optimization/
  main.py                      # optimizer loop, phase transitions, reporting
  config/
    inputs.py                  # mission, variables, component masses/locations
    constants.py               # global limits and phase constants
  core/
    pipeline.py                # per-aircraft pipeline orchestration
    aircraft.py                # aircraft data container
    modules/
      geometry.py
      weight.py                # component-level mass + CG model
      stability.py             # static margin + loading states
      aero_trim.py
      drag.py
      propulsion.py            # electric propulsor model
      performance.py           # segmented mission energy/time evaluation
  optimization/
    cross_entropy.py           # CE update and elite selection
    adaptive_samples.py
  plotting/
    convergence.py
    performance.py
    summary.py
    weight_breakdown.py
  output_packaging.py          # best-aircraft output formatting
```

## Outputs

Typical outputs in `results/`:
- `run_{N}/passing.json`, `run_{N}/rejected.json`
- `run_{N}/updated_ranges.json`
- `best_aircraft.json`
- convergence and performance plots
- optional checkpoint files under `checkpoint/`

## Notes

- Mission and payload-state behavior are configured in `config/inputs.py`.
- Component mass/location source-of-truth is component-level (separate landing gear, batteries, and payloads).
- If feasibility is extremely low, tune variable ranges and location bounds in `config/inputs.py`.