# Nurse Scheduling Problem (Hybrid Genetic Algorithm)

A from-scratch Python implementation of a Hybrid Genetic Algorithm (using `numpy`) to solve the Nurse Scheduling Problem (NSP), supporting configurable hospital scales, lexicographic constraint handling, post-GA local search refinement, and automated testing.

## Problem Formulation
Each chromosome is an `N × D` matrix (default `10 × 14`) where each cell represents a shift:
- `0`: Off
- `1`: Morning (M)
- `2`: Evening (E)
- `3`: Night (N)

### Constraints
**Hard Constraints** (strictly prioritized via lexicographic evaluation):
- Minimum required nurses per shift (M, E, N) each day.
- At least 1 senior nurse present in every shift.
- No Morning or Evening shift immediately following a Night shift (`N → M/E`).
- No Morning shift immediately following an Evening shift (`E → M`).
- Maximum 5 consecutive working days without a day off.
- Maximum 3 consecutive night shifts.

**Soft Constraints** (optimized once hard violations reach zero):
- Respect individual day-off requests (scaled proportionally with hospital size).
- Fair distribution of night shifts across all nurses (minimizing exact standard deviation).

## Algorithm Design
- **Evaluation:** Lexicographic fitness `(-hard, -soft)` ensuring a feasible schedule is always preferred over an infeasible one.
- **Selection:** Tournament selection (`k=3`) + Elitism.
- **Crossover:** Day-based single-point crossover (swapping columns between parents).
- **Mutation:** Hybrid random + targeted repair operator with an **adaptive mutation rate** that increases automatically during stagnation to maintain population diversity.
- **Post-GA Local Search:** A hill-climbing phase (`src/local_search.py`) applied after the GA loop performs targeted same-day swaps to balance night-shift distribution and satisfy day-off requests without introducing hard constraint violations.

## Convergence
The algorithm eliminates all hard constraint violations within ~50 generations for `10 × 14` and under 250 generations for `20 × 30` (shown below), then continues optimizing soft penalties before the post-GA local search further refines the final schedule:

![GA Convergence](convergence.png)

## Sensitivity Analysis (10 Nurses × 14 Days, 300 Generations, 5 Runs: `seeds 1–5`)

| Population Size | Final Hard Violations (Mean ± Std) | Final Soft Penalty (Mean ± Std) | Runtime in s (Mean ± Std) |
| :---: | :---: | :---: | :---: |
| `50` | 0.20 ± 0.40 | 1.741 ± 1.512 | 9.66 ± 0.14 |
| `120` | **0.00 ± 0.00** | **1.149 ± 0.776** | 22.90 ± 0.31 |
| `200` | **0.00 ± 0.00** | 2.236 ± 0.730 | 37.59 ± 0.46 |

- **Large-Scale Test (`20 Nurses × 30 Days`, `pop=200`, `gens=500`, `seed=42`):** Reached `hard=0` and `soft=5.487` via GA, then Post-GA Local Search reduced it to **`soft=4.458`** in `144.53s` (exported in `schedule.html`).

## Limitations & Future Work
- **Overstaffing & Total Workload Fairness:** The current model enforces minimum shift coverage and night-shift fairness; future extensions can add soft penalties for overstaffing above target staffing levels and variance in total monthly shifts per nurse.
- **Feasibility-Preserving Mutation:** Integrating swap-based, feasibility-preserving mutation operators during the post-feasibility phase can prevent adaptive mutation spikes from pushing individuals out of the feasible region.
- **True Memetic Integration:** Applying lightweight local search periodically to top offspring inside the evolutionary loop rather than solely as a post-processing step.

## How to Run
```bash
pip install -r requirements.txt
python main.py
```

Run with custom parameters and a fixed seed for reproducibility:
```bash
python main.py --nurses 20 --days 30 --pop 200 --gens 500 --seed 42
```

## Running Tests
```bash
pytest -v
```