# Nurse Scheduling Problem (Memetic Genetic Algorithm)

A from-scratch Python implementation of a Memetic Genetic Algorithm (using `numpy`) to solve the Nurse Scheduling Problem (NSP), supporting configurable hospital scales, lexicographic constraint handling, local search refinement, and automated testing.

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
- Respect individual day-off requests.
- Fair distribution of night shifts across all nurses (minimizing exact standard deviation).

## Algorithm Design
- **Evaluation:** Lexicographic fitness `(-hard, -soft)` ensuring a feasible schedule is always preferred over an infeasible one.
- **Selection:** Tournament selection (`k=3`) + Elitism.
- **Crossover:** Day-based single-point crossover (swapping columns between parents).
- **Mutation:** Hybrid random + targeted repair operator with an **adaptive mutation rate** that increases automatically during stagnation to maintain population diversity.
- **Memetic Local Search:** A post-GA hill-climbing phase (`src/local_search.py`) performs targeted same-day swaps to balance night-shift distribution and satisfy day-off requests without introducing hard constraint violations.

## Convergence
The algorithm eliminates all hard constraint violations within ~50 generations for `10 × 14` and ~180 generations for `20 × 30` (shown below), then continues optimizing soft penalties to produce a **feasible, high-quality** schedule:

![GA Convergence](convergence.png)

## Sensitivity Analysis (10 Nurses × 14 Days, 300 Generations)

| Population Size | Final Hard Violations | Final Soft Penalty | Runtime (s) | Notes |
| :---: | :---: | :---: | :---: | :--- |
| `50` | 0 | 0.300 | 10.39 | Fast convergence, minimal night-shift variance |
| `120` | 0 | 1.300 | 23.61 | Feasible schedule with balanced exploration |
| `200` | 0 | **0.000** | 40.62 | Local search refined `soft: 1.000 → 0.000` |

- **Large-Scale Test (`20 Nurses × 30 Days`, `pop=150`, `gens=500`, `seed=42`):** Reached `hard=0` and `soft=2.824` via GA, then Memetic Local Search reduced it to **`soft=1.477`** in `111.89s` (exported in `schedule.html`).

## How to Run
```bash
pip install -r requirements.txt
python main.py
```

Run with custom parameters and a fixed seed for reproducibility:
```bash
python main.py --nurses 20 --days 30 --pop 150 --gens 500 --seed 42
```

## Running Tests
```bash
pytest -v
```
