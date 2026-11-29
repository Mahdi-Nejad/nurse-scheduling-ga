# Nurse Scheduling Problem (Hybrid Genetic Algorithm)

A from-scratch Python implementation of a Hybrid Genetic Algorithm (using vectorized `numpy`) to solve the Nurse Scheduling Problem (NSP), supporting configurable hospital scales, lexicographic constraint handling, feasibility-preserving mutation, post-GA local search refinement, and automated testing.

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
- Minimize overstaffing above required daily shift levels (`0.5` penalty per extra nurse-shift).
- Fair distribution of night shifts across all nurses (exact standard deviation).
- Fair distribution of total monthly shifts across all nurses (`0.5 ×` standard deviation).

## Algorithm Design
- **Evaluation:** Vectorized NumPy evaluation with lexicographic fitness `(-hard, -soft)` ensuring a feasible schedule is always strictly preferred over an infeasible one.
- **Reproducibility:** Uses NumPy's modern `np.random.default_rng` generator passed explicitly across all operators without mutating global RNG state.
- **Selection:** Tournament selection (`k=3`) + Elitism.
- **Crossover:** Day-based single-point crossover (swapping columns between parents).
- **Mutation:** Hybrid random + targeted repair operator with an **adaptive mutation rate** during stagnation, switching to **feasibility-preserving moves** (overstaffing trimming and same-day swaps with a capped mutation rate) once `hard=0` is reached.
- **Post-GA Local Search:** A hill-climbing phase (`src/local_search.py`) applied after the GA loop trims overstaffing and performs targeted same-day swaps to balance night shifts, total workload, and day-off requests without introducing hard violations.

## Convergence
The algorithm eliminates all hard constraint violations, stabilizes `Avg Hard` around `4–5` via feasibility-preserving mutation, and optimizes soft penalties before Post-GA Local Search refines the `20 × 30` schedule from `soft=1.593` down to **`soft=0.000`**:

![GA Convergence](convergence.png)

## Sensitivity Analysis (10 Nurses × 14 Days, 300 Generations, 10 Runs: `seeds 1–10`)

| Population Size | Final Hard Violations (Mean ± Std) | Final Soft Penalty (Mean ± Std) | Runtime in s (Mean ± Std) |
| :---: | :---: | :---: | :---: |
| `50` | 0.20 ± 0.60 | 1.364 ± 0.692 | 12.53 ± 0.97 |
| `120` | 0.40 ± 0.66 | 1.374 ± 1.016 | 27.42 ± 1.75 |
| `200` | **0.00 ± 0.00** | **0.745 ± 0.300** | 46.60 ± 4.85 |

- **Large-Scale Test (`20 Nurses × 30 Days`, `pop=200`, `gens=500`, `seed=42`):** Reached `hard=0` and `soft=1.593` via GA, then Post-GA Local Search reduced it to **`soft=0.000`** in `99.68s` (exported in `schedule.html`).

## Limitations & Future Work
- **True Memetic Integration:** Applying lightweight local search periodically to top offspring inside the evolutionary loop rather than solely as a post-processing step.
- **Multi-Objective Optimization:** Replacing the scalarized soft penalty with a Pareto-based approach (e.g., NSGA-II) to explore explicit trade-offs between staffing cost, fairness, and nurse preferences.
- **Multi-Skill & Multi-Ward Scheduling:** Extending the model beyond binary Senior/Junior roles to handle specialized certifications and cross-department float pools.

## How to Run
```bash
pip install -r requirements.txt
python main.py
```

Run with custom parameters, output directory, and a fixed seed for reproducibility:
```bash
python main.py --nurses 20 --days 30 --pop 200 --gens 500 --seed 42 --out-dir .
```

## Running Tests
```bash
pip install -r requirements-dev.txt
pytest -v
```