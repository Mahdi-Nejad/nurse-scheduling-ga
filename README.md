# Nurse Scheduling Problem (Hybrid Genetic Algorithm)

A from-scratch Python implementation of a Hybrid Genetic Algorithm (using fully vectorized `numpy`) to solve the Nurse Scheduling Problem (NSP), supporting configurable hospital scales, lexicographic constraint handling, coverage-preserving refinement mutation, post-GA local search, and automated testing.

## Problem Formulation
Each chromosome is an `N × D` matrix (default `10 × 14`) where each cell represents a shift:
- `0`: Off
- `1`: Morning (M)
- `2`: Evening (E)
- `3`: Night (N)

### Constraints
**Hard Constraints** (strictly prioritized via lexicographic evaluation):
- Minimum required nurses per shift (M, E, N) each day.
- At least 1 senior nurse present in every shift with `min_staff > 0`.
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
- **Evaluation:** Fully vectorized NumPy evaluation (including `sliding_window_view` for consecutive shift streaks) with unrounded lexicographic fitness `(-hard, -soft)` ensuring a feasible schedule is always strictly preferred over an infeasible one.
- **Reproducibility:** Uses NumPy's modern `np.random.default_rng` generator passed explicitly across all operators without mutating global RNG state.
- **Selection:** Tournament selection (`k=3`) + Elitism (automatically capped for small populations).
- **Crossover:** Day-based single-point crossover (swapping columns between parents).
- **Mutation:** Hybrid random + unbiased targeted repair (`np.argwhere`) with an adaptive mutation rate during infeasibility, switching to **coverage-preserving refinement moves** (`refine_mode`: overstaffing trimming and same-day swaps without falling through to destructive bit-flips) once `hard=0` is reached.
- **Post-GA Local Search:** A hill-climbing phase (`src/local_search.py`) with random tie-breaking, targeted day-off request repair, overstaffing trimming, and workload balancing (skipped automatically if GA already reaches the global optimum `hard=0, soft=0.000`).

## Convergence
On the `20 × 30` scale (`pop=200`, `gens=500`, `seed=1`), the algorithm eliminates all hard violations before generation 200, stabilizes `Avg Hard` below `1.0` via `mode=refine`, and reaches the exact global optimum **`hard=0, soft=0.000`** prior to generation 500 in **`92.37s`**:

![GA Convergence](convergence.png)

## Sensitivity Analysis (10 Nurses × 14 Days, 300 Generations, 10 Runs: `seeds 1–10`)

| Population Size | Feasibility Rate | Final Hard Violations (Mean ± Std) | Feasible Soft Penalty (Mean ± Std) | Runtime in s (Mean ± Std) |
| :---: | :---: | :---: | :---: | :---: |
| `50` | 6/10 | 0.40 ± 0.49 | 1.159 ± 0.486 | 13.30 ± 0.21 |
| `120` | **10/10** | **0.00 ± 0.00** | **0.645 ± 0.000** | 31.21 ± 0.35 |
| `200` | **10/10** | **0.00 ± 0.00** | **0.645 ± 0.000** | 51.46 ± 0.25 |

> *Note:* For `10 × 14`, the theoretical lower bound on soft penalty (zero overstaffing, zero violated day-off requests, 28 night shifts and 84 total shifts split as evenly as possible across 10 nurses) is $\sqrt{0.16} + 0.5\sqrt{0.24} \approx 0.645$. Both `pop=120` and `pop=200` achieved this exact optimum in 10/10 runs.

- **Large-Scale Test (`20 Nurses × 30 Days`, `pop=200`, `gens=500`, `seed=1`):** Reached **`hard=0, soft=0.000`** directly inside GA (early-stopped before generation 500) in **`92.37s`** (exported in `schedule.html`).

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
python main.py --nurses 20 --days 30 --pop 200 --gens 500 --seed 1 --out-dir .
```

## Running Tests
```bash
pip install -r requirements-dev.txt
pytest -v
```