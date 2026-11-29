# Nurse Scheduling Problem (Genetic Algorithm)

A from-scratch Python implementation of a Genetic Algorithm (using `numpy`) to solve the Nurse Scheduling Problem (NSP), supporting configurable hospital scales, lexicographic constraint handling, and automated testing.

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

## Convergence
The algorithm eliminates all hard constraint violations within ~50 generations and continues optimizing soft penalties to produce a **feasible, high-quality** schedule:

![GA Convergence](convergence.png)

## How to Run
```bash
pip install -r requirements.txt
python main.py