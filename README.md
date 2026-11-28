# Nurse Scheduling Problem (Genetic Algorithm)

A Python implementation of a Genetic Algorithm from scratch (using only `numpy`) to solve the Nurse Scheduling Problem (NSP) for a 10-nurse, 14-day hospital roster.

## Problem Formulation
Each chromosome is a `10 × 14` matrix where each cell represents a shift:
- `0`: Off
- `1`: Morning (M)
- `2`: Evening (E)
- `3`: Night (N)

### Constraints
**Hard Constraints** (penalty: -100 each):
- Minimum 2 nurses per shift (M, E, N) each day.
- At least 1 senior nurse present in every shift.
- No Morning or Evening shift immediately following a Night shift.
- Maximum 5 consecutive working days without a day off.

**Soft Constraints** (penalty: -5 each):
- Respect individual day-off requests.
- Fair distribution of night shifts across all nurses (minimizing standard deviation).

## Algorithm Design
- **Selection:** Tournament selection (`k=3`) + Elitism.
- **Crossover:** Day-based single-point crossover (swapping columns between parents).
- **Mutation:** Hybrid approach combining random cell mutation with a targeted repair operator that fixes understaffed shifts and night-shift rest violations.

## Convergence
The algorithm eliminates all hard constraint violations within the first ~50 generations and converges to an optimal/near-optimal schedule:

![GA Convergence](convergence.png)

## How to Run
```bash
pip install -r requirements.txt
python main.py
```
Running the script outputs the final fitness score in the terminal and generates `convergence.png` and `schedule.html`.
