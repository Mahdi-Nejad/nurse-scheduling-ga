import numpy as np
from src.config import (
    OFF, MORNING, EVENING, NIGHT,
    NUM_NURSES, NUM_DAYS, SENIORS,
    MIN_STAFF, MAX_CONSECUTIVE_DAYS,
    OFF_REQUESTS, HARD_WEIGHT, SOFT_WEIGHT
)


def evaluate(schedule):
    hard = 0
    soft = 0

    for d in range(NUM_DAYS):
        col = schedule[:, d]
        for shift, min_req in MIN_STAFF.items():
            assigned = np.where(col == shift)[0]
            if len(assigned) < min_req:
                hard += min_req - len(assigned)
            if not any(n in SENIORS for n in assigned):
                hard += 1

    for n in range(NUM_NURSES):
        streak = 0
        for d in range(NUM_DAYS):
            shift = schedule[n, d]

            # no morning/evening right after a night shift
            if d > 0 and schedule[n, d - 1] == NIGHT and shift in (MORNING, EVENING):
                hard += 1

            if shift != OFF:
                streak += 1
                if streak > MAX_CONSECUTIVE_DAYS:
                    hard += 1
            else:
                streak = 0

    for n, days in OFF_REQUESTS.items():
        for d in days:
            if schedule[n, d] != OFF:
                soft += 1

    night_counts = np.sum(schedule == NIGHT, axis=1)
    soft += int(np.std(night_counts) * 2)

    score = -(hard * HARD_WEIGHT + soft * SOFT_WEIGHT)
    return score, hard, soft