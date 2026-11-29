import numpy as np
from src.config import OFF, MORNING, EVENING, NIGHT, ScheduleConfig


def evaluate(schedule, cfg: ScheduleConfig):
    hard = 0
    soft = 0.0

    # 1. Daily staffing & senior presence
    for d in range(cfg.num_days):
        col = schedule[:, d]
        for shift, min_req in cfg.min_staff.items():
            assigned = np.where(col == shift)[0]
            if len(assigned) < min_req:
                hard += min_req - len(assigned)
            if not any(n in cfg.seniors for n in assigned):
                hard += 1

    # 2. Nurse-level rest & consecutive shift constraints
    for n in range(cfg.num_nurses):
        work_streak = 0
        night_streak = 0
        for d in range(cfg.num_days):
            shift = schedule[n, d]

            if d > 0:
                prev = schedule[n, d - 1]
                # No Morning/Evening right after Night
                if prev == NIGHT and shift in (MORNING, EVENING):
                    hard += 1
                # No Morning right after Evening (insufficient rest)
                if prev == EVENING and shift == MORNING:
                    hard += 1

            if shift != OFF:
                work_streak += 1
                if work_streak > cfg.max_consecutive_days:
                    hard += 1
            else:
                work_streak = 0

            if shift == NIGHT:
                night_streak += 1
                if night_streak > cfg.max_consecutive_nights:
                    hard += 1
            else:
                night_streak = 0

    # 3. Soft constraints: day-off requests & night shift fairness
    for n, days in cfg.off_requests.items():
        if n < cfg.num_nurses:
            for d in days:
                if d < cfg.num_days and schedule[n, d] != OFF:
                    soft += 1.0

    night_counts = np.sum(schedule == NIGHT, axis=1)
    soft += round(float(np.std(night_counts)), 3)

    # Lexicographic fitness tuple: strictly prioritizes hard=0 over soft
    fitness = (-hard, -soft)
    return fitness, hard, soft