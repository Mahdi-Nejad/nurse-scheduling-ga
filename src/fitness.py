import numpy as np
from src.config import OFF, MORNING, EVENING, NIGHT, ScheduleConfig


def evaluate(schedule, cfg: ScheduleConfig):
    hard = 0
    soft = 0.0

    # 1. Daily staffing, senior presence (hard) & overstaffing (soft) — vectorized
    senior_indices = [n for n in cfg.seniors if n < cfg.num_nurses]
    for shift, min_req in cfg.min_staff.items():
        mask = schedule == shift
        counts = np.sum(mask, axis=0)
        hard += int(np.sum(np.maximum(0, min_req - counts)))
        soft += 0.5 * float(np.sum(np.maximum(0, counts - min_req)))

        if senior_indices:
            senior_counts = np.sum(mask[senior_indices], axis=0)
        else:
            senior_counts = np.zeros(cfg.num_days, dtype=int)
        hard += int(np.sum(senior_counts == 0))

    # 2. Rest transitions (N -> M/E, E -> M) — vectorized
    if cfg.num_days > 1:
        prev = schedule[:, :-1]
        curr = schedule[:, 1:]
        hard += int(np.sum((prev == NIGHT) & ((curr == MORNING) | (curr == EVENING))))
        hard += int(np.sum((prev == EVENING) & (curr == MORNING)))

    # 3. Consecutive working days & consecutive night shifts
    for n in range(cfg.num_nurses):
        work_streak = 0
        night_streak = 0
        row = schedule[n]
        for d in range(cfg.num_days):
            shift = row[d]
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

    # 4. Soft constraints: day-off requests, night fairness & total workload fairness
    for n, days in cfg.off_requests.items():
        if n < cfg.num_nurses:
            for d in days:
                if d < cfg.num_days and schedule[n, d] != OFF:
                    soft += 1.0

    night_counts = np.sum(schedule == NIGHT, axis=1)
    total_counts = np.sum(schedule != OFF, axis=1)
    soft += float(np.std(night_counts)) + 0.5 * float(np.std(total_counts))
    soft = round(soft, 3)

    # Lexicographic fitness tuple: strictly prioritizes hard=0 over soft
    fitness = (-hard, -soft)
    return fitness, hard, soft