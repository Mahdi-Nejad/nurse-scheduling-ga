import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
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

        if min_req > 0:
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

    # 3. Consecutive working days & consecutive night shifts — vectorized
    if cfg.num_days > cfg.max_consecutive_days:
        work_windows = sliding_window_view(schedule != OFF, cfg.max_consecutive_days + 1, axis=1)
        hard += int(np.sum(np.all(work_windows, axis=2)))

    if cfg.num_days > cfg.max_consecutive_nights:
        night_windows = sliding_window_view(schedule == NIGHT, cfg.max_consecutive_nights + 1, axis=1)
        hard += int(np.sum(np.all(night_windows, axis=2)))

    # 4. Soft constraints: day-off requests, night fairness & total workload fairness
    for n, days in cfg.off_requests.items():
        if n < cfg.num_nurses:
            for d in days:
                if d < cfg.num_days and schedule[n, d] != OFF:
                    soft += 1.0

    night_counts = np.sum(schedule == NIGHT, axis=1)
    total_counts = np.sum(schedule != OFF, axis=1)
    soft += float(np.std(night_counts)) + 0.5 * float(np.std(total_counts))

    # Lexicographic fitness tuple: strictly prioritizes hard=0 over soft
    fitness = (-hard, -soft)
    return fitness, hard, soft