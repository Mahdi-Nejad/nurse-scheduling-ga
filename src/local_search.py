import numpy as np
from src.config import NIGHT, OFF, ScheduleConfig
from src.fitness import evaluate


def local_search(schedule, cfg: ScheduleConfig, rng: np.random.Generator = None, iterations=800):
    """Hill-climbing local search to refine overstaffing, off-requests, and workload fairness."""
    if rng is None:
        rng = np.random.default_rng()

    best = schedule.copy()
    best_fit, best_hard, best_soft = evaluate(best, cfg)

    for _ in range(iterations):
        candidate = best.copy()
        d = int(rng.integers(0, cfg.num_days))
        r = rng.random()

        if r < 0.35:
            # Trim overstaffed shift, prioritizing busiest nurse on that shift
            col = candidate[:, d]
            total_counts = np.sum(candidate != OFF, axis=1)
            trimmed = False
            for shift, min_req in cfg.min_staff.items():
                assigned = np.where(col == shift)[0]
                if len(assigned) > min_req:
                    n_busy = int(max(assigned, key=lambda n: total_counts[n]))
                    candidate[n_busy, d] = OFF
                    trimmed = True
                    break
            if not trimmed:
                continue
        elif r < 0.70:
            # Targeted swap: balance night shifts between high-night and low-night nurses
            night_counts = np.sum(candidate == NIGHT, axis=1)
            night_nurses = np.where(candidate[:, d] == NIGHT)[0]
            other_nurses = np.where(candidate[:, d] != NIGHT)[0]
            if len(night_nurses) > 0 and len(other_nurses) > 0:
                n_high = int(max(night_nurses, key=lambda n: night_counts[n]))
                n_low = int(min(other_nurses, key=lambda n: night_counts[n]))
                candidate[n_high, d], candidate[n_low, d] = candidate[n_low, d], candidate[n_high, d]
            else:
                continue
        else:
            # Targeted workload or random same-day swap (balances total shifts & off-requests)
            if rng.random() < 0.5:
                total_counts = np.sum(candidate != OFF, axis=1)
                working = np.where(candidate[:, d] != OFF)[0]
                off_nurses = np.where(candidate[:, d] == OFF)[0]
                if len(working) > 0 and len(off_nurses) > 0:
                    n_high = int(max(working, key=lambda n: total_counts[n]))
                    n_low = int(min(off_nurses, key=lambda n: total_counts[n]))
                    candidate[n_high, d], candidate[n_low, d] = candidate[n_low, d], candidate[n_high, d]
                else:
                    continue
            else:
                n1, n2 = rng.choice(cfg.num_nurses, size=2, replace=False)
                candidate[n1, d], candidate[n2, d] = candidate[n2, d], candidate[n1, d]

        fit, hard, soft = evaluate(candidate, cfg)
        if fit > best_fit:
            best = candidate
            best_fit, best_hard, best_soft = fit, hard, soft

    return best, (best_fit, best_hard, best_soft)