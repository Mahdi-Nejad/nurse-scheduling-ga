import random
import numpy as np
from src.config import NIGHT, OFF, ScheduleConfig
from src.fitness import evaluate


def local_search(schedule, cfg: ScheduleConfig, iterations=600):
    """Hill-climbing local search to refine soft constraints without breaking hard constraints."""
    best = schedule.copy()
    best_fit, best_hard, best_soft = evaluate(best, cfg)

    for _ in range(iterations):
        candidate = best.copy()
        d = random.randint(0, cfg.num_days - 1)

        if random.random() < 0.7:
            # Targeted swap: move a night shift from a high-night nurse to a low-night nurse
            night_counts = np.sum(candidate == NIGHT, axis=1)
            night_nurses = np.where(candidate[:, d] == NIGHT)[0]
            other_nurses = np.where(candidate[:, d] != NIGHT)[0]

            if len(night_nurses) > 0 and len(other_nurses) > 0:
                n_high = max(night_nurses, key=lambda n: night_counts[n])
                n_low = min(other_nurses, key=lambda n: night_counts[n])
                candidate[n_high, d], candidate[n_low, d] = candidate[n_low, d], candidate[n_high, d]
            else:
                continue
        else:
            # Random same-day swap between two nurses (helps satisfy day-off requests)
            n1, n2 = random.sample(range(cfg.num_nurses), 2)
            candidate[n1, d], candidate[n2, d] = candidate[n2, d], candidate[n1, d]

        fit, hard, soft = evaluate(candidate, cfg)
        if fit > best_fit:
            best = candidate
            best_fit, best_hard, best_soft = fit, hard, soft

    return best, (best_fit, best_hard, best_soft)