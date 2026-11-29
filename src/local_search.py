import numpy as np
from src.config import NIGHT, OFF, ScheduleConfig
from src.fitness import evaluate


def _pick_random_extreme(candidates, scores, rng: np.random.Generator, pick_max=True):
    vals = scores[candidates]
    target = np.max(vals) if pick_max else np.min(vals)
    tied = candidates[vals == target]
    return int(rng.choice(tied))


def local_search(schedule, cfg: ScheduleConfig, rng: np.random.Generator = None, iterations=800):
    """Hill-climbing local search refining overstaffing, day-off requests, and workload fairness."""
    if rng is None:
        rng = np.random.default_rng()

    best = schedule.copy()
    best_fit, best_hard, best_soft = evaluate(best, cfg)

    for _ in range(iterations):
        if best_hard == 0 and best_soft == 0.0:
            break

        candidate = best.copy()
        d = int(rng.integers(0, cfg.num_days))
        r = rng.random()

        if r < 0.30:
            # Trim overstaffed shift, prioritizing busiest nurse (random tie-breaking)
            col = candidate[:, d]
            total_counts = np.sum(candidate != OFF, axis=1)
            trimmed = False
            for shift, min_req in cfg.min_staff.items():
                assigned = np.where(col == shift)[0]
                if len(assigned) > min_req:
                    n_busy = _pick_random_extreme(assigned, total_counts, rng, pick_max=True)
                    candidate[n_busy, d] = OFF
                    trimmed = True
                    break
            if not trimmed:
                continue
        elif r < 0.55:
            # Targeted repair of a violated day-off request
            violated_reqs = [
                (n, day)
                for n, days in cfg.off_requests.items()
                if n < cfg.num_nurses
                for day in days
                if day < cfg.num_days and candidate[n, day] != OFF
            ]
            if violated_reqs:
                n_req, d_req = violated_reqs[int(rng.integers(len(violated_reqs)))]
                off_nurses = np.where(candidate[:, d_req] == OFF)[0]
                if len(off_nurses) > 0:
                    n_swap = int(rng.choice(off_nurses))
                    candidate[n_req, d_req], candidate[n_swap, d_req] = (
                        candidate[n_swap, d_req],
                        candidate[n_req, d_req],
                    )
                else:
                    candidate[n_req, d_req] = OFF
            else:
                continue
        elif r < 0.80:
            # Balance night shifts with random tie-breaking
            night_counts = np.sum(candidate == NIGHT, axis=1)
            night_nurses = np.where(candidate[:, d] == NIGHT)[0]
            other_nurses = np.where(candidate[:, d] != NIGHT)[0]
            if len(night_nurses) > 0 and len(other_nurses) > 0:
                n_high = _pick_random_extreme(night_nurses, night_counts, rng, pick_max=True)
                n_low = _pick_random_extreme(other_nurses, night_counts, rng, pick_max=False)
                candidate[n_high, d], candidate[n_low, d] = candidate[n_low, d], candidate[n_high, d]
            else:
                continue
        else:
            # Balance total workload or random same-day swap
            if rng.random() < 0.6:
                total_counts = np.sum(candidate != OFF, axis=1)
                working = np.where(candidate[:, d] != OFF)[0]
                off_nurses = np.where(candidate[:, d] == OFF)[0]
                if len(working) > 0 and len(off_nurses) > 0:
                    n_high = _pick_random_extreme(working, total_counts, rng, pick_max=True)
                    n_low = _pick_random_extreme(off_nurses, total_counts, rng, pick_max=False)
                    candidate[n_high, d], candidate[n_low, d] = candidate[n_low, d], candidate[n_high, d]
                else:
                    continue
            elif cfg.num_nurses >= 2:
                n1, n2 = rng.choice(cfg.num_nurses, size=2, replace=False)
                candidate[n1, d], candidate[n2, d] = candidate[n2, d], candidate[n1, d]

        fit, hard, soft = evaluate(candidate, cfg)
        if fit > best_fit:
            best = candidate
            best_fit, best_hard, best_soft = fit, hard, soft

    return best, (best_fit, best_hard, best_soft)