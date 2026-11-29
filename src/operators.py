import numpy as np
from src.config import OFF, MORNING, EVENING, NIGHT, ScheduleConfig


def tournament_select(population, fitnesses, rng: np.random.Generator, k=3):
    idxs = rng.choice(len(population), size=k, replace=False)
    best_idx = max(idxs, key=lambda i: fitnesses[i])
    return population[best_idx].copy()


def crossover(p1, p2, cfg: ScheduleConfig, rng: np.random.Generator, rate=0.8):
    if cfg.num_days < 2 or rng.random() > rate:
        return p1.copy(), p2.copy()

    cut = int(rng.integers(1, cfg.num_days))
    c1 = np.hstack((p1[:, :cut], p2[:, cut:]))
    c2 = np.hstack((p2[:, :cut], p1[:, cut:]))
    return c1, c2


def mutate(
    schedule,
    cfg: ScheduleConfig,
    rng: np.random.Generator,
    rate=0.015,
    smart_prob=0.6,
    feasible_mode=False,
):
    sched = schedule.copy()

    if feasible_mode:
        # Feasibility-preserving moves: trim overstaffing or swap two nurses on the same day
        d = int(rng.integers(0, cfg.num_days))
        if rng.random() < 0.5:
            col = sched[:, d]
            for shift, min_req in cfg.min_staff.items():
                assigned = np.where(col == shift)[0]
                if len(assigned) > min_req:
                    seniors_in_shift = [n for n in assigned if n in cfg.seniors]
                    removable = [
                        n for n in assigned
                        if (n not in cfg.seniors) or len(seniors_in_shift) > 1
                    ]
                    if removable:
                        sched[int(rng.choice(removable)), d] = OFF
                        return sched
        else:
            n1, n2 = rng.choice(cfg.num_nurses, size=2, replace=False)
            sched[n1, d], sched[n2, d] = sched[n2, d], sched[n1, d]
            return sched

    if rng.random() < smart_prob:
        if rng.random() < 0.5:
            # Repair understaffed shift on a random day
            d = int(rng.integers(0, cfg.num_days))
            col = sched[:, d]
            for shift, min_req in cfg.min_staff.items():
                if np.sum(col == shift) < min_req:
                    off_nurses = np.where(col == OFF)[0]
                    if len(off_nurses) > 0:
                        sched[int(rng.choice(off_nurses)), d] = shift
                        return sched
        else:
            # Repair rest violations (N -> M/E or E -> M)
            for n in range(cfg.num_nurses):
                for d in range(1, cfg.num_days):
                    prev, curr = sched[n, d - 1], sched[n, d]
                    if (prev == NIGHT and curr in (MORNING, EVENING)) or (
                        prev == EVENING and curr == MORNING
                    ):
                        sched[n, d] = OFF
                        return sched

    mask = rng.random(sched.shape) < rate
    if np.any(mask):
        sched[mask] = rng.integers(0, 4, size=int(np.sum(mask)))

    return sched