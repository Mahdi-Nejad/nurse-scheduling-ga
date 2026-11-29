import random
import numpy as np
from src.config import OFF, MORNING, EVENING, NIGHT, ScheduleConfig


def tournament_select(population, fitnesses, k=3):
    idxs = random.sample(range(len(population)), k)
    best_idx = max(idxs, key=lambda i: fitnesses[i])
    return population[best_idx].copy()


def crossover(p1, p2, cfg: ScheduleConfig, rate=0.8):
    if random.random() > rate:
        return p1.copy(), p2.copy()

    cut = random.randint(1, cfg.num_days - 1)
    c1 = np.hstack((p1[:, :cut], p2[:, cut:]))
    c2 = np.hstack((p2[:, :cut], p1[:, cut:]))
    return c1, c2


def mutate(schedule, cfg: ScheduleConfig, rate=0.015, smart_prob=0.6):
    sched = schedule.copy()

    if random.random() < smart_prob:
        if random.random() < 0.5:
            # Repair understaffed shift on a random day
            d = random.randint(0, cfg.num_days - 1)
            col = sched[:, d]
            for shift, min_req in cfg.min_staff.items():
                if np.sum(col == shift) < min_req:
                    off_nurses = np.where(col == OFF)[0]
                    if len(off_nurses) > 0:
                        sched[random.choice(off_nurses), d] = shift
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

    for n in range(cfg.num_nurses):
        for d in range(cfg.num_days):
            if random.random() < rate:
                sched[n, d] = random.randint(0, 3)

    return sched