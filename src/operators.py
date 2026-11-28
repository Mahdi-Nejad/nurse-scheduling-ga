import random
import numpy as np
from src.config import OFF, NUM_NURSES, NUM_DAYS, MIN_STAFF


def tournament_select(population, scores, k=3):
    idxs = random.sample(range(len(population)), k)
    best_idx = max(idxs, key=lambda i: scores[i])
    return population[best_idx].copy()


def crossover(p1, p2, rate=0.8):
    if random.random() > rate:
        return p1.copy(), p2.copy()

    cut = random.randint(1, NUM_DAYS - 1)
    c1 = np.hstack((p1[:, :cut], p2[:, cut:]))
    c2 = np.hstack((p2[:, :cut], p1[:, cut:]))
    return c1, c2


def mutate(schedule, rate=0.015, smart_prob=0.6):
    sched = schedule.copy()

    if random.random() < smart_prob:
        # 50/50 between fixing understaffing or fixing night-shift rest violation
        if random.random() < 0.5:
            d = random.randint(0, NUM_DAYS - 1)
            col = sched[:, d]
            for shift, min_req in MIN_STAFF.items():
                if np.sum(col == shift) < min_req:
                    off_nurses = np.where(col == OFF)[0]
                    if len(off_nurses) > 0:
                        sched[random.choice(off_nurses), d] = shift
                        return sched
        else:
            for n in range(NUM_NURSES):
                for d in range(1, NUM_DAYS):
                    if sched[n, d - 1] == 3 and sched[n, d] in (1, 2):
                        sched[n, d] = OFF
                        return sched

    for n in range(NUM_NURSES):
        for d in range(NUM_DAYS):
            if random.random() < rate:
                sched[n, d] = random.randint(0, 3)

    return sched