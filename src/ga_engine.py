import numpy as np
from src.config import NUM_NURSES, NUM_DAYS
from src.fitness import evaluate
from src.operators import tournament_select, crossover, mutate


def init_population(pop_size):
    return [np.random.randint(0, 4, size=(NUM_NURSES, NUM_DAYS)) for _ in range(pop_size)]


def run_ga(pop_size=100, generations=300, elite_size=4, cx_rate=0.8, mut_rate=0.05):
    pop = init_population(pop_size)
    history = []

    best_sched = None
    best_score = float("-inf")
    best_hard = 999
    best_soft = 999

    for gen in range(generations):
        evals = [evaluate(ind) for ind in pop]
        scores = [e[0] for e in evals]

        ranked_idx = np.argsort(scores)[::-1]
        top_idx = ranked_idx[0]

        if scores[top_idx] > best_score:
            best_score, best_hard, best_soft = evals[top_idx]
            best_sched = pop[top_idx].copy()

        history.append(best_score)

        if gen % 50 == 0 or gen == generations - 1:
            print(f"gen {gen:3d} | score={best_score:6.0f} | hard={best_hard:2d} | soft={best_soft:2d}")

        if best_hard == 0 and best_soft == 0:
            break

        next_pop = [pop[i].copy() for i in ranked_idx[:elite_size]]

        while len(next_pop) < pop_size:
            p1 = tournament_select(pop, scores)
            p2 = tournament_select(pop, scores)
            c1, c2 = crossover(p1, p2, rate=cx_rate)
            next_pop.append(mutate(c1, rate=mut_rate))
            if len(next_pop) < pop_size:
                next_pop.append(mutate(c2, rate=mut_rate))

        pop = next_pop

    return best_sched, (best_score, best_hard, best_soft), history