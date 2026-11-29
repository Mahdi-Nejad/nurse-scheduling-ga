import numpy as np
from src.config import ScheduleConfig
from src.fitness import evaluate
from src.operators import tournament_select, crossover, mutate
from src.local_search import local_search


def init_population(pop_size, cfg: ScheduleConfig, rng: np.random.Generator):
    return [
        rng.integers(0, 4, size=(cfg.num_nurses, cfg.num_days))
        for _ in range(pop_size)
    ]


def run_ga(
    cfg: ScheduleConfig,
    pop_size=120,
    generations=400,
    elite_size=4,
    cx_rate=0.8,
    mut_rate=0.015,
    max_mut_rate=0.08,
    stagnation_limit=25,
    rng: np.random.Generator = None,
    verbose=True,
):
    if rng is None:
        rng = np.random.default_rng()

    effective_elites = min(elite_size, max(1, pop_size // 4))
    pop = init_population(pop_size, cfg, rng)
    history = {
        "best_hard": [],
        "avg_hard": [],
        "best_soft": [],
        "avg_soft": [],
        "feasible_gen": None,
        "ls_hard": None,
        "ls_soft": None,
    }

    best_sched = None
    best_fitness = (float("-inf"), float("-inf"))
    best_hard = 999
    best_soft = 999.0

    current_mut_rate = mut_rate
    stagnation = 0

    for gen in range(generations):
        evals = [evaluate(ind, cfg) for ind in pop]
        fitnesses = [e[0] for e in evals]
        hards = [e[1] for e in evals]
        softs = [e[2] for e in evals]

        ranked_idx = sorted(range(pop_size), key=lambda i: fitnesses[i], reverse=True)
        top_idx = ranked_idx[0]

        if fitnesses[top_idx] > best_fitness:
            best_fitness, best_hard, best_soft = evals[top_idx]
            best_sched = pop[top_idx].copy()
            current_mut_rate = mut_rate
            stagnation = 0
        elif best_hard > 0:
            stagnation += 1
            if stagnation >= stagnation_limit:
                current_mut_rate = min(max_mut_rate, current_mut_rate * 1.5)
                stagnation = 0

        if history["feasible_gen"] is None and best_hard == 0:
            history["feasible_gen"] = gen

        feasible_softs = [s for h, s in zip(hards, softs) if h == 0]
        avg_feasible_soft = float(np.mean(feasible_softs)) if feasible_softs else float("nan")

        history["best_hard"].append(best_hard)
        history["avg_hard"].append(float(np.mean(hards)))
        history["best_soft"].append(best_soft)
        history["avg_soft"].append(avg_feasible_soft)

        if verbose and (gen % 50 == 0 or gen == generations - 1):
            status = "mode=refine" if best_hard == 0 else f"mut={current_mut_rate:.3f}"
            print(
                f"gen {gen:3d} | hard={best_hard:2d} (avg={history['avg_hard'][-1]:5.1f}) "
                f"| soft={best_soft:5.2f} | {status}"
            )

        if best_hard == 0 and best_soft == 0.0:
            break

        next_pop = [pop[i].copy() for i in ranked_idx[:effective_elites]]
        refine_mode = best_hard == 0

        while len(next_pop) < pop_size:
            p1 = tournament_select(pop, fitnesses, rng)
            p2 = tournament_select(pop, fitnesses, rng)
            c1, c2 = crossover(p1, p2, cfg, rng, rate=cx_rate)
            next_pop.append(mutate(c1, cfg, rng, rate=current_mut_rate, refine_mode=refine_mode))
            if len(next_pop) < pop_size:
                next_pop.append(mutate(c2, cfg, rng, rate=current_mut_rate, refine_mode=refine_mode))

        pop = next_pop

    if best_sched is not None and not (best_hard == 0 and best_soft == 0.0):
        ls_sched, (ls_fit, ls_hard, ls_soft) = local_search(best_sched, cfg, rng=rng)
        if ls_fit > best_fitness:
            if verbose:
                print(f"local search | hard: {best_hard} -> {ls_hard} | soft: {best_soft:.3f} -> {ls_soft:.3f}")
            best_sched = ls_sched
            best_fitness, best_hard, best_soft = ls_fit, ls_hard, ls_soft
            history["ls_hard"] = ls_hard
            history["ls_soft"] = ls_soft

    return best_sched, (best_fitness, best_hard, best_soft), history