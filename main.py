import argparse
import random
import time
import numpy as np
from src.config import ScheduleConfig
from src.ga_engine import run_ga
from src.utils import save_convergence_plot, export_html


def parse_args():
    parser = argparse.ArgumentParser(description="Nurse Scheduling Problem via Hybrid Genetic Algorithm")
    parser.add_argument("--nurses", type=int, default=10, help="Number of nurses")
    parser.add_argument("--days", type=int, default=14, help="Number of days")
    parser.add_argument("--pop", type=int, default=120, help="Population size")
    parser.add_argument("--gens", type=int, default=400, help="Number of generations")
    parser.add_argument("--mut", type=float, default=0.015, help="Base mutation rate")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    args = parser.parse_args()

    if args.nurses < 4:
        parser.error("--nurses must be at least 4.")
    if args.days < 1:
        parser.error("--days must be at least 1.")
    if args.pop < 4:
        parser.error("--pop must be at least 4.")
    if args.gens < 1:
        parser.error("--gens must be at least 1.")
    if not (0.0 <= args.mut <= 1.0):
        parser.error("--mut must be between 0.0 and 1.0.")

    return args


if __name__ == "__main__":
    args = parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    cfg = ScheduleConfig.scaled(args.nurses, args.days)

    t0 = time.perf_counter()
    best, (_, hard, soft), history = run_ga(
        cfg=cfg,
        pop_size=args.pop,
        generations=args.gens,
        mut_rate=args.mut,
    )
    elapsed = time.perf_counter() - t0

    print(f"\nfinal -> hard={hard}, soft={soft:.3f} | time={elapsed:.2f}s")
    save_convergence_plot(history)
    export_html(best, cfg)
    print("saved convergence.png and schedule.html")