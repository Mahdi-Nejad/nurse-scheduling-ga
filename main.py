import argparse
import time
from pathlib import Path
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
    parser.add_argument("--out-dir", type=str, default=".", help="Directory for output artifacts")
    args = parser.parse_args()

    if args.nurses < 6:
        parser.error("--nurses must be at least 6.")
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
    rng = np.random.default_rng(args.seed)
    cfg = ScheduleConfig.scaled(args.nurses, args.days)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "convergence.png"
    html_path = out_dir / "schedule.html"

    t0 = time.perf_counter()
    best, (_, hard, soft), history = run_ga(
        cfg=cfg,
        pop_size=args.pop,
        generations=args.gens,
        mut_rate=args.mut,
        rng=rng,
    )
    elapsed = time.perf_counter() - t0

    print(f"\nfinal -> hard={hard}, soft={soft:.3f} | time={elapsed:.2f}s")
    save_convergence_plot(history, path=str(plot_path))
    export_html(best, cfg, path=str(html_path))
    print(f"saved {plot_path} and {html_path}")