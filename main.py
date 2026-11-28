from src.ga_engine import run_ga
from src.utils import save_convergence_plot, export_html

if __name__ == "__main__":
    best, (score, hard, soft), history = run_ga(
        pop_size=120,
        generations=600,
        mut_rate=0.015
    )

    print(f"\nfinal -> score={score}, hard={hard}, soft={soft}")
    save_convergence_plot(history)
    export_html(best)
    print("saved convergence.png and schedule.html")