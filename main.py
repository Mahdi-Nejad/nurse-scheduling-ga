from src.ga_engine import run_ga

if __name__ == "__main__":
    best, (score, hard, soft), history = run_ga(
        pop_size=120,
        generations=600,
        mut_rate=0.015
    )
    print("\nbest schedule found:")
    print(best)
    print(f"final -> score={score}, hard={hard}, soft={soft}")