from src.ga_engine import run_ga

if __name__ == "__main__":
    best, (score, hard, soft), history = run_ga(pop_size=100, generations=300)
    print("\nbest schedule found:")
    print(best)
    print(f"final -> score={score}, hard={hard}, soft={soft}")