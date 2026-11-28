import numpy as np
from src.config import NUM_NURSES, NUM_DAYS
from src.fitness import evaluate

if __name__ == "__main__":
    sched = np.random.randint(0, 4, size=(NUM_NURSES, NUM_DAYS))
    score, hard, soft = evaluate(sched)
    print(f"score={score}, hard={hard}, soft={soft}")