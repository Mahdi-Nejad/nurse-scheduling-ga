import random
import numpy as np
from src.config import OFF, MORNING, EVENING, NIGHT, ScheduleConfig
from src.fitness import evaluate
from src.ga_engine import run_ga


def test_night_to_morning_violation():
    cfg = ScheduleConfig(num_nurses=2, num_days=2, seniors={0}, min_staff={}, off_requests={})
    sched = np.array([
        [NIGHT, MORNING],
        [OFF, OFF],
    ])
    _, hard, _ = evaluate(sched, cfg)
    assert hard == 1


def test_evening_to_morning_violation():
    cfg = ScheduleConfig(num_nurses=2, num_days=2, seniors={0}, min_staff={}, off_requests={})
    sched = np.array([
        [EVENING, MORNING],
        [OFF, OFF],
    ])
    _, hard, _ = evaluate(sched, cfg)
    assert hard == 1


def test_max_consecutive_days_violation():
    cfg = ScheduleConfig(
        num_nurses=1, num_days=6, seniors={0}, min_staff={}, max_consecutive_days=5, off_requests={}
    )
    sched = np.array([[MORNING] * 6])
    _, hard, _ = evaluate(sched, cfg)
    assert hard == 1


def test_max_consecutive_nights_violation():
    cfg = ScheduleConfig(
        num_nurses=1, num_days=4, seniors={0}, min_staff={}, max_consecutive_nights=3, off_requests={}
    )
    sched = np.array([[NIGHT] * 4])
    _, hard, _ = evaluate(sched, cfg)
    assert hard == 1


def test_off_request_soft_penalty():
    cfg = ScheduleConfig(num_nurses=1, num_days=2, seniors={0}, min_staff={}, off_requests={0: [1]})
    sched = np.array([[OFF, MORNING]])
    _, hard, soft = evaluate(sched, cfg)
    assert hard == 0
    assert soft >= 1.0


def test_ga_finds_feasible_schedule():
    random.seed(42)
    np.random.seed(42)
    cfg = ScheduleConfig()
    _, (_, hard, _), _ = run_ga(cfg, pop_size=120, generations=300, verbose=False)
    assert hard == 0