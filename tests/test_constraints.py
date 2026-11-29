import numpy as np
import pytest
from src.config import OFF, MORNING, EVENING, NIGHT, ScheduleConfig
from src.fitness import evaluate
from src.ga_engine import run_ga
from src.local_search import local_search
from src.operators import crossover, mutate


def test_understaffing_and_senior_presence():
    cfg = ScheduleConfig(num_nurses=3, num_days=1, seniors={0}, min_staff={MORNING: 2}, off_requests={})
    # Only 1 junior assigned -> 1 understaffing + 1 missing senior = 2 hard violations
    sched = np.array([[OFF], [MORNING], [OFF]])
    _, hard, _ = evaluate(sched, cfg)
    assert hard == 2


def test_zero_min_staff_does_not_require_senior():
    cfg = ScheduleConfig(num_nurses=2, num_days=1, seniors={0}, min_staff={MORNING: 0}, off_requests={})
    sched = np.array([[OFF], [OFF]])
    _, hard, _ = evaluate(sched, cfg)
    assert hard == 0


def test_night_to_morning_violation():
    cfg = ScheduleConfig(num_nurses=2, num_days=2, seniors={0}, min_staff={}, off_requests={})
    sched = np.array([[NIGHT, MORNING], [OFF, OFF]])
    _, hard, _ = evaluate(sched, cfg)
    assert hard == 1


def test_night_to_evening_violation():
    cfg = ScheduleConfig(num_nurses=2, num_days=2, seniors={0}, min_staff={}, off_requests={})
    sched = np.array([[NIGHT, EVENING], [OFF, OFF]])
    _, hard, _ = evaluate(sched, cfg)
    assert hard == 1


def test_evening_to_morning_violation():
    cfg = ScheduleConfig(num_nurses=2, num_days=2, seniors={0}, min_staff={}, off_requests={})
    sched = np.array([[EVENING, MORNING], [OFF, OFF]])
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
    assert np.isclose(soft, 1.0)


def test_overstaffing_soft_penalty():
    cfg = ScheduleConfig(num_nurses=3, num_days=1, seniors={0}, min_staff={MORNING: 1}, off_requests={})
    sched = np.array([[MORNING], [MORNING], [MORNING]])
    _, hard, soft = evaluate(sched, cfg)
    assert hard == 0
    assert np.isclose(soft, 1.0)


def test_night_and_total_workload_fairness_penalties():
    cfg = ScheduleConfig(num_nurses=2, num_days=2, seniors={0}, min_staff={}, off_requests={})
    balanced = np.array([[NIGHT, OFF], [OFF, NIGHT]])
    unbalanced = np.array([[NIGHT, NIGHT], [OFF, OFF]])
    _, _, soft_bal = evaluate(balanced, cfg)
    _, _, soft_unbal = evaluate(unbalanced, cfg)
    assert np.isclose(soft_bal, 0.0)
    assert soft_unbal > soft_bal


def test_scaled_config_bounds():
    cfg = ScheduleConfig.scaled(6, 7)
    assert cfg.min_staff[MORNING] == 1
    assert len(cfg.seniors) == 3
    with pytest.raises(ValueError):
        ScheduleConfig.scaled(5, 7)


def test_operators_and_local_search():
    rng = np.random.default_rng(7)
    cfg = ScheduleConfig.scaled(6, 7)
    p1 = rng.integers(0, 4, size=(cfg.num_nurses, cfg.num_days))
    p2 = rng.integers(0, 4, size=(cfg.num_nurses, cfg.num_days))
    c1, c2 = crossover(p1, p2, cfg, rng, rate=1.0)
    assert c1.shape == p1.shape and c2.shape == p2.shape
    m = mutate(c1, cfg, rng, refine_mode=True)
    assert m.shape == p1.shape

    before_fit, _, _ = evaluate(m, cfg)
    _, (after_fit, _, _) = local_search(m, cfg, rng=rng, iterations=100)
    assert after_fit >= before_fit


def test_ga_reproducibility_and_small_pop():
    cfg = ScheduleConfig.scaled(6, 7)
    s1, r1, _ = run_ga(cfg, pop_size=4, generations=10, rng=np.random.default_rng(123), verbose=False)
    s2, r2, _ = run_ga(cfg, pop_size=4, generations=10, rng=np.random.default_rng(123), verbose=False)
    assert np.array_equal(s1, s2)
    assert r1 == r2


def test_ga_finds_feasible_schedule():
    rng = np.random.default_rng(42)
    cfg = ScheduleConfig()
    _, (_, hard, _), _ = run_ga(cfg, pop_size=120, generations=300, rng=rng, verbose=False)
    assert hard == 0