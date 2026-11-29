from dataclasses import dataclass, field

OFF = 0
MORNING = 1
EVENING = 2
NIGHT = 3


@dataclass
class ScheduleConfig:
    num_nurses: int = 10
    num_days: int = 14
    seniors: set = field(default_factory=lambda: {0, 1, 2, 3, 4})
    min_staff: dict = field(default_factory=lambda: {
        MORNING: 2,
        EVENING: 2,
        NIGHT: 2,
    })
    max_consecutive_days: int = 5
    max_consecutive_nights: int = 3
    off_requests: dict = field(default_factory=lambda: {
        0: [2, 3],
        4: [6, 7],
        8: [12],
    })

    @classmethod
    def scaled(cls, num_nurses: int, num_days: int):
        """Auto-generate a feasible config for configurable hospital scales."""
        if num_nurses < 6:
            raise ValueError("num_nurses must be at least 6 for a feasible 3-shift schedule.")
        if num_days < 1:
            raise ValueError("num_days must be at least 1.")

        seniors = set(range(num_nurses // 2))
        per_shift = max(1, num_nurses // 5)

        off_requests = {}
        for i, n in enumerate(range(0, num_nurses, 3)):
            d1 = (i * 4 + 2) % num_days
            days = [d1]
            if num_days >= 14 and i % 2 == 0 and d1 + 1 < num_days:
                days.append(d1 + 1)
            off_requests[n] = days

        return cls(
            num_nurses=num_nurses,
            num_days=num_days,
            seniors=seniors,
            min_staff={MORNING: per_shift, EVENING: per_shift, NIGHT: per_shift},
            off_requests=off_requests,
        )