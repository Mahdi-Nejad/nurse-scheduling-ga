OFF = 0
MORNING = 1
EVENING = 2
NIGHT = 3

NUM_NURSES = 10
NUM_DAYS = 14

SENIORS = {0, 1, 2, 3, 4}

MIN_STAFF = {
    MORNING: 2,
    EVENING: 2,
    NIGHT: 2,
}

MAX_CONSECUTIVE_DAYS = 5

# {nurse_id: [requested_days_off]}
OFF_REQUESTS = {
    0: [2, 3],
    4: [6, 7],
    8: [12],
}

HARD_WEIGHT = 100
SOFT_WEIGHT = 5