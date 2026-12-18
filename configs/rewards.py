from copy import deepcopy

DEFAULT_REWARDS: dict[str, float] = {
    "goal": 100.0,
    "ladder": 20.0,
    "normal": -1.0,
    "snake": -20.0,
    "invalid": -10.0,
    "loss": -100.0,
}

REWARD_PROFILES: dict[str, dict[str, float]] = {
    "pdf_default": deepcopy(DEFAULT_REWARDS),
    "time_optimal": {
        "goal": 100.0,
        "ladder": -1.0,
        "normal": -1.0,
        "snake": -1.0,
        "invalid": -10.0,
        "loss": -100.0,
    },
    "bloated_ladder": {
        "goal": 100.0,
        "ladder": 50.0,
        "normal": -1.0,
        "snake": -5.0,
        "invalid": -10.0,
        "loss": -100.0,
    },
    "sparse_goal": {
        "goal": 100.0,
        "ladder": 0.0,
        "normal": 0.0,
        "snake": 0.0,
        "invalid": -1.0,
        "loss": -100.0,
    },
}