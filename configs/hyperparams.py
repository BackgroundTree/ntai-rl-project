from typing import Any

SEEDS: list[int] = [0, 42, 123]

ACT1_BUDGETS: dict[str, dict[str, int]] = {
    "core_30":  {"target_episodes": 2000, "drl_max_timesteps": 20_000,  "eval_every_episodes": 10},
    "core_50":  {"target_episodes": 3500, "drl_max_timesteps": 45_000,  "eval_every_episodes": 15},
    "core_100": {"target_episodes": 5000, "drl_max_timesteps": 100_000, "eval_every_episodes": 20},
}

TABULAR_DEFAULTS: dict[str, Any] = {
    "alpha": 0.15,
    "gamma": 0.99,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_frac": 0.65,
}

DRL_DEFAULTS: dict[str, dict[str, Any]] = {
    "dqn": {
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "buffer_size": 30_000,
        "learning_starts": 200,
        "batch_size": 64,
        "train_freq": 4,
        "gradient_steps": 2,
        "target_update_interval": 250,
        "exploration_fraction": 0.25,
        "exploration_final_eps": 0.05,
        "policy_kwargs": {"net_arch": [128, 128]},
    },
    "ppo": {
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 10,
        "clip_range": 0.2,
        "ent_coef": 0.02,
        "policy_kwargs": {"net_arch": [64, 64]},
    },
    "a2c": {
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "n_steps": 16,
        "ent_coef": 0.02,
        "policy_kwargs": {"net_arch": [64, 64]},
    },
    # Specialist defaults pre-wired for Phase 4
    "qrdqn": {
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "buffer_size": 50_000,
        "learning_starts": 500,
        "batch_size": 64,
        "target_update_interval": 500,
        "exploration_fraction": 0.30,
        "exploration_final_eps": 0.05,
        "policy_kwargs": {"n_quantiles": 50, "net_arch": [128, 128]},
    },
    "maskable_ppo": {
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 10,
        "clip_range": 0.2,
        "ent_coef": 0.02,
        "policy_kwargs": {"net_arch": [64, 64]},
    },
    "recurrent_ppo": {
        "learning_rate": 5e-4,
        "gamma": 0.99,
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 10,
        "ent_coef": 0.02,
    },
}