from copy import deepcopy
from typing import Any, Optional
import gymnasium as gym
from stable_baselines3 import A2C, DQN, PPO

from configs.hyperparams import DRL_DEFAULTS


def build_drl_agent(
    algo: str,
    env: gym.Env,
    seed: int = 0,
    overrides: Optional[dict[str, Any]] = None,
    verbose: int = 0,
) -> Any:
    """Creates a configured SB3 or sb3-contrib DRL model."""
    key = algo.lower()
    if key not in DRL_DEFAULTS:
        raise ValueError(f"Unknown DRL algorithm '{algo}'. Available: {list(DRL_DEFAULTS)}")

    kwargs = deepcopy(DRL_DEFAULTS[key])
    if overrides:
        kwargs.update(overrides)

    if key == "dqn":
        return DQN("MlpPolicy", env, seed=seed, device="cpu", verbose=verbose, **kwargs)
    if key == "ppo":
        return PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=verbose, **kwargs)
    if key == "a2c":
        return A2C("MlpPolicy", env, seed=seed, device="cpu", verbose=verbose, **kwargs)

    # Lazy imports for sb3-contrib specialists (Phase 4)
    if key == "qrdqn":
        from sb3_contrib import QRDQN
        return QRDQN("MlpPolicy", env, seed=seed, device="cpu", verbose=verbose, **kwargs)
    if key == "maskable_ppo":
        from sb3_contrib import MaskablePPO
        return MaskablePPO("MlpPolicy", env, seed=seed, device="cpu", verbose=verbose, **kwargs)
    if key == "recurrent_ppo":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO("MlpLstmPolicy", env, seed=seed, device="cpu", verbose=verbose, **kwargs)

    raise ValueError(f"Unhandled DRL algorithm '{algo}'")