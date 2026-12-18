import time
from typing import Any, Callable
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class OneHotObsWrapper(gym.ObservationWrapper):
    """Converts a Discrete(K) observation space into a float32 one-hot vector."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Discrete), (
            "OneHotObsWrapper requires a Discrete observation space"
        )
        self._n = int(env.observation_space.n)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(self._n,), dtype=np.float32)

    def observation(self, obs: Any) -> np.ndarray:
        vec = np.zeros(self._n, dtype=np.float32)
        vec[int(obs)] = 1.0
        return vec

    def action_masks(self) -> np.ndarray:
        return self.env.unwrapped.action_masks()


class EpisodeMetricsWrapper(gym.Wrapper):
    """Records aligned per-episode metrics across tabular, SB3, sb3-contrib, and SBX."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.history: list[dict[str, Any]] = []
        self.global_step = 0
        self.episode_idx = 0
        self._ep_return = 0.0
        self._ep_moves = 0
        self._ep_invalid = 0
        self._start_time = time.perf_counter()

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._ep_return = 0.0
        self._ep_moves = 0
        self._ep_invalid = 0
        return obs, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.global_step += 1
        self._ep_moves += 1
        self._ep_return += float(reward)
        if info.get("invalid_move", False):
            self._ep_invalid += 1

        if terminated or truncated:
            self.episode_idx += 1
            winner = info.get("winner")
            success = int(terminated and winner != "opponent")
            record = {
                "episode": self.episode_idx,
                "global_step": self.global_step,
                "return": self._ep_return,
                "moves": self._ep_moves,
                "success": success,
                "invalid_moves": self._ep_invalid,
                "snakes_hit": info.get("snakes_hit", 0),
                "ladders_hit": info.get("ladders_hit", 0),
                "winner": winner,
                "wall_clock_sec": time.perf_counter() - self._start_time,
            }
            self.history.append(record)
            info["episode_metrics"] = record

        return obs, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return self.env.unwrapped.action_masks()


def make_mask_fn() -> Callable[[gym.Env], np.ndarray]:
    """Adapter function passed to sb3_contrib.common.wrappers.ActionMasker."""
    return lambda env: env.unwrapped.action_masks()