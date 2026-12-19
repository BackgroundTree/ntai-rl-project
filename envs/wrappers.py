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

class CompactFeatureObsWrapper(gym.ObservationWrapper):
    """
    Fixed 14-dim local-lookahead representation for scaling DRL to large boards (N=100..500):
      - [0]:    pos / N
      - [1]:    min(1.0, (N - pos) / 6.0)  (endgame proximity)
      - [2:8]:  valid_move flag for rolls 1..6 (1.0 if pos + r <= N else 0.0)
      - [8:14]: clipped signed jump progress for rolls 1..6 in [-1, 1] (+1.0 on goal, -1.0 on overshoot)
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(14,), dtype=np.float32)

    def observation(self, obs: Any) -> np.ndarray:
        base = self.env.unwrapped
        n = base.n_squares
        pos = base.pos

        feats = np.zeros(14, dtype=np.float32)
        feats[0] = float(pos) / float(n)
        feats[1] = min(1.0, float(n - pos) / 6.0)

        for idx, roll in enumerate(range(1, 7)):
            target = pos + roll
            if target > n:
                feats[2 + idx] = 0.0
                feats[8 + idx] = -1.0
            else:
                feats[2 + idx] = 1.0
                if target == n:
                    feats[8 + idx] = 1.0
                else:
                    landing = base.ladders.get(target, base.snakes.get(target, target))
                    feats[8 + idx] = float(np.clip((landing - pos) / 25.0, -1.0, 1.0))

        return feats

    def action_masks(self) -> np.ndarray:
        return self.env.unwrapped.action_masks()

class StochasticFeatureWrapper(gym.ObservationWrapper):
    """
    10-dim structured observation for C1 ('stochastic') and C2 ('shield'):
      [0]: pos / N
      [1]: current_roll / 6.0
      [2]: resource_flag (can_reroll in C1, shield_left in C2)
      [3]: 1.0 if pos + roll > N else 0.0 (overshoot)
      [4]: 1.0 if pos + roll == N else 0.0 (goal)
      [5]: 1.0 if (pos + roll) in ladders else 0.0
      [6]: 1.0 if (pos + roll) in snakes else 0.0
      [7]: clipped signed jump delta of current roll in [-1, 1]
      [8]: fraction of d6 rolls (1..6) from pos landing on a ladder
      [9]: fraction of d6 rolls (1..6) from pos landing on a snake
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(10,), dtype=np.float32)

    def observation(self, obs: Any) -> np.ndarray:
        base = self.env.unwrapped
        n = base.n_squares
        pos = base.pos
        roll = base.current_roll
        flag = base.can_reroll if base.mode == "stochastic" else base.shield_left
        target = pos + roll

        feats = np.zeros(10, dtype=np.float32)
        feats[0] = float(pos) / float(n)
        feats[1] = float(roll) / 6.0
        feats[2] = float(flag)

        if target > n:
            feats[3] = 1.0
            feats[7] = -1.0
        elif target == n:
            feats[4] = 1.0
            feats[7] = 1.0
        else:
            if target in base.ladders:
                feats[5] = 1.0
                landing = base.ladders[target]
            elif target in base.snakes:
                feats[6] = 1.0
                landing = base.snakes[target]
            else:
                landing = target
            feats[7] = float(np.clip((landing - pos) / 25.0, -1.0, 1.0))

        l_cnt = sum(1 for r in range(1, 7) if (pos + r) in base.ladders)
        s_cnt = sum(1 for r in range(1, 7) if (pos + r) in base.snakes)
        feats[8] = l_cnt / 6.0
        feats[9] = s_cnt / 6.0
        return feats

    def action_masks(self) -> np.ndarray:
        return self.env.unwrapped.action_masks()
    