from pathlib import Path
from typing import Any, Callable, Optional
import numpy as np


class TabularAgent:
    """Tabular TD agent supporting Q-Learning (off-policy) and SARSA (on-policy)."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        algo: str = "q_learning",
        alpha: float = 0.15,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_frac: float = 0.65,
        seed: int = 0,
    ) -> None:
        if algo not in {"q_learning", "sarsa"}:
            raise ValueError(f"Unsupported tabular algo '{algo}'")
        self.algo = algo
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_frac = eps_decay_frac
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((n_states, n_actions), dtype=np.float64)
        self.current_eps = eps_start

    def _epsilon_for_episode(self, ep: int, total_episodes: int) -> float:
        decay_eps = max(1, int(total_episodes * self.eps_decay_frac))
        frac = min(1.0, ep / decay_eps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def _select_action(self, state: int, eps: float) -> int:
        if self.rng.random() < eps:
            return int(self.rng.integers(0, self.n_actions))
        q_vals = self.q_table[state]
        best = np.flatnonzero(q_vals == np.max(q_vals))
        return int(self.rng.choice(best))

    def predict(self, obs: Any, deterministic: bool = True) -> tuple[int, None]:
        """SB3-compatible prediction interface."""
        state = int(obs)
        if deterministic:
            return int(np.argmax(self.q_table[state])), None
        return self._select_action(state, self.current_eps), None

    def train(
        self,
        env: Any,
        n_episodes: int,
        eval_callback: Optional[Callable[[int, "TabularAgent"], None]] = None,
        eval_every: int = 50,
        seed: int = 0,
    ) -> list[dict[str, Any]]:
        for ep in range(1, n_episodes + 1):
            self.current_eps = self._epsilon_for_episode(ep - 1, n_episodes)
            obs, _ = env.reset(seed=seed + ep)
            state = int(obs)
            action = self._select_action(state, self.current_eps)
            done = False

            while not done:
                next_obs, reward, terminated, truncated, _ = env.step(action)
                next_state = int(next_obs)
                done = terminated or truncated

                if self.algo == "q_learning":
                    target = reward if terminated else reward + self.gamma * float(np.max(self.q_table[next_state]))
                    self.q_table[state, action] += self.alpha * (target - self.q_table[state, action])
                    state = next_state
                    if not done:
                        action = self._select_action(state, self.current_eps)
                else:  # SARSA
                    next_action = self._select_action(next_state, self.current_eps)
                    target = reward if terminated else reward + self.gamma * float(self.q_table[next_state, next_action])
                    self.q_table[state, action] += self.alpha * (target - self.q_table[state, action])
                    state = next_state
                    action = next_action

            if eval_callback is not None and (ep % eval_every == 0 or ep == n_episodes):
                eval_callback(ep, self)

        return list(env.history)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.q_table)

    def load(self, path: Path) -> None:
        self.q_table = np.load(path)