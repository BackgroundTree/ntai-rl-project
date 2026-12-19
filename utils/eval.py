from typing import Any, Optional
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def evaluate_agent(
    agent: Any,
    env: Any,
    n_episodes: int = 10,
    seed: int = 10_000,
    use_action_masks: bool = False,
    recurrent: bool = False,
) -> dict[str, Any]:
    """Evaluates a trained policy greedily (deterministic=True) on separate games."""
    returns: list[float] = []
    moves_list: list[int] = []
    successes: list[int] = []
    invalid_list: list[int] = []
    snakes_list: list[int] = []
    ladders_list: list[int] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_ret = 0.0
        ep_moves = 0
        ep_invalid = 0
        lstm_states = None
        episode_start = np.ones((1,), dtype=bool)
        info: dict[str, Any] = {}

        while not done:
            if use_action_masks:
                masks = env.unwrapped.action_masks()
                action, _ = agent.predict(obs, deterministic=True, action_masks=masks)
            elif recurrent:
                action, lstm_states = agent.predict(
                    obs, state=lstm_states, episode_start=episode_start, deterministic=True
                )
                episode_start = np.zeros((1,), dtype=bool)
            else:
                action, _ = agent.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(int(np.asarray(action).item()))
            ep_ret += float(reward)
            ep_moves += 1
            if info.get("invalid_move", False):
                ep_invalid += 1
            done = terminated or truncated

        winner = info.get("winner")
        successes.append(int(terminated and winner != "opponent"))
        returns.append(ep_ret)
        moves_list.append(ep_moves)
        invalid_list.append(ep_invalid)
        snakes_list.append(int(info.get("snakes_hit", 0)))
        ladders_list.append(int(info.get("ladders_hit", 0)))

    return {
        "avg_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "avg_moves": float(np.mean(moves_list)),
        "success_rate": float(np.mean(successes)),
        "avg_invalid": float(np.mean(invalid_list)),
        "avg_snakes": float(np.mean(snakes_list)),
        "avg_ladders": float(np.mean(ladders_list)),
    }


def detect_convergence(
    eval_history: list[dict[str, Any]],
    min_success_rate: float = 0.95,
    consecutive: int = 3,
    rel_tol: float = 0.05,
) -> Optional[int]:
    """
    Convergence criterion:
      First eval checkpoint where for `consecutive` checkpoints in a row:
        1) greedy success_rate >= min_success_rate, AND
        2) greedy avg_return is within +/- max(5.0, rel_tol * |final_plateau|)
           of the mean return over the final 3 checkpoints.
    """
    if len(eval_history) < consecutive:
        return None

    returns = np.array([e["avg_return"] for e in eval_history], dtype=np.float64)
    successes = np.array([e["success_rate"] for e in eval_history], dtype=np.float64)
    final_plateau = float(np.mean(returns[-consecutive:]))
    tol = max(5.0, rel_tol * abs(final_plateau))

    for i in range(len(eval_history) - consecutive + 1):
        window_ok = True
        for j in range(i, i + consecutive):
            if successes[j] < min_success_rate or abs(returns[j] - final_plateau) > tol:
                window_ok = False
                break
        if window_ok:
            return int(eval_history[i]["episode"])
    return None


class EpisodeEvalAndStopCallback(BaseCallback):
    """
    Synchronizes SB3 training with episode counts:
      - Runs periodic greedy evaluation every `eval_every_episodes`.
      - Stops training cleanly once `target_episodes` is reached.
    """

    def __init__(
        self,
        metrics_env: Any,
        eval_env: Any,
        target_episodes: int,
        eval_every_episodes: int = 50,
        n_eval_episodes: int = 5,
        use_action_masks: bool = False,
        recurrent: bool = False,
    ) -> None:
        super().__init__(verbose=0)
        self.metrics_env = metrics_env
        self.eval_env = eval_env
        self.target_episodes = target_episodes
        self.eval_every_episodes = eval_every_episodes
        self.n_eval_episodes = n_eval_episodes
        self.use_action_masks = use_action_masks
        self.recurrent = recurrent
        self.eval_history: list[dict[str, Any]] = []
        self._last_ep = 0

    def _run_eval(self, ep: int) -> None:
        stats = evaluate_agent(
            self.model,
            self.eval_env,
            n_episodes=self.n_eval_episodes,
            use_action_masks=self.use_action_masks,
            recurrent=self.recurrent,
        )
        stats["episode"] = ep
        stats["global_step"] = self.num_timesteps
        self.eval_history.append(stats)

    def _on_step(self) -> bool:
        ep = self.metrics_env.episode_idx
        if ep > self._last_ep:
            self._last_ep = ep
            if ep % self.eval_every_episodes == 0 or ep >= self.target_episodes:
                self._run_eval(ep)
            if ep >= self.target_episodes:
                return False
        return True

    def _on_training_end(self) -> None:
        ep = self.metrics_env.episode_idx
        if ep > 0 and (not self.eval_history or self.eval_history[-1]["episode"] != ep):
            self._run_eval(ep)