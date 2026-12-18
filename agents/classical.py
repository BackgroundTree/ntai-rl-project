from collections import deque
from typing import Any, Optional
import numpy as np

from configs.rewards import DEFAULT_REWARDS
from envs.smart_dice_env import decode_stochastic_state, encode_stochastic_state


def _apply_step(
    pos: int,
    roll: int,
    n_squares: int,
    snakes: dict[int, int],
    ladders: dict[int, int],
    rewards: dict[str, float],
    use_shield: bool = False,
) -> tuple[int, float, str]:
    target = pos + roll
    if target > n_squares:
        return pos, rewards["invalid"], "invalid"
    if target == n_squares:
        return target, rewards["goal"], "goal"
    if target in ladders:
        return ladders[target], rewards["ladder"], "ladder"
    if target in snakes:
        if use_shield:
            return target, rewards["normal"], "shield_block"
        return snakes[target], rewards["snake"], "snake"
    return target, rewards["normal"], "normal"


def bfs_shortest_path(
    n_squares: int,
    snakes: dict[int, int],
    ladders: dict[int, int],
    rewards: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """Unweighted BFS finding the minimum-roll path from 1 to N."""
    r_cfg = {**DEFAULT_REWARDS, **(rewards or {})}
    queue = deque([1])
    parent: dict[int, Optional[tuple[int, int, str, float]]] = {1: None}

    while queue:
        pos = queue.popleft()
        if pos == n_squares:
            break
        for roll in range(1, 7):
            nxt, rew, event = _apply_step(pos, roll, n_squares, snakes, ladders, r_cfg)
            if nxt == pos or nxt in parent:
                continue
            parent[nxt] = (pos, roll, event, rew)
            queue.append(nxt)

    if n_squares not in parent:
        raise ValueError("Goal square N is unreachable!")

    path = []
    cur = n_squares
    total_reward = 0.0
    while parent[cur] is not None:
        prev, roll, event, rew = parent[cur]  # type: ignore[misc]
        path.append((prev, roll, cur, event, rew))
        total_reward += rew
        cur = prev
    path.reverse()

    return {
        "min_moves": len(path),
        "total_reward": float(total_reward),
        "path": path,
    }


def value_iteration_core(
    n_squares: int,
    snakes: dict[int, int],
    ladders: dict[int, int],
    rewards: Optional[dict[str, float]] = None,
    gamma: float = 0.99,
    theta: float = 1e-7,
    max_iter: int = 10_000,
    max_rollout_steps: Optional[int] = None,
) -> dict[str, Any]:
    """Exact discounted-return DP solver for deterministic core/C5/C6 boards."""
    r_cfg = {**DEFAULT_REWARDS, **(rewards or {})}
    V = np.zeros(n_squares, dtype=np.float64)
    Q = np.zeros((n_squares, 6), dtype=np.float64)

    for _ in range(max_iter):
        delta = 0.0
        for pos in range(1, n_squares):  # terminal N stays V[N-1] = 0
            s = pos - 1
            for act in range(6):
                nxt, rew, _ = _apply_step(pos, act + 1, n_squares, snakes, ladders, r_cfg)
                fut = 0.0 if nxt == n_squares else V[nxt - 1]
                Q[s, act] = rew + gamma * fut
            best = float(np.max(Q[s]))
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        if delta < theta:
            break

    policy = np.argmax(Q, axis=1)

    # Roll out greedy policy (bounded to safely detect reward-hacking cycles in C6)
    cap = max_rollout_steps or 3 * n_squares
    pos = 1
    total_reward = 0.0
    path = []
    reached_goal = False
    for _ in range(cap):
        roll = int(policy[pos - 1]) + 1
        nxt, rew, event = _apply_step(pos, roll, n_squares, snakes, ladders, r_cfg)
        path.append((pos, roll, nxt, event, rew))
        total_reward += rew
        pos = nxt
        if pos == n_squares:
            reached_goal = True
            break

    return {
        "V": V,
        "Q": Q,
        "policy": policy,
        "reached_goal": reached_goal,
        "moves": len(path),
        "total_reward": float(total_reward),
        "path": path,
    }


def value_iteration_stochastic(
    n_squares: int,
    snakes: dict[int, int],
    ladders: dict[int, int],
    rewards: Optional[dict[str, float]] = None,
    mode: str = "stochastic",
    gamma: float = 0.99,
    theta: float = 1e-7,
    max_iter: int = 10_000,
) -> dict[str, Any]:
    """Exact discounted-return DP solver for C1 ('stochastic') and C2 ('shield')."""
    assert mode in {"stochastic", "shield"}
    r_cfg = {**DEFAULT_REWARDS, **(rewards or {})}
    n_states = 12 * n_squares
    V = np.zeros(n_states, dtype=np.float64)
    Q = np.zeros((n_states, 2), dtype=np.float64)

    for _ in range(max_iter):
        delta = 0.0
        for s in range(n_states):
            pos, roll, flag = decode_stochastic_state(s)
            if pos == n_squares:
                continue

            # Action 0: KEEP / MOVE
            nxt0, r0, _ = _apply_step(pos, roll, n_squares, snakes, ladders, r_cfg)
            if nxt0 == n_squares:
                Q[s, 0] = r0
            else:
                next_flag = 1 if mode == "stochastic" else flag
                avg_v = np.mean([V[encode_stochastic_state(nxt0, rn, next_flag, n_squares)] for rn in range(1, 7)])
                Q[s, 0] = r0 + gamma * float(avg_v)

            # Action 1: REROLL (C1) or USE_SHIELD (C2)
            if mode == "stochastic":
                if flag == 1:
                    avg_v = np.mean([V[encode_stochastic_state(pos, rn, 0, n_squares)] for rn in range(1, 7)])
                    Q[s, 1] = gamma * float(avg_v)
                else:
                    Q[s, 1] = r_cfg["invalid"] + gamma * V[s]
            else:  # shield
                if flag == 1:
                    if pos + roll > n_squares:
                        Q[s, 1] = r_cfg["invalid"] + gamma * V[s]
                    else:
                        nxt1, r1, _ = _apply_step(
                            pos, roll, n_squares, snakes, ladders, r_cfg, use_shield=True
                        )
                        if nxt1 == n_squares:
                            Q[s, 1] = r1
                        else:
                            avg_v = np.mean([V[encode_stochastic_state(nxt1, rn, 0, n_squares)] for rn in range(1, 7)])
                            Q[s, 1] = r1 + gamma * float(avg_v)
                else:
                    Q[s, 1] = r_cfg["invalid"] + gamma * V[s]

            best = float(np.max(Q[s]))
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        if delta < theta:
            break

    policy = np.argmax(Q, axis=1)
    # Expected return from square 1 averaged over initial d6 roll (flag=1)
    start_value = float(
        np.mean([V[encode_stochastic_state(1, rn, 1, n_squares)] for rn in range(1, 7)])
    )
    return {"V": V, "Q": Q, "policy": policy, "start_value": start_value}