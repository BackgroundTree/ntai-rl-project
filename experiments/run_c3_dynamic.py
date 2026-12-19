import argparse
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from agents.classical import bfs_shortest_path
from agents.drl_factory import build_drl_agent
from agents.tabular import TabularAgent
from configs.boards import generate_random_board
from configs.hyperparams import SEEDS, TABULAR_DEFAULTS
from configs.rewards import REWARD_PROFILES
from envs.smart_dice_env import SmartDiceEnv
from envs.wrappers import EpisodeMetricsWrapper
from utils.eval import evaluate_agent
from utils.plotting import plot_c3_dynamic


def build_heldout_boards(n_boards: int = 50, seed: int = 9999) -> list[tuple[dict[int, int], dict[int, int]]]:
    rng = np.random.default_rng(seed)
    return [generate_random_board(30, 3, 3, rng=rng) for _ in range(n_boards)]


def eval_on_heldout(agent, eval_boards, obs_mode: str, rewards: dict[str, float], recurrent: bool = False) -> dict:
    eval_env = SmartDiceEnv(
        n_squares=30,
        rewards=rewards,
        mode="dynamic",
        obs_mode=obs_mode,
        dynamic_boards=eval_boards,
    )
    eval_env._board_cursor = 0
    return evaluate_agent(agent, eval_env, n_episodes=len(eval_boards), seed=20_000, recurrent=recurrent)


def main() -> None:
    parser = argparse.ArgumentParser(description="Challenge 3: Dynamic Shuffled Boards Generalization.")
    parser.add_argument("--fast", action="store_true", help="1-seed fast smoke run.")
    args = parser.parse_args()

    out_dir = Path("results/c3")
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    rewards = REWARD_PROFILES["time_optimal"]
    seeds = [SEEDS[0]] if args.fast else SEEDS
    n_eval_boards = 25 if args.fast else 50
    q_episodes = 2000 if args.fast else 6000
    drl_steps = 25_000 if args.fast else 100_000

    eval_boards = build_heldout_boards(n_boards=n_eval_boards, seed=9999)

    # Exact per-board BFS ground truth across the unseen evaluation set
    bfs_res = [bfs_shortest_path(30, s, l, rewards=rewards) for s, l in eval_boards]
    bfs_moves = float(np.mean([r["min_moves"] for r in bfs_res]))
    bfs_ret = float(np.mean([r["total_reward"] for r in bfs_res]))

    print(f"\n================ C3 Dynamic Boards (N=30, {n_eval_boards} Unseen Eval Boards) ================")
    print(f"Exact BFS Mean -> moves={bfs_moves:.2f} | ret={bfs_ret:.2f}")

    rows: list[dict] = [{
        "algo": "BFS",
        "obs_mode": "oracle",
        "seed": 0,
        "eval_moves": bfs_moves,
        "eval_success_rate": 1.0,
        "eval_return": bfs_ret,
        "eval_snakes": 0.0,
        "eval_ladders": np.nan,
        "bfs_gap_moves": 0.0,
        "wall_clock_sec": 0.0,
    }]

    for seed in seeds:
        # 1. Tabular Q-Learning (only sees square index -> cannot see shuffled jumps)
        tr_q = EpisodeMetricsWrapper(
            SmartDiceEnv(30, rewards=rewards, mode="dynamic", obs_mode="index", n_snakes=3, n_ladders=3)
        )
        q_agent = TabularAgent(30, 6, algo="q_learning", seed=seed, **TABULAR_DEFAULTS)
        t0 = time.perf_counter()
        q_agent.train(tr_q, n_episodes=q_episodes, seed=seed)
        q_sec = time.perf_counter() - t0
        q_ev = eval_on_heldout(q_agent, eval_boards, obs_mode="index", rewards=rewards)
        rows.append({
            "algo": "Q-Learning",
            "obs_mode": "index",
            "seed": seed,
            "eval_moves": q_ev["avg_moves"],
            "eval_success_rate": q_ev["success_rate"],
            "eval_return": q_ev["avg_return"],
            "eval_snakes": q_ev["avg_snakes"],
            "eval_ladders": q_ev["avg_ladders"],
            "bfs_gap_moves": q_ev["avg_moves"] - bfs_moves,
            "wall_clock_sec": round(q_sec, 2),
        })
        print(
            f"  [Q-Learning   | seed={seed:3d}] succ={q_ev['success_rate']*100:5.1f}% | "
            f"moves={q_ev['avg_moves']:5.2f} | ret={q_ev['avg_return']:6.2f} | {q_sec:5.1f}s"
        )

        # 2. DQN (Full board jump map)
        tr_dqn = EpisodeMetricsWrapper(
            SmartDiceEnv(30, rewards=rewards, mode="dynamic", obs_mode="full", n_snakes=3, n_ladders=3)
        )
        dqn = build_drl_agent(
            "dqn",
            tr_dqn,
            seed=seed,
            overrides={"gradient_steps": 1, "buffer_size": 50_000, "exploration_fraction": 0.35},
        )
        t0 = time.perf_counter()
        dqn.learn(total_timesteps=drl_steps, progress_bar=False)
        dqn_sec = time.perf_counter() - t0
        dqn_ev = eval_on_heldout(dqn, eval_boards, obs_mode="full", rewards=rewards)
        rows.append({
            "algo": "DQN (Full)",
            "obs_mode": "full",
            "seed": seed,
            "eval_moves": dqn_ev["avg_moves"],
            "eval_success_rate": dqn_ev["success_rate"],
            "eval_return": dqn_ev["avg_return"],
            "eval_snakes": dqn_ev["avg_snakes"],
            "eval_ladders": dqn_ev["avg_ladders"],
            "bfs_gap_moves": dqn_ev["avg_moves"] - bfs_moves,
            "wall_clock_sec": round(dqn_sec, 2),
        })
        print(
            f"  [DQN (Full)   | seed={seed:3d}] succ={dqn_ev['success_rate']*100:5.1f}% | "
            f"moves={dqn_ev['avg_moves']:5.2f} | ret={dqn_ev['avg_return']:6.2f} | {dqn_sec:5.1f}s"
        )

        # 3. PPO (Full board jump map)
        tr_ppo = EpisodeMetricsWrapper(
            SmartDiceEnv(30, rewards=rewards, mode="dynamic", obs_mode="full", n_snakes=3, n_ladders=3)
        )
        ppo = build_drl_agent(
            "ppo",
            tr_ppo,
            seed=seed,
            overrides={"policy_kwargs": {"net_arch": [128, 128]}, "n_steps": 512, "ent_coef": 0.02},
        )
        t0 = time.perf_counter()
        ppo.learn(total_timesteps=drl_steps, progress_bar=False)
        ppo_sec = time.perf_counter() - t0
        ppo_ev = eval_on_heldout(ppo, eval_boards, obs_mode="full", rewards=rewards)
        rows.append({
            "algo": "PPO (Full)",
            "obs_mode": "full",
            "seed": seed,
            "eval_moves": ppo_ev["avg_moves"],
            "eval_success_rate": ppo_ev["success_rate"],
            "eval_return": ppo_ev["avg_return"],
            "eval_snakes": ppo_ev["avg_snakes"],
            "eval_ladders": ppo_ev["avg_ladders"],
            "bfs_gap_moves": ppo_ev["avg_moves"] - bfs_moves,
            "wall_clock_sec": round(ppo_sec, 2),
        })
        print(
            f"  [PPO (Full)   | seed={seed:3d}] succ={ppo_ev['success_rate']*100:5.1f}% | "
            f"moves={ppo_ev['avg_moves']:5.2f} | ret={ppo_ev['avg_return']:6.2f} | {ppo_sec:5.1f}s"
        )

        # 4. RecurrentPPO (Partial local 6-square lookahead + LSTM memory)
        tr_rppo = EpisodeMetricsWrapper(
            SmartDiceEnv(30, rewards=rewards, mode="dynamic", obs_mode="partial", n_snakes=3, n_ladders=3)
        )
        rppo = build_drl_agent(
            "recurrent_ppo",
            tr_rppo,
            seed=seed,
            overrides={"n_steps": 512, "batch_size": 64, "ent_coef": 0.02},
        )
        t0 = time.perf_counter()
        rppo.learn(total_timesteps=drl_steps, progress_bar=False)
        rppo_sec = time.perf_counter() - t0
        rppo_ev = eval_on_heldout(rppo, eval_boards, obs_mode="partial", rewards=rewards, recurrent=True)
        rows.append({
            "algo": "RecurrentPPO",
            "obs_mode": "partial",
            "seed": seed,
            "eval_moves": rppo_ev["avg_moves"],
            "eval_success_rate": rppo_ev["success_rate"],
            "eval_return": rppo_ev["avg_return"],
            "eval_snakes": rppo_ev["avg_snakes"],
            "eval_ladders": rppo_ev["avg_ladders"],
            "bfs_gap_moves": rppo_ev["avg_moves"] - bfs_moves,
            "wall_clock_sec": round(rppo_sec, 2),
        })
        print(
            f"  [RecurrentPPO | seed={seed:3d}] succ={rppo_ev['success_rate']*100:5.1f}% | "
            f"moves={rppo_ev['avg_moves']:5.2f} | ret={rppo_ev['avg_return']:6.2f} | {rppo_sec:5.1f}s"
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "c3_dynamic_summary.csv", index=False)
    plot_c3_dynamic(df, fig_dir)

    print("\n=== C3 Dynamic Boards Mean Summary (Unseen Test Set) ===")
    print(
        df.groupby("algo")[
            ["eval_success_rate", "eval_moves", "eval_return", "eval_snakes", "bfs_gap_moves", "wall_clock_sec"]
        ].mean().round(2).to_string()
    )
    print(f"\nSaved C3 outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()