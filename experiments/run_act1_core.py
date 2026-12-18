import argparse
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")  # Safe non-interactive backend for headless/VS Code script runs

import numpy as np
import pandas as pd

from agents.classical import bfs_shortest_path, value_iteration_core
from agents.drl_factory import build_drl_agent
from agents.tabular import TabularAgent
from configs.boards import BOARDS, BoardConfig
from configs.hyperparams import ACT1_BUDGETS, SEEDS, TABULAR_DEFAULTS
from envs.smart_dice_env import SmartDiceEnv
from envs.wrappers import EpisodeMetricsWrapper, OneHotObsWrapper
from utils.eval import EpisodeEvalAndStopCallback, detect_convergence, evaluate_agent
from utils.plotting import plot_act1_summary_bars, plot_q_vs_sarsa, plot_training_curves


def _make_env(board: BoardConfig, one_hot: bool = False) -> EpisodeMetricsWrapper:
    base = SmartDiceEnv(board.n_squares, board.snakes, board.ladders, mode="core", obs_mode="index")
    wrapped = OneHotObsWrapper(base) if one_hot else base
    return EpisodeMetricsWrapper(wrapped)


def run_tabular(
    board: BoardConfig,
    algo_key: str,
    label: str,
    seed: int,
    target_episodes: int,
    eval_every: int,
    ckpt_dir: Path,
    eps_override: dict[str, float] | None = None,
) -> tuple[dict, pd.DataFrame]:
    train_env = _make_env(board, one_hot=False)
    eval_env = SmartDiceEnv(board.n_squares, board.snakes, board.ladders, mode="core", obs_mode="index")

    params = {**TABULAR_DEFAULTS, **(eps_override or {})}
    agent = TabularAgent(
        n_states=board.n_squares,
        n_actions=6,
        algo=algo_key,
        seed=seed,
        **params,
    )

    eval_history: list[dict] = []

    def _on_eval(ep: int, ag: TabularAgent) -> None:
        stats = evaluate_agent(ag, eval_env, n_episodes=5)
        stats["episode"] = ep
        eval_history.append(stats)

    t0 = time.perf_counter()
    history = agent.train(
        train_env,
        n_episodes=target_episodes,
        eval_callback=_on_eval,
        eval_every=eval_every,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0

    if eps_override is None:
        agent.save(ckpt_dir / f"{board.name}_{algo_key}_seed{seed}.npy")

    final_eval = evaluate_agent(agent, eval_env, n_episodes=10)
    ep_conv = detect_convergence(eval_history, min_success_rate=1.0)

    ep_df = pd.DataFrame(history)
    ep_df["algo"] = label
    ep_df["seed"] = seed
    ep_df["board"] = board.name

    summary = {
        "board": board.name,
        "n_squares": board.n_squares,
        "algo": label,
        "seed": seed,
        "eval_moves": final_eval["avg_moves"],
        "eval_success_rate": final_eval["success_rate"],
        "eval_return": final_eval["avg_return"],
        "eval_invalid": final_eval["avg_invalid"],
        "episodes_trained": len(history),
        "episodes_to_converge": ep_conv,
        "wall_clock_sec": round(elapsed, 2),
    }
    return summary, ep_df


def run_drl(
    board: BoardConfig,
    algo_key: str,
    label: str,
    seed: int,
    target_episodes: int,
    max_timesteps: int,
    eval_every: int,
    ckpt_dir: Path,
) -> tuple[dict, pd.DataFrame]:
    train_env = _make_env(board, one_hot=True)
    eval_env = OneHotObsWrapper(
        SmartDiceEnv(board.n_squares, board.snakes, board.ladders, mode="core", obs_mode="index")
    )

    model = build_drl_agent(algo_key, train_env, seed=seed, verbose=0)
    cb = EpisodeEvalAndStopCallback(
        metrics_env=train_env,
        eval_env=eval_env,
        target_episodes=target_episodes,
        eval_every_episodes=eval_every,
        n_eval_episodes=5,
    )

    t0 = time.perf_counter()
    model.learn(total_timesteps=max_timesteps, callback=cb, progress_bar=False)
    elapsed = time.perf_counter() - t0

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(ckpt_dir / f"{board.name}_{algo_key}_seed{seed}"))

    final_eval = evaluate_agent(model, eval_env, n_episodes=10)
    ep_conv = detect_convergence(cb.eval_history, min_success_rate=1.0)

    ep_df = pd.DataFrame(train_env.history)
    ep_df["algo"] = label
    ep_df["seed"] = seed
    ep_df["board"] = board.name

    summary = {
        "board": board.name,
        "n_squares": board.n_squares,
        "algo": label,
        "seed": seed,
        "eval_moves": final_eval["avg_moves"],
        "eval_success_rate": final_eval["success_rate"],
        "eval_return": final_eval["avg_return"],
        "eval_invalid": final_eval["avg_invalid"],
        "episodes_trained": len(train_env.history),
        "episodes_to_converge": ep_conv,
        "wall_clock_sec": round(elapsed, 2),
    }
    return summary, ep_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Act 1 Core RL Benchmark (Boards 30/50/100).")
    parser.add_argument("--fast", action="store_true", help="Quick 1-seed smoke run with reduced budgets.")
    args = parser.parse_args()

    out_dir = Path("results/act1")
    fig_dir = out_dir / "figures"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [SEEDS[0]] if args.fast else SEEDS
    scale = 0.25 if args.fast else 1.0

    all_summaries: list[dict] = []

    for board_name in ("core_30", "core_50", "core_100"):
        board = BOARDS[board_name]
        cfg = ACT1_BUDGETS[board_name]
        target_eps = max(250, int(cfg["target_episodes"] * scale))
        max_steps = max(5_000, int(cfg["drl_max_timesteps"] * scale))
        eval_every = max(25, int(cfg["eval_every_episodes"] * scale))

        bfs = bfs_shortest_path(board.n_squares, board.snakes, board.ladders)
        vi = value_iteration_core(board.n_squares, board.snakes, board.ladders)

        print(f"\n================ {board_name} (N={board.n_squares}) ================")
        print(f"Baselines -> BFS: {bfs['min_moves']} moves (ret={bfs['total_reward']:.0f}) | VI: {vi['moves']} moves (ret={vi['total_reward']:.0f})")

        all_summaries.append({
            "board": board.name,
            "n_squares": board.n_squares,
            "algo": "BFS",
            "seed": 0,
            "eval_moves": bfs["min_moves"],
            "eval_success_rate": 1.0,
            "eval_return": bfs["total_reward"],
            "eval_invalid": 0.0,
            "episodes_trained": 0,
            "episodes_to_converge": 0,
            "wall_clock_sec": 0.0,
            "bfs_gap_moves": 0.0,
            "vi_gap_return": 0.0,
        })

        board_ep_dfs: list[pd.DataFrame] = []

        for seed in seeds:
            # 1. Tabular Q-Learning & SARSA
            for key, label in (("q_learning", "Q-Learning"), ("sarsa", "SARSA")):
                s, df = run_tabular(board, key, label, seed, target_eps, eval_every, ckpt_dir)
                s["bfs_gap_moves"] = s["eval_moves"] - bfs["min_moves"]
                s["vi_gap_return"] = vi["total_reward"] - s["eval_return"]
                all_summaries.append(s)
                board_ep_dfs.append(df)
                print(
                    f"  [{label:10s} | seed={seed:3d}] moves={s['eval_moves']:4.1f} | "
                    f"succ={s['eval_success_rate']*100:5.1f}% | ret={s['eval_return']:6.1f} | "
                    f"conv_ep={str(s['episodes_to_converge']):>5s} | {s['wall_clock_sec']:5.1f}s"
                )

            # 2. Core SB3 DRL: DQN, PPO, A2C
            for key, label in (("dqn", "DQN"), ("ppo", "PPO"), ("a2c", "A2C")):
                s, df = run_drl(board, key, label, seed, target_eps, max_steps, eval_every, ckpt_dir)
                s["bfs_gap_moves"] = s["eval_moves"] - bfs["min_moves"]
                s["vi_gap_return"] = vi["total_reward"] - s["eval_return"]
                all_summaries.append(s)
                board_ep_dfs.append(df)
                print(
                    f"  [{label:10s} | seed={seed:3d}] moves={s['eval_moves']:4.1f} | "
                    f"succ={s['eval_success_rate']*100:5.1f}% | ret={s['eval_return']:6.1f} | "
                    f"conv_ep={str(s['episodes_to_converge']):>5s} | {s['wall_clock_sec']:5.1f}s"
                )

        # High-epsilon (eps=0.25) Q-Learning vs SARSA cliff-safety comparison for Report Q9-Q10
        high_eps_dfs = []
        high_eps_cfg = {"eps_start": 0.25, "eps_end": 0.25, "eps_decay_frac": 1.0}
        for seed in seeds:
            for key, label in (("q_learning", "Q-Learning"), ("sarsa", "SARSA")):
                _, df_hi = run_tabular(
                    board, key, label, seed, target_eps, eval_every, ckpt_dir, eps_override=high_eps_cfg
                )
                high_eps_dfs.append(df_hi)

        ep_all = pd.concat(board_ep_dfs, ignore_index=True)
        high_eps_all = pd.concat(high_eps_dfs, ignore_index=True)
        ep_all.to_csv(out_dir / f"{board_name}_episodes.csv", index=False)

        win = max(15, target_eps // 40)
        plot_training_curves(
            ep_all, board_name, fig_dir,
            bfs_moves=bfs["min_moves"], vi_return=vi["total_reward"], window=win,
        )
        plot_q_vs_sarsa(ep_all, board_name, fig_dir, high_eps_df=high_eps_all, window=win)

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(out_dir / "act1_summary.csv", index=False)
    plot_act1_summary_bars(summary_df, fig_dir)

    print("\n================ Act 1 Aggregated Mean Summary ================")
    agg = (
        summary_df.groupby(["board", "algo"])[
            ["eval_moves", "eval_success_rate", "eval_return", "episodes_to_converge", "wall_clock_sec"]
        ]
        .mean()
        .round(2)
    )
    print(agg.to_string())
    print(f"\nSaved metrics & figures to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()