import argparse
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from agents.classical import bfs_shortest_path, value_iteration_core
from agents.drl_factory import build_drl_agent
from agents.tabular import TabularAgent
from configs.boards import BOARDS, BoardConfig
from configs.hyperparams import SEEDS, TABULAR_DEFAULTS
from configs.rewards import REWARD_PROFILES
from envs.smart_dice_env import SmartDiceEnv
from envs.wrappers import EpisodeMetricsWrapper, OneHotObsWrapper
from utils.eval import EpisodeEvalAndStopCallback, detect_convergence, evaluate_agent
from utils.plotting import plot_c6_reward_ablation, plot_c6_reward_hacking


def _make_env(board: BoardConfig, rewards: dict[str, float], one_hot: bool) -> SmartDiceEnv | OneHotObsWrapper:
    base = SmartDiceEnv(
        board.n_squares, board.snakes, board.ladders, rewards=rewards, mode="core", obs_mode="index"
    )
    return OneHotObsWrapper(base) if one_hot else base


def trace_policy_visits(agent, env, n_squares: int) -> np.ndarray:
    """Runs one greedy rollout and counts visits to each square 1..N."""
    visits = np.zeros(n_squares, dtype=np.int32)
    obs, _ = env.reset(seed=999)
    visits[env.unwrapped.pos - 1] += 1
    done = False
    while not done:
        action, _ = agent.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(int(action))
        visits[env.unwrapped.pos - 1] += 1
        done = terminated or truncated
    return visits


def _run_pair(
    board: BoardConfig,
    profile_name: str,
    seeds: list[int],
    target_eps: int,
    max_steps: int,
    eval_every: int,
    record_visits: bool = False,
) -> tuple[list[dict], list[pd.DataFrame], list[dict]]:
    rewards = REWARD_PROFILES[profile_name]
    bfs = bfs_shortest_path(board.n_squares, board.snakes, board.ladders, rewards=rewards)
    summary_rows: list[dict] = []
    ep_dfs: list[pd.DataFrame] = []
    visit_rows: list[dict] = []

    for seed in seeds:
        # 1. Tabular Q-Learning
        tr_q = EpisodeMetricsWrapper(_make_env(board, rewards, one_hot=False))
        ev_q = _make_env(board, rewards, one_hot=False)
        q_agent = TabularAgent(board.n_squares, 6, algo="q_learning", seed=seed, **TABULAR_DEFAULTS)

        q_hist: list[dict] = []

        def _on_q_eval(ep: int, ag: TabularAgent) -> None:
            st = evaluate_agent(ag, ev_q, n_episodes=1)
            st["episode"] = ep
            q_hist.append(st)

        t0 = time.perf_counter()
        q_eps = q_agent.train(tr_q, n_episodes=target_eps, eval_callback=_on_q_eval, eval_every=eval_every, seed=seed)
        q_sec = time.perf_counter() - t0
        q_final = evaluate_agent(q_agent, ev_q, n_episodes=1)
        q_conv = detect_convergence(q_hist, min_success_rate=1.0)

        q_df = pd.DataFrame(q_eps)
        q_df["algo"] = "Q-Learning"
        q_df["profile"] = profile_name
        q_df["seed"] = seed
        ep_dfs.append(q_df)

        summary_rows.append({
            "board": board.name,
            "profile": profile_name,
            "algo": "Q-Learning",
            "seed": seed,
            "eval_moves": q_final["avg_moves"],
            "eval_success_rate": q_final["success_rate"],
            "eval_return": q_final["avg_return"],
            "eval_ladders": q_final["avg_ladders"],
            "eval_snakes": q_final["avg_snakes"],
            "bfs_gap_moves": q_final["avg_moves"] - bfs["min_moves"],
            "episodes_to_converge": q_conv,
            "wall_clock_sec": round(q_sec, 2),
        })
        print(
            f"  [{profile_name:14s} | Q-Learning | seed={seed:3d}] "
            f"moves={q_final['avg_moves']:5.1f} | succ={q_final['success_rate']*100:5.1f}% | "
            f"ret={q_final['avg_return']:7.1f} | L={q_final['avg_ladders']:4.1f} S={q_final['avg_snakes']:4.1f}"
        )

        if record_visits:
            counts = trace_policy_visits(q_agent, ev_q, board.n_squares)
            for sq_idx, cnt in enumerate(counts, start=1):
                visit_rows.append({
                    "profile": profile_name, "algo": "Q-Learning", "seed": seed, "square": sq_idx, "visits": int(cnt)
                })

        # 2. SB3 PPO
        tr_p = EpisodeMetricsWrapper(_make_env(board, rewards, one_hot=True))
        ev_p = _make_env(board, rewards, one_hot=True)
        ppo = build_drl_agent("ppo", tr_p, seed=seed)
        cb = EpisodeEvalAndStopCallback(
            metrics_env=tr_p,
            eval_env=ev_p,
            target_episodes=target_eps,
            eval_every_episodes=eval_every,
            n_eval_episodes=1,
        )

        t0 = time.perf_counter()
        ppo.learn(total_timesteps=max_steps, callback=cb, progress_bar=False)
        p_sec = time.perf_counter() - t0
        p_final = evaluate_agent(ppo, ev_p, n_episodes=1)
        p_conv = detect_convergence(cb.eval_history, min_success_rate=1.0)

        p_df = pd.DataFrame(tr_p.history)
        p_df["algo"] = "PPO"
        p_df["profile"] = profile_name
        p_df["seed"] = seed
        ep_dfs.append(p_df)

        summary_rows.append({
            "board": board.name,
            "profile": profile_name,
            "algo": "PPO",
            "seed": seed,
            "eval_moves": p_final["avg_moves"],
            "eval_success_rate": p_final["success_rate"],
            "eval_return": p_final["avg_return"],
            "eval_ladders": p_final["avg_ladders"],
            "eval_snakes": p_final["avg_snakes"],
            "bfs_gap_moves": p_final["avg_moves"] - bfs["min_moves"],
            "episodes_to_converge": p_conv,
            "wall_clock_sec": round(p_sec, 2),
        })
        print(
            f"  [{profile_name:14s} | PPO        | seed={seed:3d}] "
            f"moves={p_final['avg_moves']:5.1f} | succ={p_final['success_rate']*100:5.1f}% | "
            f"ret={p_final['avg_return']:7.1f} | L={p_final['avg_ladders']:4.1f} S={p_final['avg_snakes']:4.1f}"
        )

        if record_visits:
            counts = trace_policy_visits(ppo, ev_p, board.n_squares)
            for sq_idx, cnt in enumerate(counts, start=1):
                visit_rows.append({
                    "profile": profile_name, "algo": "PPO", "seed": seed, "square": sq_idx, "visits": int(cnt)
                })

    return summary_rows, ep_dfs, visit_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Challenge 6: Reward Shaping & Reward Hacking Ablation.")
    parser.add_argument("--fast", action="store_true", help="1-seed fast smoke run.")
    args = parser.parse_args()

    out_dir = Path("results/c6")
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [SEEDS[0]] if args.fast else SEEDS
    scale = 0.25 if args.fast else 1.0

    # Part A: 4-profile shaping ablation on core_50
    b50 = BOARDS["core_50"]
    bfs_50 = bfs_shortest_path(b50.n_squares, b50.snakes, b50.ladders)
    target_eps = max(500, int(3500 * scale))
    max_steps = max(12_000, int(45_000 * scale))
    eval_every = 25

    print("\n================ C6 Part A: Reward Shaping on core_50 ================")
    part_a_rows: list[dict] = []
    part_a_eps: list[pd.DataFrame] = []
    for prof in ("pdf_default", "time_optimal", "sparse_goal", "bloated_ladder"):
        rows, eps, _ = _run_pair(b50, prof, seeds, target_eps, max_steps, eval_every, record_visits=False)
        part_a_rows.extend(rows)
        part_a_eps.extend(eps)

    c6_df = pd.DataFrame(part_a_rows)
    ep_df = pd.concat(part_a_eps, ignore_index=True)
    c6_df.to_csv(out_dir / "c6_rewards_summary.csv", index=False)
    plot_c6_reward_ablation(c6_df, ep_df, fig_dir, bfs_moves=bfs_50["min_moves"], window=max(15, target_eps // 40))

    # Part B: Reward-hacking demonstration on c6_trap_50
    trap = BOARDS["c6_trap_50"]
    vi_hack = value_iteration_core(trap.n_squares, trap.snakes, trap.ladders, rewards=REWARD_PROFILES["bloated_ladder"])
    print("\n================ C6 Part B: Reward Hacking on c6_trap_50 ================")
    print(f"Exact DP (bloated_ladder) -> goal={vi_hack['reached_goal']}, moves={vi_hack['moves']}, ret={vi_hack['total_reward']:.0f}")

    trap_eps = max(400, int(2000 * scale))
    trap_steps = max(12_000, int(40_000 * scale))
    trap_rows: list[dict] = []
    visit_rows: list[dict] = []
    for prof in ("pdf_default", "bloated_ladder"):
        rows, _, visits = _run_pair(trap, prof, seeds, trap_eps, trap_steps, eval_every, record_visits=True)
        trap_rows.extend(rows)
        visit_rows.extend(visits)

    trap_df = pd.DataFrame(trap_rows)
    visits_df = pd.DataFrame(visit_rows)
    trap_df.to_csv(out_dir / "c6_trap_summary.csv", index=False)
    visits_df.to_csv(out_dir / "c6_trap_visits.csv", index=False)
    plot_c6_reward_hacking(trap_df, visits_df, fig_dir)

    print("\n=== C6 Part A Mean Summary (core_50) ===")
    print(
        c6_df.groupby(["profile", "algo"])[
            ["eval_moves", "eval_success_rate", "eval_return", "episodes_to_converge"]
        ].mean().round(2).to_string()
    )
    print("\n=== C6 Part B Mean Summary (c6_trap_50) ===")
    print(
        trap_df.groupby(["profile", "algo"])[
            ["eval_moves", "eval_success_rate", "eval_return", "eval_ladders", "eval_snakes"]
        ].mean().round(2).to_string()
    )
    print(f"\nSaved C6 outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()