import argparse
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from stable_baselines3 import DQN as SB3_DQN, PPO as SB3_PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from agents.classical import bfs_shortest_path, value_iteration_core
from agents.drl_factory import build_drl_agent
from agents.tabular import TabularAgent
from configs.boards import BOARDS, BoardConfig
from configs.hyperparams import SEEDS, TABULAR_DEFAULTS
from envs.smart_dice_env import SmartDiceEnv
from envs.wrappers import CompactFeatureObsWrapper, EpisodeMetricsWrapper, OneHotObsWrapper
from utils.eval import EpisodeEvalAndStopCallback, detect_convergence, evaluate_agent
from utils.plotting import plot_c5_sbx_speedup, plot_c5_scaling
from configs.rewards import REWARD_PROFILES

SCALE_BUDGETS: dict[str, dict[str, int]] = {
    "core_100": {"target_episodes": 3000, "drl_max_timesteps": 40_000, "eval_every": 50},
    "scale_200": {"target_episodes": 5000, "drl_max_timesteps": 60_000, "eval_every": 100},
    "scale_500": {"target_episodes": 7000, "drl_max_timesteps": 80_000, "eval_every": 100},
}


def _make_obs_env(
    board: BoardConfig,
    representation: str,
    rewards: dict[str, float] | None = None,
):
    base = SmartDiceEnv(
        board.n_squares, board.snakes, board.ladders, rewards=rewards, mode="core", obs_mode="index"
    )
    if representation == "onehot":
        return OneHotObsWrapper(base)
    if representation == "compact":
        return CompactFeatureObsWrapper(base)
    return base


def run_scaling_experiment(seeds: list[int], scale: float, out_dir: Path) -> pd.DataFrame:
    scale_rewards = REWARD_PROFILES["time_optimal"]
    rows: list[dict] = []

    for board_name in ("core_100", "scale_200", "scale_500"):
        board = BOARDS[board_name]
        cfg = SCALE_BUDGETS[board_name]
        target_eps = max(300, int(cfg["target_episodes"] * scale))
        max_steps = max(8_000, int(cfg["drl_max_timesteps"] * scale))
        eval_every = max(25, int(cfg["eval_every"] * scale))

        bfs = bfs_shortest_path(board.n_squares, board.snakes, board.ladders, rewards=scale_rewards)
        vi = value_iteration_core(board.n_squares, board.snakes, board.ladders, rewards=scale_rewards)

        print(f"\n================ C5 Scaling: {board_name} (N={board.n_squares}) ================")
        print(f"Baselines -> BFS: {bfs['min_moves']} moves (ret={bfs['total_reward']:.0f}) | VI: {vi['moves']} moves (ret={vi['total_reward']:.0f})")

        rows.append({
            "board": board.name,
            "n_squares": board.n_squares,
            "algo": "BFS",
            "seed": 0,
            "eval_moves": bfs["min_moves"],
            "eval_success_rate": 1.0,
            "eval_return": bfs["total_reward"],
            "bfs_gap_moves": 0.0,
            "episodes_to_converge": 0,
            "wall_clock_sec": 0.0,
        })

        for seed in seeds:
            # 1. Tabular Q-Learning
            train_env = EpisodeMetricsWrapper(_make_obs_env(board, "index", rewards=scale_rewards))
            eval_env = _make_obs_env(board, "index", rewards=scale_rewards)
            agent = TabularAgent(board.n_squares, 6, algo="q_learning", seed=seed, **TABULAR_DEFAULTS)

            eval_hist: list[dict] = []

            def _on_eval(ep: int, ag: TabularAgent) -> None:
                st = evaluate_agent(ag, eval_env, n_episodes=1)
                st["episode"] = ep
                eval_hist.append(st)

            t0 = time.perf_counter()
            agent.train(train_env, n_episodes=target_eps, eval_callback=_on_eval, eval_every=eval_every, seed=seed)
            elapsed = time.perf_counter() - t0
            final = evaluate_agent(agent, eval_env, n_episodes=1)
            conv_ep = detect_convergence(eval_hist, min_success_rate=1.0)

            rows.append({
                "board": board.name,
                "n_squares": board.n_squares,
                "algo": "Q-Learning",
                "seed": seed,
                "eval_moves": final["avg_moves"],
                "eval_success_rate": final["success_rate"],
                "eval_return": final["avg_return"],
                "bfs_gap_moves": final["avg_moves"] - bfs["min_moves"],
                "episodes_to_converge": conv_ep,
                "wall_clock_sec": round(elapsed, 2),
            })
            print(
                f"  [Q-Learning    | seed={seed:3d}] moves={final['avg_moves']:5.1f} | "
                f"succ={final['success_rate']*100:5.1f}% | ret={final['avg_return']:6.1f} | "
                f"conv={str(conv_ep):>5s} | {elapsed:5.1f}s"
            )

            # 2. DQN (One-Hot) vs. DQN (Compact 14-dim Lookahead)
            for rep, label in (("onehot", "DQN (One-Hot)"), ("compact", "DQN (Compact)")):
                tr_env = EpisodeMetricsWrapper(_make_obs_env(board, rep, rewards=scale_rewards))
                ev_env = _make_obs_env(board, rep, rewards=scale_rewards)

                overrides = {
                    "gradient_steps": 1,
                    "buffer_size": 50_000,
                    "learning_starts": 500,
                    "exploration_fraction": 0.35,
                    "target_update_interval": 400,
                }
                model = build_drl_agent("dqn", tr_env, seed=seed, overrides=overrides)
                cb = EpisodeEvalAndStopCallback(
                    metrics_env=tr_env,
                    eval_env=ev_env,
                    target_episodes=target_eps,
                    eval_every_episodes=eval_every,
                    n_eval_episodes=1,
                )

                t0 = time.perf_counter()
                model.learn(total_timesteps=max_steps, callback=cb, progress_bar=False)
                elapsed = time.perf_counter() - t0
                final = evaluate_agent(model, ev_env, n_episodes=1)
                conv_ep = detect_convergence(cb.eval_history, min_success_rate=1.0)

                rows.append({
                    "board": board.name,
                    "n_squares": board.n_squares,
                    "algo": label,
                    "seed": seed,
                    "eval_moves": final["avg_moves"],
                    "eval_success_rate": final["success_rate"],
                    "eval_return": final["avg_return"],
                    "bfs_gap_moves": final["avg_moves"] - bfs["min_moves"],
                    "episodes_to_converge": conv_ep,
                    "wall_clock_sec": round(elapsed, 2),
                })
                print(
                    f"  [{label:13s} | seed={seed:3d}] moves={final['avg_moves']:5.1f} | "
                    f"succ={final['success_rate']*100:5.1f}% | ret={final['avg_return']:6.1f} | "
                    f"conv={str(conv_ep):>5s} | {elapsed:5.1f}s"
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "c5_scale_summary.csv", index=False)
    return df


def _benchmark_single_backend(
    framework: str,
    algo: str,
    model_cls,
    board: BoardConfig,
    seed: int,
    warmup_steps: int,
    bench_steps: int,
    is_sbx: bool,
) -> dict:
    n_envs = 8 if algo == "PPO" else 1
    vec_env = DummyVecEnv([lambda: _make_obs_env(board, "onehot") for _ in range(n_envs)])
    eval_env = _make_obs_env(board, "onehot")

    common_kwargs: dict = {"seed": seed, "verbose": 0}
    if not is_sbx:
        common_kwargs["device"] = "cpu"

    if algo == "PPO":
        model = model_cls(
            "MlpPolicy",
            vec_env,
            learning_rate=1e-3,
            n_steps=256,
            batch_size=64,
            n_epochs=10,
            ent_coef=0.02,
            policy_kwargs={"net_arch": [64, 64]},
            **common_kwargs,
        )
    else:  # DQN with higher UTD ratio (4 grad steps / 4 env steps) where JAX compilation shines
        model = model_cls(
            "MlpPolicy",
            vec_env,
            learning_rate=1e-3,
            buffer_size=30_000,
            learning_starts=200,
            batch_size=64,
            train_freq=4,
            gradient_steps=4,
            target_update_interval=250,
            policy_kwargs={"net_arch": [128, 128]},
            **common_kwargs,
        )

    # 1. Warmup pass (captures JAX XLA JIT compilation separately)
    t0 = time.perf_counter()
    model.learn(total_timesteps=warmup_steps, reset_num_timesteps=True, progress_bar=False)
    warmup_sec = time.perf_counter() - t0

    # 2. Steady-state timed pass
    t1 = time.perf_counter()
    model.learn(total_timesteps=bench_steps, reset_num_timesteps=False, progress_bar=False)
    steady_sec = time.perf_counter() - t1

    final = evaluate_agent(model, eval_env, n_episodes=1)
    vec_env.close()

    return {
        "framework": framework,
        "algo": algo,
        "seed": seed,
        "n_envs": n_envs,
        "warmup_steps": warmup_steps,
        "bench_steps": bench_steps,
        "warmup_sec": round(warmup_sec, 3),
        "steady_sec": round(steady_sec, 3),
        "steady_fps": round(bench_steps / max(steady_sec, 1e-6), 1),
        "total_fps": round((warmup_steps + bench_steps) / max(warmup_sec + steady_sec, 1e-6), 1),
        "eval_return": final["avg_return"],
        "eval_success_rate": final["success_rate"],
    }


def run_sbx_benchmark(seeds: list[int], fast: bool, out_dir: Path) -> pd.DataFrame:
    board = BOARDS["core_100"]
    ppo_warmup, ppo_bench = (2048, 8192) if fast else (2048, 40_960)
    dqn_warmup, dqn_bench = (512, 4000) if fast else (512, 20_000)

    backends: list[tuple[str, dict, bool]] = [
        ("SB3 (PyTorch)", {"PPO": SB3_PPO, "DQN": SB3_DQN}, False)
    ]

    try:
        from sbx import DQN as SBX_DQN, PPO as SBX_PPO
        backends.append(("SBX (JAX)", {"PPO": SBX_PPO, "DQN": SBX_DQN}, True))
        print("\n================ C5 Timing: SB3 (PyTorch) vs. SBX (JAX) ================")
    except ImportError:
        print("\n[INFO] sbx-rl is not installed in this venv. Running SB3 baseline timing only.")
        print("       Install with `pip install sbx-rl` (or run `--sbx-only` on Kaggle/separate venv).")

    rows: list[dict] = []
    for fw_name, cls_map, is_sbx in backends:
        for algo, (w_steps, b_steps) in (("PPO", (ppo_warmup, ppo_bench)), ("DQN", (dqn_warmup, dqn_bench))):
            for seed in seeds:
                res = _benchmark_single_backend(
                    fw_name, algo, cls_map[algo], board, seed, w_steps, b_steps, is_sbx
                )
                rows.append(res)
                print(
                    f"  [{fw_name:13s} | {algo:3s} | seed={seed:3d}] "
                    f"warmup={res['warmup_sec']:5.2f}s | steady={res['steady_sec']:5.2f}s | "
                    f"FPS={res['steady_fps']:8.1f} | ret={res['eval_return']:5.1f}"
                )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "c5_sbx_timing.csv"
    df.to_csv(csv_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Challenge 5: Large-Board Scaling & SB3 vs SBX Benchmark.")
    parser.add_argument("--fast", action="store_true", help="1-seed fast smoke run.")
    parser.add_argument("--skip-sbx", action="store_true", help="Skip the SB3 vs SBX timing benchmark.")
    parser.add_argument("--sbx-only", action="store_true", help="Run only the SB3 vs SBX timing benchmark.")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate C5 plots from existing CSVs.")
    args = parser.parse_args()

    out_dir = Path("results/c5")
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [SEEDS[0]] if args.fast else SEEDS
    scale = 0.25 if args.fast else 1.0

    if args.plot_only:
        if (out_dir / "c5_scale_summary.csv").exists():
            plot_c5_scaling(pd.read_csv(out_dir / "c5_scale_summary.csv"), fig_dir)
        if (out_dir / "c5_sbx_timing.csv").exists():
            plot_c5_sbx_speedup(pd.read_csv(out_dir / "c5_sbx_timing.csv"), fig_dir)
        print(f"Regenerated C5 figures in {fig_dir.resolve()}")
        return

    if not args.sbx_only:
        scale_df = run_scaling_experiment(seeds, scale, out_dir)
        plot_c5_scaling(scale_df, fig_dir)
        print("\n=== C5 Scaling Mean Summary ===")
        print(
            scale_df.groupby(["board", "algo"])[
                ["eval_moves", "eval_success_rate", "eval_return", "wall_clock_sec"]
            ].mean().round(2).to_string()
        )

    if not args.skip_sbx:
        sbx_df = run_sbx_benchmark(seeds, args.fast, out_dir)
        plot_c5_sbx_speedup(sbx_df, fig_dir)
        print("\n=== C5 SB3 vs. SBX Timing Summary ===")
        print(
            sbx_df.groupby(["algo", "framework"])[
                ["warmup_sec", "steady_sec", "steady_fps", "eval_return"]
            ].mean().round(2).to_string()
        )

    print(f"\nSaved C5 outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()