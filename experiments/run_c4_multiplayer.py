import argparse
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from agents.classical import value_iteration_core
from agents.drl_factory import build_drl_agent
from configs.boards import BOARDS
from configs.hyperparams import SEEDS
from envs.smart_dice_env import SmartDiceEnv
from envs.wrappers import EpisodeMetricsWrapper
from utils.eval import EpisodeEvalAndStopCallback, evaluate_agent
from utils.plotting import plot_c4_multiplayer


class NaiveSinglePlayerPolicy:
    """Plays the optimal single-player path, completely ignoring the opponent."""

    def __init__(self, policy: np.ndarray) -> None:
        self.policy = policy

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[int, None]:
        n = obs.shape[0] // 2
        my_pos_idx = int(np.argmax(obs[:n]))
        return int(self.policy[my_pos_idx]), None


def main() -> None:
    parser = argparse.ArgumentParser(description="Challenge 4: 2-Player Competitive Race (PPO vs Bots).")
    parser.add_argument("--fast", action="store_true", help="1-seed fast smoke run.")
    args = parser.parse_args()

    out_dir = Path("results/c4")
    fig_dir = out_dir / "figures"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    b50 = BOARDS["core_50"]
    seeds = [SEEDS[0]] if args.fast else SEEDS
    target_eps = 1000 if args.fast else 7000
    max_steps = 15_000 if args.fast else 80_000
    n_eval = 50 if args.fast else 100

    vi_single = value_iteration_core(b50.n_squares, b50.snakes, b50.ladders)
    naive_agent = NaiveSinglePlayerPolicy(vi_single["policy"])

    summary_rows: list[dict] = []
    ep_dfs: list[pd.DataFrame] = []

    for opponent in ("greedy", "random"):
        print(f"\n================ C4 Multiplayer: vs. {opponent.upper()} Bot (bump=True) ================")
        eval_env = SmartDiceEnv(
            b50.n_squares, b50.snakes, b50.ladders, mode="multiplayer", opponent=opponent, enable_bump=True
        )

        # Baseline: Naive single-player optimal policy
        naive_eval = evaluate_agent(naive_agent, eval_env, n_episodes=n_eval, seed=5000)
        summary_rows.append({
            "opponent": opponent,
            "algo": "Naive BFS Policy",
            "seed": 0,
            "eval_win_rate": naive_eval["success_rate"],
            "eval_moves": naive_eval["avg_moves"],
            "eval_return": naive_eval["avg_return"],
            "wall_clock_sec": 0.0,
        })
        print(
            f"  [Naive BFS Policy | baseline] win_rate={naive_eval['success_rate']*100:5.1f}% | "
            f"moves={naive_eval['avg_moves']:4.1f} | ret={naive_eval['avg_return']:6.1f}"
        )

        for seed in seeds:
            tr_env = EpisodeMetricsWrapper(
                SmartDiceEnv(
                    b50.n_squares, b50.snakes, b50.ladders, mode="multiplayer", opponent=opponent, enable_bump=True
                )
            )
            model = build_drl_agent(
                "ppo",
                tr_env,
                seed=seed,
                overrides={"policy_kwargs": {"net_arch": [128, 128]}, "ent_coef": 0.06},
            )
            cb = EpisodeEvalAndStopCallback(
                metrics_env=tr_env,
                eval_env=eval_env,
                target_episodes=target_eps,
                eval_every_episodes=max(50, target_eps // 20),
                n_eval_episodes=20,
            )

            t0 = time.perf_counter()
            model.learn(total_timesteps=max_steps, callback=cb, progress_bar=False)
            elapsed = time.perf_counter() - t0

            if seed == seeds[0]:
                model.save(str(ckpt_dir / f"c4_ppo_{opponent}_seed{seed}"))

            final = evaluate_agent(model, eval_env, n_episodes=n_eval, seed=5000)
            df = pd.DataFrame(tr_env.history)
            df["opponent"] = opponent
            df["algo"] = "PPO"
            df["seed"] = seed
            ep_dfs.append(df)

            summary_rows.append({
                "opponent": opponent,
                "algo": "PPO",
                "seed": seed,
                "eval_win_rate": final["success_rate"],
                "eval_moves": final["avg_moves"],
                "eval_return": final["avg_return"],
                "wall_clock_sec": round(elapsed, 2),
            })
            print(
                f"  [PPO              | seed={seed:3d}] win_rate={final['success_rate']*100:5.1f}% | "
                f"moves={final['avg_moves']:4.1f} | ret={final['avg_return']:6.1f} | {elapsed:5.1f}s"
            )

    summary_df = pd.DataFrame(summary_rows)
    ep_df = pd.concat(ep_dfs, ignore_index=True)
    summary_df.to_csv(out_dir / "c4_multiplayer_summary.csv", index=False)
    plot_c4_multiplayer(summary_df, ep_df, fig_dir, window=max(20, target_eps // 40))

    print("\n=== C4 Multiplayer Mean Summary ===")
    print(
        summary_df.groupby(["opponent", "algo"])[
            ["eval_win_rate", "eval_moves", "eval_return", "wall_clock_sec"]
        ].mean().round(2).to_string()
    )
    print(f"\nSaved C4 outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()