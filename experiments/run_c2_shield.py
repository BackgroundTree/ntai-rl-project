import argparse
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sb3_contrib.common.wrappers import ActionMasker

from agents.classical import value_iteration_stochastic
from agents.drl_factory import build_drl_agent
from agents.tabular import TabularAgent
from configs.boards import BOARDS
from configs.hyperparams import SEEDS, TABULAR_DEFAULTS
from envs.smart_dice_env import SmartDiceEnv
from envs.wrappers import EpisodeMetricsWrapper, StochasticFeatureWrapper, make_mask_fn
from utils.eval import EpisodeEvalAndStopCallback, evaluate_agent
from utils.plotting import plot_c2_shield


class PolicyTableAgent:
    def __init__(self, policy: np.ndarray) -> None:
        self.policy = policy

    def predict(self, obs: int, deterministic: bool = True) -> tuple[int, None]:
        return int(self.policy[int(obs)]), None


def main() -> None:
    parser = argparse.ArgumentParser(description="Challenge 2: Limited Snake Shield & Action Masking.")
    parser.add_argument("--fast", action="store_true", help="1-seed fast smoke run.")
    args = parser.parse_args()

    out_dir = Path("results/c2")
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    b50 = BOARDS["core_50"]
    seeds = [SEEDS[0]] if args.fast else SEEDS
    target_eps = 1000 if args.fast else 3000
    max_steps = 30_000 if args.fast else 90_000
    n_eval = 100 if args.fast else 200

    # 1. Exact Value Iteration baseline rolled out over n_eval stochastic games
    vi = value_iteration_stochastic(b50.n_squares, b50.snakes, b50.ladders, mode="shield")
    ev_idx = SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="shield", obs_mode="index")
    ev_feat = StochasticFeatureWrapper(
        SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="shield", obs_mode="index")
    )
    vi_eval = evaluate_agent(PolicyTableAgent(vi["policy"]), ev_idx, n_episodes=n_eval, seed=7000)

    print(f"\n================ C2 Snake Shield (core_50, {n_eval} Eval Games) ================")
    print(
        f"Exact VI -> V(start)={vi['start_value']:.2f} | eval_ret={vi_eval['avg_return']:.2f} | "
        f"moves={vi_eval['avg_moves']:.2f} | snakes={vi_eval['avg_snakes']:.2f} | invalid={vi_eval['avg_invalid']:.2f}"
    )

    rows: list[dict] = [{
        "algo": "Value Iteration",
        "seed": 0,
        "eval_return": vi_eval["avg_return"],
        "eval_moves": vi_eval["avg_moves"],
        "eval_success_rate": vi_eval["success_rate"],
        "eval_snakes": vi_eval["avg_snakes"],
        "eval_invalid": vi_eval["avg_invalid"],
        "train_invalid_total": 0,
        "wall_clock_sec": 0.0,
    }]
    ep_dfs: list[pd.DataFrame] = []

    for seed in seeds:
        # 2. Tabular Q-Learning (600 states)
        tr_q = EpisodeMetricsWrapper(
            SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="shield", obs_mode="index")
        )
        q_agent = TabularAgent(12 * b50.n_squares, 2, algo="q_learning", seed=seed, **TABULAR_DEFAULTS)
        t0 = time.perf_counter()
        q_hist = q_agent.train(tr_q, n_episodes=target_eps, seed=seed)
        q_sec = time.perf_counter() - t0
        q_ev = evaluate_agent(q_agent, ev_idx, n_episodes=n_eval, seed=7000)

        q_df = pd.DataFrame(q_hist)
        q_df["algo"] = "Q-Learning"
        q_df["seed"] = seed
        ep_dfs.append(q_df)
        rows.append({
            "algo": "Q-Learning",
            "seed": seed,
            "eval_return": q_ev["avg_return"],
            "eval_moves": q_ev["avg_moves"],
            "eval_success_rate": q_ev["success_rate"],
            "eval_snakes": q_ev["avg_snakes"],
            "eval_invalid": q_ev["avg_invalid"],
            "train_invalid_total": int(q_df["invalid_moves"].sum()),
            "wall_clock_sec": round(q_sec, 2),
        })
        print(
            f"  [Q-Learning  | seed={seed:3d}] ret={q_ev['avg_return']:6.2f} | moves={q_ev['avg_moves']:5.2f} | "
            f"train_inv={int(q_df['invalid_moves'].sum()):5d} | {q_sec:5.1f}s"
        )

        # 3. Unmasked PPO vs. 4. MaskablePPO
        for key, label, use_mask in (("ppo", "PPO", False), ("maskable_ppo", "MaskablePPO", True)):
            base_env = StochasticFeatureWrapper(
                SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="shield", obs_mode="index")
            )
            metrics_env = EpisodeMetricsWrapper(base_env)
            train_env = ActionMasker(metrics_env, make_mask_fn()) if use_mask else metrics_env

            model = build_drl_agent(key, train_env, seed=seed, overrides={"n_steps": 512, "ent_coef": 0.01})
            cb = EpisodeEvalAndStopCallback(
                metrics_env=metrics_env,
                eval_env=ev_feat,
                target_episodes=target_eps,
                eval_every_episodes=max(100, target_eps // 15),
                n_eval_episodes=30,
                use_action_masks=use_mask,
            )

            t0 = time.perf_counter()
            model.learn(total_timesteps=max_steps, callback=cb, progress_bar=False)
            elapsed = time.perf_counter() - t0
            ev = evaluate_agent(model, ev_feat, n_episodes=n_eval, seed=7000, use_action_masks=use_mask)

            df_ep = pd.DataFrame(metrics_env.history)
            df_ep["algo"] = label
            df_ep["seed"] = seed
            ep_dfs.append(df_ep)
            rows.append({
                "algo": label,
                "seed": seed,
                "eval_return": ev["avg_return"],
                "eval_moves": ev["avg_moves"],
                "eval_success_rate": ev["success_rate"],
                "eval_snakes": ev["avg_snakes"],
                "eval_invalid": ev["avg_invalid"],
                "train_invalid_total": int(df_ep["invalid_moves"].sum()),
                "wall_clock_sec": round(elapsed, 2),
            })
            print(
                f"  [{label:11s} | seed={seed:3d}] ret={ev['avg_return']:6.2f} | moves={ev['avg_moves']:5.2f} | "
                f"train_inv={int(df_ep['invalid_moves'].sum()):5d} | {elapsed:5.1f}s"
            )

    summary_df = pd.DataFrame(rows)
    ep_df = pd.concat(ep_dfs, ignore_index=True)
    summary_df.to_csv(out_dir / "c2_shield_summary.csv", index=False)
    plot_c2_shield(summary_df, ep_df, fig_dir, window=max(25, target_eps // 40))

    print("\n=== C2 Shield Mean Summary ===")
    print(
        summary_df.groupby("algo")[
            ["eval_return", "eval_moves", "eval_snakes", "eval_invalid", "train_invalid_total", "wall_clock_sec"]
        ].mean().round(2).to_string()
    )
    print(f"\nSaved C2 outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()