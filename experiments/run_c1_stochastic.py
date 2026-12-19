import argparse
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch

from agents.classical import value_iteration_stochastic
from agents.drl_factory import build_drl_agent
from agents.tabular import TabularAgent
from configs.boards import BOARDS
from configs.hyperparams import SEEDS, TABULAR_DEFAULTS
from envs.smart_dice_env import SmartDiceEnv
from envs.wrappers import EpisodeMetricsWrapper, StochasticFeatureWrapper
from utils.eval import EpisodeEvalAndStopCallback, evaluate_agent
from utils.plotting import plot_c1_qrdqn_quantiles, plot_c1_stochastic


class ConstantPolicy:
    def __init__(self, action: int) -> None:
        self.action = action

    def predict(self, obs, deterministic: bool = True) -> tuple[int, None]:
        return self.action, None


class PolicyTableAgent:
    def __init__(self, policy: np.ndarray) -> None:
        self.policy = policy

    def predict(self, obs: int, deterministic: bool = True) -> tuple[int, None]:
        return int(self.policy[int(obs)]), None


def extract_qrdqn_quantiles(model, board, pos: int = 24, rolled_d6: int = 3, can_reroll: int = 1) -> np.ndarray:
    """Queries QR-DQN's quantile network at a target stochastic state -> shape (n_quantiles, 2)."""
    probe_env = StochasticFeatureWrapper(
        SmartDiceEnv(board.n_squares, board.snakes, board.ladders, mode="stochastic", obs_mode="index")
    )
    probe_env.reset(seed=0)
    raw = probe_env.unwrapped
    raw.pos = pos
    raw.current_roll = rolled_d6
    raw.can_reroll = can_reroll
    obs = probe_env.observation(raw._get_obs())

    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        quantiles = model.quantile_net(obs_tensor).cpu().numpy()[0]  # (n_quantiles, n_actions)
    return quantiles


def main() -> None:
    parser = argparse.ArgumentParser(description="Challenge 1: Stochastic Dice (1 Reroll/Turn) + QR-DQN.")
    parser.add_argument("--fast", action="store_true", help="1-seed fast smoke run.")
    args = parser.parse_args()

    out_dir = Path("results/c1")
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    b50 = BOARDS["core_50"]
    seeds = [SEEDS[0]] if args.fast else SEEDS
    target_eps = 1000 if args.fast else 3000
    max_steps = 30_000 if args.fast else 90_000
    n_eval = 100 if args.fast else 200

    ev_idx = SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="stochastic", obs_mode="index")
    ev_feat = StochasticFeatureWrapper(
        SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="stochastic", obs_mode="index")
    )

    # Baselines: Passive (never reroll) & Exact Value Iteration
    passive_eval = evaluate_agent(ConstantPolicy(0), ev_idx, n_episodes=n_eval, seed=8000)
    vi = value_iteration_stochastic(b50.n_squares, b50.snakes, b50.ladders, mode="stochastic")
    vi_eval = evaluate_agent(PolicyTableAgent(vi["policy"]), ev_idx, n_episodes=n_eval, seed=8000)

    print(f"\n================ C1 Stochastic Dice (core_50, {n_eval} Eval Games) ================")
    print(f"Passive (No Reroll) -> eval_ret={passive_eval['avg_return']:6.2f} | moves={passive_eval['avg_moves']:5.2f} | snakes={passive_eval['avg_snakes']:.2f}")
    print(f"Exact VI Optimal    -> eval_ret={vi_eval['avg_return']:6.2f} | moves={vi_eval['avg_moves']:5.2f} | snakes={vi_eval['avg_snakes']:.2f} (V0={vi['start_value']:.2f})")

    rows: list[dict] = [
        {
            "algo": "Passive (No Reroll)",
            "seed": 0,
            "eval_return": passive_eval["avg_return"],
            "eval_moves": passive_eval["avg_moves"],
            "eval_success_rate": passive_eval["success_rate"],
            "eval_snakes": passive_eval["avg_snakes"],
            "eval_ladders": passive_eval["avg_ladders"],
            "wall_clock_sec": 0.0,
        },
        {
            "algo": "Value Iteration",
            "seed": 0,
            "eval_return": vi_eval["avg_return"],
            "eval_moves": vi_eval["avg_moves"],
            "eval_success_rate": vi_eval["success_rate"],
            "eval_snakes": vi_eval["avg_snakes"],
            "eval_ladders": vi_eval["avg_ladders"],
            "wall_clock_sec": 0.0,
        },
    ]
    ep_dfs: list[pd.DataFrame] = []
    saved_quantiles: np.ndarray | None = None

    for seed in seeds:
        # 1. Tabular Q-Learning (600 states)
        tr_q = EpisodeMetricsWrapper(
            SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="stochastic", obs_mode="index")
        )
        q_agent = TabularAgent(12 * b50.n_squares, 2, algo="q_learning", seed=seed, **TABULAR_DEFAULTS)
        t0 = time.perf_counter()
        q_hist = q_agent.train(tr_q, n_episodes=target_eps, seed=seed)
        q_sec = time.perf_counter() - t0
        q_ev = evaluate_agent(q_agent, ev_idx, n_episodes=n_eval, seed=8000)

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
            "eval_ladders": q_ev["avg_ladders"],
            "wall_clock_sec": round(q_sec, 2),
        })
        print(
            f"  [Q-Learning | seed={seed:3d}] ret={q_ev['avg_return']:6.2f} | "
            f"moves={q_ev['avg_moves']:5.2f} | snakes={q_ev['avg_snakes']:.2f} | {q_sec:5.1f}s"
        )

        # 2. DQN & 3. QR-DQN (50 quantiles)
        for key, label in (("dqn", "DQN"), ("qrdqn", "QR-DQN")):
            tr_env = EpisodeMetricsWrapper(
                StochasticFeatureWrapper(
                    SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="stochastic", obs_mode="index")
                )
            )
            overrides = {
                "gradient_steps": 1,
                "buffer_size": 50_000,
                "learning_starts": 500,
                "exploration_fraction": 0.30,
                "target_update_interval": 400,
            }
            model = build_drl_agent(key, tr_env, seed=seed, overrides=overrides)
            cb = EpisodeEvalAndStopCallback(
                metrics_env=tr_env,
                eval_env=ev_feat,
                target_episodes=target_eps,
                eval_every_episodes=max(100, target_eps // 15),
                n_eval_episodes=30,
            )

            t0 = time.perf_counter()
            model.learn(total_timesteps=max_steps, callback=cb, progress_bar=False)
            elapsed = time.perf_counter() - t0
            ev = evaluate_agent(model, ev_feat, n_episodes=n_eval, seed=8000)

            if key == "qrdqn" and seed == seeds[0]:
                saved_quantiles = extract_qrdqn_quantiles(model, b50, pos=24, rolled_d6=3, can_reroll=1)

            df_ep = pd.DataFrame(tr_env.history)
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
                "eval_ladders": ev["avg_ladders"],
                "wall_clock_sec": round(elapsed, 2),
            })
            print(
                f"  [{label:10s} | seed={seed:3d}] ret={ev['avg_return']:6.2f} | "
                f"moves={ev['avg_moves']:5.2f} | snakes={ev['avg_snakes']:.2f} | {elapsed:5.1f}s"
            )

    summary_df = pd.DataFrame(rows)
    ep_df = pd.concat(ep_dfs, ignore_index=True)
    summary_df.to_csv(out_dir / "c1_stochastic_summary.csv", index=False)
    plot_c1_stochastic(summary_df, ep_df, fig_dir, window=max(25, target_eps // 40))

    if saved_quantiles is not None:
        np.save(out_dir / "c1_qrdqn_quantiles_sq24_r3.npy", saved_quantiles)
        plot_c1_qrdqn_quantiles(
            saved_quantiles,
            state_label="Square 24, Rolled 3 (Snake 27→10 vs. Reroll near Ladder 30→42)",
            out_dir=fig_dir,
        )

    print("\n=== C1 Stochastic Mean Summary ===")
    print(
        summary_df.groupby("algo")[
            ["eval_return", "eval_moves", "eval_snakes", "eval_ladders", "wall_clock_sec"]
        ].mean().round(2).to_string()
    )
    print(f"\nSaved C1 outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()