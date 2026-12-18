from pathlib import Path
from typing import Any, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

ALGO_COLORS: dict[str, str] = {
    "Q-Learning": "#1f77b4",
    "SARSA": "#ff7f0e",
    "DQN": "#2ca02c",
    "PPO": "#d62728",
    "A2C": "#9467bd",
    "QR-DQN": "#8c564b",
    "MaskablePPO": "#e377c2",
    "RecurrentPPO": "#17becf",
}


def _aggregate_metric(
    df: pd.DataFrame,
    metric: str,
    window: int = 50,
) -> pd.DataFrame:
    """Applies per-seed rolling average, then computes mean & std across seeds."""
    smoothed_parts = []
    for (algo, seed), grp in df.groupby(["algo", "seed"]):
        g = grp.sort_values("episode").copy()
        g["val"] = g[metric].rolling(window=window, min_periods=1).mean()
        smoothed_parts.append(g[["algo", "seed", "episode", "val"]])

    smoothed = pd.concat(smoothed_parts, ignore_index=True)
    agg = (
        smoothed.groupby(["algo", "episode"])["val"]
        .agg(["mean", "std"])
        .reset_index()
    )
    agg["std"] = agg["std"].fillna(0.0)
    return agg


def plot_training_curves(
    ep_df: pd.DataFrame,
    board_name: str,
    out_dir: Path,
    bfs_moves: Optional[int] = None,
    vi_return: Optional[float] = None,
    window: int = 50,
) -> None:
    """Generates the 3 core training curves: Reward, Avg Moves, Success Rate."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("return", "Total Reward vs. Training Episodes", "Cumulative Reward", vi_return, "Optimal (VI)"),
        ("moves", "Average Moves vs. Training Episodes", "Moves per Episode", bfs_moves, "Shortest Path (BFS)"),
        ("success", "Success Rate vs. Training Episodes", "Success Rate", 1.0, "100% Goal"),
    ]

    for metric, title, ylabel, ref_val, ref_label in specs:
        agg = _aggregate_metric(ep_df, metric, window=window)
        fig, ax = plt.subplots(figsize=(9, 5))

        for algo, grp in agg.groupby("algo"):
            color = ALGO_COLORS.get(algo)
            ax.plot(grp["episode"], grp["mean"], label=algo, color=color, linewidth=2.0)
            ax.fill_between(
                grp["episode"],
                grp["mean"] - grp["std"],
                grp["mean"] + grp["std"],
                color=color,
                alpha=0.15,
            )

        if ref_val is not None:
            ax.axhline(ref_val, color="black", linestyle="--", linewidth=1.4, label=f"{ref_label} ({ref_val:.0f})")

        ax.set_title(f"{board_name} — {title} ({window}-ep rolling mean ± std)")
        ax.set_xlabel("Training Episodes")
        ax.set_ylabel(ylabel)
        if metric == "success":
            ax.set_ylim(-0.05, 1.08)
        ax.legend(loc="best", frameon=True)
        fig.tight_layout()
        fig.savefig(out_dir / f"{board_name}_{metric}_vs_episodes.png", dpi=180)
        plt.close(fig)


def plot_q_vs_sarsa(
    ep_df: pd.DataFrame,
    board_name: str,
    out_dir: Path,
    high_eps_df: Optional[pd.DataFrame] = None,
    window: int = 50,
) -> None:
    """Dedicated Q-Learning vs. SARSA comparison (reward, moves, and high-eps safety)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = ep_df[ep_df["algo"].isin(["Q-Learning", "SARSA"])]

    ncols = 3 if high_eps_df is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.8))

    for ax, (metric, ylabel) in zip(
        axes[:2], [("return", "Cumulative Reward"), ("moves", "Moves per Episode")]
    ):
        agg = _aggregate_metric(sub, metric, window=window)
        for algo, grp in agg.groupby("algo"):
            color = ALGO_COLORS.get(algo)
            ax.plot(grp["episode"], grp["mean"], label=algo, color=color, linewidth=2.0)
            ax.fill_between(
                grp["episode"],
                grp["mean"] - grp["std"],
                grp["mean"] + grp["std"],
                color=color,
                alpha=0.18,
            )
        ax.set_title(f"Decaying ε: {ylabel}")
        ax.set_xlabel("Training Episodes")
        ax.set_ylabel(ylabel)
        ax.legend()

    if high_eps_df is not None:
        ax = axes[2]
        agg = _aggregate_metric(high_eps_df, "return", window=window)
        for algo, grp in agg.groupby("algo"):
            color = ALGO_COLORS.get(algo)
            ax.plot(grp["episode"], grp["mean"], label=algo, color=color, linewidth=2.0)
            ax.fill_between(
                grp["episode"],
                grp["mean"] - grp["std"],
                grp["mean"] + grp["std"],
                color=color,
                alpha=0.18,
            )
        ax.set_title("Fixed High ε=0.25 (Online Return)")
        ax.set_xlabel("Training Episodes")
        ax.set_ylabel("Online Episode Reward")
        ax.legend()

    fig.suptitle(f"{board_name} — Q-Learning vs. SARSA Performance Comparison", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / f"{board_name}_qlearning_vs_sarsa.png", dpi=180)
    plt.close(fig)


def plot_act1_summary_bars(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """Cross-board comparison bar charts (eval return, moves, convergence episodes)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rl_df = summary_df[summary_df["algo"] != "BFS"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics = [
        ("eval_return", "Evaluated Cumulative Reward"),
        ("eval_moves", "Evaluated Moves per Episode"),
        ("episodes_to_converge", "Episodes to Convergence"),
    ]
    for ax, (col, title) in zip(axes, metrics):
        sns.barplot(
            data=rl_df,
            x="board",
            y=col,
            hue="algo",
            palette=ALGO_COLORS,
            errorbar="sd",
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Board Configuration")
        ax.set_ylabel(title)
        ax.legend(title="Algorithm", fontsize=8)

    fig.suptitle("Act 1 Core Benchmark Across Board Configurations (30 / 50 / 100)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "act1_cross_board_summary.png", dpi=180)
    plt.close(fig)