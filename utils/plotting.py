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
    "DQN (One-Hot)": "#2ca02c",
    "DQN (Compact)": "#17becf",
    "BFS": "#333333",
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


def plot_c5_scaling(scale_df: pd.DataFrame, out_dir: Path) -> None:
    """Challenge 5: Scaling comparison across N=100, 200, 500 (moves, success rate, wall-clock)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = (
        scale_df.groupby(["n_squares", "algo"])[
            ["eval_moves", "eval_success_rate", "wall_clock_sec"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    panels = [
        ("eval_moves", "Evaluated Moves (Lower = Better)", "Moves per Episode", True),
        ("eval_success_rate", "Evaluated Success Rate", "Success Rate", False),
        ("wall_clock_sec", "Training Wall-Clock Time", "Seconds (CPU)", False),
    ]

    for ax, (col, title, ylabel, include_bfs) in zip(axes, panels):
        for algo in agg["algo"].unique():
            if algo == "BFS" and not include_bfs:
                continue
            sub = agg[agg["algo"] == algo].sort_values("n_squares")
            xs = sub["n_squares"].to_numpy()
            means = sub[(col, "mean")].to_numpy()
            stds = sub[(col, "std")].fillna(0.0).to_numpy()

            style = "--" if algo == "BFS" else "-"
            marker = "s" if algo == "BFS" else "o"
            color = ALGO_COLORS.get(algo)
            ax.plot(xs, means, style, marker=marker, label=algo, color=color, linewidth=2.0)
            if algo != "BFS":
                ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.15)

        ax.set_title(title)
        ax.set_xlabel("Board Size (N Squares)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([100, 200, 500])
        if col == "eval_success_rate":
            ax.set_ylim(-0.05, 1.08)
        ax.legend(fontsize=8)

    fig.suptitle("Challenge 5 — Large-Board Scalability (N = 100 / 200 / 500)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "c5_scaling_comparison.png", dpi=180)
    plt.close(fig)


def plot_c5_sbx_speedup(sbx_df: pd.DataFrame, out_dir: Path) -> None:
    """Challenge 5: SB3 (PyTorch) vs. SBX (JAX) warmup/JIT vs steady-state timing & FPS."""
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = (
        sbx_df.groupby(["algo", "framework"])[
            ["warmup_sec", "steady_sec", "steady_fps"]
        ]
        .mean()
        .reset_index()
    )
    agg["label"] = agg["algo"] + "\n(" + agg["framework"] + ")"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Stacked Warmup (JIT) + Steady-State Runtime
    x = np.arange(len(agg))
    axes[0].bar(x, agg["warmup_sec"], label="Warmup / JIT Compile", color="#ff7f0e")
    axes[0].bar(
        x, agg["steady_sec"], bottom=agg["warmup_sec"], label="Steady-State Training", color="#1f77b4"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(agg["label"])
    axes[0].set_ylabel("Wall-Clock Seconds")
    axes[0].set_title("Runtime Breakdown (Warmup vs. Steady-State)")
    axes[0].legend()

    # Panel 2: Steady-State Throughput (Steps / sec)
    colors = ["#2ca02c" if fw.startswith("SBX") else "#4c72b0" for fw in agg["framework"]]
    bars = axes[1].bar(x, agg["steady_fps"], color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(agg["label"])
    axes[1].set_ylabel("Steady-State Steps / Sec")
    axes[1].set_title("Throughput: SB3 (PyTorch) vs. SBX (JAX)")
    for bar, val in zip(bars, agg["steady_fps"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle("Challenge 5 — PyTorch (SB3) vs. JAX (SBX) Benchmark on core_100", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "c5_sb3_vs_sbx_speed.png", dpi=180)
    plt.close(fig)


def plot_c6_reward_ablation(
    c6_df: pd.DataFrame,
    ep_df: pd.DataFrame,
    out_dir: Path,
    bfs_moves: int = 4,
    window: int = 50,
) -> None:
    """Challenge 6: 4-profile shaping comparison bars + training move curves on core_50."""
    out_dir.mkdir(parents=True, exist_ok=True)
    profile_order = ["pdf_default", "time_optimal", "sparse_goal", "bloated_ladder"]

    # Figure 1: Bar summary across reward profiles
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    specs = [
        ("eval_moves", "Evaluated Moves per Episode", "Moves"),
        ("eval_success_rate", "Evaluated Success Rate", "Success Rate"),
        ("episodes_to_converge", "Episodes to Convergence", "Episodes"),
    ]
    for ax, (col, title, ylabel) in zip(axes, specs):
        sns.barplot(
            data=c6_df,
            x="profile",
            y=col,
            hue="algo",
            order=profile_order,
            palette=ALGO_COLORS,
            errorbar="sd",
            ax=ax,
        )
        if col == "eval_moves":
            ax.axhline(bfs_moves, color="black", linestyle="--", linewidth=1.2, label=f"BFS ({bfs_moves})")
        if col == "eval_success_rate":
            ax.set_ylim(0.0, 1.12)
        ax.set_title(title)
        ax.set_xlabel("Reward Profile")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=18)
        ax.legend(fontsize=8)

    fig.suptitle("Challenge 6 — Reward Shaping Ablation on core_50", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "c6_profile_comparison.png", dpi=180)
    plt.close(fig)

    # Figure 2: Training move curves per profile (comparable across reward scales)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, algo in zip(axes, ["Q-Learning", "PPO"]):
        sub = ep_df[ep_df["algo"] == algo]
        for prof in profile_order:
            p_df = sub[sub["profile"] == prof]
            if p_df.empty:
                continue
            parts = []
            for _, grp in p_df.groupby("seed"):
                g = grp.sort_values("episode").copy()
                g["val"] = g["moves"].rolling(window=window, min_periods=1).mean()
                parts.append(g[["episode", "val"]])
            agg = pd.concat(parts, ignore_index=True).groupby("episode")["val"].agg(["mean", "std"]).reset_index()
            agg["std"] = agg["std"].fillna(0.0)
            ax.plot(agg["episode"], agg["mean"], label=prof, linewidth=1.9)
            ax.fill_between(agg["episode"], agg["mean"] - agg["std"], agg["mean"] + agg["std"], alpha=0.14)

        ax.axhline(bfs_moves, color="black", linestyle="--", linewidth=1.2, label=f"BFS ({bfs_moves})")
        ax.set_title(f"{algo} — Rolling Moves by Reward Profile")
        ax.set_xlabel("Training Episodes")
        ax.set_ylabel("Moves per Episode")
        ax.legend(fontsize=8)

    fig.suptitle("Challenge 6 — Learning Speed Across Reward Designs (core_50)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "c6_training_moves_by_profile.png", dpi=180)
    plt.close(fig)


def plot_c6_reward_hacking(
    trap_df: pd.DataFrame,
    visits_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Challenge 6: Exposes infinite ladder-snake farming loop on c6_trap_50."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Mean square-visit counts on squares 1..20 (where the 6->8 / 9->3 trap sits)
    sub_v = visits_df[visits_df["square"] <= 20].copy()
    sub_v["group"] = sub_v["algo"] + " (" + sub_v["profile"] + ")"
    sns.barplot(data=sub_v, x="square", y="visits", hue="group", ax=axes[0], errorbar=None)
    axes[0].set_title("Eval Square Visits (Squares 1–20): Trap Loop Exposure")
    axes[0].set_xlabel("Board Square (Ladder 6→8, Snake 9→3)")
    axes[0].set_ylabel("Visits per Evaluation Episode")
    axes[0].legend(fontsize=8)

    # Right: Summary comparison (Success Rate vs. Snakes/Ladders Hit)
    melted = trap_df.melt(
        id_vars=["algo", "profile"],
        value_vars=["eval_moves", "eval_ladders", "eval_snakes"],
        var_name="metric",
        value_name="value",
    )
    melted["group"] = melted["algo"] + "\n(" + melted["profile"] + ")"
    sns.barplot(data=melted, x="group", y="value", hue="metric", ax=axes[1], errorbar="sd")
    axes[1].set_title("Eval Behavior on c6_trap_50 (Goal vs. Farming Loop)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Count per Episode")
    axes[1].legend(title="Metric", fontsize=8)

    fig.suptitle("Challenge 6 — Reward Hacking Demonstration (c6_trap_50)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "c6_reward_hacking_trap.png", dpi=180)
    plt.close(fig)