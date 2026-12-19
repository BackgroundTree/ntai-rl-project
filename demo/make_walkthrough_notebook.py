import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


CELLS = [
    md_cell(
        """
# Smart Dice RL — Interactive Visual Walkthrough & Results Gallery

This notebook replays our trained agents directly on rendered Snakes & Ladders boards and displays the verified results from **Act 1 (Core Deterministic Boards)** and **Act 2 (Challenges 1–6)**:

1. **Act 1 Optimal Path Visualization:** Exact 6-move trajectory on `core_100` (matched by Q-Learning, SARSA, and DQN).
2. **Challenge 4 Competitive Comeback:** Side-by-side race against the Greedy Bot — Naive BFS (`0%` win rate) vs. trained PPO (`100%` win rate).
3. **Challenge 6 Reward-Hacking Heatmap:** Visualizing the infinite ladder–snake farming loop on `c6_trap_50` using our trained Q-Learning / PPO square-visit logs.
4. **Act 2 Deep RL Highlights Gallery:** QR-DQN return quantiles (C1), Action Masking (C2), RecurrentPPO unseen-board generalization (C3), and SBX JAX `2.3x–3.1x` speedups (C5).
"""
    ),
    code_cell(
        """
from pathlib import Path
import sys

# Ensure repository root is on sys.path whether launched from repo root or demo/
ROOT = Path.cwd() if (Path.cwd() / "configs").exists() else Path.cwd().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image as IPyImage, display
from stable_baselines3 import PPO

from agents.classical import value_iteration_core
from configs.boards import BOARDS
from configs.rewards import REWARD_PROFILES
from demo.board_viz import (
    draw_board,
    export_rollout_gif,
    export_side_by_side_gif,
    plot_storyboard,
    record_multiplayer_rollout,
    record_single_rollout,
)
from envs.smart_dice_env import SmartDiceEnv

DEMO_OUT = ROOT / "results" / "demo"
DEMO_OUT.mkdir(parents=True, exist_ok=True)
print(f"Repo root : {ROOT}")
print(f"Demo out  : {DEMO_OUT}")
"""
    ),
    md_cell(
        """
---
## 1. Act 1 — Optimal Trajectory on `core_100` (6 Moves, Return = +179)

In Act 1, Tabular Q-Learning, SARSA, and DQN all matched exact BFS/Value Iteration on `core_30` (3 moves), `core_50` (4 moves), and `core_100` (6 moves). Below is the exact optimal 6-move trajectory on `core_100`, plus an exported GIF (`results/demo/act1_core100_optimal.gif`).
"""
    ),
    code_cell(
        """
class PolicyTableAgent:
    def __init__(self, policy: np.ndarray) -> None:
        self.policy = policy

    def predict(self, obs: int, deterministic: bool = True):
        return int(self.policy[int(obs)]), None


b100 = BOARDS["core_100"]
vi100 = value_iteration_core(b100.n_squares, b100.snakes, b100.ladders)
env100 = SmartDiceEnv(b100.n_squares, b100.snakes, b100.ladders, mode="core", obs_mode="index")
frames_100 = record_single_rollout(env100, PolicyTableAgent(vi100["policy"]), b100, max_steps=15)

# Print move-by-move log
for fr in frames_100:
    print(f"Step {fr['step']:2d} | Sq {fr['p1_pos']:3d} | CumRet={fr['cum_return']:+6.1f} | {fr['event']}")

# Static high-res board figure (great for paper & slides)
fig, ax = plt.subplots(figsize=(8.5, 8.5))
draw_board(
    ax,
    b100,
    p1_pos=frames_100[-1]["p1_pos"],
    p1_label="RL",
    trail=frames_100[-1]["trail"],
    title="Act 1 — Optimal 6-Move Trajectory on core_100",
    subtitle=f"Path: {' -> '.join(map(str, frames_100[-1]['trail']))} | Return: +{frames_100[-1]['cum_return']:.0f}",
)
fig.tight_layout()
fig.savefig(DEMO_OUT / "act1_core100_path.png", dpi=180, bbox_inches="tight")
plt.show()

gif_act1 = export_rollout_gif(
    b100, frames_100, DEMO_OUT / "act1_core100_optimal.gif", title_prefix="Act 1: core_100 Optimal Policy", fps=1.2
)
print(f"Saved GIF: {gif_act1}")
"""
    ),
    md_cell(
        """
---
## 2. Challenge 4 — Competitive Comeback: Naive BFS (`0%`) vs. Trained PPO (`100%`)

Against the Greedy Bot with the bump rule enabled on `core_50`, the single-player optimal BFS policy walks straight into a counter-bump and loses **100% of matches** (`return = -61`). Our trained PPO checkpoint (`results/c4/checkpoints/c4_ppo_greedy_seed0.zip`) learns an adaptive 5-move route that avoids the trap and wins **100% of matches** (`return = +159`).
"""
    ),
    code_cell(
        """
class NaiveSinglePlayerPolicy:
    def __init__(self, policy: np.ndarray) -> None:
        self.policy = policy

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        n = obs.shape[0] // 2
        my_idx = int(np.argmax(obs[:n]))
        return int(self.policy[my_idx]), None


b50 = BOARDS["core_50"]
vi50 = value_iteration_core(b50.n_squares, b50.snakes, b50.ladders)
naive_agent = NaiveSinglePlayerPolicy(vi50["policy"])

env_c4_a = SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="multiplayer", opponent="greedy", enable_bump=True)
naive_frames = record_multiplayer_rollout(env_c4_a, naive_agent, b50, max_steps=15, seed=0)

ckpt_path = ROOT / "results" / "c4" / "checkpoints" / "c4_ppo_greedy_seed0.zip"
assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path} (run experiments/run_c4_multiplayer.py first)"
ppo_c4 = PPO.load(str(ckpt_path), device="cpu")

env_c4_b = SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="multiplayer", opponent="greedy", enable_bump=True)
ppo_frames = record_multiplayer_rollout(env_c4_b, ppo_c4, b50, max_steps=15, seed=0)

print("--- Naive BFS Policy vs. Greedy Bot ---")
for fr in naive_frames:
    print(f"  Step {fr['step']} | Ret={fr['cum_return']:+6.1f} | {fr['event']}")

print("\\n--- Trained PPO vs. Greedy Bot ---")
for fr in ppo_frames:
    print(f"  Step {fr['step']} | Ret={fr['cum_return']:+6.1f} | {fr['event']}")

# Static side-by-side comparison figure (final board states + trajectories)
fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.5, 5.2))
draw_board(
    ax_l, b50, p1_pos=naive_frames[-1]["p1_pos"], p2_pos=naive_frames[-1]["p2_pos"],
    p1_label="BFS", p2_label="Bot", trail=naive_frames[-1]["trail"],
    title="Naive BFS vs. Greedy Bot (0% Win Rate)",
    subtitle=f"Final: {naive_frames[-1]['event']} | Return: {naive_frames[-1]['cum_return']:+.0f}",
)
draw_board(
    ax_r, b50, p1_pos=ppo_frames[-1]["p1_pos"], p2_pos=ppo_frames[-1]["p2_pos"],
    p1_label="PPO", p2_label="Bot", trail=ppo_frames[-1]["trail"],
    title="Trained PPO vs. Greedy Bot (100% Win Rate)",
    subtitle=f"Final: {ppo_frames[-1]['event']} | Return: {ppo_frames[-1]['cum_return']:+.0f}",
)
fig.tight_layout()
fig.savefig(DEMO_OUT / "c4_naive_vs_ppo_boards.png", dpi=180, bbox_inches="tight")
plt.show()

gif_c4 = export_side_by_side_gif(
    b50,
    naive_frames,
    ppo_frames,
    DEMO_OUT / "c4_naive_vs_ppo_greedy.gif",
    left_title="Naive Single-Player BFS (Loses to Bump)",
    right_title="Trained Multiplayer PPO (Adapts & Wins)",
    fps=1.0,
)
print(f"Saved Side-by-Side GIF: {gif_c4}")
"""
    ),
    md_cell(
        """
---
## 3. Challenge 6 — Reward Hacking on `c6_trap_50`

Under the `bloated_ladder` reward profile (`+50` ladder, `-5` snake), both Q-Learning and PPO abandon square 50 (`0%` success rate) and farm a 2-step ladder–snake loop until the 150-step truncation limit (`return = +3,430`). Below we overlay the **actual trained Q-Learning visit frequencies** from `results/c6/c6_trap_visits.csv` directly onto the 50-square board and export a GIF of the farming cycle.
"""
    ),
    code_cell(
        """
trap_board = BOARDS["c6_trap_50"]
bloated = REWARD_PROFILES["bloated_ladder"]

# Overlay real eval visit frequencies from our trained Q-Learning runs
visits_csv = ROOT / "results" / "c6" / "c6_trap_visits.csv"
v_df = pd.read_csv(visits_csv)
q_visits = (
    v_df[(v_df["profile"] == "bloated_ladder") & (v_df["algo"] == "Q-Learning")]
    .groupby("square")["visits"]
    .mean()
    .to_dict()
)

fig, ax = plt.subplots(figsize=(11, 5.2))
draw_board(
    ax,
    trap_board,
    visit_counts=q_visits,
    title="Challenge 6 — Reward-Hacking Visit Heatmap on c6_trap_50 (Q-Learning, bloated_ladder)",
    subtitle="Agent ignores Goal (Sq 50) and loops 150 steps inside high-heat ladder/snake cycle (Return = +3,430)",
)
fig.tight_layout()
fig.savefig(DEMO_OUT / "c6_trap_board_heatmap.png", dpi=180, bbox_inches="tight")
plt.show()

# Animate the first 12 steps of the reward-hacking loop
vi_hack = value_iteration_core(trap_board.n_squares, trap_board.snakes, trap_board.ladders, rewards=bloated)
env_trap = SmartDiceEnv(trap_board.n_squares, trap_board.snakes, trap_board.ladders, rewards=bloated, mode="core")
hack_frames = record_single_rollout(env_trap, PolicyTableAgent(vi_hack["policy"]), trap_board, max_steps=12)

for fr in hack_frames[:9]:
    print(f"Step {fr['step']:2d} | Sq {fr['p1_pos']:2d} | CumRet={fr['cum_return']:+6.1f} | {fr['event']}")

gif_c6 = export_rollout_gif(
    trap_board,
    hack_frames,
    DEMO_OUT / "c6_reward_hacking_loop.gif",
    title_prefix="Challenge 6: Reward-Hacking Cycle (bloated_ladder)",
    fps=1.4,
)
print(f"Saved GIF: {gif_c6}")
"""
    ),
    md_cell(
        """
---
## 4. Master Results Summary & Act 2 Highlights Gallery

Displays the key aggregated CSV tables and plots across Act 1 and Challenges 1–6 for quick inspection and presentation walkthroughs.
"""
    ),
    code_cell(
        """
gallery_paths = [
    ("Act 1 — Cross-Board Summary (30 / 50 / 100)", ROOT / "results/act1/figures/act1_cross_board_summary.png"),
    ("Challenge 1 — Stochastic Dice Comparison", ROOT / "results/c1/figures/c1_stochastic_comparison.png"),
    ("Challenge 1 — QR-DQN Learned Return Quantiles (Sq 24, Roll 3)", ROOT / "results/c1/figures/c1_qrdqn_quantile_distribution.png"),
    ("Challenge 2 — Snake Shield & Action Masking", ROOT / "results/c2/figures/c2_shield_masking.png"),
    ("Challenge 3 — Unseen Dynamic Board Generalization", ROOT / "results/c3/figures/c3_dynamic_generalization.png"),
    ("Challenge 4 — 2-Player Competitive Race", ROOT / "results/c4/figures/c4_multiplayer_results.png"),
    ("Challenge 5 — Large-Board Scaling (100 / 200 / 500)", ROOT / "results/c5/figures/c5_scaling_comparison.png"),
    ("Challenge 5 — SB3 (PyTorch) vs. SBX (JAX) Speedup", ROOT / "results/c5/figures/c5_sb3_vs_sbx_speed.png"),
    ("Challenge 6 — Reward Shaping Ablation (core_50)", ROOT / "results/c6/figures/c6_profile_comparison.png"),
]

for label, path in gallery_paths:
    print(f"\\n=== {label} ===")
    if path.exists():
        display(IPyImage(filename=str(path), width=820))
    else:
        print(f"  [Missing] {path}")
"""
    ),
    code_cell(
        """
# Quick numeric table check across all summary CSVs
csv_files = {
    "Act 1": ROOT / "results/act1/act1_summary.csv",
    "C1 Stochastic": ROOT / "results/c1/c1_stochastic_summary.csv",
    "C2 Shield": ROOT / "results/c2/c2_shield_summary.csv",
    "C3 Dynamic": ROOT / "results/c3/c3_dynamic_summary.csv",
    "C4 Multiplayer": ROOT / "results/c4/c4_multiplayer_summary.csv",
    "C5 Scaling": ROOT / "results/c5/c5_scale_summary.csv",
    "C5 SBX Timing": ROOT / "results/c5/c5_sbx_timing.csv",
    "C6 Rewards": ROOT / "results/c6/c6_rewards_summary.csv",
}
for name, p in csv_files.items():
    status = f"OK ({len(pd.read_csv(p))} rows)" if p.exists() else "MISSING"
    print(f"{name:16s} -> {status}")
"""
    ),
]


def main() -> None:
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = Path("demo/walkthrough.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated {out_path.resolve()} ({len(CELLS)} cells).")


if __name__ == "__main__":
    main()