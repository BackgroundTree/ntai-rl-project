# Smart Dice RL — Exhaustive Tabular & Deep RL Benchmarking Suite

A reproducible Reinforcement Learning benchmarking suite built on **Smart Dice** (a modular `gymnasium` formulation of Snakes and Ladders), comparing exact dynamic programming (**BFS**, **Value Iteration**), tabular RL (**Q-Learning**, **SARSA**), and Deep RL (**DQN**, **PPO**, **A2C**, **QR-DQN**, **MaskablePPO**, **RecurrentPPO**) across PyTorch (**Stable-Baselines3** / `sb3-contrib`) and JAX (**SBX**).

Repository: [https://github.com/BackgroundTree/ntai-rl-project](https://github.com/BackgroundTree/ntai-rl-project)

---

## Executive Highlights (All Results 3-Seed Mean, Local CPU)

| Suite | Experiment | Key Headline Result |
| :--- | :--- | :--- |
| **Act 1** | Core Deterministic (`30 / 50 / 100` sq) | **Q-Learning, SARSA & DQN** match exact BFS on 27/27 runs (`3 / 4 / 6` moves); tabular runs **20–35× faster** than DRL (`1.25s` vs. `43.20s` on `core_100`). |
| **Challenge 1** | Stochastic Dice + 1 Reroll (`core_50`) | Scalar **DQN collapses** (`27.05` ret) under multimodal returns; distributional **QR-DQN matches exact VI** (`100.36` vs. `99.18`). |
| **Challenge 2** | One-Use Snake Shield (`core_50`) | **PPO** (`57.38`) and **MaskablePPO** (`51.79`) crush tabular Q-Learning (`-96.03`); action masking removes **~1,900** illegal spent-shield training clicks. |
| **Challenge 3** | Dynamic Shuffled Boards (`50` unseen) | Tabular Q-Learning fails (`88%`, `+11.71` moves over BFS); partial-view **RecurrentPPO (LSTM)** generalizes zero-shot to **`99%`, `+0.66` moves of BFS**. |
| **Challenge 4** | 2-Player Race w/ Bumping (`core_50`) | Naive shortest-path policy loses **100%** to Greedy Bot (`-61.0`); **PPO (`ent_coef=0.06`)** adapts its route to a **100% win rate** (`+159.0`). |
| **Challenge 5** | Large Boards (`100 / 200 / 500`) + JAX | **SBX (JAX)** delivers **2.26× (DQN)** and **3.09× (PPO)** steady-state FPS speedups over PyTorch SB3; compact features beat One-Hot 3.8× on `200` but alias at `500`. |
| **Challenge 6** | Reward Shaping & Reward Hacking | `bloated_ladder` (`+50/-5`) causes Q-Learning & PPO to abandon the goal (`0%` success, `+3,430` loop return); `pdf_default` (`+20/-20`) exhibits the same collapse at N >= 200. |

---

## Repository Structure

```text
ntai-rl-project/
├── agents/
│   ├── classical.py             # Exact BFS shortest-path & deterministic/stochastic Value Iteration
│   ├── drl_factory.py           # Unified builder for SB3 & sb3-contrib agents
│   └── tabular.py               # Tabular Q-Learning & SARSA with eval callbacks
├── configs/
│   ├── boards.py                # Deterministic, scaling, trap, and procedural board generators
│   ├── hyperparams.py           # Centralized seeds, budgets, and algorithm defaults
│   └── rewards.py               # 4 reward-shaping profiles (pdf_default, time_optimal, sparse, bloated)
├── demo/
│   ├── board_viz.py             # Serpentine board renderer, visit heatmaps, & GIF exporter
│   ├── make_walkthrough_notebook.py
│   └── walkthrough.ipynb        # Interactive visual replays & Act 1–2 figure gallery
├── docs/
│   └── report_draft.md          # Paper-formatted technical report (APA 7th citations)
├── envs/
│   ├── smart_dice_env.py        # Multi-mode Gymnasium env (core, stochastic, shield, dynamic, multiplayer)
│   └── wrappers.py              # OneHot, CompactFeature (14-dim), StochasticFeature (10-dim), Metrics
├── experiments/
│   ├── run_act1_core.py         # Act 1: 30/50/100 core benchmark
│   ├── run_c1_stochastic.py     # C1: Stochastic dice + QR-DQN quantile inspection
│   ├── run_c2_shield.py         # C2: Snake shield + MaskablePPO
│   ├── run_c3_dynamic.py        # C3: Unseen shuffled boards + RecurrentPPO
│   ├── run_c4_multiplayer.py    # C4: 2-player competitive race vs. Greedy & Random bots
│   ├── run_c5_scale_sbx.py      # C5: 100/200/500 scaling + SB3 vs. SBX (JAX) timing
│   └── run_c6_rewards.py        # C6: 4-profile shaping ablation + reward-hacking trap
├── results/                     # Aggregated CSVs, publication figures, and demo GIFs
└── utils/
    ├── eval.py                  # Deterministic/stochastic evaluators & convergence detector
    └── plotting.py              # Publication-grade plotting utilities for all suites
```

---

## Quick Reproduction

### 1. Environment Setup (Python 3.11+)

```bash
git clone https://github.com/BackgroundTree/ntai-rl-project.git
cd ntai-rl-project
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install gymnasium stable-baselines3 sb3-contrib sbx-rl numpy pandas matplotlib seaborn pillow jupyter
```

### 2. Run Experiments

Every script supports `--fast` for a ~1-minute 1-seed smoke test, or runs the full 3-seed benchmark by default:

```bash
python -m experiments.run_act1_core
python -m experiments.run_c1_stochastic
python -m experiments.run_c2_shield
python -m experiments.run_c3_dynamic
python -m experiments.run_c4_multiplayer
python -m experiments.run_c5_scale_sbx
python -m experiments.run_c6_rewards
```

### 3. Visual Walkthrough & Animated Replays

Open `demo/walkthrough.ipynb` and click **Run All** to inspect live trajectories and regenerate the presentation GIFs in `results/demo/`:

* `act1_core100_optimal.gif` — Exact 6-move optimal path on `core_100`.
* `c4_naive_vs_ppo_greedy.gif` — Side-by-side race: Naive BFS counter-bumped (`0%`) vs. PPO comeback (`100%`).
* `c6_reward_hacking_loop.gif` — Infinite ladder–snake farming loop under `bloated_ladder`.