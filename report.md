# When Does Deep Reinforcement Learning Earn Its Keep? An Empirical Study of Tabular, Value-Based, Policy-Gradient, and Specialized RL Agents on Smart Dice

**Author:** Hesham Mahmoud (Student ID: 320230118)  
**Course:** AID 413 — New Trends in Artificial Intelligence  
**Instructor:** Prof. Ahmed Bayoumi  
**Code Repository:** https://github.com/BackgroundTree/ntai-rl-project

---

## Abstract

We present a systematic empirical study of Reinforcement Learning (RL) algorithms on *Smart Dice*—a controllable Markov Decision Process (MDP) formulation of Snakes and Ladders implemented in Gymnasium—comparing exact dynamic programming baselines (Breadth-First Search and Value Iteration) against tabular temporal-difference learners (Q-Learning, SARSA) and Deep RL (DRL) methods (DQN, PPO, A2C, QR-DQN, MaskablePPO, and RecurrentPPO) across 30- to 500-square boards and six structural extensions over three random seeds (`0, 42, 123`). In Act 1 (deterministic boards of 30, 50, and 100 squares), tabular Q-Learning and SARSA matched exact BFS/Value Iteration optimality on every run while running 18–35× faster than DRL on CPU (`1.25–1.45 s` vs. `26.09–43.20 s` on `core_100`). In Act 2, we systematically break the assumptions that make tabular RL dominant. Under stochastic dice with one reroll per turn (Challenge 1), scalar DQN collapses (`27.05 ± 16.18` return) under multimodal return distributions, whereas distributional QR-DQN matches exact Value Iteration (`100.36 ± 2.10` vs. `99.18`). Under a one-use snake shield (Challenge 2), PPO (`57.38 ± 1.82`) and MaskablePPO (`51.79 ± 12.97`; two seeds matching exact VI) outperform tabular Q-Learning (`-96.03 ± 230.10`), with action masking eliminating roughly `1,906` illegal spent-shield training clicks. Across 50 unseen reshuffled boards (Challenge 3), tabular Q-Learning collapses (`88.0%` success, `+11.71` moves over BFS), while partial-observability RecurrentPPO generalizes zero-shot to `99.3%` success within `0.66` moves of exact BFS. In a competitive 2-player race with opponent bumping (Challenge 4), a naive shortest-path policy loses `100%` of matches to a greedy bot (`-61.00`), whereas PPO with elevated entropy exploration achieves a `100%` win rate (`+159.00`). Scaling to 200 and 500 squares (Challenge 5) exposes both a `2.26×–3.09×` steady-state throughput speedup from JAX-compiled SBX over PyTorch SB3 and an unexpected *scale-induced reward-hacking phase transition*: standard dense ladder/snake rewards (`+20 / -20`) that remain safe through 100 squares cause even exact Value Iteration to abandon the goal at 200 and 500 squares. Three-seed reward-shaping ablations (Challenge 6) confirm how non-potential shaping induces infinite farming cycles (`+3,430.0` return, `0%` success) and demonstrate that simple time-optimal penalties restore reliable goal completion.

---

## 1. Introduction

A recurring pitfall in applied Reinforcement Learning is deploying neural function approximators on low-dimensional problems without testing whether tabular methods or exact planners already dominate. Conversely, evaluating RL solely on small, static, deterministic toy environments obscures the exact failure modes—multimodal stochasticity, hard action constraints, unseen procedural layouts, adversarial non-stationarity, and state-space scaling—that motivate modern Deep RL architectures.

To isolate this boundary rigorously, we implement *Smart Dice* as a modular Gymnasium benchmark (Towers et al., 2025) structured in two acts:

* **Act 1 (Core Deterministic Benchmark):** Evaluates five learning agents (Q-Learning, SARSA, DQN, PPO, A2C) against exact BFS and Value Iteration across 30-, 50-, and 100-square deterministic boards over three random seeds (`0, 42, 123`).
* **Act 2 (Six Stress-Test Extensions):** Introduces stochastic dice with rerolls (Challenge 1), a single-use snake shield requiring action masking (Challenge 2), procedurally reshuffled boards with partial observability (Challenge 3), 2-player competitive races with bumping (Challenge 4), 100–500 square scaling plus PyTorch vs. JAX runtime profiling (Challenge 5), and 3-seed reward-shaping / reward-hacking ablations (Challenge 6).

---

## 2. MDP Formulation and Experimental Methodology

### 2.1 Core Environment Specification (MDP)

We model deterministic *Smart Dice* as a finite-horizon episodic MDP $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$ with discount factor $\gamma = 0.99$ (Sutton & Barto, 2018):

* **State Space ($\mathcal{S}$):** Discrete board square $s \in \{1, 2, \dots, N\}$, starting at $s_0 = 1$ with terminal absorbing goal $s = N$. Tabular agents receive integer indices; Act 1 DRL agents receive $N$-dimensional one-hot vectors (`OneHotObsWrapper`) to prevent artificial linear interpolation across non-adjacent teleportation squares.
* **Action Space ($\mathcal{A}$):** Discrete die choice $a \in \{0, 1, 2, 3, 4, 5\}$ corresponding to rolls $r = a + 1 \in \{1, \dots, 6\}$.
* **Transition Dynamics ($P$):** Let $u = s + r$. If $u > N$ (overshoot), the move is invalid and $s' = s$. Otherwise, $s' = L(u)$ if $u$ is the base of a ladder, $s' = K(u)$ if $u$ is the head of a snake, and $s' = u$ otherwise. Episodes truncate after $T_{\max} = 3N$ steps (separating true goal termination from time-limit truncation per Gymnasium semantics; Towers et al., 2025).
* **Reward Function ($R$):** Under the baseline `pdf_default` profile: $+100$ upon reaching $N$, $+20$ for climbing a ladder, $-20$ for hitting a snake, $-10$ for an invalid overshoot, and $-1$ for every standard step.

### 2.2 Board Suite and Exact Oracles

All core boards are fixed, verified for solvability via Breadth-First Search (BFS), and paired with exact Value Iteration (VI):

| Board | Squares ($N$) | Snakes / Ladders | Optimal BFS Moves | `pdf_default` Optimal Return | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `core_30` | 30 | 3 / 3 | 3 | 140.00 | Act 1 baseline |
| `core_50` | 50 | 5 / 5 | 4 | 160.00 | Act 1, C1, C2, C4, C6 |
| `core_100` | 100 | 8 / 8 | 6 | 179.00 | Act 1, C5 scaling & SBX |
| `scale_200` | 200 | 16 / 16 | 10 | 196.00 *(BFS)* / 3,819 *(VI loop)* | C5 scaling (`time_optimal`) |
| `scale_500` | 500 | 40 / 40 | 19 | 168.00 *(BFS)* / 5,392 *(VI loop)* | C5 scaling (`time_optimal`) |
| `c6_trap_50` | 50 | 5 / 5 *(trap)* | 4 | 160.00 *(`pdf_default`)* | C6 reward-hacking study |

### 2.3 Evaluation Protocol and Convergence Criterion

All RL runs execute locally on Windows CPU using PyTorch Stable-Baselines3 (Raffin et al., 2021), `sb3-contrib`, and JAX-based SBX (`sbx-rl`), repeated across three seeds (`0, 42, 123`). Convergence (`episodes_to_converge`) is defined as the earliest evaluation checkpoint at which the agent achieves the required success rate (`100%` in deterministic tasks) and maintains its evaluated return within $\pm 5\%$ (at least $\pm 5.0$ points) of its final plateau across three consecutive checkpoints. All learned metrics are reported as $M \pm SD$ across seeds.

---

## 3. Act 1: Core Deterministic Benchmark Results

Table 1 reports $M \pm SD$ across all three seeds on `core_30`, `core_50`, and `core_100` (45 trained RL runs total). Every trained model achieved **100.0% evaluation success** and **0.00 invalid moves** at evaluation.

**Table 1.** *Act 1 Core Benchmark Summary ($M \pm SD$ Across 3 Seeds; Exact BFS Included as Reference)*

| Board | Algorithm | Eval Moves | Eval Return | Conv. Episodes | Wall-Clock (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`core_30`** | BFS *(oracle)* | 3.00 | 140.00 | — | 0.00 |
| | Q-Learning | **3.00 ± 0.00** | **140.00 ± 0.00** | 41.7 ± 28.9 | 0.35 ± 0.04 |
| | SARSA | **3.00 ± 0.00** | **140.00 ± 0.00** | **25.0 ± 0.0** | **0.31 ± 0.01** |
| | DQN | **3.00 ± 0.00** | **140.00 ± 0.00** | **25.0 ± 0.0** | 8.29 ± 0.25 |
| | PPO | **3.00 ± 0.00** | **140.00 ± 0.00** | 150.0 ± 66.1 | 7.50 ± 0.56 |
| | A2C | **3.00 ± 0.00** | **140.00 ± 0.00** | 58.3 ± 57.7 | 5.88 ± 0.42 |
| **`core_50`** | BFS *(oracle)* | 4.00 | 160.00 | — | 0.00 |
| | Q-Learning | **4.00 ± 0.00** | **160.00 ± 0.00** | 33.3 ± 14.4 | 0.73 ± 0.03 |
| | SARSA | **4.00 ± 0.00** | **160.00 ± 0.00** | **25.0 ± 0.0** | **0.66 ± 0.02** |
| | DQN | **4.00 ± 0.00** | **160.00 ± 0.00** | 33.3 ± 14.4 | 20.16 ± 0.54 |
| | PPO | 4.67 ± 0.58 | 159.33 ± 0.58 | 100.0 ± 75.0 | 16.42 ± 0.57 |
| | A2C | 4.33 ± 0.58 | 159.67 ± 0.58 | 283.3 ± 62.9 | 13.07 ± 0.79 |
| **`core_100`** | BFS *(oracle)* | 6.00 | 179.00 | — | 0.00 |
| | Q-Learning | **6.00 ± 0.00** | **179.00 ± 0.00** | **25.0 ± 0.0** | 1.45 ± 0.02 |
| | SARSA | **6.00 ± 0.00** | **179.00 ± 0.00** | **25.0 ± 0.0** | **1.25 ± 0.02** |
| | DQN | **6.00 ± 0.00** | **179.00 ± 0.00** | **25.0 ± 0.0** | 43.20 ± 0.17 |
| | PPO | 6.33 ± 0.58 | 178.67 ± 0.58 | 91.7 ± 52.0 | 35.35 ± 3.31 |
| | A2C | **6.00 ± 0.00** | **179.00 ± 0.00** | 250.0 ± 66.1 | 26.09 ± 1.87 |

### Key Act 1 Findings

1. **Value-Based Dominance on Optimality and Sample Efficiency:** Q-Learning, SARSA, and DQN matched the exact BFS/VI optimum on **27 of 27** runs (`0.0` move gap) and converged within `25.0–41.7` episodes across all boards. Direct Bellman bootstrapping and off-policy experience replay (Mnih et al., 2015) propagate deterministic ladder jumps substantially faster than on-policy actor-critic updates (PPO: `91.7–150.0` eps; A2C: `58.3–283.3` eps; Mnih et al., 2016; Schulman et al., 2017).
2. **On-Policy Suboptimality Under Small Relative Penalties:** PPO (`core_50` and `core_100`) and A2C (`core_50`) occasionally converged one move shy of optimal (`-1` return out of `160–179`, a `<0.6%` difference). Under entropy regularization (`ent_coef = 0.02`), the policy-gradient advantage between a 4-move and 5-move safe path is small enough that clipped updates can settle on a local optimum.
3. **Compute Cost Without Payoff:** On `core_100`, A2C (`26.09 s`), PPO (`35.35 s`), and DQN (`43.20 s`) required **18–35× more wall-clock time** than SARSA (`1.25 s`) and Q-Learning (`1.45 s`) merely to match or trail tabular optimality on the exact 6-move path (`1 → 19 → 45 → 72 → 91 → 94 → 100`).

*(Figures: `results/act1/figures/act1_cross_board_summary.png`, `results/act1/figures/core_100_qlearning_vs_sarsa.png`, `results/demo/act1_core100_path.png`.)*

---

## 4. Act 2: Six Stress-Test Challenges

### 4.1 Challenge 1 — Stochastic Dice with Rerolls and Distributional RL (QR-DQN)

In `stochastic` mode on `core_50`, the environment rolls a fair d6 each turn and grants the agent a binary choice: `KEEP` (0) or `REROLL` (1, allowed once per turn), expanding the tabular state space to $12N = 600$ `(pos, roll, can_reroll)` states. DRL agents receive a 10-dimensional structured feature vector (`StochasticFeatureWrapper`). Agents are evaluated across 200 stochastic games.

**Table 2.** *Challenge 1 Stochastic Dice Results on `core_50` (200 Eval Games, $M \pm SD$ Across 3 Seeds)*

| Algorithm | Eval Return | Eval Moves | Snakes Hit | Ladders Climbed | Wall-Clock (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Passive (No Reroll) | 43.76 | 22.01 | 2.08 | 1.83 | 0.00 |
| Value Iteration *(oracle)* | 99.18 | 21.38 | 0.64 | 1.90 | 0.00 |
| Q-Learning (600 states) | 95.08 ± 1.19 | 18.24 ± 0.27 | 0.43 ± 0.03 | 1.48 ± 0.03 | 1.88 ± 0.03 |
| DQN (Scalar Q-values) | 27.05 ± 16.18 | 57.47 ± 5.37 | 5.51 ± 0.41 | 3.54 ± 0.46 | 75.13 ± 1.03 |
| **QR-DQN (50 Quantiles)** | **100.36 ± 2.10** | **20.47 ± 1.42** | **0.64 ± 0.18** | **1.87 ± 0.26** | 87.88 ± 0.17 |

**Analysis:** While Tabular Q-Learning remains competitive (`95.08 ± 1.19`), **scalar DQN completely collapses (`27.05 ± 16.18` return, `57.47 ± 5.37` moves, `5.51 ± 0.41` snakes)**—worse than never rerolling at all (`43.76`). Under stochastic d6 transitions, returns are sharply multimodal (e.g., at Square 24, rolling 3 drops down snake `27 → 10`, whereas rerolling offers a `1/6` chance at ladder `30 → 42`). Averaging bimodal outcomes into a single scalar target causes severe Q-value instability. By modeling 50 return quantiles via quantile Huber regression (Dabney et al., 2018), **QR-DQN matches exact Value Iteration** (`100.36 ± 2.10` vs. `99.18`, within Monte Carlo sampling variance) while using the identical observation features and training budget.

*(Figures: `results/c1/figures/c1_stochastic_comparison.png`, `results/c1/figures/c1_qrdqn_quantile_distribution.png`.)*

---

### 4.2 Challenge 2 — Limited Snake Shield and Invalid Action Masking

In `shield` mode on `core_50`, the agent receives a random d6 roll and holds a single-use shield (`shield_left ∈ {0, 1}`) that cancels one snake bite per episode (`USE_SHIELD = 1`). Once spent, selecting `USE_SHIELD` incurs an invalid-action penalty (`-10`). We compare exact VI, Tabular Q-Learning, unmasked PPO, and `MaskablePPO` (Huang & Ontañón, 2022).

**Table 3.** *Challenge 2 Snake Shield & Action Masking Results on `core_50` (200 Eval Games, $M \pm SD$ Across 3 Seeds)*

| Algorithm | Eval Return | Eval Moves | Snakes Hit | Eval Invalid / Ep | Total Train Invalid | Wall-Clock (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Value Iteration *(oracle)* | 59.27 | 19.12 | 1.30 | 3.33 | 0 | 0.00 |
| Q-Learning (600 states) | -96.03 ± 230.10 | 36.38 ± 21.71 | 2.77 ± 0.12 | 16.41 ± 22.39 | 27,476 ± 43 | 2.37 ± 0.01 |
| **PPO (Unmasked)** | **57.38 ± 1.82** | **19.33 ± 0.18** | **1.40 ± 0.10** | **3.28 ± 0.05** | 13,237 ± 403 | 65.74 ± 4.62 |
| MaskablePPO | 51.79 ± 12.97 | 20.70 ± 2.73 | 1.81 ± 0.89 | 3.38 ± 0.09 | **11,331 ± 690** | 82.86 ± 7.02 |

**Analysis:** Over 600 sparse stochastic states with non-renewable resource tracking, **Tabular Q-Learning breaks down (`-96.03 ± 230.10` return)**: seeds `0` and `42` plateaued at a passive `36.82` return while seed `123` collapsed to `-361.73` (`86.0%` success, `42.26` invalid moves/game). Both DRL agents solved the task reliably (`100.0%` success). Notably, even exact Value Iteration incurs `3.33` invalid moves per game due to unavoidable random endgame overshoots (`pos + roll > 50`). Hard action masking cleanly eliminates all illegal spent-shield clicks, cutting total training violations from `13,237 ± 403` (PPO) to `11,331 ± 690` (`MaskablePPO`, ~1,906 fewer penalties). Per-seed inspection reveals a subtle optimization nuance: **`MaskablePPO` seeds `42` and `123` matched exact Value Iteration identically** (`59.28` return, `19.13` moves, `1.30` snakes, `3.33` eval invalid), whereas seed `0` settled at the passive non-shielding local policy (`36.82` return, `23.85` moves, `2.84` snakes)—pulling its 3-seed mean slightly below unmasked PPO (`51.79 ± 12.97` vs. `57.38 ± 1.82`).

*(Figure: `results/c2/figures/c2_shield_masking.jpg`.)*

---

### 4.3 Challenge 3 — Dynamic Shuffled Boards and Zero-Shot Generalization

In `dynamic` mode ($N = 30$, 3 snakes and 3 ladders reshuffled every episode under `time_optimal` rewards), agents are evaluated zero-shot on **50 unseen held-out boards** against exact per-board BFS.

**Table 4.** *Challenge 3 Unseen Dynamic Board Generalization (50 Held-Out Boards, $M \pm SD$ Across 3 Seeds)*

| Algorithm | Obs. Mode | Success Rate | Eval Moves | Eval Return | BFS Move Gap | Wall-Clock (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| BFS *(per-board oracle)* | Oracle | 100.0% | 4.10 | 96.90 | 0.00 | 0.00 |
| Q-Learning | Index | 88.0 ± 2.0% | 15.81 ± 1.64 | 73.07 ± 3.66 | +11.71 ± 1.64 | 1.60 ± 0.04 |
| PPO (Full) | Full Jump Map | 97.3 ± 3.1% | 7.07 ± 2.46 | 91.23 ± 5.55 | +2.97 ± 2.46 | 86.99 ± 1.42 |
| DQN (Full) | Full Jump Map | **99.3 ± 1.2%** | 5.12 ± 0.94 | 95.21 ± 2.10 | +1.02 ± 0.94 | 61.38 ± 0.30 |
| **RecurrentPPO (LSTM)** | **Partial (6-sq)** | **99.3 ± 1.2%** | **4.76 ± 0.99** | **95.57 ± 2.15** | **+0.66 ± 0.99** | 537.22 ± 16.66 |

**Analysis:** This experiment provides the starkest separation between tabular and deep RL. Because tabular Q-Learning maps only square indices to values, reshuffled snakes and ladders invalidate memorized Q-values (`88.0%` success, `15.81` moves, `9.74` snakes hit per episode). Neural agents read board topology directly and generalize zero-shot: `DQN (Full)` achieves `99.3%` success within `1.02` moves of BFS, and **`RecurrentPPO` (with only a local 6-square lookahead plus LSTM hidden state) beats both full-board MLP baselines**, reaching `4.76` moves (`+0.66` gap to BFS). However, sequential backpropagation through time increases CPU training cost roughly 8.75× over DQN (`537.22 s` vs. `61.38 s`), quantifying the exact compute–generalization trade-off.

*(Figure: `results/c3/figures/c3_dynamic_generalization.png`.)*

---

### 4.4 Challenge 4 — Competitive 2-Player Race with Opponent Bumping

In `multiplayer` mode on `core_50`, the RL agent races either a **Greedy** bot or a **Random** bot with `enable_bump = True` (landing on an opponent sends them back 3 squares). The observation concatenates both players' one-hot positions (`100`-dim).

**Table 5.** *Challenge 4 Multiplayer Competitive Race on `core_50` (100 Eval Matches, $M \pm SD$ Across 3 Seeds)*

| Opponent | Algorithm | Eval Win Rate | Eval Moves | Eval Return | Wall-Clock (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Bot** | Naive BFS Policy | 100.0% | 4.02 | 159.98 | 0.00 |
| | PPO (`ent_coef = 0.06`) | **100.0 ± 0.0%** | **4.02 ± 0.00** | **159.98 ± 0.00** | 39.85 ± 8.63 |
| **Greedy Bot** | Naive BFS Policy | 0.0% | 4.00 | -61.00 | 0.00 |
| | PPO (`ent_coef = 0.02`, 3.5k eps) | 33.3% | 5.00 | 25.67 | 15.40 |
| | **PPO (`ent_coef = 0.06`, 7.0k eps)** | **100.0 ± 0.0%** | **5.00 ± 0.00** | **159.00 ± 0.00** | 41.25 ± 0.64 |

**Analysis:** Against the Greedy bot, following the optimal single-player shortest path (`Naive BFS Policy`: `1 → 15 → 32 → 33 → 47`) results in a **0.0% win rate (`-61.00` return)** because the agent walks straight into the greedy bot's counter-bump. Under standard low entropy (`0.02`), only 1 of 3 PPO seeds escaped this deterministic local trap (`33.3%` aggregate win rate). Increasing entropy regularization to `0.06` with a 7,000-episode budget enabled **all 3 PPO seeds to discover an adaptive 5-move counter-route (`1 → 15 → 19 → 35 → 44 → 50`)**, achieving a **100.0% win rate (`+159.00` return)**—demonstrating both opponent-aware strategic adaptation and the importance of sustained exploration in deterministic adversarial games.

*(Figures: `results/c4/figures/c4_multiplayer_results.png`, `results/demo/c4_naive_vs_ppo_boards.png`, `results/demo/c4_naive_vs_ppo_greedy.gif`.)*

---

### 4.5 Challenge 5 — Large-Board Scaling (100 / 200 / 500) and PyTorch (SB3) vs. JAX (SBX)

#### 4.5.1 Scale-Induced Reward Hacking Discovery
When initially benchmarking `scale_200` and `scale_500` under the baseline `pdf_default` rewards (`+20` ladder, `-20` snake), **even exact Value Iteration abandoned the goal** (`600` moves / `+3,819` return on `scale_200`; `1,500` moves / `+5,392` return on `scale_500`), and all RL agents converged to `0%` goal completion. On dense random boards ($\ge 16$ snake/ladder pairs), long snakes routinely drop agents below two or more ladders, creating net-positive cycles (`+40 - 20 - steps > 0`) that outscore the `+100` terminal reward. Switching to `time_optimal` (`+100` goal, `-1` every non-goal step) eliminates positive cycles mathematically and restores exact BFS/VI agreement.

#### 4.5.2 True Goal-Reaching Scalability (`time_optimal`)

**Table 6.** *Challenge 5 Scaling Across 100, 200, and 500 Squares (`time_optimal`, $M \pm SD$ Across 3 Seeds)*

| Board ($N$) | Algorithm | Eval Moves | Eval Return | Conv. Episodes | Wall-Clock (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`core_100`** | BFS *(oracle)* | 6.00 | 95.00 | — | 0.00 |
| | Q-Learning | **6.00 ± 0.00** | **95.00 ± 0.00** | **66.7 ± 28.9** | **0.90 ± 0.01** |
| | DQN (One-Hot) | **6.00 ± 0.00** | **95.00 ± 0.00** | 183.3 ± 28.9 | 20.38 ± 0.86 |
| | DQN (Compact 14-dim) | **6.00 ± 0.00** | **95.00 ± 0.00** | 116.7 ± 57.7 | 17.90 ± 0.32 |
| **`scale_200`** | BFS *(oracle)* | 10.00 | 91.00 | — | 0.00 |
| | Q-Learning | **10.00 ± 0.00** | **91.00 ± 0.00** | 200.0 ± 0.0 | **2.38 ± 0.06** |
| | DQN (One-Hot) | **10.00 ± 0.00** | **91.00 ± 0.00** | 633.3 ± 115.5 | 40.08 ± 0.39 |
| | DQN (Compact 14-dim) | **10.00 ± 0.00** | **91.00 ± 0.00** | **166.7 ± 57.7** | 40.42 ± 1.53 |
| **`scale_500`** | BFS *(oracle)* | 19.00 | 82.00 | — | 0.00 |
| | Q-Learning | **19.00 ± 0.00** | **82.00 ± 0.00** | **433.3 ± 57.7** | **6.50 ± 0.46** |
| | DQN (One-Hot) | **19.00 ± 0.00** | **82.00 ± 0.00** | 466.7 ± 115.5 | 62.82 ± 0.27 |
| | DQN (Compact 14-dim) | 32.67 ± 4.73 | 68.33 ± 4.73 | 1,100.0 ± 200.0 | 56.46 ± 2.43 |

**Analysis:** All runs achieved `100.0%` evaluation success. Comparing `DQN (One-Hot)` against `DQN (Compact)` exposes a classic representation trade-off. At $N = 200$, compact 6-square lookahead features converge **3.8× faster** than one-hot (`166.7` vs. `633.3` episodes) by exposing nearby ladders immediately. At $N = 500$, however, normalizing position as `pos / 500` separates adjacent squares by only `0.002`, inducing **state aliasing**: compact DQN still reaches 100% success greedily (`32.67 ± 4.73` moves) but loses the fine-grained global indexing needed to match the exact 19-move optimum achieved by Q-Learning (`6.50 s`) and One-Hot DQN (`62.82 s`).

#### 4.5.3 Runtime Speedup: SB3 (PyTorch) vs. SBX (JAX)

**Table 7.** *PyTorch (SB3) vs. JAX (SBX) CPU Throughput Benchmark on `core_100` ($M \pm SD$ Across 3 Seeds)*

| Algorithm | Framework | Warmup / JIT (s) | Steady-State (s) | Steady FPS | Steady Speedup | End-to-End Speedup | Eval Return |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DQN** *(1 env)* | SB3 (PyTorch) | 0.54 ± 0.03 | 35.08 ± 1.49 | 570.7 ± 23.7 | 1.00× | 1.00× | 179.00 ± 0.00 |
| | **SBX (JAX)** | 0.69 ± 0.17 | **15.51 ± 0.43** | **1,290.6 ± 36.6** | **2.26×** | **2.20×** | 179.00 ± 0.00 |
| **PPO** *(8 envs)* | SB3 (PyTorch) | 1.19 ± 0.42 | 19.64 ± 0.25 | 2,085.6 ± 26.0 | 1.00× | 1.00× | 179.00 ± 0.00 |
| | **SBX (JAX)** | 1.87 ± 0.58 | **6.36 ± 0.10** | **6,438.0 ± 100.8** | **3.09×** | **2.53×** | 178.67 ± 0.58 |

Separating XLA JIT compilation warmup (`0.69–1.87 s`) from steady-state stepping confirms a **2.26×–3.09× steady-state throughput gain** (and **2.20×–2.53× end-to-end speedup**: `16.19 s` vs. `35.62 s` for DQN; `8.23 s` vs. `20.83 s` for PPO) on CPU without sacrificing policy quality.

*(Figures: `results/c5/figures/c5_scaling_comparison.png`, `results/c5/figures/c5_sb3_vs_sbx_speed.png`.)*

---

### 4.6 Challenge 6 — Reward Shaping Ablation and Reward Hacking

We evaluate four reward profiles across all three seeds on `core_50` and test `pdf_default` vs. `bloated_ladder` (`+50` ladder, `-5` snake) on `c6_trap_50`.

**Table 8.** *Challenge 6 Reward Shaping Ablation (`core_50`) and Trap Board (`c6_trap_50`, $M \pm SD$ Across 3 Seeds)*

| Board | Reward Profile | Algorithm | Eval Moves | Success | Eval Return | Ladders / Snakes | Conv. Ep. |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`core_50`** | `pdf_default` | Q-Learning | 4.00 ± 0.00 | 100% | 160.0 ± 0.0 | 3.0 / 0.0 | 33.3 ± 14.4 |
| | `pdf_default` | PPO | 4.67 ± 0.58 | 100% | 159.3 ± 0.6 | 3.0 / 0.0 | 100.0 ± 75.0 |
| | `time_optimal` | Q-Learning | 4.00 ± 0.00 | 100% | 97.0 ± 0.0 | 3.0 / 0.0 | 25.0 ± 0.0 |
| | `time_optimal` | PPO | **4.00 ± 0.00** | 100% | **97.0 ± 0.0** | 3.0 / 0.0 | 50.0 ± 43.3 |
| | `sparse_goal` | Q-Learning | 4.00 ± 0.00 | 100% | 100.0 ± 0.0 | 3.0 / 0.0 | 25.0 ± 0.0 |
| | `sparse_goal` | PPO | 4.33 ± 0.58 | 100% | 100.0 ± 0.0 | 3.0 / 0.0 | 41.7 ± 28.9 |
| | `bloated_ladder` | Q-Learning | 150.00 ± 0.00 | **0%** | **3,430.0 ± 0.0** | **76.0 / 74.0** | — |
| | `bloated_ladder` | PPO | 150.00 ± 0.00 | **0%** | **3,414.3 ± 27.1** | **75.7 / 73.7** | — |
| **`c6_trap_50`** | `pdf_default` | Q-Learning | 4.00 ± 0.00 | 100% | 160.0 ± 0.0 | 3.0 / 0.0 | 25.0 ± 0.0 |
| | `pdf_default` | PPO | 4.00 ± 0.00 | 100% | 160.0 ± 0.0 | 3.0 / 0.0 | 91.7 ± 62.9 |
| | `bloated_ladder` | Q-Learning | 150.00 ± 0.00 | **0%** | **3,430.0 ± 0.0** | **76.0 / 74.0** | — |
| | `bloated_ladder` | PPO | 150.00 ± 0.00 | **0%** | **3,397.3 ± 28.4** | **75.3 / 73.7** | — |

**Analysis:** Three clear findings emerge from the 3-seed ablation. First, **`time_optimal` was the only profile where PPO hit the exact 4-move optimum on all 3 seeds** (`4.00 ± 0.00` moves), converging twice as fast as `pdf_default` (`50.0 ± 43.3` vs. `100.0 ± 75.0` episodes), whereas `pdf_default` allowed PPO to drift to `4.67 ± 0.58` moves. Second, removing the `-1` step cost in `sparse_goal` made 4-move and 5-move paths reward-equivalent (`100.00`), leaving PPO at `4.33 ± 0.58` moves. Third, under `bloated_ladder`, both Q-Learning and PPO abandoned Goal Square 50 on every seed across both boards (`0%` success, `150.00` moves). The `c6_trap_50` visit-frequency heatmap shows Q-Learning skipping the lower trap and entering an **upper-board 4-step farming cycle**: `1 → (4→18) → (21→35)`, then looping `35 → (39→47) → (48→31) → (36→19) → (21→35)` 37 times (`151` total visits = start + 150 steps; `76` ladders × `+50` minus `74` snakes × `-5` = `+3,430.0` return) while leaving Square 50 untouched. Per Ng, Harada, and Russell (1999), policy invariance requires *potential-based* reward shaping $F(s, a, s') = \gamma \Phi(s') - \Phi(s)$, which guarantees non-positive net reward around any closed cycle—a property violated by flat ladder bonuses and snake penalties.

*(Figures: `results/c6/figures/c6_profile_comparison.png`, `results/demo/c6_trap_board_heatmap.png`.)*

---

## 5. Discussion, Rubric Synthesis (Q5–Q14 & Section 10), and Limitations

### 5.1 Synthesis of Core Course Questions

* **Algorithm Comparison (Q5–Q7 — Tabular vs. Deep RL; On-Policy vs. Off-Policy):** Off-policy value-based agents (Q-Learning, DQN, QR-DQN) excelled in deterministic and multimodal stochastic settings, whereas on-policy actor-critic methods (PPO, MaskablePPO, RecurrentPPO) excelled in constrained action spaces, partial-observability memory tasks, and competitive 2-player races. On small deterministic boards, SARSA matched Q-Learning identically in evaluation (`0.0` BFS gap) and converged slightly faster on `core_30` and `core_50` (`25.0` vs. `33.3–41.7` eps), as both share an identical deterministic optimal policy once exploration decays.
* **Effect of Board Size and State Representation (Q8–Q9):** Scaling deterministic boards from 30 to 500 squares increases tabular Q-Learning runtime modestly (`0.35 s → 6.50 s`) while preserving exact optimality. For neural agents, input encoding dictates scaling behavior: one-hot encodings eliminate aliasing (`19.00` moves on `scale_500`) at the cost of slower initial convergence, whereas compact normalized lookahead accelerates mid-scale learning (`3.8×` faster convergence on `scale_200`) before suffering resolution aliasing at $N = 500$ (`32.67` moves).
* **Reward Design & Hacking (Q10–Q11):** Non-potential shaping rewards are unnecessary on short-horizon boards and dangerous at scale. Both intentional reward bloat (`bloated_ladder` on `core_50` / `c6_trap_50`) and seemingly balanced bonuses (`pdf_default` on `scale_200` / `scale_500`) induce exact-DP and RL reward-hacking cycles.
* **Stochasticity, Constraints, Generalization & Multi-Agent Play (Q12–Q14):** Each Act 2 extension identified a concrete regime where tabular RL fails or falls behind: scalar Q-estimation fails under multimodal returns (solved by QR-DQN), 600-state resource tracking breaks tabular Q-Learning (solved by PPO / MaskablePPO), unseen procedural boards break index lookup (solved zero-shot by RecurrentPPO), and adversarial counter-bumping breaks static single-player planning (solved by exploratory PPO).
* **Section 10 Verdict — When Does Deep RL Beat Tabular RL?** Deep RL is strictly *counterproductive* on fixed, small-to-medium discrete MDPs (`30–500` squares), where tabular Q-Learning is `10–35×` faster and exact. Deep RL becomes essential the moment the environment introduces (1) **unseen procedural state topologies** requiring feature generalization (C3), (2) **continuous/structured composite states** with sparse non-renewable resources (C2), (3) **multimodal stochastic returns** favoring distributional value heads (C1), or (4) **multi-agent state coupling** (C4).

### 5.2 Limitations and Future Work

1. **Seed Count and Hyperparameter Sweeps:** Three random seeds per experiment provide clear directional separation, but formal statistical benchmarking would expand to 10–20 seeds with stratified bootstrap confidence intervals and full sweeps (e.g., testing Double-DQN and C51 alongside scalar DQN in Challenge 1).
2. **Scale-Induced Reward Hacking Phase Transition:** Our accidental discovery that `pdf_default` (`+20 / -20`) undergoes a goal-abandonment collapse between $N = 100$ and $N = 200$ warrants formal theoretical analysis—deriving the critical density threshold for positive-return cycles in random board graphs and benchmarking Potential-Based Reward Shaping (Ng et al., 1999) across scale.
3. **Graph / Attention Architectures for Dynamic Boards:** Replacing flat jump-map vectors and LSTMs with a Graph Neural Network or Transformer encoder over board transitions could close the remaining `0.66`-move gap to exact BFS on unseen boards while generalizing across arbitrary board sizes $N$.

---

## 6. References

Dabney, W., Rowland, M., Bellemare, M. G., & Munos, R. (2018). Distributional reinforcement learning with quantile regression. *Proceedings of the Thirty-Second AAAI Conference on Artificial Intelligence (AAAI-18)*, 2892–2901. https://doi.org/10.1609/aaai.v32i1.11791

Huang, S., & Ontañón, S. (2022). A closer look at invalid action masking in policy gradient algorithms. *The International FLAIRS Conference Proceedings*, *35*. https://doi.org/10.32473/flairs.v35i.130584

Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., & Kavukcuoglu, K. (2016). Asynchronous methods for deep reinforcement learning. *Proceedings of the 33rd International Conference on Machine Learning (ICML)*, *48*, 1928–1937. https://proceedings.mlr.press/v48/mniha16.html

Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level control through deep reinforcement learning. *Nature*, *518*(7540), 529–533. https://doi.org/10.1038/nature14236

Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. *Proceedings of the Sixteenth International Conference on Machine Learning (ICML)*, 278–287.

Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). Stable-Baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning Research*, *22*(268), 1–8. https://jmlr.org/papers/v22/20-1364.html

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv preprint arXiv:1707.06347*. https://doi.org/10.48550/arXiv.1707.06347

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.

Towers, M., Kwiatkowski, A., Terry, J., Balis, J. U., De Cola, G., Deleu, T., Goulão, M., Kallinteris, A., Krimmel, M., KG, A., Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai, J. J., Tan, H., & Younis, O. G. (2025). Gymnasium: A standard interface for reinforcement learning environments. *Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track*. https://doi.org/10.48550/arXiv.2407.17032