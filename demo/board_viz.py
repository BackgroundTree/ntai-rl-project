from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.animation as animation
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from configs.boards import BoardConfig


def _choose_grid(n_squares: int) -> tuple[int, int]:
    """Returns (n_rows, n_cols) for standard board sizes."""
    if n_squares == 30:
        return 5, 6
    if n_squares == 50:
        return 5, 10
    if n_squares == 100:
        return 10, 10
    n_cols = 10
    n_rows = int(np.ceil(n_squares / n_cols))
    return n_rows, n_cols


def square_to_xy(square: int, n_cols: int) -> tuple[float, float]:
    """Maps 1-indexed board square to serpentine (x, y) cell center."""
    idx = square - 1
    row = idx // n_cols
    col_in_row = idx % n_cols
    col = col_in_row if (row % 2 == 0) else (n_cols - 1 - col_in_row)
    return float(col) + 0.5, float(row) + 0.5


def draw_board(
    ax: plt.Axes,
    board: BoardConfig,
    p1_pos: int | None = None,
    p2_pos: int | None = None,
    p1_label: str = "RL",
    p2_label: str = "Bot",
    trail: list[int] | None = None,
    visit_counts: dict[int, float] | None = None,
    title: str = "",
    subtitle: str = "",
) -> None:
    """Draws a serpentine Snakes & Ladders board with arrows, tokens, and optional heatmap."""
    n = board.n_squares
    n_rows, n_cols = _choose_grid(n)
    ax.clear()

    # Optional visit-frequency heatmap scaling
    max_visit = max(visit_counts.values()) if (visit_counts and max(visit_counts.values()) > 0) else 1.0
    cmap = plt.get_cmap("YlOrRd")

    # 1. Board tiles & square numbers
    sq_font = 8.5 if n <= 50 else 6.8
    for sq in range(1, n + 1):
        cx, cy = square_to_xy(sq, n_cols)
        x0, y0 = cx - 0.5, cy - 0.5

        if visit_counts is not None:
            v = visit_counts.get(sq, 0.0)
            if v > 0:
                norm_v = np.log1p(v) / np.log1p(max_visit)
                facecolor = cmap(0.15 + 0.75 * norm_v)
            else:
                facecolor = "#f7f7f7"
        else:
            if sq == 1:
                facecolor = "#d9ead3"
            elif sq == n:
                facecolor = "#ffe599"
            elif sq in board.ladders:
                facecolor = "#e8f5e9"
            elif sq in board.snakes:
                facecolor = "#fdecea"
            else:
                facecolor = "#fcfbf7" if (int(x0) + int(y0)) % 2 == 0 else "#f2efe4"

        rect = patches.Rectangle(
            (x0, y0), 1.0, 1.0, facecolor=facecolor, edgecolor="#bdbdbd", linewidth=0.8
        )
        ax.add_patch(rect)
        ax.text(
            x0 + 0.08,
            y0 + 0.88,
            str(sq),
            fontsize=sq_font,
            color="#444444",
            va="top",
            ha="left",
            fontweight="bold" if sq in (1, n) else "normal",
        )

        if visit_counts is not None and visit_counts.get(sq, 0.0) >= 1.0:
            ax.text(
                cx,
                cy - 0.14,
                f"{visit_counts[sq]:.0f}x",
                fontsize=7.5 if n <= 50 else 6.0,
                color="#7f0000" if visit_counts[sq] > max_visit * 0.4 else "#444444",
                ha="center",
                va="center",
                fontweight="bold",
            )

    # 2. Ladders (emerald green)
    for start, end in board.ladders.items():
        sx, sy = square_to_xy(start, n_cols)
        ex, ey = square_to_xy(end, n_cols)
        arrow = patches.FancyArrowPatch(
            (sx, sy),
            (ex, ey),
            connectionstyle="arc3,rad=0.10",
            arrowstyle="-|>,head_length=6,head_width=3.5",
            color="#1b9e77",
            linewidth=2.0,
            alpha=0.82,
            zorder=3,
        )
        ax.add_patch(arrow)

    # 3. Snakes (crimson dashed/curved)
    for start, end in board.snakes.items():
        sx, sy = square_to_xy(start, n_cols)
        ex, ey = square_to_xy(end, n_cols)
        arrow = patches.FancyArrowPatch(
            (sx, sy),
            (ex, ey),
            connectionstyle="arc3,rad=-0.16",
            arrowstyle="-|>,head_length=6,head_width=3.5",
            color="#d62728",
            linewidth=1.9,
            linestyle="--",
            alpha=0.80,
            zorder=3,
        )
        ax.add_patch(arrow)

    # 4. Optional path trail
    if trail and len(trail) >= 2:
        pts = [square_to_xy(sq, n_cols) for sq in trail]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color="#1f77b4", linewidth=2.4, alpha=0.65, zorder=4)
        ax.scatter(xs, ys, color="#1f77b4", s=24, alpha=0.7, zorder=4)

    # 5. Player tokens
    same_sq = (p1_pos is not None) and (p2_pos is not None) and (p1_pos == p2_pos)
    token_r = 0.25 if n <= 50 else 0.28

    if p1_pos is not None:
        px, py = square_to_xy(p1_pos, n_cols)
        if same_sq:
            px -= 0.17
        circ = patches.Circle(
            (px, py), token_r, facecolor="#1f77b4", edgecolor="white", linewidth=1.8, zorder=6
        )
        ax.add_patch(circ)
        ax.text(
            px, py, p1_label, color="white", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=7
        )

    if p2_pos is not None:
        ox, oy = square_to_xy(p2_pos, n_cols)
        if same_sq:
            ox += 0.17
        circ2 = patches.Circle(
            (ox, oy), token_r, facecolor="#ff7f0e", edgecolor="white", linewidth=1.8, zorder=6
        )
        ax.add_patch(circ2)
        ax.text(
            ox, oy, p2_label, color="white", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=7
        )

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")
        spine.set_linewidth(1.2)

    full_title = title if not subtitle else f"{title}\n{subtitle}"
    if full_title:
        ax.set_title(full_title, fontsize=10.5, pad=8, fontweight="bold")


def _describe_single_event(board: BoardConfig, prev_pos: int, roll: int, new_pos: int) -> str:
    raw = prev_pos + roll
    if raw > board.n_squares:
        return f"Roll {roll} -> Overshoot (stay {new_pos})"
    if raw == board.n_squares:
        return f"Roll {roll} -> GOAL ({board.n_squares})!"
    if raw in board.ladders:
        return f"Roll {roll} -> Ladder {raw}->{board.ladders[raw]}"
    if raw in board.snakes:
        return f"Roll {roll} -> Snake {raw}->{board.snakes[raw]}"
    return f"Roll {roll} -> Square {new_pos}"


def record_single_rollout(
    env: Any,
    agent: Any,
    board: BoardConfig,
    max_steps: int = 30,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Records a deterministic single-player episode frame-by-frame."""
    obs, _ = env.reset(seed=seed)
    pos = int(env.unwrapped.pos)
    frames: list[dict[str, Any]] = [
        {
            "step": 0,
            "p1_pos": pos,
            "p2_pos": None,
            "action_roll": None,
            "reward": 0.0,
            "cum_return": 0.0,
            "event": "Start at Square 1",
            "trail": [pos],
            "done": False,
        }
    ]

    cum_ret = 0.0
    trail = [pos]
    for step in range(1, max_steps + 1):
        action, _ = agent.predict(obs, deterministic=True)
        act_int = int(np.asarray(action).item())
        roll = act_int + 1
        prev_pos = int(env.unwrapped.pos)

        obs, reward, terminated, truncated, _ = env.step(act_int)
        new_pos = int(env.unwrapped.pos)
        cum_ret += float(reward)
        trail = trail + [new_pos]

        frames.append(
            {
                "step": step,
                "p1_pos": new_pos,
                "p2_pos": None,
                "action_roll": roll,
                "reward": float(reward),
                "cum_return": cum_ret,
                "event": _describe_single_event(board, prev_pos, roll, new_pos),
                "trail": trail,
                "done": bool(terminated or truncated),
            }
        )
        if terminated or truncated:
            break

    return frames


def record_multiplayer_rollout(
    env: Any,
    agent: Any,
    board: BoardConfig,
    max_steps: int = 30,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Records a 2-player race frame-by-frame by decoding the 2*N multiplayer obs."""
    n = board.n_squares
    obs, _ = env.reset(seed=seed)
    p1 = int(np.argmax(obs[:n])) + 1
    p2 = int(np.argmax(obs[n:])) + 1

    frames: list[dict[str, Any]] = [
        {
            "step": 0,
            "p1_pos": p1,
            "p2_pos": p2,
            "action_roll": None,
            "reward": 0.0,
            "cum_return": 0.0,
            "event": "Race Start (Both at Sq 1)",
            "trail": [p1],
            "done": False,
        }
    ]

    cum_ret = 0.0
    trail = [p1]
    for step in range(1, max_steps + 1):
        action, _ = agent.predict(obs, deterministic=True)
        act_int = int(np.asarray(action).item())
        roll = act_int + 1
        prev_p1, prev_p2 = p1, p2

        obs, reward, terminated, truncated, info = env.step(act_int)
        p1 = int(np.argmax(obs[:n])) + 1
        p2 = int(np.argmax(obs[n:])) + 1
        cum_ret += float(reward)
        trail = trail + [p1]

        if terminated and p1 == n:
            event = f"P1 rolls {roll} -> WINS! (Sq {n})"
        elif terminated and p2 == n:
            event = f"P1 rolls {roll} (Sq {p1}) | Bot WINS! (Sq {n})"
        elif p1 < prev_p1 + roll and (prev_p1 + roll) not in board.snakes and (prev_p1 + roll) <= n:
            event = f"P1 rolls {roll} -> BUMPED to Sq {p1} | Bot Sq {p2}"
        else:
            event = f"P1 rolls {roll} -> Sq {p1} | Bot -> Sq {p2}"

        frames.append(
            {
                "step": step,
                "p1_pos": p1,
                "p2_pos": p2,
                "action_roll": roll,
                "reward": float(reward),
                "cum_return": cum_ret,
                "event": event,
                "trail": trail,
                "done": bool(terminated or truncated),
            }
        )
        if terminated or truncated:
            break

    return frames


def plot_storyboard(
    board: BoardConfig,
    frames: list[dict[str, Any]],
    title: str = "",
    out_path: Path | None = None,
    p1_label: str = "RL",
    p2_label: str = "Bot",
    max_panels: int = 6,
) -> plt.Figure:
    """Renders a static horizontal/grid strip of key frames for reports & notebooks."""
    if len(frames) <= max_panels:
        selected = frames
    else:
        idxs = np.linspace(0, len(frames) - 1, max_panels, dtype=int)
        selected = [frames[i] for i in idxs]

    n_panels = len(selected)
    n_cols = min(3, n_panels)
    n_rows = int(np.ceil(n_panels / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.6 * n_cols, 3.8 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, fr in zip(axes_flat, selected):
        sub = f"Step {fr['step']} | Ret: {fr['cum_return']:+.0f}\n{fr['event']}"
        draw_board(
            ax,
            board,
            p1_pos=fr["p1_pos"],
            p2_pos=fr["p2_pos"],
            p1_label=p1_label,
            p2_label=p2_label,
            trail=fr["trail"],
            subtitle=sub,
        )

    for ax in axes_flat[n_panels:]:
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    return fig


def export_rollout_gif(
    board: BoardConfig,
    frames: list[dict[str, Any]],
    out_path: Path,
    title_prefix: str = "",
    p1_label: str = "RL",
    p2_label: str = "Bot",
    fps: float = 1.4,
    hold_end: int = 2,
) -> Path:
    """Exports a single-board animated GIF using PillowWriter."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    padded = frames + [frames[-1]] * hold_end
    n_rows, n_cols = _choose_grid(board.n_squares)
    fig, ax = plt.subplots(figsize=(0.85 * n_cols + 1.2, 0.85 * n_rows + 1.5))

    def _update(i: int) -> None:
        fr = padded[i]
        sub = f"Step {fr['step']} | Return: {fr['cum_return']:+.0f} | {fr['event']}"
        draw_board(
            ax,
            board,
            p1_pos=fr["p1_pos"],
            p2_pos=fr["p2_pos"],
            p1_label=p1_label,
            p2_label=p2_label,
            trail=fr["trail"],
            title=title_prefix,
            subtitle=sub,
        )

    anim = animation.FuncAnimation(fig, _update, frames=len(padded), interval=int(1000 / fps))
    anim.save(str(out_path), writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return out_path


def export_side_by_side_gif(
    board: BoardConfig,
    left_frames: list[dict[str, Any]],
    right_frames: list[dict[str, Any]],
    out_path: Path,
    left_title: str = "Naive BFS Policy",
    right_title: str = "Trained PPO",
    fps: float = 1.2,
    hold_end: int = 3,
) -> Path:
    """Exports a synchronized side-by-side comparison GIF (ideal for C4 Naive vs. PPO)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = max(len(left_frames), len(right_frames)) + hold_end
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.5, 5.4))

    def _update(i: int) -> None:
        lf = left_frames[min(i, len(left_frames) - 1)]
        rf = right_frames[min(i, len(right_frames) - 1)]
        draw_board(
            ax_l,
            board,
            p1_pos=lf["p1_pos"],
            p2_pos=lf["p2_pos"],
            p1_label="BFS",
            p2_label="Bot",
            trail=lf["trail"],
            title=left_title,
            subtitle=f"Step {lf['step']} | Ret: {lf['cum_return']:+.0f} | {lf['event']}",
        )
        draw_board(
            ax_r,
            board,
            p1_pos=rf["p1_pos"],
            p2_pos=rf["p2_pos"],
            p1_label="PPO",
            p2_label="Bot",
            trail=rf["trail"],
            title=right_title,
            subtitle=f"Step {rf['step']} | Ret: {rf['cum_return']:+.0f} | {rf['event']}",
        )
        fig.tight_layout()

    anim = animation.FuncAnimation(fig, _update, frames=total, interval=int(1000 / fps))
    anim.save(str(out_path), writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return out_path