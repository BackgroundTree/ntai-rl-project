from collections import deque
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class BoardConfig:
    name: str
    n_squares: int
    snakes: dict[int, int]
    ladders: dict[int, int]


def is_reachable(n_squares: int, snakes: dict[int, int], ladders: dict[int, int]) -> bool:
    """Quick BFS check verifying square N is reachable from square 1."""
    jumps = {**snakes, **ladders}
    visited = {1}
    queue = deque([1])
    while queue:
        pos = queue.popleft()
        if pos == n_squares:
            return True
        for roll in range(1, 7):
            nxt = pos + roll
            if nxt > n_squares:
                continue
            nxt = jumps.get(nxt, nxt)
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def validate_board(n_squares: int, snakes: dict[int, int], ladders: dict[int, int]) -> None:
    """Asserts valid single-hop snake/ladder rules and goal reachability."""
    assert n_squares >= 10, f"Board too small: {n_squares}"

    for head, tail in snakes.items():
        assert 1 < head < n_squares, f"Invalid snake head {head}"
        assert 1 < tail < head, f"Snake must go down: {head} -> {tail}"

    for start, end in ladders.items():
        assert 1 < start < n_squares, f"Invalid ladder start {start}"
        assert start < end < n_squares, f"Ladder must go up: {start} -> {end}"

    all_starts = set(snakes.keys()) | set(ladders.keys())
    assert len(all_starts) == len(snakes) + len(ladders), "Overlapping snake/ladder starts"

    all_ends = set(snakes.values()) | set(ladders.values())
    assert all_starts.isdisjoint(all_ends), (
        f"Chained jumps disallowed: {all_starts & all_ends}"
    )
    assert is_reachable(n_squares, snakes, ladders), "Goal square N is unreachable!"


def generate_random_board(
    n_squares: int,
    n_snakes: int,
    n_ladders: int,
    rng: Optional[np.random.Generator] = None,
    min_jump: int = 2,
    max_jump_frac: float = 0.35,
) -> tuple[dict[int, int], dict[int, int]]:
    """Generates a validated random single-hop board layout."""
    if rng is None:
        rng = np.random.default_rng()

    max_jump = max(min_jump + 2, int(n_squares * max_jump_frac))

    for _ in range(200):
        used: set[int] = {1, n_squares}
        snakes: dict[int, int] = {}
        ladders: dict[int, int] = {}

        attempts = 0
        while len(ladders) < n_ladders and attempts < 5000:
            attempts += 1
            start = int(rng.integers(2, n_squares - min_jump))
            end = int(rng.integers(start + min_jump, min(n_squares, start + max_jump + 1)))
            if start in used or end in used:
                continue
            ladders[start] = end
            used.update((start, end))

        attempts = 0
        while len(snakes) < n_snakes and attempts < 5000:
            attempts += 1
            head = int(rng.integers(min_jump + 2, n_squares))
            tail = int(rng.integers(max(2, head - max_jump), head - min_jump + 1))
            if head in used or tail in used:
                continue
            snakes[head] = tail
            used.update((head, tail))

        if len(snakes) == n_snakes and len(ladders) == n_ladders:
            if is_reachable(n_squares, snakes, ladders):
                return snakes, ladders

    raise RuntimeError(f"Failed to generate valid board (N={n_squares}, S={n_snakes}, L={n_ladders})")


def _build_boards() -> dict[str, BoardConfig]:
    core_30 = BoardConfig(
        name="core_30",
        n_squares=30,
        ladders={3: 14, 9: 21, 16: 27},
        snakes={17: 4, 24: 7, 29: 19},
    )
    core_50 = BoardConfig(
        name="core_50",
        n_squares=50,
        ladders={4: 18, 12: 26, 21: 35, 30: 42, 39: 47},
        snakes={13: 5, 27: 10, 36: 19, 43: 24, 48: 31},
    )
    core_100 = BoardConfig(
        name="core_100",
        n_squares=100,
        ladders={4: 19, 11: 33, 22: 45, 38: 57, 51: 72, 63: 84, 74: 91, 82: 96},
        snakes={12: 3, 23: 8, 46: 25, 58: 37, 73: 49, 85: 61, 92: 68, 98: 77},
    )
    # Trap board for C6: adds ladder 6->8 and snake 9->3 (net +45 per 2-step cycle under bloated_ladder)
    c6_trap_50 = BoardConfig(
        name="c6_trap_50",
        n_squares=50,
        ladders={**core_50.ladders, 6: 8},
        snakes={**core_50.snakes, 9: 3},
    )

    s200, l200 = generate_random_board(200, 16, 16, rng=np.random.default_rng(200))
    scale_200 = BoardConfig("scale_200", 200, s200, l200)

    s500, l500 = generate_random_board(500, 40, 40, rng=np.random.default_rng(500))
    scale_500 = BoardConfig("scale_500", 500, s500, l500)

    boards = {
        b.name: b for b in (core_30, core_50, core_100, c6_trap_50, scale_200, scale_500)
    }
    for b in boards.values():
        validate_board(b.n_squares, b.snakes, b.ladders)
    return boards


BOARDS: dict[str, BoardConfig] = _build_boards()