from typing import Any, Optional
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from configs.boards import generate_random_board, validate_board
from configs.rewards import DEFAULT_REWARDS


def encode_stochastic_state(pos: int, roll: int, flag: int, n_squares: int) -> int:
    """Bijection mapping (pos in 1..N, roll in 1..6, flag in {0,1}) -> 0..(12N-1)."""
    return ((pos - 1) * 6 + (roll - 1)) * 2 + flag


def decode_stochastic_state(idx: int) -> tuple[int, int, int]:
    """Inverse of encode_stochastic_state."""
    flag = idx % 2
    rem = idx // 2
    roll = (rem % 6) + 1
    pos = (rem // 6) + 1
    return pos, roll, flag


class SmartDiceEnv(gym.Env):
    """
    Unified Smart Dice Board Game (Snakes & Ladders) Gymnasium environment.

    Modes:
      - "core":        Deterministic dice control; actions 0..5 -> roll 1..6 (Act 1, C5, C6)
      - "stochastic":  Random d6; actions 0=KEEP, 1=REROLL (1 reroll/turn) (C1)
      - "shield":      Random d6; actions 0=MOVE, 1=USE_SHIELD (1 dodge/game) (C2)
      - "dynamic":     Dice control on boards reshuffled every episode (C3)
      - "multiplayer": 2-player race vs "greedy" or "random" opponent (C4)
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 2}

    def __init__(
        self,
        n_squares: int = 30,
        snakes: Optional[dict[int, int]] = None,
        ladders: Optional[dict[int, int]] = None,
        rewards: Optional[dict[str, float]] = None,
        mode: str = "core",
        obs_mode: Optional[str] = None,
        n_snakes: int = 3,
        n_ladders: int = 3,
        dynamic_boards: Optional[list[tuple[dict[int, int], dict[int, int]]]] = None,
        opponent: str = "greedy",
        enable_bump: bool = False,
        max_steps: Optional[int] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        valid_modes = {"core", "stochastic", "shield", "dynamic", "multiplayer"}
        if mode not in valid_modes:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {valid_modes}")

        self.n_squares = n_squares
        self.mode = mode
        self.rewards = {**DEFAULT_REWARDS, **(rewards or {})}
        self.n_snakes = n_snakes
        self.n_ladders = n_ladders
        self.dynamic_boards = dynamic_boards
        self._board_cursor = 0
        self.opponent = opponent
        self.enable_bump = enable_bump
        self.render_mode = render_mode
        self.max_steps = max_steps or (6 * n_squares if mode in {"stochastic", "shield"} else 3 * n_squares)

        # Default observation encoding per mode
        if obs_mode is None:
            if mode in {"core", "stochastic", "shield"}:
                obs_mode = "index"
            elif mode == "dynamic":
                obs_mode = "full"
            else:
                obs_mode = "multiplayer"
        self.obs_mode = obs_mode

        # Action space (SB3 requires Discrete spaces starting at 0)
        if mode in {"core", "dynamic", "multiplayer"}:
            self.action_space = spaces.Discrete(6)
        else:
            self.action_space = spaces.Discrete(2)

        # Observation space
        if obs_mode == "index":
            n_states = 12 * n_squares if mode in {"stochastic", "shield"} else n_squares
            self.observation_space = spaces.Discrete(n_states)
        elif obs_mode == "onehot":
            n_states = 12 * n_squares if mode in {"stochastic", "shield"} else n_squares
            self.observation_space = spaces.Box(0.0, 1.0, shape=(n_states,), dtype=np.float32)
        elif obs_mode == "full":
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(2 * n_squares,), dtype=np.float32)
        elif obs_mode == "partial":
            # [one_hot(pos), 6-square local jump deltas, clipped previous reward]
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(n_squares + 7,), dtype=np.float32)
        elif obs_mode == "multiplayer":
            self.observation_space = spaces.Box(0.0, 1.0, shape=(2 * n_squares,), dtype=np.float32)
        else:
            raise ValueError(f"Unsupported obs_mode '{obs_mode}'")

        # Board initialization
        self.snakes: dict[int, int] = dict(snakes or {})
        self.ladders: dict[int, int] = dict(ladders or {})
        if mode != "dynamic":
            validate_board(self.n_squares, self.snakes, self.ladders)
        self._jump_map = np.zeros(self.n_squares, dtype=np.float32)
        self._rebuild_jump_map()

        # Runtime state
        self.pos = 1
        self.opp_pos = 1
        self.current_roll = 1
        self.can_reroll = 1
        self.shield_left = 1
        self.steps = 0
        self.last_reward = 0.0
        self.last_event = "start"
        self.snakes_hit = 0
        self.ladders_hit = 0
        self.invalid_moves = 0

    def _rebuild_jump_map(self) -> None:
        self._jump_map.fill(0.0)
        for src, dst in self.ladders.items():
            self._jump_map[src - 1] = float(dst - src) / float(self.n_squares)
        for src, dst in self.snakes.items():
            self._jump_map[src - 1] = float(dst - src) / float(self.n_squares)

    def _apply_roll(self, pos: int, roll: int, use_shield: bool = False) -> tuple[int, float, str, bool]:
        """Single source of truth for board transitions."""
        target = pos + roll
        if target > self.n_squares:
            return pos, self.rewards["invalid"], "invalid", False
        if target == self.n_squares:
            return target, self.rewards["goal"], "goal", True
        if target in self.ladders:
            return self.ladders[target], self.rewards["ladder"], "ladder", False
        if target in self.snakes:
            if use_shield:
                return target, self.rewards["normal"], "shield_block", False
            return self.snakes[target], self.rewards["snake"], "snake", False
        return target, self.rewards["normal"], "normal", False

    def _opponent_roll(self) -> int:
        if self.opponent == "random":
            return int(self.np_random.integers(1, 7))
        # Greedy heuristic: pick roll producing the highest landing square without overshooting
        best_roll = 1
        best_score = -1
        for roll in range(1, 7):
            nxt, _, _, _ = self._apply_roll(self.opp_pos, roll)
            if nxt == self.opp_pos:
                continue  # overshoot
            score = nxt * 100 + roll
            if score > best_score:
                best_score = score
                best_roll = roll
        return best_roll

    def _get_obs(self) -> Any:
        if self.obs_mode == "index":
            if self.mode == "stochastic":
                return encode_stochastic_state(self.pos, self.current_roll, self.can_reroll, self.n_squares)
            if self.mode == "shield":
                return encode_stochastic_state(self.pos, self.current_roll, self.shield_left, self.n_squares)
            return self.pos - 1

        if self.obs_mode == "onehot":
            if self.mode == "stochastic":
                idx = encode_stochastic_state(self.pos, self.current_roll, self.can_reroll, self.n_squares)
                vec = np.zeros(12 * self.n_squares, dtype=np.float32)
            elif self.mode == "shield":
                idx = encode_stochastic_state(self.pos, self.current_roll, self.shield_left, self.n_squares)
                vec = np.zeros(12 * self.n_squares, dtype=np.float32)
            else:
                idx = self.pos - 1
                vec = np.zeros(self.n_squares, dtype=np.float32)
            vec[idx] = 1.0
            return vec

        if self.obs_mode == "full":
            pos_oh = np.zeros(self.n_squares, dtype=np.float32)
            pos_oh[self.pos - 1] = 1.0
            return np.concatenate([pos_oh, self._jump_map], dtype=np.float32)

        if self.obs_mode == "partial":
            pos_oh = np.zeros(self.n_squares, dtype=np.float32)
            pos_oh[self.pos - 1] = 1.0
            lookahead = np.zeros(6, dtype=np.float32)
            for d in range(1, 7):
                if self.pos + d <= self.n_squares:
                    lookahead[d - 1] = self._jump_map[self.pos + d - 1]
            prev_r = np.array([np.clip(self.last_reward / 100.0, -1.0, 1.0)], dtype=np.float32)
            return np.concatenate([pos_oh, lookahead, prev_r], dtype=np.float32)

        # multiplayer
        my_oh = np.zeros(self.n_squares, dtype=np.float32)
        opp_oh = np.zeros(self.n_squares, dtype=np.float32)
        my_oh[self.pos - 1] = 1.0
        opp_oh[self.opp_pos - 1] = 1.0
        return np.concatenate([my_oh, opp_oh], dtype=np.float32)

    def action_masks(self) -> np.ndarray:
        """Boolean mask of valid actions for sb3-contrib MaskablePPO."""
        if self.mode == "stochastic":
            return np.array([True, self.can_reroll == 1], dtype=bool)
        if self.mode == "shield":
            return np.array([True, self.shield_left == 1], dtype=bool)
        return np.array([self.pos + r <= self.n_squares for r in range(1, 7)], dtype=bool)

    def _info(self, winner: Optional[str] = None) -> dict[str, Any]:
        info: dict[str, Any] = {
            "pos": self.pos,
            "event": self.last_event,
            "moves": self.steps,
            "invalid_move": self.last_event == "invalid",
            "snakes_hit": self.snakes_hit,
            "ladders_hit": self.ladders_hit,
            "invalid_moves": self.invalid_moves,
        }
        if self.mode == "stochastic":
            info["rolled_d6"] = self.current_roll
            info["can_reroll"] = self.can_reroll
        elif self.mode == "shield":
            info["rolled_d6"] = self.current_roll
            info["shield_left"] = self.shield_left
        elif self.mode == "multiplayer":
            info["opp_pos"] = self.opp_pos
            info["winner"] = winner
        return info

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)

        if self.mode == "dynamic":
            if options and "snakes" in options and "ladders" in options:
                self.snakes = dict(options["snakes"])
                self.ladders = dict(options["ladders"])
            elif self.dynamic_boards:
                snakes, ladders = self.dynamic_boards[self._board_cursor % len(self.dynamic_boards)]
                self._board_cursor += 1
                self.snakes, self.ladders = dict(snakes), dict(ladders)
            else:
                self.snakes, self.ladders = generate_random_board(
                    self.n_squares, self.n_snakes, self.n_ladders, rng=self.np_random
                )
            self._rebuild_jump_map()

        self.pos = 1
        self.opp_pos = 1
        self.steps = 0
        self.last_reward = 0.0
        self.last_event = "start"
        self.snakes_hit = 0
        self.ladders_hit = 0
        self.invalid_moves = 0
        self.can_reroll = 1
        self.shield_left = 1
        self.current_roll = int(self.np_random.integers(1, 7))

        return self._get_obs(), self._info()

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        act = int(action)
        assert self.action_space.contains(act), f"Invalid action index {act}"
        self.steps += 1
        terminated = False
        winner: Optional[str] = None

        if self.mode in {"core", "dynamic"}:
            self.pos, reward, event, terminated = self._apply_roll(self.pos, act + 1)

        elif self.mode == "stochastic":
            if act == 1:  # REROLL
                if self.can_reroll == 1:
                    self.current_roll = int(self.np_random.integers(1, 7))
                    self.can_reroll = 0
                    reward, event = 0.0, "reroll"
                else:
                    reward, event = self.rewards["invalid"], "invalid"
            else:  # KEEP
                self.pos, reward, event, terminated = self._apply_roll(self.pos, self.current_roll)
                if not terminated:
                    self.current_roll = int(self.np_random.integers(1, 7))
                    self.can_reroll = 1

        elif self.mode == "shield":
            if act == 1:  # USE_SHIELD
                if self.shield_left == 1:
                    if self.pos + self.current_roll > self.n_squares:
                        reward, event = self.rewards["invalid"], "invalid"
                    else:
                        self.pos, reward, event, terminated = self._apply_roll(
                            self.pos, self.current_roll, use_shield=True
                        )
                        self.shield_left = 0
                        if not terminated:
                            self.current_roll = int(self.np_random.integers(1, 7))
                else:
                    reward, event = self.rewards["invalid"], "invalid"
            else:  # MOVE
                self.pos, reward, event, terminated = self._apply_roll(self.pos, self.current_roll)
                if not terminated:
                    self.current_roll = int(self.np_random.integers(1, 7))

        else:  # multiplayer
            self.pos, reward, event, terminated = self._apply_roll(self.pos, act + 1)
            if terminated:
                winner = "agent"
            else:
                if self.enable_bump and self.pos == self.opp_pos and 1 < self.pos < self.n_squares:
                    self.opp_pos = max(1, self.opp_pos - 3)
                opp_roll = self._opponent_roll()
                self.opp_pos, _, _, opp_won = self._apply_roll(self.opp_pos, opp_roll)
                if opp_won:
                    reward = self.rewards["loss"]
                    event = "loss"
                    terminated = True
                    winner = "opponent"
                elif self.enable_bump and self.opp_pos == self.pos and 1 < self.pos < self.n_squares:
                    self.pos = max(1, self.pos - 3)

        if event == "snake":
            self.snakes_hit += 1
        elif event == "ladder":
            self.ladders_hit += 1
        elif event == "invalid":
            self.invalid_moves += 1

        self.last_reward = float(reward)
        self.last_event = event
        truncated = (not terminated) and (self.steps >= self.max_steps)

        return self._get_obs(), float(reward), terminated, truncated, self._info(winner=winner)

    def render(self) -> Optional[str]:
        if self.render_mode != "ansi":
            return None
        lines = [
            f"Square {self.pos}/{self.n_squares} | Step {self.steps} | Event: {self.last_event}"
        ]
        if self.mode == "stochastic":
            lines.append(f"Rolled d6: {self.current_roll} | Reroll left: {self.can_reroll}")
        elif self.mode == "shield":
            lines.append(f"Rolled d6: {self.current_roll} | Shield left: {self.shield_left}")
        elif self.mode == "multiplayer":
            lines.append(f"Opponent square: {self.opp_pos}/{self.n_squares}")
        return "\n".join(lines)