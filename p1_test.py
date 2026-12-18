from gymnasium.utils.env_checker import check_env
from configs.boards import BOARDS
from configs.rewards import REWARD_PROFILES
from envs.smart_dice_env import SmartDiceEnv
from envs.wrappers import EpisodeMetricsWrapper, OneHotObsWrapper
from agents.classical import bfs_shortest_path, value_iteration_core, value_iteration_stochastic


def main() -> None:
    b30, b50, b100, trap50 = (
        BOARDS["core_30"], BOARDS["core_50"], BOARDS["core_100"], BOARDS["c6_trap_50"]
    )

    print("=== 1. Gymnasium check_env() across all modes ===")
    tests = [
        ("core (index)", SmartDiceEnv(b30.n_squares, b30.snakes, b30.ladders, mode="core")),
        ("core (onehot)", OneHotObsWrapper(SmartDiceEnv(b30.n_squares, b30.snakes, b30.ladders, mode="core"))),
        ("stochastic (C1)", SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="stochastic")),
        ("shield (C2)", SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="shield")),
        ("dynamic full (C3)", SmartDiceEnv(30, mode="dynamic", obs_mode="full", n_snakes=3, n_ladders=3)),
        ("dynamic partial (C3)", SmartDiceEnv(30, mode="dynamic", obs_mode="partial", n_snakes=3, n_ladders=3)),
        ("multiplayer (C4)", EpisodeMetricsWrapper(SmartDiceEnv(b50.n_squares, b50.snakes, b50.ladders, mode="multiplayer", enable_bump=True))),
    ]
    for name, env in tests:
        check_env(env, warn=True, skip_render_check=True)
        print(f"  [PASS] {name} | obs={env.observation_space} | act={env.action_space}")

    print("\n=== 2. Act 1 Classical Baselines (BFS vs Value Iteration) ===")
    for b in (b30, b50, b100):
        bfs = bfs_shortest_path(b.n_squares, b.snakes, b.ladders)
        vi = value_iteration_core(b.n_squares, b.snakes, b.ladders)
        print(
            f"  {b.name}: BFS={bfs['min_moves']} moves (ret={bfs['total_reward']:.0f}) | "
            f"VI={vi['moves']} moves (ret={vi['total_reward']:.0f}, goal={vi['reached_goal']})"
        )

    print("\n=== 3. C1/C2 Stochastic Exact VI Start Values (Board 50) ===")
    vi_c1 = value_iteration_stochastic(b50.n_squares, b50.snakes, b50.ladders, mode="stochastic")
    vi_c2 = value_iteration_stochastic(b50.n_squares, b50.snakes, b50.ladders, mode="shield")
    print(f"  C1 Stochastic (1 reroll/turn) V(start) = {vi_c1['start_value']:.2f}")
    print(f"  C2 Shield (1 dodge/game)      V(start) = {vi_c2['start_value']:.2f}")

    print("\n=== 4. C6 Reward-Hacking Sanity Check (c6_trap_50 + bloated_ladder) ===")
    vi_hack = value_iteration_core(
        trap50.n_squares, trap50.snakes, trap50.ladders, rewards=REWARD_PROFILES["bloated_ladder"]
    )
    print(
        f"  Reached goal? {vi_hack['reached_goal']} | moves={vi_hack['moves']} | "
        f"farmed return={vi_hack['total_reward']:.0f}"
    )


if __name__ == "__main__":
    main()