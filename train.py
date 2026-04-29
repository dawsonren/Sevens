from __future__ import annotations

import argparse
from collections import Counter

from sevens import GameEngine, RewardFunction
from sevens.policies import HeuristicPolicy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-ranks", type=int, default=5)
    parser.add_argument("--num-players", type=int, default=4)
    parser.add_argument("--num-games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    policies = [HeuristicPolicy(seed=args.seed + i) for i in range(args.num_players)]
    reward_fn = RewardFunction()

    wins: Counter[int] = Counter()
    total_reward: dict[int, float] = {i: 0.0 for i in range(args.num_players)}

    for g in range(args.num_games):
        engine = GameEngine(
            num_ranks=args.num_ranks,
            num_players=args.num_players,
            policies=policies,
            reward_fn=reward_fn,
            seed=args.seed + g,
        )
        transcript = engine.run_game()
        for t in transcript:
            total_reward[t.player_id] += t.reward
            if t.action_type == "win":
                wins[t.player_id] += 1

    print(f"Ran {args.num_games} games (num_ranks={args.num_ranks}, num_players={args.num_players})")
    print("Win rates:")
    for pid in range(args.num_players):
        rate = wins[pid] / args.num_games
        avg_r = total_reward[pid] / args.num_games
        print(f"  Player {pid}: {wins[pid]:5d} wins ({rate:6.2%})  avg reward {avg_r:+.3f}")


if __name__ == "__main__":
    main()
