from __future__ import annotations

import argparse
from collections import Counter

from sevens import GameEngine, RewardFunction
from sevens.policies import HeuristicPolicy, RLAgent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-ranks", type=int, default=5)
    parser.add_argument("--num-players", type=int, default=4)
    parser.add_argument("--num-games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--rl-seat", type=int, default=0)
    args = parser.parse_args()

    rl_agent = RLAgent(num_ranks=args.num_ranks, num_players=args.num_players)
    if args.checkpoint:
        rl_agent.load(args.checkpoint)

    policies = []
    for seat in range(args.num_players):
        if seat == args.rl_seat:
            policies.append(rl_agent)
        else:
            policies.append(HeuristicPolicy(seed=args.seed + seat))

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

    rl = args.rl_seat
    print(f"RL seat {rl}: {wins[rl]} wins ({wins[rl]/args.num_games:.2%})  "
          f"avg reward {total_reward[rl]/args.num_games:+.3f}")
    for pid in range(args.num_players):
        if pid == rl:
            continue
        print(f"Heuristic seat {pid}: {wins[pid]} wins ({wins[pid]/args.num_games:.2%})")


if __name__ == "__main__":
    main()
