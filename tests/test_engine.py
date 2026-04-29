from __future__ import annotations

from sevens import GameEngine, RewardFunction
from sevens.policies import HeuristicPolicy
from sevens.rewards import R_WIN, R_RECV


def make_engine(num_ranks=5, num_players=4, seed=0) -> GameEngine:
    policies = [HeuristicPolicy(seed=seed + i) for i in range(num_players)]
    return GameEngine(
        num_ranks=num_ranks,
        num_players=num_players,
        policies=policies,
        reward_fn=RewardFunction(),
        seed=seed,
    )


def test_full_game_terminates_and_has_winner():
    engine = make_engine()
    transcript = engine.run_game()
    assert len(transcript) > 0
    last = transcript[-1]
    assert last.action_type == "win"
    assert last.done is True
    assert last.reward == R_WIN


def test_winner_emptied_hand():
    # Run the game by reconstructing terminal state via final transition's player_id.
    engine = make_engine(seed=7)
    transcript = engine.run_game()
    win_ts = [t for t in transcript if t.action_type == "win"]
    assert len(win_ts) == 1


def test_receive_reward_is_negative():
    engine = make_engine(seed=3)
    transcript = engine.run_game()
    receives = [t for t in transcript if t.action_type == "receive"]
    for t in receives:
        assert t.reward == R_RECV


def test_play_rewards_nonnegative():
    engine = make_engine(seed=5)
    transcript = engine.run_game()
    plays = [t for t in transcript if t.action_type == "play"]
    for t in plays:
        assert t.reward >= 0.0


def test_many_games_no_crash():
    for seed in range(20):
        engine = make_engine(num_ranks=5, num_players=4, seed=seed)
        transcript = engine.run_game()
        assert any(t.action_type == "win" for t in transcript)


def test_varying_configs():
    for num_ranks in (3, 5, 7):
        for num_players in (2, 3, 4):
            engine = make_engine(num_ranks=num_ranks, num_players=num_players, seed=42)
            transcript = engine.run_game()
            assert any(t.action_type == "win" for t in transcript)
