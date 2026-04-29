from __future__ import annotations

import random

from sevens.card import Card, Deck, NUM_SUITS, SPADES, anchor_rank
from sevens.game_state import GameState


def make_state(num_ranks=5, num_players=4, seed=0) -> GameState:
    deck = Deck(num_ranks)
    hands = deck.deal(num_players, rng=random.Random(seed))
    return GameState(num_ranks, num_players, hands)


def test_initial_legal_plays_only_anchor_of_spades():
    state = make_state()
    anchor = anchor_rank(state.num_ranks)
    starter = state.current_player
    plays = state.legal_plays(starter)
    assert plays == [Card(anchor, SPADES)]
    # Other players have no legal plays initially.
    for pid in range(state.num_players):
        if pid == starter:
            continue
        assert state.legal_plays(pid) == []


def test_play_anchor_updates_frontier():
    state = make_state()
    starter = state.current_player
    anchor = anchor_rank(state.num_ranks)
    state.play_card(starter, Card(anchor, SPADES))
    assert state.frontier[SPADES] == (anchor, anchor)


def test_play_extends_low_and_high():
    # Construct a hand-tailored state to exercise frontier extension.
    num_ranks = 5
    anchor = anchor_rank(num_ranks)  # 3
    # Player 0 holds anchor of spades + adjacent spades + adjacent hearts.
    p0 = [Card(anchor, SPADES), Card(anchor - 1, SPADES), Card(anchor + 1, SPADES),
          Card(anchor, 1), Card(anchor + 1, 1)]
    p1 = [Card(r, s) for s in range(NUM_SUITS) for r in range(1, num_ranks + 1)
          if Card(r, s) not in set(p0)]
    state = GameState(num_ranks, 2, [p0, p1])
    assert state.current_player == 0

    state.play_card(0, Card(anchor, SPADES))
    # Now spades anchor is on board. Player 1's turn, but they may have no plays.
    # Force back to player 0 by checking we can play next.
    # Manually advance to player 0 by playing whatever player 1 has if anything.
    # Simpler: directly test legal_plays for player 0.
    state.current_player = 0
    legal = set(state.legal_plays(0))
    # Spades adjacent to anchor are legal (both directions).
    assert Card(anchor - 1, SPADES) in legal
    assert Card(anchor + 1, SPADES) in legal
    # Hearts anchor is legal because spades anchor is on board.
    assert Card(anchor, 1) in legal
    # Hearts non-anchor (anchor+1) is not legal because hearts frontier is empty.
    assert Card(anchor + 1, 1) not in legal

    state.play_card(0, Card(anchor + 1, SPADES))
    assert state.frontier[SPADES] == (anchor, anchor + 1)
    state.current_player = 0
    state.play_card(0, Card(anchor - 1, SPADES))
    assert state.frontier[SPADES] == (anchor - 1, anchor + 1)


def test_spade_unlock_blocks_other_suits():
    num_ranks = 5
    anchor = anchor_rank(num_ranks)
    # Player 0 has anchor of hearts but spades anchor not yet played by anyone.
    p0 = [Card(anchor, 1)]
    # Player 1 holds anchor of spades.
    p1 = [Card(anchor, SPADES)]
    # fill remaining
    used = {Card(anchor, 1), Card(anchor, SPADES)}
    rest = [Card(r, s) for s in range(NUM_SUITS) for r in range(1, num_ranks + 1)
            if Card(r, s) not in used]
    p0 += rest[: len(rest) // 2]
    p1 += rest[len(rest) // 2 :]
    state = GameState(num_ranks, 2, [p0, p1])
    # Starter is player 1 (holds anchor of spades).
    assert state.current_player == 1
    # Player 0 cannot play hearts anchor yet — spades not unlocked.
    assert Card(anchor, 1) not in state.legal_plays(0)


def test_request_and_give_immediate_play():
    num_ranks = 5
    anchor = anchor_rank(num_ranks)
    # Player 0 holds anchor of spades. Player 1 holds anchor of hearts.
    p0 = [Card(anchor, SPADES)]
    p1 = [Card(anchor, 1)]
    # Distribute the rest: ensure player 0 has only the anchor of spades to start;
    # after playing it, player 0 has no legal plays and must request.
    used = {Card(anchor, SPADES), Card(anchor, 1)}
    rest = [Card(r, s) for s in range(NUM_SUITS) for r in range(1, num_ranks + 1)
            if Card(r, s) not in used]
    # Give all "rest" cards that are non-adjacent to anchor in spades to player 1, and a couple
    # filler cards to player 0 that are NOT legal after spades anchor is played.
    p0 += [Card(1, 1), Card(num_ranks, 1)]  # hearts 1 and 5 — not adjacent yet
    p1 += [c for c in rest if c not in {Card(1, 1), Card(num_ranks, 1)}]
    state = GameState(num_ranks, 2, [p0, p1])
    state.play_card(0, Card(anchor, SPADES))
    # Now it's player 1's turn. Force back to player 0 to test request.
    state.current_player = 0
    assert state.legal_plays(0) == []
    giver = state.request_card(0)
    assert giver == 1
    immediately_playable = state.give_card(1, 0, Card(anchor, 1))
    assert immediately_playable is True
    # Now player 0 has the hearts anchor and it should be in their legal plays.
    assert Card(anchor, 1) in state.legal_plays(0)


def test_winner_set_when_hand_emptied():
    num_ranks = 1
    # Anchor = 1. 4 cards total. Each suit has only the anchor.
    # Player 0 holds spades anchor; rest distributed to other players.
    deck = Deck(num_ranks)
    hands = [[] for _ in range(4)]
    hands[0] = [Card(1, SPADES)]
    hands[1] = [Card(1, 1)]
    hands[2] = [Card(1, 2)]
    hands[3] = [Card(1, 3)]
    state = GameState(num_ranks, 4, hands)
    state.play_card(0, Card(1, SPADES))
    assert state.is_terminal()
    assert state.winner() == 0
