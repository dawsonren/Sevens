from __future__ import annotations

import random

from sevens.card import Card, Deck, NUM_SUITS, anchor_rank


def test_anchor_rank():
    assert anchor_rank(5) == 3
    assert anchor_rank(13) == 7
    assert anchor_rank(1) == 1


def test_deck_size():
    for n in (1, 5, 13):
        deck = Deck(n)
        assert len(deck.cards) == n * NUM_SUITS
        assert len(set(deck.cards)) == n * NUM_SUITS


def test_deck_contents():
    deck = Deck(5)
    expected = {Card(r, s) for r in range(1, 6) for s in range(NUM_SUITS)}
    assert set(deck.cards) == expected


def test_deal_evenness():
    deck = Deck(13)  # 52 cards
    rng = random.Random(0)
    hands = deck.deal(4, rng=rng)
    assert len(hands) == 4
    assert all(len(h) == 13 for h in hands)
    flat = [c for h in hands for c in h]
    assert len(set(flat)) == 52


def test_deal_uneven():
    deck = Deck(5)  # 20 cards
    hands = deck.deal(3, rng=random.Random(1))
    sizes = sorted(len(h) for h in hands)
    # 20 / 3 = 7,7,6
    assert sizes == [6, 7, 7]
