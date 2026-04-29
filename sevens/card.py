from __future__ import annotations

import random
from dataclasses import dataclass

NUM_SUITS = 4
SPADES = 0


def anchor_rank(num_ranks: int) -> int:
    return (num_ranks + 1) // 2


@dataclass(frozen=True)
class Card:
    rank: int
    suit: int

    def __repr__(self) -> str:
        suit_names = {0: "S", 1: "H", 2: "D", 3: "C"}
        return f"{self.rank}{suit_names.get(self.suit, '?')}"


class Deck:
    def __init__(self, num_ranks: int):
        if num_ranks < 1:
            raise ValueError("num_ranks must be >= 1")
        self.num_ranks = num_ranks
        self.cards: list[Card] = [
            Card(rank=r, suit=s)
            for s in range(NUM_SUITS)
            for r in range(1, num_ranks + 1)
        ]

    def deal(self, num_players: int, rng: random.Random | None = None) -> list[list[Card]]:
        if num_players < 1:
            raise ValueError("num_players must be >= 1")
        rng = rng if rng is not None else random.Random()
        cards = list(self.cards)
        rng.shuffle(cards)

        hands: list[list[Card]] = [[] for _ in range(num_players)]
        for i, card in enumerate(cards):
            hands[i % num_players].append(card)
        return hands
