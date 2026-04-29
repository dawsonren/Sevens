from __future__ import annotations

from .card import Card

SUIT_EMOJI = ["♠", "♥", "♦", "♣"]
SUIT_NAMES = ["Spades", "Hearts", "Diamonds", "Clubs"]


def suit_emoji(suit: int) -> str:
    return SUIT_EMOJI[suit]


def suit_name(suit: int) -> str:
    return SUIT_NAMES[suit]


def rank_label(rank: int, num_ranks: int) -> str:
    if num_ranks == 13:
        return {1: "A", 11: "J", 12: "Q", 13: "K"}.get(rank, str(rank))
    return str(rank)


def card_label(card: Card, num_ranks: int) -> str:
    return f"{rank_label(card.rank, num_ranks)}{suit_emoji(card.suit)}"
