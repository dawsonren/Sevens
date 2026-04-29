from __future__ import annotations

from dataclasses import dataclass, field

from .card import Card, NUM_SUITS, SPADES
from .game_state import GameState


@dataclass
class Observation:
    spades_low: int
    spades_high: int
    other_frontiers: list[tuple[int, int]]

    spades_playable: list[Card] = field(default_factory=list)
    spades_blocked: list[Card] = field(default_factory=list)
    other_playable: list[Card] = field(default_factory=list)
    other_blocked: list[Card] = field(default_factory=list)

    num_cards_in_hand: int = 0
    player_id: int = 0
    is_give_context: bool = False

    num_ranks: int = 0
    num_players: int = 0

    @property
    def all_playable(self) -> list[Card]:
        return self.spades_playable + self.other_playable

    @property
    def all_blocked(self) -> list[Card]:
        return self.spades_blocked + self.other_blocked

    @property
    def hand(self) -> list[Card]:
        return self.all_playable + self.all_blocked

    @property
    def hand_size(self) -> int:
        return self.num_cards_in_hand


def build_observation(
    state: GameState, player_id: int, is_give_context: bool = False
) -> Observation:
    spades_low, spades_high = state.frontier[SPADES]
    other_frontiers = [state.frontier[s] for s in range(1, NUM_SUITS)]

    spades_playable: list[Card] = []
    spades_blocked: list[Card] = []
    other_playable: list[Card] = []
    other_blocked: list[Card] = []

    for card in state.hands[player_id]:
        legal = state.is_legal(card)
        if card.suit == SPADES:
            (spades_playable if legal else spades_blocked).append(card)
        else:
            (other_playable if legal else other_blocked).append(card)

    return Observation(
        spades_low=spades_low,
        spades_high=spades_high,
        other_frontiers=other_frontiers,
        spades_playable=sorted(spades_playable, key=lambda c: (c.suit, c.rank)),
        spades_blocked=sorted(spades_blocked, key=lambda c: (c.suit, c.rank)),
        other_playable=sorted(other_playable, key=lambda c: (c.suit, c.rank)),
        other_blocked=sorted(other_blocked, key=lambda c: (c.suit, c.rank)),
        num_cards_in_hand=len(state.hands[player_id]),
        player_id=player_id,
        is_give_context=is_give_context,
        num_ranks=state.num_ranks,
        num_players=state.num_players,
    )
