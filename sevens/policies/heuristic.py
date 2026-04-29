from __future__ import annotations

import random
from collections import Counter

from ..card import Card, SPADES, anchor_rank
from ..observation import Observation
from .base import Policy


class RandomPlayPolicy(Policy):
    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def choose_play(self, obs: Observation) -> Card:
        playable = obs.all_playable
        if not playable:
            raise ValueError("choose_play called with no playable cards")
        return self._rng.choice(playable)

    def choose_give(self, obs: Observation) -> Card:
        raise NotImplementedError("RandomPlayPolicy does not implement choose_give")


class FurthestFromAnchorGivePolicy(Policy):
    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def choose_play(self, obs: Observation) -> Card:
        raise NotImplementedError(
            "FurthestFromAnchorGivePolicy does not implement choose_play"
        )

    def choose_give(self, obs: Observation) -> Card:
        hand = obs.hand
        if not hand:
            raise ValueError("choose_give called with empty hand")

        anchor = anchor_rank(obs.num_ranks)
        suit_counts = Counter(c.suit for c in hand)

        def key(card: Card) -> tuple[int, int, int]:
            # Primary: maximize distance from anchor (negate for min-sort).
            distance = -abs(card.rank - anchor)
            # Tiebreak: prefer non-spades (spades=0; non-spades=1 wins as smaller? we want non-spades first)
            # We want to PREFER non-spades, i.e. give non-spades. So spades gets a higher (worse) key value.
            spade_pen = 1 if card.suit == SPADES else 0
            # Tiebreak further: prefer suits where we have MORE cards (offload less-invested... wait,
            # plan says "prefer a card in a suit where you have more cards"). Negate count so larger
            # counts sort first.
            count_pref = -suit_counts[card.suit]
            return (distance, spade_pen, count_pref)

        return min(hand, key=key)


class HeuristicPolicy(Policy):
    def __init__(self, seed: int | None = None):
        self._play = RandomPlayPolicy(seed=seed)
        self._give = FurthestFromAnchorGivePolicy(seed=seed)

    def choose_play(self, obs: Observation) -> Card:
        return self._play.choose_play(obs)

    def choose_give(self, obs: Observation) -> Card:
        return self._give.choose_give(obs)
