from __future__ import annotations

from .card import Card
from .observation import Observation

R_WIN = 20.0
R_PLAY = 1.0
R_RECV = -1.0
R_GIVE = 0.5
R_GIVE_BLOCKED_BONUS = 0.5


class RewardFunction:
    def on_play(self, obs: Observation, card: Card) -> float:
        return R_PLAY if len(obs.all_playable) > 1 else 0.0

    def on_receive(self) -> float:
        return R_RECV

    def on_give(self, obs: Observation, card_given: Card) -> float:
        was_blocked = (
            card_given in obs.other_blocked or card_given in obs.spades_blocked
        )
        return R_GIVE + (R_GIVE_BLOCKED_BONUS if was_blocked else 0.0)

    def on_win(self) -> float:
        return R_WIN
