from __future__ import annotations

from ..card import Card
from ..observation import Observation
from .base import Policy


class RLAgent(Policy):
    def __init__(self, num_ranks: int, num_players: int):
        self.num_ranks = num_ranks
        self.num_players = num_players
        # TODO: initialize network / value function

    def choose_play(self, obs: Observation) -> Card:
        raise NotImplementedError

    def choose_give(self, obs: Observation) -> Card:
        raise NotImplementedError

    def update(
        self,
        obs: Observation,
        action: Card,
        reward: float,
        next_obs: Observation,
        done: bool,
    ) -> None:
        # TODO: learning update
        pass

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass
