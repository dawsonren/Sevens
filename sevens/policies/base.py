from __future__ import annotations

from abc import ABC, abstractmethod

from ..card import Card
from ..observation import Observation


class Policy(ABC):
    @abstractmethod
    def choose_play(self, obs: Observation) -> Card:
        ...

    @abstractmethod
    def choose_give(self, obs: Observation) -> Card:
        ...
