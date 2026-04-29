from __future__ import annotations

from .card import Card, NUM_SUITS, SPADES, anchor_rank


class GameState:
    def __init__(self, num_ranks: int, num_players: int, hands: list[list[Card]]):
        if len(hands) != num_players:
            raise ValueError("hands length must equal num_players")
        self.num_ranks = num_ranks
        self.num_players = num_players
        self.anchor = anchor_rank(num_ranks)

        # Sentinel: low > high means "nothing played for this suit yet"
        self.frontier: dict[int, tuple[int, int]] = {
            s: (self.anchor + 1, self.anchor - 1) for s in range(NUM_SUITS)
        }

        self.hands: list[set[Card]] = [set(h) for h in hands]

        # First player is the one holding the anchor of spades.
        anchor_spades = Card(self.anchor, SPADES)
        starter = None
        for pid, hand in enumerate(self.hands):
            if anchor_spades in hand:
                starter = pid
                break
        if starter is None:
            raise ValueError("No player holds the anchor of spades")
        self.current_player: int = starter

        self._winner: int | None = None

    # ---------- Helpers ----------

    def anchor_card(self) -> Card:
        return Card(self.anchor, SPADES)

    def _suit_empty(self, suit: int) -> bool:
        low, high = self.frontier[suit]
        return low > high

    def _on_board(self, card: Card) -> bool:
        low, high = self.frontier[card.suit]
        return low <= card.rank <= high

    def _spade_condition(self, card: Card) -> bool:
        if card.suit == SPADES:
            return True
        low, high = self.frontier[SPADES]
        return low <= card.rank <= high

    def _sequence_condition(self, card: Card) -> bool:
        low, high = self.frontier[card.suit]
        if self._suit_empty(card.suit):
            return card.rank == self.anchor
        if card.rank == low - 1:
            return True
        if card.rank == high + 1:
            return True
        return False

    def is_legal(self, card: Card) -> bool:
        return self._sequence_condition(card) and self._spade_condition(card)

    # ---------- Public API ----------

    def legal_plays(self, player_id: int) -> list[Card]:
        return [c for c in self.hands[player_id] if self.is_legal(c)]

    def play_card(self, player_id: int, card: Card) -> None:
        if player_id != self.current_player:
            raise ValueError(f"Not player {player_id}'s turn")
        if card not in self.hands[player_id]:
            raise ValueError(f"Player {player_id} does not hold {card}")
        if not self.is_legal(card):
            raise ValueError(f"Card {card} is not a legal play")

        self.hands[player_id].remove(card)
        low, high = self.frontier[card.suit]
        if self._suit_empty(card.suit):
            self.frontier[card.suit] = (card.rank, card.rank)
        elif card.rank == low - 1:
            self.frontier[card.suit] = (card.rank, high)
        elif card.rank == high + 1:
            self.frontier[card.suit] = (low, card.rank)

        if not self.hands[player_id]:
            self._winner = player_id
        else:
            self.current_player = (self.current_player + 1) % self.num_players

    def play_card_no_advance(self, player_id: int, card: Card) -> None:
        """Play a card without advancing the turn counter. Used for the immediate-play
        following a give, where the recipient is the current player."""
        if card not in self.hands[player_id]:
            raise ValueError(f"Player {player_id} does not hold {card}")
        if not self.is_legal(card):
            raise ValueError(f"Card {card} is not a legal play")

        self.hands[player_id].remove(card)
        low, high = self.frontier[card.suit]
        if self._suit_empty(card.suit):
            self.frontier[card.suit] = (card.rank, card.rank)
        elif card.rank == low - 1:
            self.frontier[card.suit] = (card.rank, high)
        elif card.rank == high + 1:
            self.frontier[card.suit] = (low, card.rank)

        if not self.hands[player_id]:
            self._winner = player_id

    def advance_turn(self) -> None:
        self.current_player = (self.current_player + 1) % self.num_players

    def request_card(self, requester_id: int) -> int:
        if requester_id != self.current_player:
            raise ValueError("Only current player may request")
        if self.legal_plays(requester_id):
            raise ValueError("Requester has legal plays; must play instead")
        return (requester_id + 1) % self.num_players

    def give_card(self, giver_id: int, recipient_id: int, card: Card) -> bool:
        if card not in self.hands[giver_id]:
            raise ValueError(f"Giver {giver_id} does not hold {card}")
        self.hands[giver_id].remove(card)
        self.hands[recipient_id].add(card)
        return self.is_legal(card)

    def is_terminal(self) -> bool:
        return self._winner is not None

    def winner(self) -> int | None:
        return self._winner
