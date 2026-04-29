# Sevens RL Simulation — Implementation Plan

## Overview

Build a modular, configurable simulation of the card game **Sevens** (4 suits, parameterized rank count and player count) with:
- A clean game engine
- Heuristic baseline policies
- An empty scaffold for a future RL agent

---

## Game Rules (Canonical Reference)

- **Deck**: 4 suits × `num_ranks` cards. Ranks are integers `1..num_ranks`. The anchor rank is `ceil(num_ranks / 2)` (e.g. rank 3 in a 1–5 game, rank 7 in a 1–13 game). Suit 0 is always **spades** (the reference suit).
- **Deal**: cards dealt as evenly as possible among `num_players`.
- **Turn order**: player holding the anchor of spades goes first.
- **Play condition**: to play card `(rank, suit)`, two conditions must both hold:
  1. `(rank ± 1, suit)` is already on the board (whichever side is closer to the anchor), OR the card is itself the anchor of that suit.
  2. `(rank, spades)` is already on the board, OR `suit == spades`.
- **Must play**: if a player has any legal play, they **must** play one.
- **Request rule**: if a player has no legal play, they must request a card from the next player in turn order. The next player selects a card from their hand and gives it; the recipient **may immediately play it** if it is now legal, before the turn passes.
- **Win condition**: first player to empty their hand wins.

---

## File Structure

```
sevens/
├── sevens/
│   ├── __init__.py
│   ├── card.py            # Card, Deck primitives
│   ├── game_state.py      # GameState: board frontier, hands, turn logic
│   ├── observation.py     # Observation: per-agent view of state
│   ├── engine.py          # GameEngine: runs a full game given policies
│   ├── policies/
│   │   ├── __init__.py
│   │   ├── base.py        # Abstract Policy base class
│   │   ├── heuristic.py   # RandomPlayPolicy, FurthestFromAnchorGivePolicy, HeuristicPolicy
│   │   └── rl_agent.py    # RLAgent scaffold (no implementation yet)
│   └── rewards.py         # RewardFunction: stateless reward computation
├── train.py               # Entry point: run simulation / training loop
├── evaluate.py            # Entry point: evaluate a policy against heuristic
└── tests/
    ├── test_card.py
    ├── test_game_state.py
    └── test_engine.py
```

---

## Module Specifications

### `card.py`

```python
@dataclass(frozen=True)
class Card:
    rank: int   # 1..num_ranks
    suit: int   # 0 = spades, 1 = hearts, 2 = diamonds, 3 = clubs

class Deck:
    def __init__(self, num_ranks: int)
    def deal(self, num_players: int) -> list[list[Card]]
    # Returns num_players hands; deals as evenly as possible
```

**Notes:**
- Suits are always integers 0–3; suit 0 is always spades.
- `anchor_rank = (num_ranks + 1) // 2`

---

### `game_state.py`

This is the heart of the simulation. It tracks everything needed to determine legality and drive turn progression.

```python
class GameState:
    def __init__(self, num_ranks: int, num_players: int, hands: list[list[Card]])

    # Board frontier: for each suit, the current (low, high) extent of played cards.
    # Initialized to (anchor+1, anchor-1) meaning "nothing played yet".
    # After anchor of spades is played: spades frontier becomes (anchor, anchor).
    frontier: dict[int, tuple[int, int]]   # suit -> (low_end, high_end)

    hands: list[set[Card]]                 # hands[player_id] = set of cards held
    current_player: int
    num_ranks: int
    num_players: int

    def legal_plays(self, player_id: int) -> list[Card]
    # Returns all cards in player's hand satisfying both play conditions.

    def play_card(self, player_id: int, card: Card) -> None
    # Validates legality, removes card from hand, updates frontier, advances turn.

    def request_card(self, requester_id: int) -> int
    # Validates that requester has no legal plays.
    # Returns the player_id who will be asked (next player in order).
    # Does NOT execute the give — that is a separate action.

    def give_card(self, giver_id: int, recipient_id: int, card: Card) -> bool
    # Transfers card from giver to recipient.
    # Returns True if the card is immediately playable by recipient (so engine can offer immediate play).

    def is_terminal(self) -> bool
    def winner(self) -> int | None

    def anchor_card(self) -> Card
    # Returns Card(anchor_rank, 0) — the starting card (7 of spades equivalent).
```

**Frontier encoding detail:**
- `frontier[suit] = (low, high)` means cards from rank `low` to rank `high` have been played for that suit.
- A card `(rank, suit)` is on the board iff `low <= rank <= high`.
- Initially: `frontier[suit] = (anchor+1, anchor-1)` — empty sentinel (low > high means nothing played).
- Spade condition: `(rank, spades)` is on board iff `frontier[0][0] <= rank <= frontier[0][1]`.

---

### `observation.py`

The per-agent view passed to policies at decision time. This is what the RL agent will eventually learn from.

```python
@dataclass
class Observation:
    # Board frontier — spades first
    spades_low: int
    spades_high: int
    other_frontiers: list[tuple[int, int]]   # [(low, high)] for suits 1,2,3 in order

    # Hand decomposition
    spades_playable: list[Card]    # spades in hand that are currently legal
    spades_blocked: list[Card]     # spades in hand that are not currently legal
    other_playable: list[Card]     # non-spades in hand that are currently legal
    other_blocked: list[Card]      # non-spades in hand that are not currently legal

    # Context
    num_cards_in_hand: int
    player_id: int
    is_give_context: bool          # True if this observation is for a give decision

    # Convenience
    @property
    def all_playable(self) -> list[Card]
    @property
    def hand_size(self) -> int
```

**Why this decomposition:**
- Spades are separated because they have dual unlock value.
- Playable/blocked split directly surfaces the action-relevant structure.
- `is_give_context` distinguishes the two policy heads.

---

### `rewards.py`

Stateless reward computation — takes events and returns scalar rewards.

```python
R_WIN   = 20.0
R_PLAY  = 1.0      # playing a card when you had a real choice
R_RECV  = -1.0     # receiving a card (had to request)
R_GIVE  = 0.5      # base reward for giving a card away
R_GIVE_BLOCKED_BONUS = 0.5   # extra reward if the card given was blocked (bad for recipient)

class RewardFunction:
    def on_play(self, obs: Observation, card: Card) -> float:
        # Returns R_PLAY if len(obs.all_playable) > 1, else 0.0 (forced move)

    def on_receive(self) -> float:
        # Returns R_RECV always

    def on_give(self, obs: Observation, card_given: Card) -> float:
        # Returns R_GIVE + R_GIVE_BLOCKED_BONUS if card_given was in obs.other_blocked or obs.spades_blocked

    def on_win(self) -> float:
        # Returns R_WIN
```

---

### `policies/base.py`

```python
from abc import ABC, abstractmethod

class Policy(ABC):
    @abstractmethod
    def choose_play(self, obs: Observation) -> Card:
        """Select a card to play. Called only when obs.all_playable is non-empty."""
        ...

    @abstractmethod
    def choose_give(self, obs: Observation) -> Card:
        """Select a card to give. Called when is_give_context=True."""
        ...
```

---

### `policies/heuristic.py`

Two concrete heuristic policies, composed into one `HeuristicPolicy`.

```python
class RandomPlayPolicy(Policy):
    """choose_play: uniformly random from legal plays."""

class FurthestFromAnchorGivePolicy(Policy):
    """
    choose_give: give the card whose rank is furthest from the anchor rank.
    Tiebreak: prefer non-spades (spades have unlock value, keep them).
    Tiebreak further: prefer a card in a suit where you have more cards
    (offloading a suit you're less invested in).
    """

class HeuristicPolicy(Policy):
    """Combines RandomPlayPolicy for play and FurthestFromAnchorGivePolicy for give."""
```

---

### `policies/rl_agent.py`

Empty scaffold — no learning logic yet.

```python
class RLAgent(Policy):
    def __init__(self, num_ranks: int, num_players: int):
        # Placeholder: initialize network / value function here later
        pass

    def choose_play(self, obs: Observation) -> Card:
        # TODO: implement RL policy
        # For now: random fallback
        raise NotImplementedError

    def choose_give(self, obs: Observation) -> Card:
        # TODO: implement RL give policy
        raise NotImplementedError

    def update(self, obs: Observation, action: Card, reward: float, next_obs: Observation, done: bool):
        # TODO: learning update (Q-learning, policy gradient, etc.)
        pass

    def save(self, path: str): pass
    def load(self, path: str): pass
```

---

### `engine.py`

Orchestrates a full game. Calls policies, applies rewards, returns a game transcript.

```python
@dataclass
class Transition:
    player_id: int
    obs: Observation
    action: Card
    action_type: Literal["play", "give"]
    reward: float
    next_obs: Observation
    done: bool

class GameEngine:
    def __init__(
        self,
        num_ranks: int,
        num_players: int,
        policies: list[Policy],         # len must equal num_players
        reward_fn: RewardFunction,
        seed: int | None = None,
    )

    def run_game(self) -> list[Transition]:
        """
        Runs one complete game. Returns full transcript of transitions.

        Turn loop:
          1. Build Observation for current player.
          2. Check legal plays.
             a. If non-empty: call policy.choose_play(), apply play_card(), emit Transition.
             b. If empty: emit receive penalty for current player,
                build give Observation for next player,
                call next_player.choose_give(), apply give_card(),
                check if received card is immediately playable,
                  if yes: current player plays it (emit Transition),
                  if no: turn passes to next player.
          3. Check is_terminal(). If so, emit win reward and return transcript.
        """
```

---

### `train.py`

Entry point for running simulations.

```python
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-ranks", type=int, default=5)
    parser.add_argument("--num-players", type=int, default=4)
    parser.add_argument("--num-games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)

    # Instantiates 4 HeuristicPolicy agents, runs num_games, prints win rates.
```

---

### `evaluate.py`

Entry point for pitting an RL agent against heuristics.

```python
def main():
    # Load RLAgent from checkpoint, fill remaining seats with HeuristicPolicy,
    # run num_games, report win rate + avg reward per game for RL agent.
```

---

## Implementation Notes for Claude Code

1. **Anchor rank formula**: `anchor = (num_ranks + 1) // 2`. For `num_ranks=5`, anchor=3. For `num_ranks=13`, anchor=7.

2. **Frontier sentinel**: initialize `frontier[suit] = (anchor + 1, anchor - 1)` so that `low > high` means "nothing played." The first card played in a suit must be its anchor (spades first), which sets `frontier[suit] = (anchor, anchor)`.

3. **Spade unlock check**: `(rank, suit)` satisfies the spade condition iff `suit == 0` OR `frontier[0][0] <= rank <= frontier[0][1]`.

4. **Sequence condition**: `(rank, suit)` satisfies the sequence condition iff:
   - `rank == anchor` and `frontier[suit] == (anchor+1, anchor-1)` (playing the anchor itself), OR
   - `rank == frontier[suit][0] - 1` (extending low end), OR
   - `rank == frontier[suit][1] + 1` (extending high end)

5. **Give → immediate play**: after `give_card()`, check `legal_plays(recipient)` — if the new card appears there, offer the recipient a play action before advancing the turn counter.

6. **Turn order for requests**: "next player" means `(current_player + 1) % num_players`. The giver does NOT lose their own upcoming turn — the request is resolved within the current player's turn slot.

7. **Reproducibility**: thread `seed` through `Deck.deal()` and any random policy choices via a seeded `random.Random` instance, not the global state.

8. **Tests to write**:
   - `test_card.py`: deck size, deal evenness
   - `test_game_state.py`: legal_plays correctness at game start (only anchor of spades), frontier update after play, give→immediate-play detection
   - `test_engine.py`: full game terminates, winner has empty hand, transcript reward signs are correct

---

## Open Questions (Deferred)

- **RL algorithm choice**: Q-learning vs. policy gradient vs. actor-critic. State space with hand + frontier is small enough for tabular or shallow-net approaches in the reduced game.
- **Observation encoding for RL**: the `Observation` dataclass will need a `.to_vector() -> np.ndarray` method once we commit to a network architecture.
- **Heuristic play policy upgrade**: the `FurthestFromAnchorGivePolicy` give heuristic is well-defined; the play heuristic (`RandomPlayPolicy`) is intentionally weak. A stronger heuristic for the RL agent to train against — preferring to play cards that unblock others in hand, or prioritizing extreme ranks — should be designed as a second milestone.