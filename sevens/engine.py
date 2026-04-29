from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from .card import Card, Deck
from .game_state import GameState
from .observation import Observation, build_observation
from .policies.base import Policy
from .rewards import RewardFunction


@dataclass
class Transition:
    player_id: int
    obs: Observation
    action: Card | None
    action_type: Literal["play", "give", "receive", "win"]
    reward: float
    next_obs: Observation | None
    done: bool


class GameEngine:
    def __init__(
        self,
        num_ranks: int,
        num_players: int,
        policies: list[Policy],
        reward_fn: RewardFunction,
        seed: int | None = None,
    ):
        if len(policies) != num_players:
            raise ValueError("policies length must equal num_players")
        self.num_ranks = num_ranks
        self.num_players = num_players
        self.policies = policies
        self.reward_fn = reward_fn
        self.seed = seed
        self._rng = random.Random(seed)

    def _new_state(self) -> GameState:
        deck = Deck(self.num_ranks)
        hands = deck.deal(self.num_players, rng=self._rng)
        return GameState(self.num_ranks, self.num_players, hands)

    def run_game(self) -> list[Transition]:
        state = self._new_state()
        transcript: list[Transition] = []
        max_steps = 10_000
        steps = 0

        while not state.is_terminal():
            steps += 1
            if steps > max_steps:
                raise RuntimeError("Game exceeded max steps; possible infinite loop")

            current = state.current_player
            obs = build_observation(state, current, is_give_context=False)
            legal = state.legal_plays(current)

            if legal:
                card = self.policies[current].choose_play(obs)
                if card not in legal:
                    raise ValueError(
                        f"Policy chose illegal play {card}; legal={legal}"
                    )
                reward = self.reward_fn.on_play(obs, card)
                state.play_card(current, card)
                done = state.is_terminal()
                next_obs = build_observation(state, current) if not done else None
                transcript.append(
                    Transition(
                        player_id=current,
                        obs=obs,
                        action=card,
                        action_type="play",
                        reward=reward,
                        next_obs=next_obs,
                        done=done,
                    )
                )
                if done:
                    transcript.append(
                        Transition(
                            player_id=current,
                            obs=obs,
                            action=None,
                            action_type="win",
                            reward=self.reward_fn.on_win(),
                            next_obs=None,
                            done=True,
                        )
                    )
                    return transcript
            else:
                # No legal plays: receive penalty, then ask next player to give.
                recv_reward = self.reward_fn.on_receive()
                transcript.append(
                    Transition(
                        player_id=current,
                        obs=obs,
                        action=None,
                        action_type="receive",
                        reward=recv_reward,
                        next_obs=None,
                        done=False,
                    )
                )

                giver = state.request_card(current)
                give_obs = build_observation(state, giver, is_give_context=True)
                if not state.hands[giver]:
                    # Edge case: giver has no cards. Pass the turn.
                    state.advance_turn()
                    continue

                gift = self.policies[giver].choose_give(give_obs)
                if gift not in state.hands[giver]:
                    raise ValueError(
                        f"Giver {giver} chose card {gift} not in hand"
                    )
                give_reward = self.reward_fn.on_give(give_obs, gift)
                immediately_playable = state.give_card(giver, current, gift)

                give_next_obs = build_observation(state, giver)
                transcript.append(
                    Transition(
                        player_id=giver,
                        obs=give_obs,
                        action=gift,
                        action_type="give",
                        reward=give_reward,
                        next_obs=give_next_obs,
                        done=False,
                    )
                )

                if immediately_playable:
                    play_obs = build_observation(state, current)
                    play_reward = self.reward_fn.on_play(play_obs, gift)
                    state.play_card_no_advance(current, gift)
                    done = state.is_terminal()
                    next_obs = (
                        build_observation(state, current) if not done else None
                    )
                    transcript.append(
                        Transition(
                            player_id=current,
                            obs=play_obs,
                            action=gift,
                            action_type="play",
                            reward=play_reward,
                            next_obs=next_obs,
                            done=done,
                        )
                    )
                    if done:
                        transcript.append(
                            Transition(
                                player_id=current,
                                obs=play_obs,
                                action=None,
                                action_type="win",
                                reward=self.reward_fn.on_win(),
                                next_obs=None,
                                done=True,
                            )
                        )
                        return transcript
                    state.advance_turn()
                else:
                    state.advance_turn()

        return transcript
