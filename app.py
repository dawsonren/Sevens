from __future__ import annotations

import random

import streamlit as st

from sevens.card import Card, Deck, NUM_SUITS, SPADES, anchor_rank
from sevens.display import card_label, rank_label, suit_emoji, suit_name
from sevens.game_state import GameState
from sevens.observation import build_observation
from sevens.policies import HeuristicPolicy

st.set_page_config(page_title="Sevens", page_icon="🃏", layout="wide")


# ---------- Session state helpers ----------

def init_session() -> None:
    if "phase" not in st.session_state:
        st.session_state.phase = "setup"
    if "log" not in st.session_state:
        st.session_state.log = []


def reset_to_setup() -> None:
    for k in ("state", "bot_policies", "human_seat", "pending", "log",
              "num_ranks", "num_players"):
        st.session_state.pop(k, None)
    st.session_state.phase = "setup"


def start_game(num_ranks: int, num_players: int, human_seat: int, seed: int) -> None:
    rng = random.Random(seed)
    deck = Deck(num_ranks)
    hands = deck.deal(num_players, rng=rng)
    state = GameState(num_ranks, num_players, hands)
    bot_policies = [
        HeuristicPolicy(seed=seed + 1 + i) if i != human_seat else None
        for i in range(num_players)
    ]
    st.session_state.state = state
    st.session_state.bot_policies = bot_policies
    st.session_state.human_seat = human_seat
    st.session_state.num_ranks = num_ranks
    st.session_state.num_players = num_players
    st.session_state.pending = None
    st.session_state.log = [f"Game started: {num_players} players, ranks 1–{num_ranks}."]
    st.session_state.phase = "playing"
    advance_until_human()


def log(msg: str) -> None:
    st.session_state.log.append(msg)


# ---------- Engine driver ----------

def advance_until_human() -> None:
    """Run bot actions until the human seat is the actor, or the game ends.

    Sets st.session_state.pending describing what the human must do next.
    """
    state: GameState = st.session_state.state
    human: int = st.session_state.human_seat
    nr: int = st.session_state.num_ranks

    safety = 0
    while not state.is_terminal():
        safety += 1
        if safety > 5000:
            log("Aborting: too many bot steps.")
            break

        current = state.current_player
        legal = state.legal_plays(current)

        if current == human:
            if legal:
                st.session_state.pending = {"kind": "play"}
            else:
                giver = (current + 1) % state.num_players
                # If giver is also human (e.g. 1-player edge case), still fine.
                if giver == human:
                    # Can't give to yourself — skip turn (pathological; unlikely).
                    state.advance_turn()
                    continue
                # Human must wait for bot to give. Run the bot give now.
                bot_give_to_human(giver, current)
                continue
            return

        # Bot turn.
        if legal:
            obs = build_observation(state, current, is_give_context=False)
            card = st.session_state.bot_policies[current].choose_play(obs)
            state.play_card(current, card)
            log(f"Player {current} played {card_label(card, nr)}.")
        else:
            giver = (current + 1) % state.num_players
            log(f"Player {current} has no legal plays — requests from Player {giver}.")
            if giver == human:
                # Bot is requesting from human. Pause and ask human to give.
                st.session_state.pending = {"kind": "give", "to": current}
                return
            # Bot-to-bot give.
            give_obs = build_observation(state, giver, is_give_context=True)
            if not state.hands[giver]:
                state.advance_turn()
                continue
            gift = st.session_state.bot_policies[giver].choose_give(give_obs)
            playable = state.give_card(giver, current, gift)
            log(f"Player {giver} gave {card_label(gift, nr)} to Player {current}.")
            if playable:
                state.play_card_no_advance(current, gift)
                log(f"Player {current} immediately played {card_label(gift, nr)}.")
                if state.is_terminal():
                    break
                state.advance_turn()
            else:
                state.advance_turn()

    if state.is_terminal():
        st.session_state.phase = "game_over"
        log(f"Player {state.winner()} wins!")


def bot_give_to_human(giver: int, recipient: int) -> None:
    state: GameState = st.session_state.state
    nr = st.session_state.num_ranks
    if not state.hands[giver]:
        state.advance_turn()
        return
    give_obs = build_observation(state, giver, is_give_context=True)
    gift = st.session_state.bot_policies[giver].choose_give(give_obs)
    playable = state.give_card(giver, recipient, gift)
    log(f"Player {giver} gave {card_label(gift, nr)} to you.")
    if playable:
        # Per rules: human MAY play it. Offer choice.
        st.session_state.pending = {"kind": "immediate_play", "card": gift}
    else:
        state.advance_turn()
        st.session_state.pending = None


# ---------- Setup view ----------

def render_setup() -> None:
    st.title("🃏 Sevens")
    st.markdown(
        "Play a card adjacent to the board frontier. The middle card of each suit "
        "starts a row. Spades are special — a non-spade can only be played once "
        "the matching spade is on the board."
    )

    with st.form("setup_form"):
        c1, c2 = st.columns(2)
        with c1:
            num_players = st.number_input(
                "Number of players (including you)", min_value=2, max_value=6, value=4, step=1
            )
        with c2:
            num_ranks = st.selectbox(
                "Number of ranks per suit",
                options=[3, 5, 7, 9, 11, 13],
                index=1,
                help="13 uses standard A,2..10,J,Q,K labels.",
            )
        seed = st.number_input("Random seed", value=42, step=1)
        human_seat = st.number_input(
            "Your seat (0 = first)", min_value=0, max_value=int(num_players) - 1, value=0, step=1
        )
        submitted = st.form_submit_button("Deal", type="primary")

    if submitted:
        start_game(int(num_ranks), int(num_players), int(human_seat), int(seed))
        st.rerun()


# ---------- Game view ----------

def render_board() -> None:
    state: GameState = st.session_state.state
    nr = st.session_state.num_ranks

    st.subheader("Board")
    for suit in range(NUM_SUITS):
        cols = st.columns([1] + [1] * nr)
        cols[0].markdown(f"**{suit_emoji(suit)} {suit_name(suit)}**")
        low, high = state.frontier[suit]
        for i, rank in enumerate(range(1, nr + 1), start=1):
            on_board = low <= rank <= high
            label = card_label(Card(rank, suit), nr)
            if on_board:
                cols[i].markdown(
                    f"<div style='border:1px solid #888;border-radius:4px;"
                    f"padding:6px;text-align:center;background:#1e293b;color:#fafafa;'>"
                    f"{label}</div>",
                    unsafe_allow_html=True,
                )
            else:
                cols[i].markdown(
                    f"<div style='border:1px dashed #444;border-radius:4px;"
                    f"padding:6px;text-align:center;color:#555;'>"
                    f"{label}</div>",
                    unsafe_allow_html=True,
                )


def render_status() -> None:
    state: GameState = st.session_state.state
    human = st.session_state.human_seat
    cols = st.columns(state.num_players)
    for pid in range(state.num_players):
        label = "You" if pid == human else f"Bot {pid}"
        is_turn = pid == state.current_player
        marker = "▶ " if is_turn else ""
        cols[pid].metric(f"{marker}{label} (seat {pid})", f"{len(state.hands[pid])} cards")


def render_hand_and_actions() -> None:
    state: GameState = st.session_state.state
    human = st.session_state.human_seat
    nr = st.session_state.num_ranks
    pending = st.session_state.get("pending")

    st.subheader("Your hand")
    hand = sorted(state.hands[human], key=lambda c: (c.suit, c.rank))
    if not hand:
        st.info("You have no cards.")
        return

    legal = set(state.legal_plays(human))

    # Determine clickability based on pending action.
    mode = pending["kind"] if pending else None

    cols_per_row = min(len(hand), 12)
    rows = [hand[i : i + cols_per_row] for i in range(0, len(hand), cols_per_row)]
    for row in rows:
        cols = st.columns(len(row))
        for i, card in enumerate(row):
            label = card_label(card, nr)
            key = f"hand_{card.rank}_{card.suit}"
            if mode == "play":
                disabled = card not in legal
                btn_type = "primary" if not disabled else "secondary"
                if cols[i].button(label, key=key, disabled=disabled, type=btn_type,
                                  use_container_width=True):
                    state.play_card(human, card)
                    log(f"You played {label}.")
                    st.session_state.pending = None
                    if state.is_terminal():
                        st.session_state.phase = "game_over"
                        log("You win!")
                    else:
                        advance_until_human()
                    st.rerun()
            elif mode == "give":
                if cols[i].button(label, key=key, type="primary",
                                  use_container_width=True):
                    recipient = pending["to"]
                    give_obs = build_observation(state, human, is_give_context=True)
                    playable = state.give_card(human, recipient, card)
                    log(f"You gave {label} to Player {recipient}.")
                    st.session_state.pending = None
                    if playable:
                        # Recipient is bot — let bot policy decide?
                        # Per rules: recipient MAY play. Bot will if it can; we play it.
                        state.play_card_no_advance(recipient, card)
                        log(f"Player {recipient} immediately played {label}.")
                        if state.is_terminal():
                            st.session_state.phase = "game_over"
                            log(f"Player {recipient} wins!")
                        else:
                            state.advance_turn()
                            advance_until_human()
                    else:
                        state.advance_turn()
                        advance_until_human()
                    st.rerun()
            else:
                cols[i].button(label, key=key, disabled=True,
                               use_container_width=True)

    if mode == "play":
        st.info("Choose a legal card (highlighted) to play.")
    elif mode == "give":
        st.warning(f"You must give a card to Player {pending['to']}. Pick any card.")
    elif mode == "immediate_play":
        card = pending["card"]
        st.success(f"You received {card_label(card, nr)} and it is playable!")
        c1, c2 = st.columns(2)
        if c1.button("Play it", type="primary", use_container_width=True):
            state.play_card_no_advance(human, card)
            log(f"You immediately played {card_label(card, nr)}.")
            st.session_state.pending = None
            if state.is_terminal():
                st.session_state.phase = "game_over"
                log("You win!")
            else:
                state.advance_turn()
                advance_until_human()
            st.rerun()
        if c2.button("Skip", use_container_width=True):
            log(f"You declined to play {card_label(card, nr)}.")
            st.session_state.pending = None
            state.advance_turn()
            advance_until_human()
            st.rerun()


def render_log() -> None:
    with st.expander("Game log", expanded=False):
        for line in reversed(st.session_state.log[-200:]):
            st.text(line)


def render_playing() -> None:
    state: GameState = st.session_state.state
    nr = st.session_state.num_ranks
    anchor = anchor_rank(nr)

    top_l, top_r = st.columns([4, 1])
    top_l.title(f"🃏 Sevens — anchor rank {rank_label(anchor, nr)}")
    if top_r.button("New game"):
        reset_to_setup()
        st.rerun()

    render_status()
    st.divider()
    render_board()
    st.divider()
    render_hand_and_actions()
    st.divider()
    render_log()


def render_game_over() -> None:
    state: GameState = st.session_state.state
    human = st.session_state.human_seat
    winner = state.winner()
    if winner == human:
        st.balloons()
        st.success("🎉 You win!")
    else:
        st.error(f"Player {winner} wins. Better luck next time!")
    render_status()
    render_board()
    render_log()
    if st.button("New game", type="primary"):
        reset_to_setup()
        st.rerun()


# ---------- Entry ----------

def main() -> None:
    init_session()
    phase = st.session_state.phase
    if phase == "setup":
        render_setup()
    elif phase == "playing":
        render_playing()
    elif phase == "game_over":
        render_game_over()


main()
