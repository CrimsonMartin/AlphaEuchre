"""
PPO (Proximal Policy Optimization) Trainer for Euchre AI
Uses Actor-Critic with GAE, clipped surrogate objective, and optional self-play

Key correctness properties (fixing earlier bugs):
- Action masks are stored per transition and re-applied when computing new
  log-probs during PPO epochs, so the ratio compares like-for-like policies.
- GAE is computed per episode over the chronological stream of ALL model
  decisions (trump, discard, card), so a trump call gets credit through the
  card plays that follow it. No value leakage across episode boundaries.
- Sparse rewards are assigned once at the transition that caused them
  (trick/hand/game outcomes), letting GAE handle temporal credit instead of
  smearing rewards across every transition.
- No epsilon-greedy: PPO's importance ratio requires actions sampled from the
  policy itself; exploration comes from the entropy bonus.
- Dropout is disabled: old/new log-probs must be computed under the same
  network, not under different random dropout masks.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import copy
import sys
import os
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, namedtuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "shared"))

from euchre_core.game import EuchreGame, GamePhase
from euchre_core.player import PlayerType
from euchre_core.card import Card, Suit
from networks.basic_nn import (
    BasicEuchreNN,
    encode_game_state,
    encode_trump_state,
    encode_discard_state,
)
from networks.critic_nn import EuchreCritic


# Stores a single decision step with all info needed for PPO updates
Transition = namedtuple(
    "Transition",
    [
        "state",
        "action_idx",
        "log_prob",
        "value",
        "reward",
        "decision_type",
        "position",
        "valid_indices",
        "step",
    ],
)

SUIT_ORDER = [Suit.CLUBS, Suit.DIAMONDS, Suit.HEARTS, Suit.SPADES]
SUIT_TO_IDX = {s: i for i, s in enumerate(SUIT_ORDER)}
SUIT_TO_CHAR = {Suit.CLUBS: "C", Suit.DIAMONDS: "D", Suit.HEARTS: "H", Suit.SPADES: "S"}


_CARD_KEY_CACHE: dict = {}


def card_key(card: Card) -> str:
    """
    Canonical card string like '10C' / 'JH', matching the encoders' and the
    trainer's card index table. NOTE: str(card) yields unicode suit symbols
    ('10♣') which do NOT match — never use str(card) for indexing.
    """
    k = (card.suit, card.rank)
    v = _CARD_KEY_CACHE.get(k)
    if v is None:
        v = f"{card.rank}{card.suit.value}"
        _CARD_KEY_CACHE[k] = v
    return v


def build_state_dict(game: EuchreGame, position: int) -> dict:
    """
    Build the game-state dict the encode_* functions expect, from the live
    game objects. game.get_state()/to_dict() cannot be used here: it nests
    hands under players[] and stringifies cards with unicode suit symbols,
    which the encoders silently fail to match (all card features zero).
    """
    st = game.state

    def trick_dict(trick):
        return {
            "cards": [
                {"position": pos, "card": card_key(c)} for pos, c in trick.cards
            ],
        }

    player = st.get_player(position)
    trump_round = 0
    if st.trump is not None and st.turned_up_card is not None:
        trump_round = 1 if st.trump == st.turned_up_card.suit else 2

    return {
        "hand": [card_key(c) for c in player.hand],
        "trump": st.trump.value if st.trump else None,
        "current_trick": trick_dict(st.current_trick) if st.current_trick else None,
        "completed_tricks": [trick_dict(t) for t in st.tricks_played],
        "current_player_position": position,
        "team1_score": st.team1_score,
        "team2_score": st.team2_score,
        "team1_tricks": st.team1_tricks,
        "team2_tricks": st.team2_tricks,
        "dealer_position": st.dealer_position,
        "going_alone": st.going_alone,
        "trump_caller_position": st.trump_caller_position,
        "trump_round": trump_round,
        "turned_up_card": card_key(st.turned_up_card) if st.turned_up_card else None,
    }


class Episode:
    """Records a single game episode with all transitions and game stats"""

    def __init__(self):
        # Store transitions by decision type
        self.card_transitions = []
        self.trump_transitions = []
        self.discard_transitions = []

        # Game-level reward (score differential), for stats
        self.game_reward = 0.0

        # Track game statistics
        self.team1_score = 0
        self.team2_score = 0
        self.trump_calls = defaultdict(int)
        self.euchres = defaultdict(int)
        self.alone_calls = 0


class PPOTrainer:
    """Trains actor-critic models using Proximal Policy Optimization"""

    def __init__(
        self,
        model: BasicEuchreNN,
        critic: EuchreCritic,
        lr_actor: float = 0.0003,
        lr_critic: float = 0.001,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_beta: float = 0.02,
        ppo_epochs: int = 4,
        mini_batch_size: int = 64,
        exploration_rate: float = 0.0,
        use_cuda: bool = True,
        self_play: bool = False,
        opponent_update_interval: int = 20,
        opponent_pool_size: int = 10,
    ):
        self.opponent_pool_size = opponent_pool_size
        self.model = model
        self.critic = critic
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_beta = entropy_beta
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.exploration_rate = exploration_rate
        self.self_play = self_play
        self.opponent_update_interval = opponent_update_interval

        # Determine device
        self.device = torch.device(
            "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        self.critic.to(self.device)

        # Dropout breaks PPO ratio consistency between rollout and update
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0

        # Separate optimizers for actor and critic
        self.actor_optimizer = optim.Adam(self.model.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # Opponent model for self-play (frozen copy)
        self.opponent_model = None
        # Pool of past opponent snapshots for league training
        self.opponent_pool = []

        # Card mapping
        self.all_cards = []
        for suit in ["C", "D", "H", "S"]:
            for rank in ["9", "10", "J", "Q", "K", "A"]:
                self.all_cards.append(f"{rank}{suit}")

        # Statistics
        self.total_games = 0
        self.total_wins = 0
        self.avg_reward = 0.0
        self.running_reward = None

        # Optional multiprocessing rollout pool
        self._pool = None
        self._pool_workers = 0

    def init_rollout_pool(self, workers: int):
        """Spin up CPU rollout workers (see training/rollout_pool.py)."""
        import multiprocessing as mp
        from training import rollout_pool

        ctx = mp.get_context("spawn")
        self._pool = ctx.Pool(workers, initializer=rollout_pool._init_worker)
        self._pool_workers = workers

    def close_rollout_pool(self):
        if self._pool is not None:
            self._pool.terminate()
            self._pool = None

    def play_games_parallel(self, n: int) -> List["Episode"]:
        """
        Distribute n games across the rollout pool (falls back to the
        in-process vectorized path when no pool is initialized). Each chunk
        gets its own self-play opponent sampled from the league pool.
        """
        if self._pool is None:
            return self.play_games(n)

        from training import rollout_pool

        model_sd = {k: v.cpu() for k, v in self.model.state_dict().items()}
        critic_sd = {k: v.cpu() for k, v in self.critic.state_dict().items()}

        chunks = []
        remaining = n
        per = max(1, n // self._pool_workers)
        while remaining > 0:
            size = min(per, remaining)
            remaining -= size
            if self.self_play:
                opp = self._select_opponent()
                opp_sd = (
                    {k: v.cpu() for k, v in opp.state_dict().items()}
                    if opp is not None
                    else None
                )
            elif self.opponent_model is not None:
                opp_sd = {
                    k: v.cpu() for k, v in self.opponent_model.state_dict().items()
                }
            else:
                opp_sd = None
            chunks.append((model_sd, critic_sd, opp_sd, size))

        results = self._pool.map(rollout_pool.play_chunk, chunks)
        return [ep for chunk in results for ep in chunk]

    def select_action(
        self,
        state_encoding: np.ndarray,
        valid_indices: List[int],
        decision_type: str,
    ) -> Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample an action from the masked policy and get the critic's value.

        Returns:
            (action_idx, log_prob, value, entropy)
        """
        state_tensor = torch.FloatTensor(state_encoding).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if decision_type == "card":
                logits = self.model.forward(state_tensor, return_logits=True)
                value = self.critic.forward_card(state_tensor)
            elif decision_type == "trump":
                logits = self.model.forward_trump(state_tensor, return_logits=True)
                value = self.critic.forward_trump(state_tensor)
            else:  # discard
                logits = self.model.forward_discard(state_tensor, return_logits=True)
                value = self.critic.forward_discard(state_tensor)

            # Mask invalid actions by setting logits to -inf
            mask = torch.full_like(logits, float("-inf"))
            mask[0, valid_indices] = 0
            masked_logits = logits + mask

            dist = torch.distributions.Categorical(logits=masked_logits)
            entropy = dist.entropy()

            if self.exploration_rate > 0 and random.random() < self.exploration_rate:
                action_tensor = torch.tensor(
                    random.choice(valid_indices), device=self.device
                )
            else:
                action_tensor = dist.sample()
            action_idx = action_tensor.item()
            # reshape() to a scalar: dist has batch shape (1,), so log_prob
            # comes back as shape (1,); stacking those later must yield (n,)
            log_prob = dist.log_prob(action_tensor).reshape(())

        return action_idx, log_prob, value.reshape(()), entropy

    def _opponent_select_action(
        self,
        state_encoding: np.ndarray,
        valid_indices: List[int],
        decision_type: str,
    ) -> int:
        """Select action for opponent using opponent model or random play."""
        if self.opponent_model is None:
            return random.choice(valid_indices)

        state_tensor = torch.FloatTensor(state_encoding).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if decision_type == "card":
                logits = self.opponent_model.forward(state_tensor, return_logits=True)
            elif decision_type == "trump":
                logits = self.opponent_model.forward_trump(state_tensor, return_logits=True)
            else:  # discard
                logits = self.opponent_model.forward_discard(state_tensor, return_logits=True)

            mask = torch.full_like(logits, float("-inf"))
            mask[0, valid_indices] = 0
            masked_logits = logits + mask

            dist = torch.distributions.Categorical(logits=masked_logits)
            action_tensor = dist.sample()

        return action_tensor.item()

    def update_opponent(self):
        """Deep copy current model weights into opponent model and add to pool."""
        self.opponent_model = copy.deepcopy(self.model)
        self.opponent_model.eval()

        snapshot = copy.deepcopy(self.model)
        snapshot.eval()
        self.opponent_pool.append(snapshot)
        if len(self.opponent_pool) > self.opponent_pool_size:
            # Trim the oldest non-seeded snapshot; seeded champions persist
            self.opponent_pool.pop(getattr(self, "_seeded_count", 0))

    def add_opponent_snapshot(self, model):
        """Seed the league pool with an external model, kept permanently
        (pool trimming never evicts seeded champions)."""
        snapshot = copy.deepcopy(model)
        snapshot.eval()
        seeded = getattr(self, "_seeded_count", 0)
        self.opponent_pool.insert(seeded, snapshot)
        self._seeded_count = seeded + 1
        self.opponent_pool_size = max(self.opponent_pool_size, len(self.opponent_pool))

    def _select_opponent(self):
        """50% latest opponent, 50% uniform from pool (league training)."""
        if not self.opponent_pool:
            return None
        if random.random() < 0.5:
            return self.opponent_pool[-1]
        return random.choice(self.opponent_pool)

    @staticmethod
    def _hand_strength(hand_cards: List[str], trump_suit_char: str) -> float:
        """Rough hand strength in [0, ~1] for the given trump suit."""
        trump_count = sum(1 for c in hand_cards if c.endswith(trump_suit_char)) / 5.0
        has_right_bower = 1.0 if f"J{trump_suit_char}" in hand_cards else 0.0
        color_map = {"C": "S", "S": "C", "D": "H", "H": "D"}
        same_color_suit = color_map.get(trump_suit_char, "C")
        has_left_bower = 1.0 if f"J{same_color_suit}" in hand_cards else 0.0
        off_aces = sum(
            1
            for c in hand_cards
            if c.startswith("A") and not c.endswith(trump_suit_char)
        ) / 3.0
        return (
            trump_count * 2
            + has_right_bower * 3
            + has_left_bower * 2.5
            + off_aces * 1.5
        ) / 10.0

    @staticmethod
    def _add_reward(ref: Tuple[list, int], amount: float):
        """Add reward to the transition referenced by (list, index)."""
        lst, idx = ref
        lst[idx] = lst[idx]._replace(reward=lst[idx].reward + amount)

    class _GameCtx:
        """
        One game's state machine, decomposed so many games can run in
        lock-step: next_request() advances the game to the next decision
        point and describes it; apply() executes a chosen action and handles
        reward assignment. This lets the trainer batch all pending NN
        forwards across games into single GPU calls.
        """

        def __init__(self, trainer: "PPOTrainer"):
            self.trainer = trainer
            self.episode = Episode()
            self.game = EuchreGame(f"training-{random.randint(1000, 9999)}")
            for i in range(4):
                self.game.add_player(f"Player{i}", PlayerType.RANDOM_AI)
            self.step = 0
            self.calling_team = None
            self.last_ref = None
            self.hand_refs = []
            self.trick_refs = []
            self.done = False
            self._req = None
            self.game.start_new_hand()

        def _record(self, ttype: str, transition: Transition):
            lst = {
                "card": self.episode.card_transitions,
                "trump": self.episode.trump_transitions,
                "discard": self.episode.discard_transitions,
            }[ttype]
            lst.append(transition)
            ref = (lst, len(lst) - 1)
            self.step += 1
            self.hand_refs.append(ref)
            self.last_ref = ref
            return ref

        def next_request(self):
            """
            Advance to the next decision point. Returns a request dict, or
            None when the game is over (episode finalized).
            """
            game = self.game
            while True:
                phase = game.state.phase

                if phase == GamePhase.GAME_OVER:
                    ep = self.episode
                    ep.team1_score = game.state.team1_score
                    ep.team2_score = game.state.team2_score
                    ep.game_reward = (ep.team1_score - ep.team2_score) / 10.0
                    if self.last_ref is not None:
                        PPOTrainer._add_reward(self.last_ref, ep.game_reward)
                    self.done = True
                    self._req = None
                    return None

                if phase == GamePhase.HAND_COMPLETE:
                    self.hand_refs = []
                    self.trick_refs = []
                    self.calling_team = None
                    game.start_new_hand()
                    continue

                current_pos = game.state.current_player_position
                is_model = current_pos in [0, 2]

                if phase in (
                    GamePhase.TRUMP_SELECTION_ROUND1,
                    GamePhase.TRUMP_SELECTION_ROUND2,
                ):
                    round1 = phase == GamePhase.TRUMP_SELECTION_ROUND1
                    sd = build_state_dict(game, current_pos)
                    turned_up = (
                        card_key(game.state.turned_up_card)
                        if game.state.turned_up_card
                        else None
                    )
                    state = encode_trump_state(sd, turned_up).astype(np.float32)
                    turned_up_suit = (
                        game.state.turned_up_card.suit
                        if game.state.turned_up_card
                        else Suit.CLUBS
                    )
                    suit_idx = SUIT_TO_IDX[turned_up_suit]
                    is_dealer = current_pos == game.state.dealer_position
                    if round1:
                        valid = [suit_idx, 4, 5 + suit_idx]
                    else:
                        valid = [i for i in range(4) if i != suit_idx]
                        valid += [5 + i for i in range(4) if i != suit_idx]
                        if not is_dealer:
                            valid.append(4)
                    self._req = {
                        "ttype": "trump",
                        "state": state,
                        "valid": valid,
                        "position": current_pos,
                        "is_model": is_model,
                        "round1": round1,
                        "turned_up_suit": turned_up_suit,
                    }
                    return self._req

                if phase == GamePhase.DEALER_DISCARD:
                    dealer = game.state.get_player(game.state.dealer_position)
                    sd = build_state_dict(game, game.state.dealer_position)
                    hand_with_pickup = [card_key(c) for c in dealer.hand]
                    state = encode_discard_state(sd, hand_with_pickup).astype(np.float32)
                    valid = [
                        self.trainer.all_cards.index(card_key(c))
                        for c in dealer.hand
                        if card_key(c) in self.trainer.all_cards
                    ]
                    if not valid:
                        game.dealer_discard(dealer.hand[0])
                        continue
                    self._req = {
                        "ttype": "discard",
                        "state": state,
                        "valid": valid,
                        "position": current_pos,
                        "is_model": is_model,
                        "dealer": dealer,
                    }
                    return self._req

                if phase == GamePhase.PLAYING:
                    sd = build_state_dict(game, current_pos)
                    state = encode_game_state(sd).astype(np.float32)
                    valid_cards = game.get_valid_moves(current_pos)
                    if not valid_cards:
                        raise RuntimeError(
                            f"No valid moves for position {current_pos}"
                        )
                    valid = [
                        self.trainer.all_cards.index(card_key(c))
                        for c in valid_cards
                    ]
                    self._req = {
                        "ttype": "card",
                        "state": state,
                        "valid": valid,
                        "position": current_pos,
                        "is_model": is_model,
                        "valid_cards": valid_cards,
                    }
                    return self._req

                raise RuntimeError(f"Unhandled phase {phase}")

        def apply(self, action_idx, log_prob=None, value=None):
            """Execute the chosen action for the pending request."""
            req = self._req
            game = self.game
            ttype = req["ttype"]
            current_pos = req["position"]
            is_model = req["is_model"]

            if is_model:
                self._record(
                    ttype,
                    Transition(
                        state=req["state"],
                        action_idx=action_idx,
                        log_prob=log_prob,
                        value=value,
                        reward=0.0,
                        decision_type=ttype,
                        position=current_pos,
                        valid_indices=list(req["valid"]),
                        step=self.step,
                    ),
                )
                if ttype == "card":
                    self.trick_refs.append(self.last_ref)

            if ttype == "trump":
                if action_idx == 4:
                    game.pass_trump()
                else:
                    go_alone = action_idx >= 5
                    suit_slot = action_idx - 5 if go_alone else action_idx
                    called_suit = (
                        req["turned_up_suit"] if req["round1"] else SUIT_ORDER[suit_slot]
                    )
                    game.call_trump(called_suit, go_alone=go_alone)
                    self.calling_team = 1 if current_pos in [0, 2] else 2
                    if is_model:
                        self.episode.trump_calls[current_pos] += 1
                        if go_alone:
                            self.episode.alone_calls += 1
                        # No shaping on the calling decision: rewards are game
                        # outcomes only, so calling strategy is self-learned.
                        # (_hand_strength remains for observational probes.)

            elif ttype == "discard":
                dealer = req["dealer"]
                card_str = self.trainer.all_cards[action_idx]
                card = next(
                    (c for c in dealer.hand if card_key(c) == card_str),
                    dealer.hand[0],
                )
                game.dealer_discard(card)

            else:  # card
                card_str = self.trainer.all_cards[action_idx]
                selected = next(
                    (c for c in req["valid_cards"] if card_key(c) == card_str),
                    req["valid_cards"][0],
                )
                result = game.play_card(selected)

                if result.get("trick_complete"):
                    winner_pos = result["trick_winner"]
                    trick_reward = 0.05 if winner_pos in [0, 2] else -0.05
                    for ref in self.trick_refs:
                        PPOTrainer._add_reward(ref, trick_reward)
                    self.trick_refs = []

                if result.get("hand_complete"):
                    hand_winner = result["hand_winner"]
                    winning_team = hand_winner["winning_team"]
                    points_awarded = hand_winner["points_awarded"]
                    if winning_team == 1:
                        hand_reward = points_awarded * 0.2
                    else:
                        hand_reward = -points_awarded * 0.2
                    if self.calling_team == 1 and winning_team == 2:
                        self.episode.euchres[0] += 1
                        self.episode.euchres[2] += 1
                    if self.hand_refs:
                        PPOTrainer._add_reward(self.hand_refs[-1], hand_reward)
                    self.hand_refs = []
                    self.trick_refs = []
                    self.calling_team = None
                    if game.state.phase != GamePhase.GAME_OVER:
                        game.start_new_hand()

    def _batch_forward(self, net, states, valids, ttype):
        """Batched masked policy forward. Returns (actions, log_probs)."""
        st = torch.FloatTensor(np.array(states)).to(self.device)
        with torch.no_grad():
            if ttype == "card":
                logits = net.forward(st, return_logits=True)
            elif ttype == "trump":
                logits = net.forward_trump(st, return_logits=True)
            else:
                logits = net.forward_discard(st, return_logits=True)
            # Build mask on CPU in one shot; per-row writes to a CUDA tensor
            # are one kernel launch each and dominate rollout time
            width = logits.shape[1]
            mask_np = np.full((len(states), width), -np.inf, dtype=np.float32)
            for i, vi in enumerate(valids):
                # Legacy nets have a 5-wide trump head (no alone actions);
                # clip so old league snapshots simply never go alone
                mask_np[i, [a for a in vi if a < width]] = 0.0
            mask = torch.from_numpy(mask_np).to(self.device)
            dist = torch.distributions.Categorical(logits=logits + mask)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)
        return actions, log_probs

    def _batch_values(self, states, ttype):
        st = torch.FloatTensor(np.array(states)).to(self.device)
        with torch.no_grad():
            if ttype == "card":
                v = self.critic.forward_card(st)
            elif ttype == "trump":
                v = self.critic.forward_trump(st)
            else:
                v = self.critic.forward_discard(st)
        return v.reshape(-1)

    def play_games(self, n: int) -> List[Episode]:
        """
        Play n games in lock-step, batching all pending NN decisions of the
        same type into single GPU forwards. Equivalent to n play_game()
        calls but far faster.
        """
        if self.self_play:
            selected_opponent = self._select_opponent()
            if selected_opponent is not None:
                self.opponent_model = selected_opponent

        ctxs = [self._GameCtx(self) for _ in range(n)]
        pending = {}  # ctx index -> request
        for i, ctx in enumerate(ctxs):
            req = ctx.next_request()
            if req is not None:
                pending[i] = req

        while pending:
            # Group pending decisions by (actor, decision type)
            groups = {}
            for i, req in pending.items():
                actor = "model" if req["is_model"] else (
                    "opp" if self.opponent_model is not None else "rand"
                )
                groups.setdefault((actor, req["ttype"]), []).append(i)

            next_pending = {}
            for (actor, ttype), idxs in groups.items():
                if actor == "rand":
                    for i in idxs:
                        ctxs[i].apply(random.choice(pending[i]["valid"]))
                else:
                    states = [pending[i]["state"] for i in idxs]
                    valids = [pending[i]["valid"] for i in idxs]
                    net = self.model if actor == "model" else self.opponent_model
                    actions, log_probs = self._batch_forward(net, states, valids, ttype)
                    if actor == "model":
                        values = self._batch_values(states, ttype)
                        if self.exploration_rate > 0:
                            # off-policy epsilon-greedy (biased; default off)
                            for k, i in enumerate(idxs):
                                if random.random() < self.exploration_rate:
                                    actions[k] = random.choice(valids[k])
                        log_probs_f = log_probs.tolist()
                        values_f = values.tolist()
                        for k, i in enumerate(idxs):
                            ctxs[i].apply(
                                actions[k].item(),
                                log_prob=log_probs_f[k],
                                value=values_f[k],
                            )
                    else:
                        for k, i in enumerate(idxs):
                            ctxs[i].apply(actions[k].item())

            for i in list(pending.keys()):
                if not ctxs[i].done:
                    req = ctxs[i].next_request()
                    if req is not None:
                        next_pending[i] = req
            pending = next_pending

        return [ctx.episode for ctx in ctxs]

    def play_game(self) -> Episode:
        """Play a single game (see play_games for the batched path)."""
        return self.play_games(1)[0]

    def compute_gae(
        self,
        rewards: List[float],
        values: List[float],
        gamma: float,
        gae_lambda: float,
    ) -> Tuple[List[float], List[float]]:
        """
        Compute Generalized Advantage Estimation (GAE) for one episode.

        Returns:
            (returns, advantages) as lists of floats
        """
        values_extended = list(values) + [0.0]

        deltas = [
            rewards[t] + gamma * values_extended[t + 1] - values_extended[t]
            for t in range(len(rewards))
        ]

        advantages = [0.0] * len(deltas)
        gae = 0.0
        for t in reversed(range(len(deltas))):
            gae = deltas[t] + gamma * gae_lambda * gae
            advantages[t] = gae

        returns = [adv + val for adv, val in zip(advantages, values)]
        return returns, advantages

    def evaluate(self, num_games: int = 100) -> Dict[str, float]:
        """
        Play games vs pure-random opponents with no exploration and report
        win rate / call rate / euchre rate. Does not update any weights.
        """
        saved_opponent = self.opponent_model
        saved_self_play = self.self_play
        saved_exploration = self.exploration_rate
        self.opponent_model = None
        self.self_play = False
        self.exploration_rate = 0.0

        wins = 0
        trump_opps = 0
        trump_calls = 0
        alone_calls = 0
        euchres = 0
        try:
            for ep in self.play_games_parallel(num_games):
                if ep.team1_score > ep.team2_score:
                    wins += 1
                euchres += sum(ep.euchres.values()) // 2
                alone_calls += ep.alone_calls
                for t in ep.trump_transitions:
                    trump_opps += 1
                    if t.action_idx != 4:
                        trump_calls += 1
        finally:
            self.opponent_model = saved_opponent
            self.self_play = saved_self_play
            self.exploration_rate = saved_exploration

        return {
            "win_rate": wins / max(1, num_games),
            "trump_call_rate": trump_calls / max(1, trump_opps),
            "euchre_rate": euchres / max(1, trump_calls),
            "alone_rate": alone_calls / max(1, trump_calls),
        }

    def train_on_batch(self, episodes: List[Episode]) -> Dict[str, float]:
        """
        Train actor and critic on a batch of episodes using PPO.

        GAE is computed per-episode over the chronological stream of all
        model decisions, then transitions are grouped by decision type for
        the network updates (each type has its own head/input size).
        """
        # Per-type buckets: (state, action, old_log_prob, return, adv, valid_indices)
        buckets = {"card": [], "trump": [], "discard": []}

        total_reward = 0.0
        total_wins = 0
        all_advantages = []

        for episode in episodes:
            total_reward += episode.game_reward
            if episode.team1_score > episode.team2_score:
                total_wins += 1

            # Chronological stream of all model decisions in this episode
            stream = sorted(
                episode.card_transitions
                + episode.trump_transitions
                + episode.discard_transitions,
                key=lambda t: t.step,
            )
            if not stream:
                continue

            rewards = [t.reward for t in stream]
            values = [
                t.value.item() if isinstance(t.value, torch.Tensor) else float(t.value)
                for t in stream
            ]
            returns, advantages = self.compute_gae(
                rewards, values, self.gamma, self.gae_lambda
            )

            for t, ret, adv in zip(stream, returns, advantages):
                buckets[t.decision_type].append(
                    (t.state, t.action_idx, t.log_prob, ret, adv, t.valid_indices)
                )
                all_advantages.append(adv)

        # Update running reward baseline
        batch_avg_reward = total_reward / max(1, len(episodes))
        if self.running_reward is None:
            self.running_reward = batch_avg_reward
        else:
            self.running_reward = 0.95 * self.running_reward + 0.05 * batch_avg_reward

        # Global advantage normalization (single scale across all heads)
        adv_mean = float(np.mean(all_advantages)) if all_advantages else 0.0
        adv_std = float(np.std(all_advantages)) if all_advantages else 1.0
        if adv_std < 1e-8:
            adv_std = 1.0

        # Pre-build tensors per decision type
        prepared = {}
        for dtype, data in buckets.items():
            if not data:
                continue
            states, actions, old_lps, returns, advs, valid_lists = zip(*data)
            n = len(states)
            state_tensor = torch.FloatTensor(np.array(states)).to(self.device)
            action_tensor = torch.LongTensor(actions).to(self.device)
            old_lp_tensor = torch.as_tensor(
                [float(lp) for lp in old_lps], dtype=torch.float32
            ).to(self.device)
            returns_tensor = torch.FloatTensor(returns).to(self.device)
            advs_tensor = torch.FloatTensor(
                [(a - adv_mean) / adv_std for a in advs]
            ).to(self.device)

            # Action mask: -inf for invalid actions, 0 for valid
            action_dim = {"card": 24, "trump": 9, "discard": 24}[dtype]
            mask = torch.full((n, action_dim), float("-inf"))
            for i, vi in enumerate(valid_lists):
                mask[i, vi] = 0.0
            mask = mask.to(self.device)

            prepared[dtype] = (
                state_tensor,
                action_tensor,
                old_lp_tensor,
                returns_tensor,
                advs_tensor,
                mask,
            )

        # Track stats across PPO epochs
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy_val = 0.0
        total_clip_fraction = 0.0
        num_updates = 0

        for _ in range(self.ppo_epochs):
            epoch_policy_loss = torch.tensor(0.0, device=self.device)
            epoch_value_loss = torch.tensor(0.0, device=self.device)
            epoch_entropy = torch.tensor(0.0, device=self.device)
            epoch_clip_count = 0
            epoch_total_count = 0

            for dtype, tensors in prepared.items():
                (
                    state_tensor,
                    action_tensor,
                    old_lp_tensor,
                    returns_tensor,
                    advs_tensor,
                    mask,
                ) = tensors
                n = state_tensor.shape[0]

                if dtype == "card":
                    new_logits = self.model.forward(state_tensor, return_logits=True)
                    new_values = self.critic.forward_card(state_tensor).squeeze(-1)
                elif dtype == "trump":
                    new_logits = self.model.forward_trump(state_tensor, return_logits=True)
                    new_values = self.critic.forward_trump(state_tensor).squeeze(-1)
                else:
                    new_logits = self.model.forward_discard(state_tensor, return_logits=True)
                    new_values = self.critic.forward_discard(state_tensor).squeeze(-1)

                # Re-apply the same action masks used at rollout time so the
                # new/old log-probs come from comparable distributions
                new_dist = torch.distributions.Categorical(logits=new_logits + mask)
                new_log_probs = new_dist.log_prob(action_tensor)
                entropy = new_dist.entropy()

                ratio = torch.exp(new_log_probs - old_lp_tensor)
                surr1 = ratio * advs_tensor
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    * advs_tensor
                )
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(new_values, returns_tensor)

                epoch_policy_loss = epoch_policy_loss + policy_loss
                epoch_value_loss = epoch_value_loss + value_loss
                # Trump head has only 5 actions; without extra weight its
                # entropy is drowned out by the 24-action card head and the
                # call/pass policy can collapse unresisted.
                entropy_weight = 3.0 if dtype == "trump" else 1.0
                epoch_entropy = epoch_entropy + entropy_weight * entropy.mean()

                with torch.no_grad():
                    epoch_clip_count += (
                        (torch.abs(ratio - 1.0) > self.clip_epsilon)
                        .float()
                        .sum()
                        .item()
                    )
                    epoch_total_count += n

            if not prepared:
                break

            combined_loss = (
                epoch_policy_loss
                + 0.5 * epoch_value_loss
                - self.entropy_beta * epoch_entropy
            )

            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            combined_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.actor_optimizer.step()
            self.critic_optimizer.step()

            total_policy_loss += epoch_policy_loss.item()
            total_value_loss += epoch_value_loss.item()
            total_entropy_val += epoch_entropy.item()
            if epoch_total_count > 0:
                total_clip_fraction += epoch_clip_count / epoch_total_count
            num_updates += 1

        avg_policy_loss = total_policy_loss / max(1, num_updates)
        avg_value_loss = total_value_loss / max(1, num_updates)
        avg_entropy = total_entropy_val / max(1, num_updates)
        avg_clip_fraction = total_clip_fraction / max(1, num_updates)

        self.total_games += len(episodes)
        self.total_wins += total_wins
        self.avg_reward = batch_avg_reward

        return {
            "loss": avg_policy_loss + 0.5 * avg_value_loss,
            "avg_reward": self.avg_reward,
            "win_rate": total_wins / max(1, len(episodes)),
            "running_reward": self.running_reward,
            "entropy": avg_entropy,
            "policy_loss": avg_policy_loss,
            "value_loss": avg_value_loss,
            "clip_fraction": avg_clip_fraction,
        }
