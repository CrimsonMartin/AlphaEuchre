"""
Card-play quality analyzer for EuchreBot checkpoints.

Plays games with the model (positions 0/2) vs random (1/3), instruments every
model card decision, and reports strategic-quality metrics vs a random baseline:

  1. efficient_win: playing 4th and winning — used the LOWEST card that wins
  2. no_trump_partner: partner winning when model plays trump unnecessarily (lower=better)
  3. smart_slough: playing 4th, can't win — dumped the lowest-value card
  4. trump_lead_caller: leading a trick when model's team called — led trump
"""
import os
import sys, torch, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "shared"))

from networks.basic_nn import BasicEuchreNN, encode_game_state
from networks.critic_nn import EuchreCritic
from training.ppo_trainer import PPOTrainer, build_state_dict, card_key
from euchre_core.game import EuchreGame, GamePhase
from euchre_core.player import PlayerType
from euchre_core.card import Suit, Rank


def effective_suit(card, trump):
    """Suit a card counts as, accounting for the left bower."""
    if card.rank == Rank.JACK and card.suit == trump.opposite():
        return trump
    return card.suit


def card_power(card, trump, lead_suit):
    """Total ordering of a card's strength within a trick context."""
    es = effective_suit(card, trump)
    if es == trump:
        if card.rank == Rank.JACK:
            return 100 if card.suit == trump else 99  # right, left bower
        return 90 + card.rank.value
    if es == lead_suit:
        return 50 + card.rank.value
    return card.rank.value  # off-suit, cannot win


def trick_winner_power(trick_cards, trump, lead_suit):
    return max(card_power(c, trump, lead_suit) for _, c in trick_cards)


def analyze(select_fn, num_games, label, seed=123, discard_fn=None):
    random.seed(seed); torch.manual_seed(seed)
    stats = {
        "eff_win_ok": 0, "eff_win_n": 0,
        "trump_partner": 0, "trump_partner_n": 0,
        "slough_ok": 0, "slough_n": 0,
        "trump_lead": 0, "trump_lead_n": 0,
        "void_discard": 0, "discard_n": 0,
    }
    lead_profile = {"right_bower": 0, "left_bower": 0, "other_trump": 0,
                    "off_ace": 0, "off_KQ": 0, "off_low": 0}
    lead_n = 0

    for _ in range(num_games):
        game = EuchreGame("analyze")
        for i in range(4):
            game.add_player(f"P{i}", PlayerType.RANDOM_AI)
        game.start_new_hand()
        calling_team = None

        while game.state.phase != GamePhase.GAME_OVER:
            phase = game.state.phase
            pos = game.state.current_player_position

            if phase in (GamePhase.TRUMP_SELECTION_ROUND1, GamePhase.TRUMP_SELECTION_ROUND2):
                # random trump decisions for everyone (isolates card play)
                if phase == GamePhase.TRUMP_SELECTION_ROUND1:
                    if random.random() < 0.25:
                        game.call_trump(game.state.turned_up_card.suit)
                        calling_team = 1 if pos in (0, 2) else 2
                    else:
                        game.pass_trump()
                else:
                    is_dealer = pos == game.state.dealer_position
                    tu = game.state.turned_up_card.suit
                    suits = [s for s in Suit if s != tu]
                    if is_dealer or random.random() < 0.25:
                        game.call_trump(random.choice(suits))
                        calling_team = 1 if pos in (0, 2) else 2
                    else:
                        game.pass_trump()

            elif phase == GamePhase.DEALER_DISCARD:
                dealer = game.state.get_player(game.state.dealer_position)
                if pos in (0, 2) and discard_fn is not None:
                    card = discard_fn(game, dealer)
                else:
                    card = random.choice(list(dealer.hand))
                if pos in (0, 2):
                    trump = game.state.trump
                    if effective_suit(card, trump) != trump:
                        remaining = [
                            c for c in dealer.hand
                            if c != card and effective_suit(c, trump) == effective_suit(card, trump)
                        ]
                        stats["discard_n"] += 1
                        if not remaining:
                            stats["void_discard"] += 1
                game.dealer_discard(card)

            elif phase == GamePhase.PLAYING:
                valid_cards = game.get_valid_moves(pos)
                trump = game.state.trump
                trick = game.state.current_trick
                n_played = len(trick.cards)
                lead_suit = trick.lead_suit if n_played else None

                if pos in (0, 2):
                    chosen = select_fn(game, pos, valid_cards)
                else:
                    chosen = random.choice(list(valid_cards))

                if pos in (0, 2):
                    # metric 4: leading as caller's team
                    if n_played == 0 and calling_team == 1:
                        stats["trump_lead_n"] += 1
                        if effective_suit(chosen, trump) == trump:
                            stats["trump_lead"] += 1

                    # lead profile (all model leads)
                    if n_played == 0:
                        lead_n += 1
                        es = effective_suit(chosen, trump)
                        if es == trump:
                            if chosen.rank == Rank.JACK and chosen.suit == trump:
                                lead_profile["right_bower"] += 1
                            elif chosen.rank == Rank.JACK:
                                lead_profile["left_bower"] += 1
                            else:
                                lead_profile["other_trump"] += 1
                        elif chosen.rank == Rank.ACE:
                            lead_profile["off_ace"] += 1
                        elif chosen.rank in (Rank.KING, Rank.QUEEN):
                            lead_profile["off_KQ"] += 1
                        else:
                            lead_profile["off_low"] += 1

                    if n_played > 0:
                        lead = trick.lead_suit
                        win_pow = trick_winner_power(trick.cards, trump, lead)
                        winner_pos = max(
                            trick.cards, key=lambda pc: card_power(pc[1], trump, lead)
                        )[0]
                        partner_winning = winner_pos == (pos + 2) % 4

                        if n_played == 3:
                            winning_cards = [
                                c for c in valid_cards
                                if card_power(c, trump, lead) > win_pow
                            ]
                            if winning_cards and not partner_winning:
                                # metric 1: efficient win
                                stats["eff_win_n"] += 1
                                cheapest = min(
                                    winning_cards, key=lambda c: card_power(c, trump, lead)
                                )
                                if card_power(chosen, trump, lead) > win_pow and \
                                   card_power(chosen, trump, lead) <= card_power(cheapest, trump, lead):
                                    stats["eff_win_ok"] += 1
                            elif not winning_cards:
                                # metric 3: smart slough
                                stats["slough_n"] += 1
                                lowest = min(
                                    valid_cards, key=lambda c: card_power(c, trump, lead)
                                )
                                if card_power(chosen, trump, lead) <= card_power(lowest, trump, lead):
                                    stats["slough_ok"] += 1

                        # metric 2: trumping partner's ASSURED winner (4th seat only)
                        if partner_winning and n_played == 3:
                            can_avoid = any(
                                effective_suit(c, trump) != trump for c in valid_cards
                            )
                            if can_avoid:
                                stats["trump_partner_n"] += 1
                                if effective_suit(chosen, trump) == trump:
                                    stats["trump_partner"] += 1

                game.play_card(chosen)
                if game.state.phase == GamePhase.HAND_COMPLETE:
                    calling_team = None
                    game.start_new_hand()

            elif phase == GamePhase.HAND_COMPLETE:
                calling_team = None
                game.start_new_hand()

    def pct(a, b):
        return f"{a/max(1,b):6.1%} (n={b})"

    print(f"--- {label} ---")
    print(f"  efficient win (4th seat, cheapest winner):   {pct(stats['eff_win_ok'], stats['eff_win_n'])}")
    print(f"  trumps partner's winning trick (lower=good): {pct(stats['trump_partner'], stats['trump_partner_n'])}")
    print(f"  smart slough (4th seat, lowest when losing): {pct(stats['slough_ok'], stats['slough_n'])}")
    print(f"  leads trump when own team called:            {pct(stats['trump_lead'], stats['trump_lead_n'])}")
    print(f"  discard creates a void (dealer, non-trump):  {pct(stats['void_discard'], stats['discard_n'])}")
    if lead_n:
        prof = ", ".join(f"{k}={v/lead_n:.1%}" for k, v in lead_profile.items())
        print(f"  lead profile ({lead_n} leads): {prof}")


def model_selector(ckpt_path):
    from networks.basic_nn import encode_discard_state
    m = BasicEuchreNN(use_cuda=True)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    m.load_state_dict(ckpt['state_dict']); m.to('cuda'); m.eval()
    trainer = PPOTrainer(m, EuchreCritic(use_cuda=True), use_cuda=True)

    def discard(game, dealer):
        sd = build_state_dict(game, game.state.dealer_position)
        enc = encode_discard_state(sd, [card_key(c) for c in dealer.hand])
        st = torch.FloatTensor(enc).unsqueeze(0).to('cuda')
        with torch.no_grad():
            logits = m.forward_discard(st, return_logits=True)
        valid_idx = [trainer.all_cards.index(card_key(c)) for c in dealer.hand]
        mask = torch.full_like(logits, float('-inf'))
        mask[0, valid_idx] = 0
        best = (logits + mask).argmax(dim=1).item()
        target = trainer.all_cards[best]
        return next(c for c in dealer.hand if card_key(c) == target)

    def select(game, pos, valid_cards):
        sd = build_state_dict(game, pos)
        enc = encode_game_state(sd)
        st = torch.FloatTensor(enc).unsqueeze(0).to('cuda')
        with torch.no_grad():
            logits = m.forward(st, return_logits=True)
        valid_idx = [trainer.all_cards.index(card_key(c)) for c in valid_cards]
        mask = torch.full_like(logits, float('-inf'))
        mask[0, valid_idx] = 0
        best = (logits + mask).argmax(dim=1).item()  # greedy
        target = trainer.all_cards[best]
        return next(c for c in valid_cards if card_key(c) == target)

    return select, discard


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    analyze(lambda g, p, v: random.choice(list(v)), n, "random baseline")
    if ckpt:
        sel, disc = model_selector(ckpt)
        analyze(sel, n, f"model {ckpt}", discard_fn=disc)
