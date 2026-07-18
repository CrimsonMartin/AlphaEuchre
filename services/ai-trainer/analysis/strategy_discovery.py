"""
Emergent-strategy miner for EuchreBot.

Instead of checking the policy against preconceived (human) strategies, this:
  1. Plays instrumented games where a policy controls ALL FOUR seats.
  2. Logs every card decision with neutral context features and a behavior
     label defined only relative to the alternatives available (duck / win-cheap /
     win-big / ruff / slough-low / lead categories...).
  3. Does the same for baselines (random, greedy).
  4. Ranks (context-bucket, behavior) cells by champion-vs-baseline divergence.
     Large divergences in buckets nobody hand-picked = candidate emergent
     strategies.
Also mines score-conditional calling behavior (endgame adaptation).
"""
import os
import sys, torch, random
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "shared"))

from networks.basic_nn import BasicEuchreNN, encode_game_state, encode_trump_state
from training.ppo_trainer import PPOTrainer, build_state_dict, card_key, SUIT_TO_IDX
from euchre_core.game import EuchreGame, GamePhase
from euchre_core.player import PlayerType
from euchre_core.card import Suit, Rank

ALL_CARDS = [f"{r}{s}" for s in "CDHS" for r in ["9", "10", "J", "Q", "K", "A"]]


def effective_suit(card, trump):
    if card.rank == Rank.JACK and card.suit == trump.opposite():
        return trump
    return card.suit


def card_power(card, trump, lead_suit):
    es = effective_suit(card, trump)
    if es == trump:
        if card.rank == Rank.JACK:
            return 100 if card.suit == trump else 99
        return 90 + card.rank.value
    if lead_suit is not None and es == lead_suit:
        return 50 + card.rank.value
    return card.rank.value


def classify_card_action(chosen, valid_cards, trick, trump, pos):
    """Behavior label relative to alternatives, no strategy assumptions."""
    n_played = len(trick.cards)
    if n_played == 0:
        es = effective_suit(chosen, trump)
        # Is chosen the strongest card in hand?
        strongest = max(valid_cards, key=lambda c: card_power(c, trump, None))
        if es == trump:
            return "lead_trump_boss" if chosen == strongest else "lead_trump_low"
        if chosen.rank == Rank.ACE:
            return "lead_off_ace"
        weakest = min(valid_cards, key=lambda c: card_power(c, trump, None))
        return "lead_off_low" if chosen == weakest else "lead_off_mid"

    lead = trick.lead_suit
    win_pow = max(card_power(c, trump, lead) for _, c in trick.cards)
    winner_pos = max(trick.cards, key=lambda pc: card_power(pc[1], trump, lead))[0]
    partner_winning = winner_pos == (pos + 2) % 4

    winners = [c for c in valid_cards if card_power(c, trump, lead) > win_pow]
    chose_winner = card_power(chosen, trump, lead) > win_pow
    can_follow = any(effective_suit(c, trump) == lead for c in valid_cards)
    chosen_is_trump = effective_suit(chosen, trump) == trump

    if winners:
        if chose_winner:
            cheapest = min(winners, key=lambda c: card_power(c, trump, lead))
            label = "win_cheap" if chosen == cheapest else "win_big"
            if partner_winning:
                label = "overtake_partner"
            elif not can_follow and chosen_is_trump:
                label = "ruff"  # trumped in from a void
            return label
        else:
            lowest = min(valid_cards, key=lambda c: card_power(c, trump, lead))
            if partner_winning:
                return "duck_under_partner" if chosen == lowest else "duck_partner_high"
            return "duck_low" if chosen == lowest else "duck_mid"
    else:
        lowest = min(valid_cards, key=lambda c: card_power(c, trump, lead))
        return "slough_low" if chosen == lowest else "slough_high"


def context_features(game, pos, trick, trump, calling_team_mine, alone):
    n_played = len(trick.cards)
    hand = game.state.get_player(pos).hand
    trump_count = sum(1 for c in hand if effective_suit(c, trump) == trump)
    me, opp = ((game.state.team1_score, game.state.team2_score)
               if pos in (0, 2) else (game.state.team2_score, game.state.team1_score))
    my_tricks = game.state.team1_tricks if pos in (0, 2) else game.state.team2_tricks
    opp_tricks = game.state.team2_tricks if pos in (0, 2) else game.state.team1_tricks
    return {
        "seat": f"seat{n_played + 1}",
        "trick": f"trick{len(game.state.tricks_played) + 1}",
        "caller": "we_called" if calling_team_mine else "they_called",
        "alone": "alone_hand" if alone else "normal_hand",
        "trumps": f"trumps{min(trump_count,3)}" + ("+" if trump_count >= 3 else ""),
        "score": ("match_pt_us" if me >= 8 else
                  "match_pt_them" if opp >= 8 else
                  "behind" if me < opp else "ahead_or_tied"),
        "tricks_st": ("hand_won" if my_tricks >= 3 else
                      "hand_lost" if opp_tricks >= 3 else "hand_open"),
    }


def make_policy(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    sd = ckpt['state_dict']
    keys = [k for k in sd if k.startswith('trump_network.') and k.endswith('.bias')]
    tout = sd[max(keys, key=lambda k: int(k.split('.')[1]))].shape[0]
    m = BasicEuchreNN(trump_output_size=tout, use_cuda=True)
    m.load_state_dict(sd); m.to('cuda'); m.eval()

    def card_select(game, pos, valid_cards):
        enc = encode_game_state(build_state_dict(game, pos))
        st = torch.FloatTensor(enc).unsqueeze(0).to('cuda')
        with torch.no_grad():
            logits = m.forward(st, return_logits=True)
        vi = [ALL_CARDS.index(card_key(c)) for c in valid_cards]
        mask = torch.full_like(logits, float('-inf')); mask[0, vi] = 0
        target = ALL_CARDS[(logits + mask).argmax(dim=1).item()]
        return next(c for c in valid_cards if card_key(c) == target)

    def trump_select(game, pos, valid_idx):
        sd_ = build_state_dict(game, pos)
        enc = encode_trump_state(sd_, sd_["turned_up_card"])
        st = torch.FloatTensor(enc).unsqueeze(0).to('cuda')
        with torch.no_grad():
            logits = m.forward_trump(st, return_logits=True)
        vi = [i for i in valid_idx if i < logits.shape[1]]
        mask = torch.full_like(logits, float('-inf')); mask[0, vi] = 0
        return (logits + mask).argmax(dim=1).item()

    return card_select, trump_select


def greedy_card(game, pos, valid_cards):
    trump = game.state.trump
    trick = game.state.current_trick
    lead = trick.lead_suit if trick.cards else None
    if not trick.cards:
        return max(valid_cards, key=lambda c: card_power(c, trump, None))
    win_pow = max(card_power(c, trump, lead) for _, c in trick.cards)
    winners = [c for c in valid_cards if card_power(c, trump, lead) > win_pow]
    if winners:
        return min(winners, key=lambda c: card_power(c, trump, lead))
    return min(valid_cards, key=lambda c: card_power(c, trump, lead))


def run_games(card_fn, trump_fn, num_games, seed=777):
    """Policy controls ALL 4 seats. Returns behavior logs + call logs."""
    random.seed(seed); torch.manual_seed(seed)
    behavior = []   # (context dict, label)
    calls = []      # (score_ctx, round, action)  action in {pass, call, alone}
    for _ in range(num_games):
        g = EuchreGame("mine")
        for i in range(4):
            g.add_player(f"P{i}", PlayerType.RANDOM_AI)
        g.start_new_hand()
        calling_team = None
        alone = False
        while g.state.phase != GamePhase.GAME_OVER:
            phase = g.state.phase
            pos = g.state.current_player_position
            if phase in (GamePhase.TRUMP_SELECTION_ROUND1, GamePhase.TRUMP_SELECTION_ROUND2):
                r1 = phase == GamePhase.TRUMP_SELECTION_ROUND1
                s_idx = SUIT_TO_IDX[g.state.turned_up_card.suit]
                is_dealer = pos == g.state.dealer_position
                if r1:
                    valid = [s_idx, 4, 5 + s_idx]
                else:
                    valid = [i for i in range(4) if i != s_idx]
                    valid += [5 + i for i in range(4) if i != s_idx]
                    if not is_dealer:
                        valid.append(4)
                if trump_fn:
                    a = trump_fn(g, pos, valid)
                else:
                    a = random.choice([v for v in valid if v < 5] or valid)
                me, opp = ((g.state.team1_score, g.state.team2_score)
                           if pos in (0, 2) else (g.state.team2_score, g.state.team1_score))
                sc = ("match_pt_us" if me >= 8 else "match_pt_them" if opp >= 8
                      else "behind" if me < opp else "ahead_or_tied")
                if a == 4:
                    calls.append((sc, "r1" if r1 else "r2", "pass"))
                    g.pass_trump()
                else:
                    go_alone = a >= 5
                    slot = a - 5 if go_alone else a
                    suit = g.state.turned_up_card.suit if r1 else \
                        [Suit.CLUBS, Suit.DIAMONDS, Suit.HEARTS, Suit.SPADES][slot]
                    calls.append((sc, "r1" if r1 else "r2", "alone" if go_alone else "call"))
                    g.call_trump(suit, go_alone=go_alone)
                    calling_team = 1 if pos in (0, 2) else 2
                    alone = go_alone
            elif phase == GamePhase.DEALER_DISCARD:
                d = g.state.get_player(g.state.dealer_position)
                g.dealer_discard(random.choice(list(d.hand)))
            elif phase == GamePhase.PLAYING:
                valid_cards = g.get_valid_moves(pos)
                trump = g.state.trump
                trick = g.state.current_trick
                chosen = card_fn(g, pos, valid_cards)
                if len(valid_cards) > 1:  # forced plays carry no information
                    mine_team = 1 if pos in (0, 2) else 2
                    ctx = context_features(g, pos, trick, trump,
                                           calling_team == mine_team, alone)
                    label = classify_card_action(chosen, valid_cards, trick, trump, pos)
                    behavior.append((ctx, label))
                g.play_card(chosen)
                if g.state.phase == GamePhase.HAND_COMPLETE:
                    calling_team, alone = None, False
                    g.start_new_hand()
            elif phase == GamePhase.HAND_COMPLETE:
                calling_team, alone = None, False
                g.start_new_hand()
    return behavior, calls


def rate_table(behavior):
    """P(label | context feature value), per single feature and per pair."""
    table = defaultdict(lambda: defaultdict(int))
    for ctx, label in behavior:
        items = list(ctx.items())
        keys = [("ALL", "ALL")] + [(k, v) for k, v in items]
        # feature pairs (limited to keep buckets meaningful)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                keys.append((f"{items[i][0]}+{items[j][0]}",
                             f"{items[i][1]}+{items[j][1]}"))
        for key in keys:
            table[key][label] += 1
            table[key]["_n"] += 1
    return table


def divergences(champ_table, base_table, min_n=150, top=30):
    out = []
    for key, labels in champ_table.items():
        n_c = labels["_n"]
        base = base_table.get(key)
        if base is None or n_c < min_n or base["_n"] < min_n:
            continue
        for label, cnt in labels.items():
            if label == "_n":
                continue
            p_c = cnt / n_c
            p_b = base.get(label, 0) / base["_n"]
            if max(p_c, p_b) < 0.05:
                continue
            out.append((abs(p_c - p_b), key, label, p_c, p_b, n_c))
    out.sort(reverse=True)
    return out[:top]


def call_summary(calls, name):
    agg = defaultdict(lambda: defaultdict(int))
    for sc, rnd, action in calls:
        agg[sc][action] += 1
        agg[sc]["_n"] += 1
    print(f"\n== {name}: trump decisions by score context ==")
    for sc in ["ahead_or_tied", "behind", "match_pt_us", "match_pt_them"]:
        d = agg.get(sc)
        if not d:
            continue
        n = d["_n"]
        print(f"  {sc:14s} n={n:6d}  pass={d['pass']/n:5.1%}  "
              f"call={d['call']/n:5.1%}  alone={d['alone']/n:5.1%}")


if __name__ == "__main__":
    ckpt = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    # Optional: a second checkpoint to diff against (what changed between
    # generations), via: strategy_discovery.py <ckpt> <n> --vs <other_ckpt>
    vs_ckpt = None
    if "--vs" in sys.argv:
        vs_ckpt = sys.argv[sys.argv.index("--vs") + 1]

    card_m, trump_m = make_policy(ckpt)
    print(f"mining {n} champion self-play games (all 4 seats)...")
    champ_b, champ_c = run_games(card_m, trump_m, n)
    print(f"  {len(champ_b)} informative card decisions")
    print(f"mining {n} random-policy games...")
    rand_b, rand_c = run_games(lambda g, p, v: random.choice(list(v)), None, n)
    print(f"mining {n} greedy-policy games...")
    greedy_b, _ = run_games(greedy_card, None, n)

    ct, rt, gt = rate_table(champ_b), rate_table(rand_b), rate_table(greedy_b)

    print("\n== TOP DIVERGENCES: champion vs RANDOM ==")
    print(f"{'context':38s} {'behavior':20s} {'champ':>7s} {'rand':>7s} {'n':>7s}")
    for d, key, label, pc, pb, nc in divergences(ct, rt):
        print(f"{key[0]+'='+key[1]:38s} {label:20s} {pc:7.1%} {pb:7.1%} {nc:7d}")

    print("\n== TOP DIVERGENCES: champion vs GREEDY ==")
    print(f"{'context':38s} {'behavior':20s} {'champ':>7s} {'greedy':>6s} {'n':>7s}")
    for d, key, label, pc, pb, nc in divergences(ct, gt):
        print(f"{key[0]+'='+key[1]:38s} {label:20s} {pc:7.1%} {pb:7.1%} {nc:7d}")

    call_summary(champ_c, "champion")
    call_summary(rand_c, "random")

    if vs_ckpt:
        print(f"\nmining {n} games of comparison champion {vs_ckpt}...")
        card_v, trump_v = make_policy(vs_ckpt)
        vs_b, vs_c = run_games(card_v, trump_v, n)
        vt = rate_table(vs_b)
        print(f"\n== TOP DIVERGENCES: {ckpt} vs {vs_ckpt} ==")
        print(f"{'context':38s} {'behavior':20s} {'new':>7s} {'old':>7s} {'n':>7s}")
        for d, key, label, pc, pb, nc in divergences(ct, vt):
            print(f"{key[0]+'='+key[1]:38s} {label:20s} {pc:7.1%} {pb:7.1%} {nc:7d}")
        call_summary(vs_c, f"comparison ({vs_ckpt})")
