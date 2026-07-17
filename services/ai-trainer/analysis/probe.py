import os
import sys, torch, random

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "shared"))

from networks.basic_nn import BasicEuchreNN, encode_trump_state
from training.ppo_trainer import PPOTrainer, build_state_dict, card_key, SUIT_TO_IDX, SUIT_TO_CHAR
from euchre_core.game import EuchreGame
from euchre_core.player import PlayerType


def main(ckpt_path):
    random.seed(42); torch.manual_seed(42)
    m = BasicEuchreNN(use_cuda=True)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    m.load_state_dict(ckpt['state_dict']); m.to('cuda'); m.eval()

    buckets = {}
    for _ in range(4000):
        game = EuchreGame("probe")
        for i in range(4):
            game.add_player(f"P{i}", PlayerType.RANDOM_AI)
        game.start_new_hand()
        pos = game.state.current_player_position
        sd = build_state_dict(game, pos)
        ts = encode_trump_state(sd, sd["turned_up_card"])
        suit_idx = SUIT_TO_IDX[game.state.turned_up_card.suit]
        st = torch.FloatTensor(ts).unsqueeze(0).to('cuda')
        with torch.no_grad():
            logits = m.forward_trump(st, return_logits=True)
        mask = torch.full_like(logits, float('-inf')); mask[0, [suit_idx, 4]] = 0
        probs = torch.softmax(logits + mask, dim=1)[0]
        p_call = probs[suit_idx].item()
        hand = [card_key(c) for c in game.state.get_player(pos).hand]
        s = PPOTrainer._hand_strength(hand, SUIT_TO_CHAR[game.state.turned_up_card.suit])
        b = min(int(s * 10), 9)
        buckets.setdefault(b, []).append(p_call)

    print(f"probe of {ckpt_path}")
    print("strength bucket -> mean P(call round 1), n")
    for b in sorted(buckets):
        v = buckets[b]
        print(f"  {b/10:.1f}-{(b+1)/10:.1f}: {sum(v)/len(v):.3f}  (n={len(v)})")


if __name__ == "__main__":
    main(sys.argv[1])
