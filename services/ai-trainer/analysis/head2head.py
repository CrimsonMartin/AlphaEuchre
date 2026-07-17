"""Head-to-head: checkpoint A (positions 0/2) vs checkpoint B (positions 1/3)."""
import os
import sys, torch, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "shared"))

from networks.basic_nn import BasicEuchreNN
from networks.critic_nn import EuchreCritic
from training.ppo_trainer import PPOTrainer


def load(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    sd = ckpt['state_dict']
    keys = [k for k in sd if k.startswith('trump_network.') and k.endswith('.bias')]
    trump_out = sd[max(keys, key=lambda k: int(k.split('.')[1]))].shape[0]
    m = BasicEuchreNN(trump_output_size=trump_out, use_cuda=True)
    m.load_state_dict(sd); m.to('cuda'); m.eval()
    return m


def main(path_a, path_b, n=500):
    random.seed(99); torch.manual_seed(99)
    t = PPOTrainer(load(path_a), EuchreCritic(use_cuda=True), use_cuda=True)
    t.opponent_model = load(path_b)
    t.self_play = False
    wins = points_a = points_b = 0
    for ep in t.play_games(n):
        if ep.team1_score > ep.team2_score:
            wins += 1
        points_a += ep.team1_score
        points_b += ep.team2_score
    print(f"A={path_a}")
    print(f"B={path_b}")
    print(f"A wins {wins}/{n} = {wins/n:.1%}  (avg points {points_a/n:.2f} vs {points_b/n:.2f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 500)
