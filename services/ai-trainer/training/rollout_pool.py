"""
Multiprocessing rollout workers for PPO training.

Each worker holds a CPU-only PPOTrainer and plays vectorized game chunks;
the main process keeps the GPU for the actual PPO updates. Workers receive
fresh actor/critic/opponent weights with every chunk, so they are always
on-policy.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "shared"))

_worker_trainer = None


def _init_worker():
    global _worker_trainer
    import torch

    # One thread per worker: the pool provides the parallelism, and torch
    # thread pools oversubscribing 24 cores x N threads hurts throughput
    torch.set_num_threads(1)

    from networks.basic_nn import BasicEuchreNN
    from networks.critic_nn import EuchreCritic
    from training.ppo_trainer import PPOTrainer

    model = BasicEuchreNN(use_cuda=False)
    critic = EuchreCritic(use_cuda=False)
    _worker_trainer = PPOTrainer(model, critic, use_cuda=False)


def play_chunk(args):
    """
    Play n games with the given weights.

    args: (model_sd, critic_sd, opponent_sd_or_None, n_games)
    Returns a list of Episode objects.
    """
    model_sd, critic_sd, opponent_sd, n_games = args
    t = _worker_trainer
    t.model.load_state_dict(model_sd)
    t.critic.load_state_dict(critic_sd)

    if opponent_sd is not None:
        from networks.basic_nn import BasicEuchreNN

        # Legacy snapshots may have a narrower trump head (no alone actions)
        trump_bias_keys = [
            k for k in opponent_sd
            if k.startswith("trump_network.") and k.endswith(".bias")
        ]
        final_key = max(trump_bias_keys, key=lambda k: int(k.split(".")[1]))
        trump_out = opponent_sd[final_key].shape[0]

        if (
            t.opponent_model is None
            or t.opponent_model.trump_network[-1].out_features != trump_out
        ):
            t.opponent_model = BasicEuchreNN(
                trump_output_size=trump_out, use_cuda=False
            )
        t.opponent_model.load_state_dict(opponent_sd)
        t.opponent_model.eval()
    else:
        t.opponent_model = None

    # Opponent selection already happened in the main process
    t.self_play = False
    return t.play_games(n_games)
