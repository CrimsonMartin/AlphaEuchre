#!/usr/bin/env python3
"""
Migrate a legacy 5-action trump-head checkpoint (call x4 + pass) to the
9-action head that includes go-alone (5-8 = call suit alone).

The four alone actions are warm-started from their call counterparts with a
bias offset so alone starts unlikely-but-explorable (~20% of calls at kickoff)
and PPO learns when it pays from there.

Usage:
    python scripts/migrate_trump_head.py <old_ckpt.pt> <out_ckpt.pt>
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from networks.basic_nn import BasicEuchreNN

ALONE_BIAS_OFFSET = -1.5


def migrate(src_path: str, dst_path: str):
    ckpt = torch.load(src_path, map_location="cpu", weights_only=True)
    old_sd = ckpt["state_dict"]

    new_model = BasicEuchreNN(use_cuda=False)  # default head is 9 actions
    new_sd = new_model.state_dict()

    for k, v in old_sd.items():
        if v.shape == new_sd[k].shape:
            new_sd[k] = v
            continue
        assert "trump_network" in k, f"unexpected shape mismatch in {k}"
        if k.endswith("weight"):
            new_sd[k][:5] = v          # call x4 + pass
            new_sd[k][5:9] = v[:4]     # alone x4 from call weights
        else:
            new_sd[k][:5] = v
            new_sd[k][5:9] = v[:4] + ALONE_BIAS_OFFSET
        print(f"expanded {k}: {tuple(v.shape)} -> {tuple(new_sd[k].shape)}")

    new_model.load_state_dict(new_sd)  # validates shapes
    torch.save(
        {
            "state_dict": new_sd,
            "critic_state_dict": ckpt.get("critic_state_dict"),
            "update": 0,
            "fitness": 0.0,
            "elo": ckpt.get("elo", 1500),
        },
        dst_path,
    )
    print(f"saved {dst_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    migrate(sys.argv[1], sys.argv[2])
