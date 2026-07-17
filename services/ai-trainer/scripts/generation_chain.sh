#!/bin/bash
# Chained generations I -> J -> K, 11 rollout workers each.
set -e
cd "$(dirname "$0")/.."
PY=../../.venv/bin/python
LOG_DIR=logs

COMMON="--no-db --self-play --opponent-update-interval 10 --opponent-pool-size 40 \
  --num-updates 600 --batch-size 2500 --eval-every 50 --eval-games 400 \
  --save-every 50 --rollout-workers 11"

echo "=== GENERATION I: $(date) ==="
$PY train_ppo.py $COMMON \
  --load-model checkpoints/runH/PPO-Final-Update1500.pt \
  --seed-opponent checkpoints/runG/PPO-Final-Update1500.pt \
  --seed-opponent checkpoints/runH/PPO-Final-Update1500.pt \
  --checkpoint-dir checkpoints/runI > "$LOG_DIR/runI.log" 2>&1
test -f checkpoints/runI/PPO-Final-Update600.pt

echo "=== GENERATION J: $(date) ==="
$PY train_ppo.py $COMMON \
  --load-model checkpoints/runI/PPO-Final-Update600.pt \
  --seed-opponent checkpoints/runH/PPO-Final-Update1500.pt \
  --seed-opponent checkpoints/runI/PPO-Final-Update600.pt \
  --checkpoint-dir checkpoints/runJ > "$LOG_DIR/runJ.log" 2>&1
test -f checkpoints/runJ/PPO-Final-Update600.pt

echo "=== GENERATION K: $(date) ==="
$PY train_ppo.py $COMMON \
  --load-model checkpoints/runJ/PPO-Final-Update600.pt \
  --seed-opponent checkpoints/runI/PPO-Final-Update600.pt \
  --seed-opponent checkpoints/runJ/PPO-Final-Update600.pt \
  --checkpoint-dir checkpoints/runK > "$LOG_DIR/runK.log" 2>&1
test -f checkpoints/runK/PPO-Final-Update600.pt

echo "=== ALL GENERATIONS COMPLETE: $(date) ==="
