#!/bin/bash
# ablation: ours without the safety rule anywhere (BC, DAgger, PPO, evaluation)
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
$PY bc_dagger.py --no-mask --out runs/bc_dagger_nomask
$PY lab.py ppo --init runs/bc_dagger_nomask/last.pt --critic-warmup 20 --lr 1e-4 --steps 20e6 --out runs/ppo_bc_dagger_nomask.pt
$PY analyze_failures.py --model runs/ppo_bc_dagger_nomask.pt --norule
$PY analyze_failures.py --model runs/ppo_bc_dagger_nomask.pt
echo ALL_DONE
