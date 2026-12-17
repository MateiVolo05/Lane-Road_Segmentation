#!/usr/bin/env bash
# Run on the VM. Fine-tunes r34 TuSimple on CULane in a NEW experiment; the TuSimple checkpoint is only read.
# Safe to rerun after a spot preemption: continues from the last saved epoch.
set -euo pipefail
cd ~/LaneATT
EXP=laneatt_r34_culane_from_tusimple
CFG=cfgs/laneatt_culane_resnet34_from_tusimple.yml
if ls "experiments/$EXP/models/"model_*.pt >/dev/null 2>&1; then
  ARGS=(--resume)
else
  ARGS=(--cfg "$CFG" --init_from experiments/laneatt_r34_tusimple/models/model_0100.pt)
fi
nohup python main.py train --exp_name "$EXP" "${ARGS[@]}" > "train_$(date +%m%d_%H%M).log" 2>&1 &
echo "Training started (pid $!). Follow it with: tail -f ~/LaneATT/train_*.log"
