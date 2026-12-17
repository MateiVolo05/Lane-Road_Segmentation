#!/usr/bin/env bash
# Run locally (Git Bash). Creates the L4 spot VM and uploads the code + the r34 TuSimple checkpoint.
# Starts billing (~VM + GPU per hour, disk per month) as soon as the VM exists.
set -euo pipefail
PROJECT=lane-culane-12031244
ZONE=us-east4-c
VM=lane-train
cd "$(dirname "$0")/.."

gcloud compute instances create "$VM" --project "$PROJECT" --zone "$ZONE" \
  --machine-type g2-standard-8 --accelerator type=nvidia-l4,count=1 \
  --maintenance-policy TERMINATE \
  --image-family pytorch-2-9-cu129-ubuntu-2204-nvidia-580 --image-project deeplearning-platform-release \
  --boot-disk-size 200GB --boot-disk-type pd-balanced \
  --metadata install-nvidia-driver=True

# code without datasets/outputs; only the checkpoint we fine-tune from
tar cf /tmp/laneatt.tar --exclude='LaneATT/datasets' --exclude='LaneATT/experiments' --exclude='__pycache__' LaneATT cloud
tar rf /tmp/laneatt.tar LaneATT/experiments/laneatt_r34_tusimple/models/model_0100.pt  # --exclude would drop it above
gzip -f /tmp/laneatt.tar && mv /tmp/laneatt.tar.gz /tmp/laneatt.tgz
gcloud compute scp /tmp/laneatt.tgz "$VM":laneatt.tgz --project "$PROJECT" --zone "$ZONE"
gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --command 'tar xzf laneatt.tgz && bash cloud/setup_vm.sh'
