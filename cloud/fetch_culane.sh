#!/usr/bin/env bash
# Copies the 8 CULane archives from the bucket and extracts them into ~/LaneATT/datasets/culane.
cd ~/LaneATT/datasets/culane
B=gs://lane-culane-12031244-data/culane
FILES="list.tar.gz driver_37_30frame.tar.gz driver_100_30frame.tar.gz driver_161_90frame.tar.gz driver_182_30frame.tar.gz driver_193_90frame.tar.gz driver_23_30frame.tar.gz annotations_new.tar.gz"  # corrected annotations last
for f in $FILES; do
  until gcloud storage ls "$B/$f" >/dev/null 2>&1; do sleep 30; done
  gcloud storage cp "$B/$f" . && tar xzf "$f" && rm "$f" && echo "$(date +%H:%M:%S) extracted $f"
done
echo "ALL EXTRACTED"; ls
