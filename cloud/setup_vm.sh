#!/usr/bin/env bash
# Run on the VM. Installs deps, builds the CUDA NMS, downloads CULane (~44 GB) into LaneATT/datasets/culane.
set -euo pipefail
cd ~/LaneATT
nvidia-smi
sudo apt-get update -q && sudo apt-get install -y -q build-essential python3-dev libgl1 libglib2.0-0  # gcc + Python.h for the NMS build, libGL for cv2
pip install -q -r requirements.txt
pip install -q "numpy<2" "opencv-python<4.12"  # imgaug 0.4 breaks on numpy 2 (np.sctypes)

(cd lib/nms && pip install -q --no-build-isolation .)
python -c "import torch; from nms import nms; print('CUDA NMS ok')"

# CULane, Google Drive ids from DATASETS.md. Drive may refuse with a download quota error; then retry later.
mkdir -p datasets/culane && cd datasets/culane
for id in 1AQjQZwOAkeBTSG_1I9fYn8KBcxBBbYyk 1PH7UdmtZOK3Qi3SBqtYOkWSH2dpbfmkL 14Gi1AXbgkqvSysuoLyq1CsjFSypvoLVL \
          1LTdUXzUWcnHuEEAiMoG42oAGuJggPQs8 1daWl7XVzH06GwcZtF4WD8Xpvci5SZiUV 1Z6a463FQ3pfP54HMwF3QS5h9p2Ch3An7 \
          1QbB1TOk9Fy6Sk0CoOsR3V8R56_eG6Xnu 18alVEPAMBA9Hpr3RDAAchqSj5IxZNRKd; do
  python -m gdown --continue "https://drive.google.com/uc?id=$id"
done
for f in *.tar.gz; do tar xzf "$f" && rm "$f"; done
ls
echo "Setup done. Start training with: bash ~/cloud/train.sh"
