"""Run on the VM from ~/LaneATT after `main.py test`.
Writes to ~/viz: per-category F1 (CULane test splits), sample images with ground truth vs prediction,
and two short videos (day and night). Ground truth = green, prediction = red."""
import os
import random
import json
import cv2
import numpy as np
from utils.culane_metric import eval_predictions

ROOT = 'datasets/culane'
PRED = 'experiments/laneatt_r34_culane_from_tusimple/results/epoch_0005/test_predictions'
OUT = os.path.expanduser('~/viz')
SPLITS = ['normal', 'crowd', 'hlight', 'shadow', 'noline', 'arrow', 'curve', 'cross', 'night']
PER_SPLIT = 4
random.seed(0)


def read_lanes(path):
    if not os.path.exists(path):
        return []
    lanes = []
    for line in open(path):
        v = list(map(float, line.split()))
        pts = [(int(round(x)), int(round(y))) for x, y in zip(v[::2], v[1::2]) if x >= 0]
        if len(pts) >= 2:
            lanes.append(np.array(pts, np.int32))
    return lanes


def draw(rel, label=None):
    img = cv2.imread(os.path.join(ROOT, rel))
    lines = rel[:-3] + 'lines.txt'
    for lane in read_lanes(os.path.join(ROOT, lines)):
        cv2.polylines(img, [lane], False, (0, 200, 0), 10)
    for lane in read_lanes(os.path.join(PRED, lines)):
        cv2.polylines(img, [lane], False, (0, 0, 255), 4)
    if label:
        cv2.rectangle(img, (0, 0), (560, 50), (0, 0, 0), -1)
        cv2.putText(img, label, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    return img


def split_files(i, name):
    return [l.strip().lstrip('/') for l in open(f'{ROOT}/list/test_split/test{i}_{name}.txt') if l.strip()]


os.makedirs(f'{OUT}/images', exist_ok=True)
metrics = {}
for i, name in enumerate(SPLITS):
    r = eval_predictions(PRED, ROOT, f'{ROOT}/list/test_split/test{i}_{name}.txt', official=True)
    metrics[name] = {k: (round(float(v), 4) if isinstance(v, float) else int(v)) for k, v in r.items()}
    print(name, metrics[name], flush=True)
    for j, rel in enumerate(random.sample(split_files(i, name), PER_SPLIT)):
        cv2.imwrite(f'{OUT}/images/{i}_{name}_{j}.jpg', draw(rel, f'{name}  (verde=adevar, rosu=model)'))
json.dump(metrics, open(f'{OUT}/f1_per_category.json', 'w'), indent=2)


def video(files, path, fps=10):
    first = draw(files[0])
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (first.shape[1], first.shape[0]))
    for rel in files:
        w.write(draw(rel))
    w.release()


for idx, name in [(0, 'normal'), (8, 'night')]:
    by_seq = {}
    for rel in split_files(idx, name):
        by_seq.setdefault(os.path.dirname(rel), []).append(rel)
    seq = max(by_seq.values(), key=len)  # longest continuous clip in that category
    video(sorted(seq)[:300], f'{OUT}/video_{name}.mp4')
    print('video', name, len(seq), flush=True)
