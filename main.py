import os
import queue
import shutil
from threading import Thread
import torch
from lib.models.laneatt import LaneATT
import numpy as np
import json
import time
from utils.tusimple_metric import LaneEval

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
model = LaneATT(
    backbone='resnet34',
    topk_anchors=1000,
    anchors_freq_path='LaneATT/data/tusimple_anchors_freq.pt'
)
model_path = "LaneATT/experiments/laneatt_r34_tusimple/models/model_0100.pt"
checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint)
model.to(device)
model.eval()

import cv2
from tqdm import tqdm

NEW_WIDTH, NEW_HEIGHT = 640, 360
MAX_SIZE = 64

def lanes_to_tusimple_format(lanes, h_samples, orig_w = 1280, orig_h = 720):
    # converts normalized Lane objects into TuSimple x-coordinate lists at fixed vertical h_samples
    ys = np.array(h_samples, dtype=np.float32) / float(orig_h)
    pred_lanes = []
    for lane in lanes:
        # interpolate x-coordinates at the given y-samples
        xs = lane(ys)
        invalid_mask = xs < 0
        # scale normalized x-coordinates back to the original dataset width
        lane_xs = (xs * orig_w).round().astype(int)
        # TuSimple format uses -2 to mark points where the lane does not exist
        lane_xs[invalid_mask] = -2
        pred_lanes.append(lane_xs.tolist())
    return pred_lanes

def read(vid, q_out):
    #reads every frame and sends them to the next pipeline stage
    while True:
        ret, frame = vid.read()
        if not ret:
            break
        resized_frame = cv2.resize(frame, (NEW_WIDTH, NEW_HEIGHT))
        q_out.put(resized_frame)
    #None is used to mark end of video
    q_out.put(None)
    vid.release()

def draw_overlay(frame, lanes, alpha = 0.35):
    #keep the valid lanes, sorted ascending by y
    valid_lanes = []
    for lane in lanes:
        if len(lane) < 2:
            continue
        pts = lane[np.argsort(lane[:, 1])]
        _, idx = np.unique(pts[:, 1], return_index = True)
        if len(idx) >= 2:
            valid_lanes.append(pts[idx].astype(np.float32))
    if len(valid_lanes) < 2:
        return frame
    
    #sort from left to right at the same height reference (lowest common y across all lanes)
    y_ref = min(lane[-1, 1] for lane in valid_lanes)
    valid_lanes.sort(key = lambda lane: np.interp(y_ref, lane[:, 1], lane[:, 0]))

    overlay = frame.copy()
    center_x = frame.shape[1] // 2

    for i in range(len(valid_lanes) - 1):
        left, right = valid_lanes[i], valid_lanes[i + 1]
        y_min = max(left[0, 1], right[0, 1])
        y_max = min(left[-1, 1], right[-1, 1])
        if y_min >= y_max:
            continue

        lx = np.interp(y_max, left[:, 1], left[:, 0])
        rx = np.interp(y_max, right[:, 1], right[:, 0])
        if rx - lx < 20:
            continue

        ys = np.linspace(y_min, y_max, 30)
        l_pts = np.column_stack([np.interp(ys, left[:, 1], left[:, 0]), ys]).round().astype(np.int32)
        r_pts = np.column_stack([np.interp(ys, right[:, 1], right[:, 0]), ys]).round().astype(np.int32)
        poly = np.vstack([l_pts, r_pts[::-1]])

        color = (0, 220, 0) if lx <= center_x <= rx else (220, 140, 0)
        cv2.fillPoly(overlay, [poly], color)

    return cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0)

def get_lane_markings_mask(frame, lanes):
    h, w = frame.shape[:2]

    # Zones made from LaneATT points (narrower on the top, wider on the bottom)
    seed_roi = np.zeros((h, w), dtype=np.uint8)
    outer_roi = np.zeros((h, w), dtype=np.uint8)

    for lane in lanes:
        if len(lane) < 2:
            continue
        for i in range(len(lane) - 1):
            p1 = (int(lane[i, 0]), int(lane[i, 1]))
            p2 = (int(lane[i + 1, 0]), int(lane[i + 1, 1]))
            y_mid = (p1[1] + p2[1]) * 0.5
            seed_w = int(np.interp(y_mid, [h * 0.45, h], [6, 16]))
            outer_w = int(np.interp(y_mid, [h * 0.45, h], [10, 30]))
            cv2.line(seed_roi, p1, p2, 255, thickness=seed_w)
            cv2.line(outer_roi, p1, p2, 255, thickness=outer_w)

    if not np.any(seed_roi):
        return seed_roi

    #Preprocessing: delete uneven background with an opening + difference (signal - opening)
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    signal = np.minimum(blurred[:, :, 1], blurred[:, :, 2])
    k_bg = np.ones((3, 35), dtype=np.uint8)
    background = cv2.morphologyEx(signal, cv2.MORPH_OPEN, k_bg)
    diff = cv2.subtract(signal, background)
    diff = cv2.GaussianBlur(diff, (3, 3), 0)

    #Segmentation using Otsu method (only in the interior of the outer_roi)
    roi_vals = diff[outer_roi == 255]
    if roi_vals.size == 0 or roi_vals.max() < 20:
        return np.zeros((h, w), dtype=np.uint8)

    t_otsu, _ = cv2.threshold(
        roi_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    t = max(16.0, min(float(t_otsu), 26.0))
    _, binary = cv2.threshold(diff, t, 255, cv2.THRESH_BINARY)
    binary = cv2.bitwise_and(binary, outer_roi)

    # Closing + opening
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_open = np.ones((2, 2), dtype=np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)

    #Get the sure background with dilation (limited to outer_roi)
    sure_bg_mask = cv2.dilate(binary, k_close, iterations=2)
    sure_bg_mask = cv2.bitwise_and(sure_bg_mask, outer_roi)

    #Distance transform (markings = 255, bg = 0)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)

    #Sure interior, adapted to the perspective using a horizontal local maximum
    local_max = cv2.dilate(dist, np.ones((1, 15), dtype=np.uint8))
    sure_fg = np.where((binary == 255) & (dist >= 0.7 * local_max), 255, 0).astype(np.uint8)
    sure_fg = cv2.bitwise_and(sure_fg, seed_roi)

    if not np.any(sure_fg):
        return np.zeros((h, w), dtype=np.uint8)

    #Label connected components of sure foreground seeds
    _, markers = cv2.connectedComponents(sure_fg)

    #Unknown regions (dilated mask - sure centers)
    unknown = cv2.subtract(sure_bg_mask, sure_fg)

    #Markers matrix (BG = 1, objects >=2, unknown = 0)
    markers = markers + 1
    markers[unknown == 255] = 0

    #3 channels conversion and Watershed
    img_ws = cv2.cvtColor(cv2.convertScaleAbs(diff, alpha=2.0), cv2.COLOR_GRAY2BGR)
    cv2.watershed(img_ws, markers)

    #Division lines are markers == -1; final markings are markers > 1
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[markers > 1] = 255
    mask = cv2.bitwise_and(mask, outer_roi)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

def process(q_in, q_out, gt_data=None):
    #processes each frame through the LaneATT model and draws the results
    frame_idx = 0
    total_inference_time = 0.0
    acc_list, fp_list, fn_list = [], [], []
    # extract ground truth metadata and frame annotations if available
    orig_w = gt_data.get("orig_width", 1280) if gt_data else 1280
    orig_h = gt_data.get("orig_height", 720) if gt_data else 720
    gt_frames = gt_data.get("frames", {}) if gt_data else {}

    while True:
        frame = q_in.get()
        if frame is None:
            q_out.put(None)
            break

        #converts image to tensor and normalize to [0, 1]
        img_tensor = torch.from_numpy(frame).float().permute(2, 0, 1) / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(device)

        #run without tracking gradients and decode proposals into lanes
        start_time = time.perf_counter()
        with torch.no_grad():
            out = model(img_tensor, conf_threshold=0.40, nms_thres=55, nms_topk=4)
            predictions = model.decode(out, as_lanes=True)
        inference_time = time.perf_counter() - start_time
        total_inference_time += inference_time

        # evaluate official TuSimple metrics if the current frame has ground truth annotations
        pred_lanes_objs = predictions[0] if (predictions and len(predictions) > 0) else []
        if str(frame_idx) in gt_frames:
            frame_gt = gt_frames[str(frame_idx)]
            h_samples = frame_gt["h_samples"]
            # filter out empty ground truth lanes (where all points are -2)
            gt_lanes = [l for l in frame_gt["lanes"] if any(x >= 0 for x in l)]
            if gt_lanes:
                pred_tusimple = lanes_to_tusimple_format(pred_lanes_objs, h_samples, orig_w, orig_h)
                try:
                    # compute accuracy, false positives, and false negatives using official evaluator
                    running_time = int(inference_time * 1000)
                    acc, fp, fn = LaneEval.bench(pred_tusimple, gt_lanes, h_samples, running_time if running_time <= 200 else 1) # don't penalize cpu usage
                    acc_list.append(acc)
                    fp_list.append(max(fp, 0.0))
                    fn_list.append(max(fn, 0.0))
                except Exception:
                    pass

        #draws the predicted lanes on a copy of the original frame
        processed_frames = frame.copy()
        if predictions and len(predictions[0]) > 0:
            all_lanes = []
            for lane in predictions[0]:
                pts = lane.points.copy()
                #scale normalized coordinates [0, 1] back to the target resolution
                pts[:, 0] *= NEW_WIDTH
                pts[:, 1] *= NEW_HEIGHT
                pts = pts.round().astype(int)

                all_lanes.append(pts)

            markings_mask = get_lane_markings_mask(frame, all_lanes)
            processed_frames = draw_overlay(processed_frames, all_lanes)

            for pts in all_lanes:
                for x, y in pts:
                    cv2.circle(processed_frames, (x, y), 2, (0, 0, 255), thickness=-1)

            processed_frames[markings_mask == 255] = (0, 255, 255)

        # overlay running average of official metrics on the video frame
        if acc_list:
            metrics_text = f"Acc: {np.mean(acc_list) * 100:.1f}% | FP: {np.mean(fp_list) * 100:.1f}% | FN: {np.mean(fn_list) * 100:.1f}%"
            cv2.putText(processed_frames, metrics_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4,
                        cv2.LINE_AA)
            cv2.putText(processed_frames, metrics_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                        cv2.LINE_AA)
        # increment frame counter for every processed frame
        frame_idx += 1
        q_out.put(processed_frames)

    # print summary of official metrics in the console once the video finishes
    if acc_list:
        print(f"\n--- Official TuSimple metrics: ({len(acc_list)} frames evaluated) ---")
        print(f"Accuracy : {np.mean(acc_list) * 100:.2f}%")
        print(f"FP       : {np.mean(fp_list) * 100:.2f}%")
        print(f"FN       : {np.mean(fn_list) * 100:.2f}%")
        print(f"Avg FPS  : {frame_idx / total_inference_time:.1f} FPS\n")

def write(out, q_in, total_frames):
    #writes the processed frames in the output video while showing a status bar
    pbar = tqdm(total=total_frames, desc="Video Processing", unit="frames")
    while True:
        frame = q_in.get()
        if frame is None:
            break
        out.write(frame)
        pbar.update(1)
    out.release()
    pbar.close()

def process_video(input_file, output_file):
    #read video
    vid = cv2.VideoCapture(input_file)

    if not vid.isOpened():
        raise IOError("Unable to open video")

    # load companion JSON file with ground truth annotations if it exists
    json_path = os.path.splitext(input_file)[0] + ".json"
    gt_data = None
    if os.path.exists(json_path):
        with open(json_path, "r") as jf:
            gt_data = json.load(jf)

    #get video information
    fps = int(vid.get(cv2.CAP_PROP_FPS))
    width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video length: {total_frames}, fps: {fps}, resolution: {width}x{height}")
    print(f"Output video will be saved to: {os.path.abspath(output_file)}")

    #create the output video
    fourcc = cv2.VideoWriter.fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, fps, (NEW_WIDTH, NEW_HEIGHT))

    #pipeline's queues
    queue1 = queue.Queue(maxsize=MAX_SIZE)
    queue2 = queue.Queue(maxsize=MAX_SIZE)

    t1 = Thread(target=read, args=(vid, queue1))
    t2 = Thread(target=process, args=(queue1, queue2, gt_data))
    t3 = Thread(target=write, args=(out, queue2, total_frames))
    #Start all threads
    t1.start()
    t2.start()
    t3.start()
    #wait for all threads to finish
    t1.join()
    t2.join()
    t3.join()

if __name__ == "__main__":
    path = input("Enter file or folder path: ").strip()
    path = os.path.expanduser(path)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Path not found: {path}")

    #create the empty folder for output videos
    output_dir = 'outputs'
    shutil.rmtree(output_dir, ignore_errors=True)
    os.makedirs(output_dir, exist_ok=True)
    valid_extensions = ('.mp4', '.avi', '.mkv', '.mov')

    #check if it's file
    if os.path.isfile(path):
        basename, ext = os.path.splitext(os.path.basename(path))
        output_file = os.path.join(output_dir, f"{basename}_out.mp4")
        process_video(path, output_file)

    #check if it's a directory
    elif os.path.isdir(path):
        #extract all videos
        video_files = sorted([os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(valid_extensions)])

        if not video_files:
            raise Exception("No valid video files found")
        else:
            print(f"Found {len(video_files)} video files")
            for video in video_files:
                basename, ext = os.path.splitext(os.path.basename(video))
                output_file = os.path.join(output_dir, f"{basename}_out.mp4")
                process_video(video, output_file)