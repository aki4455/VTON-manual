"""DensePose body-part video in the format MagicTryOn was trained on: each of the 24 DensePose body
parts painted with OpenCV's PARULA colour map (part index * 255 / 24) on a black background.

Runs in the `rtv` conda environment, which has detectron2 built.

usage: python densepose_video.py <frames dir> <output.mp4> [fps]
"""
import glob
import os
import subprocess
import sys

import cv2
import numpy as np
import torch

ROOT = "/home/user/projects/VTON-advanced"
sys.path.insert(0, f"{ROOT}/third_party/detectron2/projects/DensePose")
from detectron2.config import get_cfg  # noqa: E402
from detectron2.engine import DefaultPredictor  # noqa: E402
from densepose import add_densepose_config  # noqa: E402
from densepose.vis.extractor import DensePoseResultExtractor  # noqa: E402

CONFIG = f"{ROOT}/third_party/detectron2/projects/DensePose/configs/densepose_rcnn_R_50_FPN_s1x.yaml"
WEIGHTS = f"{ROOT}/models/idm_vton_space/ckpt/densepose/model_final_162be9.pkl"
N_PARTS = 24


def build_predictor():
    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file(CONFIG)
    cfg.MODEL.WEIGHTS = WEIGHTS
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.freeze()
    return DefaultPredictor(cfg)


def part_labels(predictor, extractor, frame_bgr):
    """Full-frame map of DensePose part indices (0 = no body) for the most confident person."""
    h, w = frame_bgr.shape[:2]
    labels = np.zeros((h, w), np.uint8)
    with torch.no_grad():
        instances = predictor(frame_bgr)["instances"].to("cpu")
    if len(instances) == 0:
        return labels
    best = int(instances.scores.argmax())
    results, boxes_xywh = extractor(instances[best:best + 1])
    if not results:
        return labels
    part = results[0].labels.numpy().astype(np.uint8)  # in box coordinates
    x, y, bw, bh = boxes_xywh[0].numpy()
    x0, y0 = int(x), int(y)
    ph, pw = part.shape
    x1, y1 = min(x0 + pw, w), min(y0 + ph, h)
    labels[max(y0, 0):y1, max(x0, 0):x1] = part[max(-y0, 0):y1 - y0, max(-x0, 0):x1 - x0]
    return labels


def colorize(labels):
    vis = cv2.applyColorMap((labels.astype(np.float32) * 255.0 / N_PARTS).astype(np.uint8), cv2.COLORMAP_PARULA)
    vis[labels == 0] = 0
    return vis


def main():
    frames_dir, out_path = sys.argv[1], sys.argv[2]
    fps = sys.argv[3] if len(sys.argv) > 3 else "16"
    frames = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    predictor, extractor = build_predictor(), DensePoseResultExtractor()
    tmp_dir = out_path + ".frames"
    os.makedirs(tmp_dir, exist_ok=True)
    for i, path in enumerate(frames):
        labels = part_labels(predictor, extractor, cv2.imread(path))
        cv2.imwrite(os.path.join(tmp_dir, f"{i:04d}.png"), colorize(labels))
        if i % 32 == 0:
            print(f"densepose {i + 1}/{len(frames)}: {np.count_nonzero(labels)} body pixels", flush=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", fps, "-i", os.path.join(tmp_dir, "%04d.png"),
                    "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", out_path], check=True)
    print(f"wrote {out_path} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
