"""Finds the pose (DWPose: body, hands, face; as pose_video.py) in one picture and saves it as JSON, in pixels.
Runs in the fashn conda environment, on the CPU.

usage: ~/miniconda3/envs/fashn/bin/python detect_pose.py <picture> <out.json>
"""
import json
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image
from fashn_vton.dwpose import DWposeDetector

WEIGHTS = "/home/user/projects/VTON-advanced/third_party/fashn-vton-1.5/weights/dwpose"


def main():
    src, out = sys.argv[1], sys.argv[2]
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    session = ort.InferenceSession
    ort.InferenceSession = lambda *a, **k: session(*a, sess_options=options, **k)  # DWPose makes its own sessions
    img = np.asarray(Image.open(src).convert("RGB"))
    h, w = img.shape[:2]
    pose = DWposeDetector(checkpoints_dir=WEIGHTS, device="cpu")(img)
    body = pose["bodies"]["candidate"][:18] * [w, h]
    seen = pose["bodies"]["subset"][0] >= 0
    hands = pose["hands"][:2] * [w, h]
    face = pose["faces"][0] * [w, h]
    res = dict(picture=src, width=w, height=h,
               body=[[round(float(x), 2), round(float(y), 2)] if s else None for (x, y), s in zip(body, seen)],
               hands=[[[round(float(x), 2), round(float(y), 2)] if x > 0 and y > 0 else None for x, y in hand] for hand in hands],
               face=[[round(float(x), 2), round(float(y), 2)] if x > 0 and y > 0 else None for x, y in face])
    json.dump(res, open(out, "w"), indent=1)
    print(f"body points found: {sum(seen)}/18, hand points: {[sum(p is not None for p in hd) for hd in res['hands']]}, "
          f"face points: {sum(p is not None for p in res['face'])}/68")


if __name__ == "__main__":
    main()
