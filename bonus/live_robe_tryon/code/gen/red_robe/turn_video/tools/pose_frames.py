"""DWPose (body, hands) for some frames of a pass, at once (fashn environment, CPU).

usage: ~/miniconda3/envs/fashn/bin/python pose_frames.py <pass dir> <frame> [<frame> ...]
adds the frames to <pass dir>/poses.json: {"<frame>": {"body": [[x, y] or null, ... 18], "hands": [[...21], [...21]]}}
"""
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image
from fashn_vton.dwpose import DWposeDetector

WEIGHTS = "/home/user/projects/VTON-advanced/third_party/fashn-vton-1.5/weights/dwpose"


def main():
    pdir, frames = sys.argv[1], [int(f) for f in sys.argv[2:]]
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    session = ort.InferenceSession
    ort.InferenceSession = lambda *a, **k: session(*a, sess_options=options, **k)  # DWPose makes its own sessions
    det = DWposeDetector(checkpoints_dir=WEIGHTS, device="cpu")
    out_path = os.path.join(pdir, "poses.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for f in frames:
        if str(f) in out:
            continue
        img = np.asarray(Image.open(os.path.join(pdir, "frames", f"{f:04d}.png")).convert("RGB"))
        h, w = img.shape[:2]
        pose = det(img)
        body = pose["bodies"]["candidate"][:18] * [w, h]
        seen = pose["bodies"]["subset"][0] >= 0
        hands = pose["hands"][:2] * [w, h]
        out[str(f)] = dict(body=[[round(float(x), 1), round(float(y), 1)] if s else None for (x, y), s in zip(body, seen)],
                           hands=[[[round(float(x), 1), round(float(y), 1)] if x > 0 and y > 0 else None for x, y in hd] for hd in hands])
    json.dump(out, open(out_path, "w"))
    print(f"{len(frames)} frames, {len(out)} in {out_path}")


if __name__ == "__main__":
    main()
