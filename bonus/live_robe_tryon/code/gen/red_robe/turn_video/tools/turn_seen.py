"""How far she has really turned in each frame of a pass, against the plan (turn.json): from the width of her
shoulders (DWPose), which is the start picture's width times cos(turn) when she turns about the upright line.
Runs in the fashn conda environment, on the CPU.

The width tells the turn only up to front/back and left/right, so the estimate is the angle with that width that is
nearest to the plan; it is exact enough only where the width changes fast with the turn (turn 30-150 and 210-330
degrees: there the error is counted). Near the front and the back the width hardly changes, so those frames are shown
but not counted.

usage: ~/miniconda3/envs/fashn/bin/python turn_seen.py <pass dir> [--every 2]
writes <pass dir>/turn_seen.json (per frame: planned turn, shoulder width / start width, estimated turn) and prints the
summary (mean and largest difference, and whether she is ahead of the plan or behind it)
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import onnxruntime as ort
from PIL import Image
from fashn_vton.dwpose import DWposeDetector

WEIGHTS = "/home/user/projects/VTON-advanced/third_party/fashn-vton-1.5/weights/dwpose"
HERE = os.path.dirname(os.path.abspath(__file__))
RSHO, LSHO = 2, 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pass_dir")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--start-pose", default=os.path.join(os.path.dirname(HERE), "start", "start_pose.json"))
    args = ap.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    session = ort.InferenceSession
    ort.InferenceSession = lambda *a, **k: session(*a, sess_options=options, **k)  # DWPose makes its own sessions
    det = DWposeDetector(checkpoints_dir=WEIGHTS, device="cpu")
    start = json.load(open(args.start_pose))["body"]
    w0 = abs(start[LSHO][0] - start[RSHO][0])
    tj = json.load(open(os.path.join(args.pass_dir, "control", "turn.json")))
    files = sorted(glob.glob(os.path.join(args.pass_dir, "frames", "*.png")))
    rows = []
    for i in range(0, len(files), args.every):
        img = np.asarray(Image.open(files[i]).convert("RGB"))
        h, w = img.shape[:2]
        pose = det(img)
        cand, seen = pose["bodies"]["candidate"][:18] * [w, h], pose["bodies"]["subset"][0] >= 0
        plan = float(tj["turn"][i])
        r = dict(frame=i, plan=round(plan, 1))
        if seen[RSHO] and seen[LSHO]:
            ratio = min(1.0, abs(cand[LSHO][0] - cand[RSHO][0]) / w0)
            phi = math.degrees(math.acos(ratio))
            est = min((phi, 180 - phi, 180 + phi, 360 - phi), key=lambda a: abs(a - plan))
            r.update(width=round(ratio, 3), seen=round(est, 1), diff=round(est - plan, 1),
                     counted=bool(abs(math.sin(math.radians(plan))) > 0.5))
        rows.append(r)
    counted = [r for r in rows if r.get("counted")]
    d = np.array([r["diff"] for r in counted])
    # ahead = she has turned further than the plan (the plan's turn grows)
    summary = dict(frames=len(rows), counted=len(counted), mean_diff=round(float(d.mean()), 1) if len(d) else None,
                   mean_abs=round(float(np.abs(d).mean()), 1) if len(d) else None,
                   largest=round(float(d[np.argmax(np.abs(d))]), 1) if len(d) else None,
                   at_quarter_middles={str(m): next((r["diff"] for r in sorted(counted, key=lambda r: abs(r["plan"] - m))[:1]
                                                     if abs(r["plan"] - m) < 8), None) for m in (45, 135, 225, 315)})
    json.dump(dict(summary=summary, frames=rows), open(os.path.join(args.pass_dir, "turn_seen.json"), "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
