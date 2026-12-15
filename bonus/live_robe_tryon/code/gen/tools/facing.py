"""Which way the person faces in each frame of a video: front, back, or in profile facing the left or right side of
the picture, from DWPose's body points (the copy that comes with FASHN VTON 1.5). Used to tell MiniMax H3, in
each clip's prompt, which way she faces when: a stick-figure pose video looks almost the same from the front and
from the back, and without this MiniMax sometimes turned her the wrong way.

- The shoulders: her left shoulder's position minus her right one's, across the picture, compared with the length
  of her body from neck to hips. Over 0.3: she faces the camera (her left shoulder is on the picture's right);
  under -0.3: her back is to the camera; between: she is in profile, facing the side where her nose is (left or
  right of her neck). DWPose's face confidence is not used: it "finds" a face on the back of her head too (0.8).

Runs in the `fashn` conda environment, on the CPU (--threads cores). Writes JSON: {"step": N, "frames": {frame:
{"facing": "front" | "back" | "left" | "right", "shoulders": ..., "face": ...}}}.

usage: python facing.py <video> <out.json> [--every 4] [--threads 8] [--frames 300,390]
"""
import argparse
import json
import subprocess
import time

import numpy as np
import onnxruntime as ort
from fashn_vton.dwpose import DWposeDetector

WEIGHTS = "/home/user/projects/VTON-advanced/third_party/fashn-vton-1.5/weights/dwpose"
NOSE, NECK, R_SHOULDER, L_SHOULDER, R_HIP, L_HIP, R_EYE, L_EYE = 0, 1, 2, 5, 8, 11, 14, 15


def facing(points, scores):
    """points: (18, 2) pixels in OpenPose order, scores: (18,)."""
    face = float(min(scores[NOSE], max(scores[R_EYE], scores[L_EYE])))
    hips = (points[R_HIP] + points[L_HIP]) / 2
    body = max(np.linalg.norm(points[NECK] - hips), 1.0)
    shoulders = float((points[L_SHOULDER, 0] - points[R_SHOULDER, 0]) / body)  # > 0 when facing the camera
    if shoulders > 0.3:
        label = "front"
    elif shoulders < -0.3:
        label = "back"
    else:
        label = "right" if points[NOSE, 0] > points[NECK, 0] else "left"
    return label, round(shoulders, 3), round(face, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--frames", help="only these frames, e.g. 300,390 (for testing)")
    args = ap.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    session = ort.InferenceSession
    ort.InferenceSession = lambda *a, **k: session(*a, sess_options=options, **k)
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                                      "-of", "json", args.video], capture_output=True, check=True).stdout)["streams"][0]
    w, h = info["width"], info["height"]
    wanted = [int(f) for f in args.frames.split(",")] if args.frames else None
    sel = "+".join(f"eq(n\\,{f})" for f in wanted) if wanted else f"not(mod(n\\,{args.every}))"
    src = subprocess.Popen(["ffmpeg", "-v", "error", "-i", args.video, "-vf", f"select='{sel}'", "-vsync", "0", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    detector = DWposeDetector(checkpoints_dir=WEIGHTS, device="cpu")
    numbers = iter(wanted) if wanted else iter(range(0, 10 ** 9, args.every))
    out, t0 = {}, time.time()
    while True:
        buf = src.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        candidate, subset = detector.pose_estimation(frame)
        n = next(numbers)
        if len(candidate) == 0:
            out[n] = {"facing": None}
            continue
        best = int(np.argmax(subset[:, :18].mean(1)))
        label, shoulders, face = facing(candidate[best, :18], subset[best, :18])
        out[n] = {"facing": label, "shoulders": shoulders, "face": face}
    src.wait()
    json.dump({"step": args.every, "frames": out}, open(args.out, "w"))
    counts = {k: sum(v["facing"] == k for v in out.values()) for k in ("front", "back", "left", "right", None)}
    print(f"{len(out)} frames in {time.time() - t0:.0f}s: {counts}; wrote {args.out}")


if __name__ == "__main__":
    main()
