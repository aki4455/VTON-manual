"""Where the person is in a video: runs detectron2's person detector (the DensePose R-CNN model) on every Nth
frame and prints the box that holds her in every frame, plus the frames that set each edge. Used to choose
one fixed crop for a whole video (arms out to the side and raised hands included).

Runs in the `rtv` conda environment (detectron2). Frames are decoded by ffmpeg, which applies the video's
rotation, at half size; boxes are given in full-size pixels.

usage: python person_extent.py <video> [every_nth_frame] [out.json]
"""
import json
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/user/projects/VTON-advanced/gen/tools")
from densepose_video import build_predictor  # noqa: E402


def size_of(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:stream_side_data=rotation", "-of", "json", video],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    w, h = s["width"], s["height"]
    rot = next((abs(int(d.get("rotation", 0))) for d in s.get("side_data_list", []) if "rotation" in d), 0)
    return (h, w) if rot in (90, 270) else (w, h)


def main():
    video = sys.argv[1]
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    out_json = sys.argv[3] if len(sys.argv) > 3 else None
    W, H = size_of(video)
    w, h = W // 2, H // 2
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-vf", f"select=not(mod(n\\,{every})),scale={w}:{h}",
                             "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    predictor = build_predictor()
    boxes, missing, k = {}, [], 0
    while True:
        buf = proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        with torch.no_grad():
            inst = predictor(frame)["instances"].to("cpu")
        n = k * every
        if len(inst):
            b = inst.pred_boxes.tensor[int(inst.scores.argmax())].numpy() * 2  # full-size pixels
            boxes[n] = [round(float(v)) for v in b]
        else:
            missing.append(n)
        k += 1
    proc.wait()
    arr = np.array(list(boxes.values()))
    frames = np.array(list(boxes.keys()))
    x0, y0, x1, y1 = arr[:, 0].min(), arr[:, 1].min(), arr[:, 2].max(), arr[:, 3].max()
    print(f"video {W}x{H}; {k} frames checked (every {every}th); person found in {len(boxes)}, missing in {len(missing)}")
    print(f"box holding her in every frame: x {x0}..{x1}, y {y0}..{y1} ({x1 - x0} x {y1 - y0})")
    for name, col, pick in [("left", 0, np.argmin), ("top", 1, np.argmin), ("right", 2, np.argmax), ("bottom", 3, np.argmax)]:
        i = pick(arr[:, col])
        print(f"  {name:6s} edge {arr[i, col]:5d} at frame {frames[i]} ({frames[i] / 23.976:.1f} s); "
              f"1%/99% of frames: {np.percentile(arr[:, col], 1):.0f} / {np.percentile(arr[:, col], 99):.0f}")
    if missing:
        print("frames without a person:", missing[:20])
    if out_json:
        json.dump({"size": [W, H], "every": every, "boxes": boxes, "missing": missing}, open(out_json, "w"))


if __name__ == "__main__":
    main()
