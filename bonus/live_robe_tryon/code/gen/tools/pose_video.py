"""Draws a pose video from a video: stick figures of the body, hands and face, in OpenPose colours on black, found
with DWPose (the copy that comes with FASHN VTON 1.5). This is the control video for pose-guided video models
(MiniMax H3 Fun ControlNet, Wan Fun Control). Same size and frame rate as the input.

Runs in the `fashn` conda environment. On the CPU by default, with --threads cores: the environment's onnxruntime
(1.32) needs CUDA 13 for the GPU, and the environment has CUDA 12. About 2138 frames take long on the CPU.

usage: python pose_video.py <video> <out.mp4> [--start-frame 0] [--frames N] [--threads 8]
"""
import argparse
import json
import subprocess
import time

import numpy as np
import onnxruntime as ort
from fashn_vton.dwpose import DWposeDetector, draw_pose

WEIGHTS = "/home/user/projects/VTON-advanced/third_party/fashn-vton-1.5/weights/dwpose"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--frames", type=int, default=0, help="0: to the end")
    ap.add_argument("--threads", type=int, default=8, help="CPU cores to use (the server is shared)")
    ap.add_argument("--device", default="cpu", help="cuda:0 needs an onnxruntime that matches the CUDA libraries")
    args = ap.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    session = ort.InferenceSession
    ort.InferenceSession = lambda *a, **k: session(*a, sess_options=options, **k)  # DWPose makes its own sessions
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                                      "stream=width,height,r_frame_rate", "-of", "json", args.video],
                                     capture_output=True, check=True).stdout)["streams"][0]
    w, h, fps = info["width"], info["height"], info["r_frame_rate"]
    end = f":end_frame={args.start_frame + args.frames}" if args.frames else ""
    src = subprocess.Popen(["ffmpeg", "-v", "error", "-i", args.video, "-vf",
                            f"trim=start_frame={args.start_frame}{end},setpts=PTS-STARTPTS", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    dst = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", fps, "-i", "-", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", args.out],
                           stdin=subprocess.PIPE)
    detector = DWposeDetector(checkpoints_dir=WEIGHTS, device=args.device)
    n, missing, t0 = 0, 0, time.time()
    while True:
        buf = src.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        pose = detector(frame)
        if len(pose["bodies"]["candidate"]) == 0:
            missing += 1
        dst.stdin.write(np.ascontiguousarray(draw_pose(pose, h, w)).tobytes())
        n += 1
    dst.stdin.close()
    dst.wait()
    src.wait()
    print(f"{n} frames ({w}x{h}, {fps} fps) in {time.time() - t0:.0f}s; no person found in {missing}; wrote {args.out}")


if __name__ == "__main__":
    main()
