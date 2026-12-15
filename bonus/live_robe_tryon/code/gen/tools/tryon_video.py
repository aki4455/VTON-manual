"""Offline try-on of a full-body garment model on a video, with RTV's full-body try-on code
(VITON/viton_fullbody_seq.py: BEV body model, DensePose, recurrent pix2pixHD, RTV's compositing), as the live
server runs it. For comparing garment models on the same input, e.g. RTV's coat/han against our own.

Frames are resized to the live server's 576x1024 (portrait) first. The checkpoint is found as RTV's try-on finds
it: RTV/rtv_ckpts/<name>/latest_net_G.pth (link a trained model's folder there).

Runs in the `rtv` conda environment, on the GPU, from any folder.

usage: python tryon_video.py <input video> <garment name> <out.mp4> [--crop 576x432] [--seconds 20] [--start 0]
                             [--overlay clean|rtv]
       --overlay clean (default): RTV/live_compose.py, as the live server does for our own models (no black dots);
       --overlay rtv: RTV's own way, for RTV's coat and han
       (writes out.mp4: input and try-on side by side)
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

RTV = "/home/user/projects/VTON-advanced/RTV"
FRAME_W, FRAME_H = 576, 1024  # the live server's frame size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("garment")
    ap.add_argument("out")
    ap.add_argument("--crop", default="576x432", help="the model's crop size, height x width")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--fps", type=float, default=24)
    ap.add_argument("--overlay", choices=["clean", "rtv"], default="clean")
    args = ap.parse_args()
    video, out = os.path.abspath(args.video), os.path.abspath(args.out)
    crop_h, crop_w = (int(v) for v in args.crop.split("x"))
    os.chdir(RTV)
    sys.path.insert(0, RTV)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from VITON.viton_fullbody_seq import FullBodySeqFrameProcessor
    if args.overlay == "clean":
        import VITON.viton_fullbody_seq as seq
        from live_compose import clean_overlay
        seq.naive_overlay_alpha = clean_overlay

    proc = FullBodySeqFrameProcessor(args.garment)
    proc.roi_height, proc.roi_width = crop_h, crop_w
    if hasattr(proc.viton_model, "reset"):
        proc.viton_model.reset()
    src = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(args.start), "-t", str(args.seconds), "-i", video,
                            "-vf", f"fps={args.fps},scale={FRAME_W}:{FRAME_H}:force_original_aspect_ratio=increase,"
                                   f"crop={FRAME_W}:{FRAME_H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                           stdout=subprocess.PIPE)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    dst = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                            f"{FRAME_W * 2}x{FRAME_H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-crf", "16",
                            "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    n, t0, times = 0, time.time(), []
    while True:
        buf = src.stdout.read(FRAME_W * FRAME_H * 3)
        if len(buf) < FRAME_W * FRAME_H * 3:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(FRAME_H, FRAME_W, 3).copy()
        t = time.time()
        result = proc.forward(frame)
        times.append(time.time() - t)
        dst.stdin.write(np.concatenate([frame, result], 1).tobytes())
        n += 1
    dst.stdin.close()
    dst.wait()
    src.wait()
    steady = times[5:] or times
    print(f"{n} frames in {time.time() - t0:.0f}s; {1000 * np.mean(steady):.0f} ms per frame (RTV's code, "
          f"one frame at a time, no speed-ups); wrote {out}", flush=True)


if __name__ == "__main__":
    main()
