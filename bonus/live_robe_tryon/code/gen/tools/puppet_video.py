"""Runs the cut-out robe (RTV/live_puppet.py) on a video, as the live server would: a check without the server.

    cd RTV; ~/miniconda3/envs/rtv/bin/python ../gen/tools/puppet_video.py <video> <out.mp4> [--start 0] [--frames 300]
        [--every 1] [--wide 1.3] [--side] [--save 10,200]
--wide: the picture stretched sideways (a broader person). --side: camera picture and result side by side.
--save: these frame numbers also as PNG pictures beside the video. Prints time per step and how much of the person's
own clothes and arms stays uncovered (share of the parser's clothes and bare skin above the hem).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RTV = os.path.join(ROOT, "RTV")
sys.path.insert(0, RTV)
W, H = 576, 1024


def portrait(f, wide=1.0, crop=None, light=1.0):
    """crop: (x, y, width) as shares of the picture's width and height: a closer camera (9:16). light: darker or brighter."""
    h, w = f.shape[:2]
    if crop:
        cw = crop[2] * w
        x, y = int(crop[0] * w), int(crop[1] * h)
        f = f[y:min(y + int(cw * H / W), h), x:min(x + int(cw), w)]
        h, w = f.shape[:2]
    if light != 1.0:
        f = np.clip(f.astype(np.float32) * light, 0, 255).astype(np.uint8)
    if wide != 1.0:
        f = cv2.resize(f, (int(w * wide), h), interpolation=cv2.INTER_LINEAR)
        w = f.shape[1]
    cw = min(h * W // H, w)
    x = (w - cw) // 2
    return cv2.resize(f[:, x:x + cw], (W, H), interpolation=cv2.INTER_AREA if h > H else cv2.INTER_LINEAR)


class Run:
    """The whole pipeline on one stream (live_puppet.LivePuppet, as the live server runs it, one step after the other)."""

    def __init__(self, folder):
        import live_parser
        import live_puppet
        from SMPL.smpl_regressor import SMPL_Regressor

        self.live = live_puppet.LivePuppet(folder, SMPL_Regressor(use_bev=True, fix_body=True), live_parser.Parser(), W, H)
        self.times, self.n, self.info = [], 0, None

    def __call__(self, frame, t):
        c = time.perf_counter
        t0 = c()
        hints = self.live.hints(frame, 2 if self.n == 0 else 0)
        self.n += 1
        t1 = c()
        masks = self.live.see(frame)
        t2 = c()
        drawn = self.live.draw(frame, hints, masks, t)
        t3 = c()
        out = self.live.compose(frame, drawn, masks)
        self.times.append([t1 - t0, t2 - t1, t3 - t2, c() - t3])
        self.info = None
        if drawn is not None:
            robe, masks, fit = drawn
            hide = masks["hide"] > 100
            hem = fit["centre"][-1, 1]
            hide[int(max(hem - 0.1 * fit["tl"], 0)):] = False
            zone = hide & ~(masks["on_top"] > 120)
            self.info = dict(turn=fit["turn"], uncovered=float((zone & (robe[:, :, 3] < 128)).sum() / max(zone.sum(), 1)),
                             robe=robe, fit=fit, masks=masks)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--garment", default=os.path.join(ROOT, "gen", "red_robe", "puppet", "front"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--wide", type=float, default=1.0)
    ap.add_argument("--crop", default="", help="x,y,width as shares: a closer camera")
    ap.add_argument("--light", type=float, default=1.0)
    ap.add_argument("--side", action="store_true")
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    out_path = os.path.abspath(a.out)
    video = os.path.abspath(a.video)
    folder = os.path.abspath(a.garment)
    os.chdir(RTV)
    run = Run(folder)
    cap = cv2.VideoCapture(video)
    fps = (cap.get(cv2.CAP_PROP_FPS) or 24) / a.every
    save = {int(v) for v in a.save.split(",") if v}
    tmp = out_path[:-4] + "_raw.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * (2 if a.side else 1), H))
    unc, turns = [], []
    n = -1
    done = 0
    while done < a.frames:
        ok, f = cap.read()
        if not ok:
            break
        n += 1
        if n < a.start or (n - a.start) % a.every:
            continue
        f = portrait(f, a.wide, [float(v) for v in a.crop.split(",")] if a.crop else None, a.light)
        o = run(f, done / fps)
        if run.info:
            unc.append(run.info["uncovered"])
            turns.append(run.info["turn"])
        both = np.concatenate([f, o], 1) if a.side else o
        vw.write(both)
        if n in save:
            cv2.imwrite(out_path[:-4] + f"_{n}.png", both)
        done += 1
    vw.release()
    os.system(f'ffmpeg -y -loglevel error -i "{tmp}" -c:v libx264 -crf 20 -pix_fmt yuv420p "{out_path}" && rm "{tmp}"')
    ms = np.median(np.array(run.times[5:] or run.times), 0) * 1000
    print(f"{done} frames; uncovered own clothes/skin: mean {100 * np.mean(unc):.1f}%, worst {100 * np.max(unc):.1f}%")
    print("ms: body (every 2nd frame) %.1f, parser and joints %.1f, fit and draw %.1f, place %.1f" % tuple(ms))


if __name__ == "__main__":
    main()
