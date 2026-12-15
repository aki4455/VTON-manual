"""Runs the cut-out robe (RTV/live_puppet.py) on many short clips of different people, and prints numbers for each.

    cd RTV; ~/miniconda3/envs/rtv/bin/python ../gen/tools/puppet_people.py <out folder> [--only name,name] [--video]

Clips: data/test_people/clips.json: [{"name", "file", "start" (s), "end" (s), "box" [x, y, w, h] in pixels or null}].
For every clip: <out>/<name>.jpg (some frames, camera picture and result side by side) and with --video <name>.mp4.
Numbers: uncovered = share of the own clothes and bare arms (above the hem) the robe does not cover; widths = the robe's
width / the person's width (arms not counted) at chest, waist and hips (1.00 = exactly as wide); faults = frames where
the person was not found; jump = how far the robe's shoulder line moves from frame to frame against the person's joints.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import puppet_video as pv

ROOT = pv.ROOT
CLIPS = os.path.join(ROOT, "data", "test_people", "clips.json")


def frames_of(c):
    cap = cv2.VideoCapture(os.path.join(ROOT, "data", "test_people", c["file"]) if not c["file"].startswith("/") else c["file"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    fps = fps if 5 < fps < 121 else 25
    a, b = int(c.get("start", 0) * fps), int(c.get("end", 1e9) * fps)
    step = max(int(round(fps / 25)), 1)
    n = -1
    while True:
        ok, f = cap.read()
        n += 1
        if not ok or n > b:
            break
        if n < a or (n - a) % step:
            continue
        if c.get("box"):
            x, y, w, h = [int(v) for v in c["box"]]
            f = f[max(y, 0):y + h, max(x, 0):x + w]
        yield (n - a) / fps, pv.portrait(f, c.get("wide", 1.0), None, c.get("light", 1.0))


def widths(info, shape):
    """The robe's width / the person's width at chest, waist and hips (rows between shoulders and hips)."""
    h, w = shape
    m, fit, robe = info["masks"], info["fit"], info["robe"][:, :, 3]
    if abs((fit["turn"] + 180) % 360 - 180) > 35:
        return None
    p = fit["joints"]
    ms, mh = (p["l_shoulder"] + p["r_shoulder"]) / 2, (p["l_hip"] + p["r_hip"]) / 2
    body = cv2.resize(255 - m["background"], (w, h), interpolation=cv2.INTER_LINEAR)
    arms = cv2.resize(cv2.max(m["arms"], m["hands"]), (w, h), interpolation=cv2.INTER_LINEAR) if "arms" in m else np.zeros((h, w), np.uint8)
    out = []
    for k in (0.28, 0.68, 1.0):
        q = ms + k * (mh - ms)
        y = int(q[1])
        if not 0 <= y < h:
            out.append(np.nan)
            continue
        def run(row, x):
            x = int(np.clip(x, 0, w - 1))
            if not row[x]:
                return np.nan
            a = x
            while a > 0 and row[a - 1]:
                a -= 1
            b = x
            while b < w - 1 and row[b + 1]:
                b += 1
            return (b - a + 1) if a > 0 and b < w - 1 else np.nan
        out.append(run(robe[y] > 128, q[0]) / run((body[y] > 128) & ~(arms[y] > 128), q[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only", default="")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--max", type=int, default=250)
    ap.add_argument("--clips", default=CLIPS)
    ap.add_argument("--garment", default=os.path.join(ROOT, "gen", "red_robe", "puppet", "front"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clips = json.load(open(args.clips))
    if args.only:
        clips = [c for c in clips if c["name"] in args.only.split(",")]
    run = pv.Run(args.garment)
    for c in clips:
        run.n, run.times = 0, []
        shots, unc, wid, none = [], [], [], 0
        video = None
        fs = list(frames_of(c))[:args.max]
        pick = set(np.linspace(min(8, len(fs) - 1), len(fs) - 1, 6).astype(int))
        for i, (t, f) in enumerate(fs):
            out = run(f, t)
            if run.info is None:
                none += 1
            else:
                unc.append(run.info["uncovered"])
                v = widths(run.info, f.shape[:2])
                if v:
                    wid.append(v)
            if i in pick:
                both = np.concatenate([f, out], 0)
                cv2.putText(both, str(i), (8, 34), 0, 1, (255, 255, 255), 2)
                shots.append(cv2.resize(both, None, fx=0.56, fy=0.56, interpolation=cv2.INTER_AREA))
            if args.video:
                if video is None:
                    video = cv2.VideoWriter(os.path.join(args.out, c["name"] + ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1152, 1024))
                video.write(np.concatenate([f, out], 1))
        if video is not None:
            video.release()
        cv2.imwrite(os.path.join(args.out, c["name"] + ".jpg"), np.concatenate(shots, 1), [1, 92])
        ms = np.array(run.times[5:]) * 1000
        wm = np.nanmedian(np.array(wid), 0).round(2).tolist() if wid else None
        print(f"{c['name']:>22}: {len(fs)} frames, not found {none}, uncovered mean {np.mean(unc) * 100 if unc else -1:.1f}% worst "
              f"{np.max(unc) * 100 if unc else -1:.1f}%, robe/person width chest, waist, hips {wm}, "
              f"ms {np.median(ms, 0).round(1).tolist()}", flush=True)


if __name__ == "__main__":
    main()
