"""How much light and shade (folds) the robe's red cloth has in video frames: the same two numbers as
gen/red_robe/depth/tools/flatness.py (which measures the live keys' comparison videos), but on frame folders, to
compare the new turn video with the AI videos of keys 10 (flat) and 11/12 (with real light).
  fold contrast   how strongly the cloth's brightness goes up and down over a few pixels, in % of the brightness
  bright/dark     the cloth's bright 5% against its dark 5% (ratio)

usage: ~/miniconda3/envs/rtv/bin/python fold_contrast.py NAME=<frames dir>[:first-last] ... [--every 5] [--json out.json]
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np


def red(lab):
    A, B = lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(B, A))
    C = np.hypot(A, B)
    return (np.clip((A - 12) / 10, 0, 1) * np.clip((48 - hue) / 10, 0, 1) * np.clip((hue + 15) / 10, 0, 1)
            * np.clip((C - 15) / 10, 0, 1)).astype(np.float32)


def measure(path):
    im = cv2.imread(path).astype(np.float32) / 255
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    m = red(lab)
    if m.sum() < 2000:
        return None
    Y = np.maximum(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 0.004)
    lg = np.log(Y)
    blur = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
    low = lambda s: blur(lg * m, s) / np.maximum(blur(m, s), 1e-3)
    band = (low(1.5) - low(9.0)) * (blur(m, 9.0) > 0.7)
    sel = (m > 0.8) & (blur(m, 9.0) > 0.7)
    if sel.sum() < 1500:
        return None
    v = Y[sel]
    return float(np.sqrt((band[sel] ** 2).mean())) * 100, float(np.percentile(v, 95) / max(np.percentile(v, 5), 1e-3))


def folder(path, rng=None, every=5, names=None):
    """The mean of both numbers over a frame folder (frames lo-hi only, or only these file names)."""
    files = sorted(glob.glob(os.path.join(path, "*.png")))
    if rng:
        lo, hi = rng
        files = [f for f in files if lo <= int(os.path.basename(f)[:4]) <= hi]
    if names is not None:
        files = [f for f in files if os.path.basename(f) in names]
    vals = [v for v in (measure(f) for f in files[::every]) if v]
    return dict(frames=len(vals), fold_contrast=round(float(np.mean([v[0] for v in vals])), 2),
                bright_dark=round(float(np.mean([v[1] for v in vals])), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {}
    for s in a.sets:
        name, spec = s.split("=", 1)
        path, rng = (spec.split(":") + [None])[:2]
        res[name] = folder(path, tuple(int(x) for x in rng.split("-")) if rng else None, a.every)
        print(name, res[name], flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
