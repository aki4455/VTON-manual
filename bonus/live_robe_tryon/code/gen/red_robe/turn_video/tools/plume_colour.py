"""Gives the feather plume above the turban the product photo's light cream-gold colour in one picture, keeping its
shape and shading (for stills where the video model drew it darker, e.g. seen from behind). The plume = what is not
wall above the turban's green top, plus the same colours a little into the turban.

usage: ~/miniconda3/envs/rtv/bin/python plume_colour.py <in.png> <out.png> [--lab 84,-3,21] [--into 6]
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clip_check as cc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--lab", default="84,-3,21", help="the plume's mean colour (L 0-100, a, b): the product photo's")
    ap.add_argument("--into", type=int, default=6, help="rows below the turban's top that may still be plume")
    args = ap.parse_args()
    img = cc.load(args.src)
    m = cc.person_mask(img, cc.fit_wall(img, cc.wall_zone(*img.shape[:2])))
    red, green = cc.hue_masks(img)
    rows = np.nonzero((green & m).sum(1) >= 5)[0]
    top = rows[0]
    cols = np.nonzero((green & m)[top:top + 40].any(0))[0]
    plume = np.zeros_like(m)
    c0, c1 = max(cols[0] - 15, 0), cols[-1] + 16   # the plume may stand out a little beyond the turban's sides
    plume[:top + args.into, c0:c1] = m[:top + args.into, c0:c1]
    plume &= ~green
    lab = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    tl, ta, tb = (float(v) for v in args.lab.split(","))
    sel = plume
    nl = tl + (L - L[sel].mean()) * 0.8
    na = ta + (A - A[sel].mean()) * 0.5
    nb = tb + (B - B[sel].mean()) * 0.5
    new = np.stack([np.clip(nl * 255 / 100, 0, 255), np.clip(na + 128, 0, 255), np.clip(nb + 128, 0, 255)], -1)
    rgb = cv2.cvtColor(new.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    alpha = cv2.GaussianBlur(sel.astype(np.float32), (0, 0), 1.0)[..., None]
    out = img * (1 - alpha) + rgb * alpha
    Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)).save(args.out)
    ys, xs = np.nonzero(sel)
    print(f"plume: {sel.sum()} pixels, rows {ys.min()}-{ys.max()}, cols {xs.min()}-{xs.max()}; was Lab "
          f"({L[sel].mean():.0f},{A[sel].mean():.0f},{B[sel].mean():.0f})")


if __name__ == "__main__":
    main()
