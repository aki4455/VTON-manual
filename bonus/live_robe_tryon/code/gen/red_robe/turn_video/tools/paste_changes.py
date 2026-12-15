"""Pastes only the clearly changed parts of an edited picture into the original (e.g. the lowered arms, or a feather),
so that everything else stays exactly as in the original (the edit model re-draws the whole picture a little).

usage: ~/miniconda3/envs/rtv/bin/python paste_changes.py <original.png> <edited.png> <out.png> [--min 25] [--grow 9]
           [--rows A-B]   (only these rows may change)
writes <out.png> and <out>_mask.png (white = taken from the edit)
"""
import argparse

import cv2
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("original")
    ap.add_argument("edited")
    ap.add_argument("out")
    ap.add_argument("--min", type=float, default=25, help="a pixel counts as changed above this difference (0-255)")
    ap.add_argument("--grow", type=int, default=9, help="the changed area is grown by this many pixels")
    ap.add_argument("--rows")
    args = ap.parse_args()
    o = np.asarray(Image.open(args.original).convert("RGB")).astype(np.float32)
    e = np.asarray(Image.open(args.edited).convert("RGB")).astype(np.float32)
    d = cv2.GaussianBlur(np.abs(e - o).mean(2), (0, 0), 1.5)
    m = (d > args.min).astype(np.uint8)
    if args.rows:
        a, b = (int(v) for v in args.rows.split("-"))
        m[:a] = 0
        m[b:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 60:   # small specks are the edit's re-drawing, not a real change
            keep[lab == i] = 1
    keep = cv2.dilate(keep, np.ones((args.grow, args.grow), np.uint8))
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    a = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 3)[..., None]
    out = o * (1 - a) + e * a
    Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)).save(args.out)
    Image.fromarray((a[..., 0] * 255).astype(np.uint8)).save(args.out.rsplit(".", 1)[0] + "_mask.png")
    print(f"{args.out}: {keep.mean() * 100:.1f}% of the picture taken from the edit")


if __name__ == "__main__":
    main()
