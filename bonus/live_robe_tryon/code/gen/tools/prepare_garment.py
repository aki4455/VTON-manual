"""Prepares a garment photo (a person wearing the garment, as an RGBA cut-out) for both generators:

  person_rgba.png      the person cut out cleanly (parser + GrabCut matte, limited to the photo's own alpha)
  reference.png        the person on white, framed like the driving video, for Wan-Animate-2
  cloth.png            the garment alone on white, padded to the video's shape, for MagicTryOn
  garment_mask.png     which pixels of person_rgba.png are the garment
  debug.jpg            photo | matte | body-part parse | garment mask, to check by eye

The garment is every clothing label of IDM-VTON's human parser (upper clothes, dress, skirt, trousers,
belt, bag, scarf); hat, hair, face, arms, legs and shoes are left out.

Runs in the `magictryon` conda environment.

usage: python prepare_garment.py <photo.png> <out dir> [--size 592x1024] [--feet-y 975] [--height 930]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image

GEN_MASK = "/home/user/projects/VTON-advanced/third_party/Magic-TryOn/inference/customize/gen_mask"
sys.path[:0] = [GEN_MASK, os.path.join(GEN_MASK, "preprocess", "openpose")]
from preprocess.humanparsing.run_parsing import Parsing  # noqa: E402

GARMENT_LABELS = [4, 5, 6, 7, 8, 16, 17]  # upper clothes, skirt, pants, dress, belt, bag, scarf
WHITE = 255


def grabcut_matte(rgb, labels, photo_alpha, work_height=1600):
    """Person matte in [0, 1]. The parser says roughly where the person is; GrabCut then finds the edge
    from colour, at work_height pixels tall; the result is softened by a pixel for anti-aliasing and
    limited to the photo's own alpha (which is already exact where the cut-out meets transparency)."""
    h, w = rgb.shape[:2]
    s = work_height / h
    size = (round(w * s), work_height)
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    lab = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    alpha = cv2.resize(photo_alpha, size, interpolation=cv2.INTER_AREA)
    body = (lab != 0).astype(np.uint8)
    gc = np.full(lab.shape, cv2.GC_PR_BGD, np.uint8)
    gc[cv2.dilate(body, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(body, np.ones((25, 25), np.uint8)) > 0] = cv2.GC_FGD
    gc[alpha < 0.5] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(gc, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.float32)
    fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    fg = cv2.GaussianBlur(fg, (0, 0), sigmaX=1.0 / s)
    return np.clip((fg - 0.5) * 2 + 0.5, 0, 1) * photo_alpha


def parse_labels(rgb):
    """IDM-VTON's ATR body-part labels at full size; the parser itself sees a 384x512 (3:4) copy."""
    h, w = rgb.shape[:2]
    target_w = round(h * 3 / 4)
    left = max((target_w - w) // 2, 0)
    padded = cv2.copyMakeBorder(rgb, 0, 0, left, max(target_w - w - left, 0), cv2.BORDER_CONSTANT, value=(WHITE,) * 3)
    parsed, _ = Parsing(0)(Image.fromarray(padded).resize((384, 512), Image.BICUBIC))
    labels = cv2.resize(np.array(parsed).astype(np.uint8), (padded.shape[1], padded.shape[0]), interpolation=cv2.INTER_NEAREST)
    return labels[:, left:left + w]


def largest_components(mask, keep_fraction=0.02):
    """Drops specks: keeps connected parts larger than keep_fraction of the biggest one, and fills holes."""
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= keep_fraction * areas.max()]
    out = np.isin(comp, keep).astype(np.uint8)
    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(out)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def on_white(rgb, alpha):
    a = alpha[..., None].astype(np.float32)
    return (rgb.astype(np.float32) * a + WHITE * (1 - a)).round().astype(np.uint8)


def fit_into(rgb, alpha, size, height, feet_y):
    """Scales the person so its box is `height` px tall and places its bottom at feet_y, centred."""
    W, H = size
    ys, xs = np.nonzero(alpha > 0.5)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb, alpha = rgb[y0:y1, x0:x1], alpha[y0:y1, x0:x1]
    s = height / (y1 - y0)
    nw, nh = max(1, round((x1 - x0) * s)), round(height)
    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), WHITE, np.uint8)
    top, left = feet_y - nh, (W - nw) // 2
    assert top >= 0 and left >= 0, f"person does not fit: top {top}, left {left}"
    canvas[top:top + nh, left:left + nw] = on_white(rgb, alpha)
    return canvas


def pad_to_aspect(rgb, aspect, margin=0.04):
    """Pads with white to width/height == aspect, plus a small margin all round."""
    h, w = rgb.shape[:2]
    m = round(margin * h)
    rgb = cv2.copyMakeBorder(rgb, m, m, m, m, cv2.BORDER_CONSTANT, value=(WHITE,) * 3)
    h, w = rgb.shape[:2]
    if w / h < aspect:
        extra = round(h * aspect) - w
        return cv2.copyMakeBorder(rgb, 0, 0, extra // 2, extra - extra // 2, cv2.BORDER_CONSTANT, value=(WHITE,) * 3)
    extra = round(w / aspect) - h
    return cv2.copyMakeBorder(rgb, extra // 2, extra - extra // 2, 0, 0, cv2.BORDER_CONSTANT, value=(WHITE,) * 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("out_dir")
    ap.add_argument("--size", default="592x1024")
    ap.add_argument("--feet-y", type=int, default=975, help="where the feet go in reference.png")
    ap.add_argument("--height", type=int, default=930, help="person height in reference.png, head (or hat) to feet")
    args = ap.parse_args()
    W, H = map(int, args.size.split("x"))
    os.makedirs(args.out_dir, exist_ok=True)

    rgba = np.array(Image.open(args.photo).convert("RGBA"))
    ys, xs = np.nonzero(rgba[..., 3] > 0)
    pad = 40
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, rgba.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, rgba.shape[1])
    rgba = rgba[y0:y1, x0:x1]
    photo_alpha = rgba[..., 3].astype(np.float32) / 255
    rgb = on_white(rgba[..., :3], photo_alpha)

    labels = parse_labels(rgb)
    matte = grabcut_matte(rgb, labels, photo_alpha)
    person = largest_components(matte > 0.5)
    matte = matte * cv2.dilate(person.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    garment = largest_components(person & np.isin(labels, GARMENT_LABELS), keep_fraction=0.01)
    garment_alpha = matte * garment
    print(f"person {person.mean() * 100:.1f}% of the crop, garment {garment.mean() * 100:.1f}%; labels found:",
          {int(k): int(v) for k, v in zip(*np.unique(labels[person], return_counts=True))})

    Image.fromarray(np.dstack([rgba[..., :3], (matte * 255).astype(np.uint8)])).save(os.path.join(args.out_dir, "person_rgba.png"))
    Image.fromarray((garment * 255).astype(np.uint8)).save(os.path.join(args.out_dir, "garment_mask.png"))
    Image.fromarray(fit_into(rgba[..., :3], matte, (W, H), args.height, args.feet_y)).save(os.path.join(args.out_dir, "reference.png"))

    # Hands resting against the garment leave notches in its outline; fill them from the surrounding fabric.
    hands = cv2.dilate((np.isin(labels, [14, 15]) & person).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    closed = cv2.morphologyEx(garment.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (151, 151))) > 0
    fill = hands & closed & ~garment
    cloth_rgb = cv2.inpaint(np.ascontiguousarray(rgba[..., :3]), fill.astype(np.uint8) * 255, 15, cv2.INPAINT_TELEA)
    garment_alpha = np.maximum(garment_alpha, fill.astype(np.float32))
    print(f"filled {fill.sum()} px of hand notches in the garment outline")
    gy, gx = np.nonzero(garment | fill)
    cloth = on_white(cloth_rgb, garment_alpha)[gy.min():gy.max() + 1, gx.min():gx.max() + 1]
    cloth = pad_to_aspect(cloth, W / H)
    Image.fromarray(cv2.resize(cloth, (W * 2, H * 2), interpolation=cv2.INTER_AREA)).save(os.path.join(args.out_dir, "cloth.png"))

    parse_vis = cv2.applyColorMap((labels.astype(np.float32) * 255 / 17).astype(np.uint8), cv2.COLORMAP_JET)
    parse_vis[labels == 0] = 0
    tiles = [rgb, (np.dstack([matte] * 3) * 255).astype(np.uint8), parse_vis[..., ::-1],
             (np.dstack([garment] * 3) * 255).astype(np.uint8)]
    small = [cv2.resize(t, (round(t.shape[1] * 900 / t.shape[0]), 900), interpolation=cv2.INTER_AREA) for t in tiles]
    Image.fromarray(np.hstack(small)).save(os.path.join(args.out_dir, "debug.jpg"), quality=90)
    print("wrote", ", ".join(sorted(os.listdir(args.out_dir))))


if __name__ == "__main__":
    main()
