"""Mask and masked-person ("agnostic") videos for MagicTryOn, made the way its own preprocessing makes
them: IDM-VTON's human parser and OpenPose, then get_mask_location(<model_type>, <category>).
White in the mask is where the new garment is drawn; the agnostic video is the person with that area
painted grey (127), as MagicTryOn's get_masked_person.py does.

Frames are padded to 3:4 before parsing, because the parser and OpenPose expect 384x512 images.
--widen-hem additionally fills the mask below the hips out to a trapezoid, so a long garment that flares
out (a robe or coat) has room for its hem.

Runs in the `magictryon` conda environment.

usage: python magictryon_masks.py <frames dir> <out dir> [--category dresses] [--widen-hem] [--fps 16]
"""
import argparse
import glob
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

GEN_MASK = "/home/user/projects/VTON-advanced/third_party/Magic-TryOn/inference/customize/gen_mask"
sys.path[:0] = [GEN_MASK, os.path.join(GEN_MASK, "preprocess", "openpose")]
from preprocess.humanparsing.run_parsing import Parsing  # noqa: E402
from preprocess.openpose.run_openpose import OpenPose  # noqa: E402
from preprocess.utils_mask import get_mask_location  # noqa: E402

GREY = 127


def pad_to_3x4(img):
    """Pads an RGB array on the left and right (or top and bottom) to 3:4, repeating the edge pixels."""
    h, w = img.shape[:2]
    target_w = round(h * 3 / 4)
    if target_w >= w:
        left = (target_w - w) // 2
        return cv2.copyMakeBorder(img, 0, 0, left, target_w - w - left, cv2.BORDER_REPLICATE), (0, left)
    target_h = round(w * 4 / 3)
    top = (target_h - h) // 2
    return cv2.copyMakeBorder(img, top, target_h - h - top, 0, 0, cv2.BORDER_REPLICATE), (top, 0)


def widen_hem(mask, parse_small, size):
    """Fills the mask from the hips down to a trapezoid whose bottom is 1.6x the width at the hips,
    stopping above the feet, so a flaring hem fits."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return mask
    # hips: the top of the trousers/skirt in the parse, scaled to the mask size
    lower = np.isin(np.array(parse_small), [5, 6])
    lower = cv2.resize(lower.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    if not lower.any():
        return mask
    hip_y = int(np.nonzero(lower)[0].min())
    bottom_y = int(ys.max())
    row = np.nonzero(mask[hip_y])[0]
    if len(row) == 0 or bottom_y <= hip_y:
        return mask
    x0, x1 = row.min(), row.max()
    cx, half_top = (x0 + x1) / 2, (x1 - x0) / 2
    half_bottom = half_top * 1.6
    poly = np.array([[cx - half_top, hip_y], [cx + half_top, hip_y],
                     [cx + half_bottom, bottom_y], [cx - half_bottom, bottom_y]], np.int32)
    out = mask.copy()
    cv2.fillPoly(out, [poly], 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--category", default="dresses")
    ap.add_argument("--model-type", default="dc")
    ap.add_argument("--widen-hem", action="store_true")
    ap.add_argument("--fps", default="16")
    args = ap.parse_args()

    parsing, openpose = Parsing(0), OpenPose(0)
    frames = sorted(glob.glob(os.path.join(args.frames_dir, "*.png")))
    mask_dir, agn_dir = os.path.join(args.out_dir, "mask_frames"), os.path.join(args.out_dir, "agnostic_frames")
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(agn_dir, exist_ok=True)
    for i, path in enumerate(frames):
        frame = np.array(Image.open(path).convert("RGB"))
        h, w = frame.shape[:2]
        padded, (top, left) = pad_to_3x4(frame)
        small = Image.fromarray(padded).resize((384, 512), Image.BICUBIC)
        keypoints = openpose(small)
        parse_small, _ = parsing(small)
        mask_small, _ = get_mask_location(args.model_type, args.category, parse_small, keypoints)
        ph, pw = padded.shape[:2]
        mask = np.array(mask_small.resize((pw, ph), Image.NEAREST)) > 127
        if args.widen_hem:
            mask = widen_hem(mask.astype(np.uint8), parse_small, (pw, ph)).astype(bool)
        mask = mask[top:top + h, left:left + w]
        agnostic = frame.copy()
        agnostic[mask] = GREY
        name = f"{i:04d}.png"
        Image.fromarray((mask * 255).astype(np.uint8)).save(os.path.join(mask_dir, name))
        Image.fromarray(agnostic).save(os.path.join(agn_dir, name))
        if i % 32 == 0:
            print(f"mask {i + 1}/{len(frames)}: {mask.mean() * 100:.1f}% of the frame", flush=True)
    for src, out in [(mask_dir, "mask.mp4"), (agn_dir, "agnostic.mp4")]:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", args.fps, "-i", os.path.join(src, "%04d.png"),
                        "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", os.path.join(args.out_dir, out)], check=True)
    print(f"wrote mask.mp4 and agnostic.mp4 to {args.out_dir} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
