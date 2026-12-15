"""Garment masks for every frame of a garment video, made by the FASHN human parser (SegFormer, in the Hugging
Face cache): from the probability that a pixel belongs to a garment class, as an 8-bit PNG with soft edges
(0 = not garment, 255 = garment).

Garment classes: top, dress, skirt, pants, belt, scarf. Not garment: background, face, hair, arms, hands, legs,
feet (and shoes), torso (skin), bag, hat, glasses, jewelry. Checked on the red robe: the robe, its sleeves,
collar, belt and hem are found; face, hands and slippers are left out.

Runs in the `vtongen` conda environment, on the GPU if there is room (--device cuda) or on the CPU (about
0.8 s per frame with 8 threads).

usage: python garment_masks.py <frames dir with NNNN.png> <masks dir> [--device cpu|cuda] [--every N]
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation

GARMENT = ["top", "dress", "skirt", "pants", "belt", "scarf"]
INPUT_W, INPUT_H = 384, 576  # the parser's input size (2:3)
LOW, HIGH = 0.2, 0.8  # garment probability -> mask: 0 below LOW, 1 above HIGH


def load_parser(device):
    path = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--fashn-ai--fashn-human-parser/snapshots/*/"))
    if not path:
        raise SystemExit("the FASHN human parser is not in the Hugging Face cache (fashn-ai/fashn-human-parser)")
    model = SegformerForSemanticSegmentation.from_pretrained(path[0]).to(device).eval()
    ids = [int(k) for k, v in model.config.id2label.items() if v in GARMENT]
    assert len(ids) == len(GARMENT), model.config.id2label
    return model, ids


@torch.no_grad()
def garment_probability(model, ids, image, device):
    """image: PIL RGB. Returns float32 [H, W] in 0..1, at the image's size."""
    w, h = image.size
    x = torch.from_numpy(np.asarray(image.resize((INPUT_W, INPUT_H), Image.BILINEAR))).to(device)
    x = x.permute(2, 0, 1).float().div(255)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    logits = model(pixel_values=((x - mean) / std)[None]).logits  # [1, classes, H/4, W/4]
    logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    p = logits.softmax(1)[0, ids].sum(0)
    # The parser is never fully sure: about 0.08 on the background and 0.95 inside the garment (the six garment
    # classes keep about 1.3% each everywhere). Below LOW is background, above HIGH is garment, a ramp between
    # (the edge, about 2-4 pixels wide).
    return ((p - LOW) / (HIGH - LOW)).clamp(0, 1).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("masks")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--every", type=int, default=1, help="only every Nth frame (for a quick look)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    frames = sorted(glob.glob(os.path.join(args.frames, "*.png")))[:: args.every]
    if not frames:
        raise SystemExit(f"no PNG frames in {args.frames}")
    os.makedirs(args.masks, exist_ok=True)
    model, ids = load_parser(args.device)
    t0, done = time.time(), 0
    for path in frames:
        out = os.path.join(args.masks, os.path.basename(path))
        if os.path.exists(out):
            continue
        p = garment_probability(model, ids, Image.open(path).convert("RGB"), args.device)
        Image.fromarray((p * 255).round().astype(np.uint8)).save(out + ".tmp.png")
        os.replace(out + ".tmp.png", out)
        done += 1
        if done % 100 == 0:
            print(f"{done}/{len(frames)} masks, {(time.time() - t0) / done:.2f}s each", flush=True)
    print(f"wrote {done} masks to {args.masks} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
