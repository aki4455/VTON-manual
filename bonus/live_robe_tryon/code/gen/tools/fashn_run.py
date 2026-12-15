"""FASHN VTON 1.5 photo try-on: dresses the person in --person in the garment from --garment. The result keeps
the person photo's shape; it is also saved resized back to the person photo's exact size.

Runs in the `fashn` conda environment.

usage: python fashn_run.py --person frame.png --garment garment.png --type flat-lay|model --out result.png
           [--category one-pieces] [--steps 30] [--guidance 1.5] [--seed 42]
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from fashn_vton import TryOnPipeline

WEIGHTS = "/home/user/projects/VTON-advanced/third_party/fashn-vton-1.5/weights"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True)
    ap.add_argument("--garment", required=True)
    ap.add_argument("--type", default="flat-lay", choices=["flat-lay", "model"])
    ap.add_argument("--category", default="one-pieces", choices=["tops", "bottoms", "one-pieces"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rgb-only", action="store_true", help="ignore the garment image's transparency")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    person = Image.open(args.person).convert("RGB")
    garment = Image.open(args.garment)
    if args.rgb_only or garment.mode != "RGBA":
        garment = garment.convert("RGB")
    else:  # transparent areas become white
        white = Image.new("RGB", garment.size, "white")
        white.paste(garment, mask=garment.getchannel("A"))
        garment = white

    t0 = time.time()
    pipeline = TryOnPipeline(weights_dir=WEIGHTS)
    t1 = time.time()
    torch.manual_seed(args.seed)
    result = pipeline(person_image=person, garment_image=garment, category=args.category,
                      garment_photo_type=args.type, num_timesteps=args.steps, guidance_scale=args.guidance)
    image = result.images[0]
    t2 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    image.save(args.out)
    image.resize(person.size, Image.LANCZOS).save(os.path.splitext(args.out)[0] + f"_{person.size[0]}x{person.size[1]}.png")
    print(f"FASHN: loaded in {t1 - t0:.0f}s, try-on in {t2 - t1:.1f}s, output {image.size} -> resized to {person.size}; "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
