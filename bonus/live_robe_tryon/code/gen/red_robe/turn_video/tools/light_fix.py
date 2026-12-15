"""Light correction for the turn video's pieces. MiniMax H3 makes a clip a little darker than the picture it starts
from, and in a chain of pieces that adds up. The studio wall never changes, so every frame's light is matched to the
start picture's wall: a smooth light map per colour (2nd-degree surface, as gen/tools/minimax_chain.py does with the
room), fitted on the wall at both sides and at the top (where she never is), smoothed over 9 frames, and applied to
the whole frame.

usage: ~/miniconda3/envs/rtv/bin/python light_fix.py <raw frames dir> <fixed frames dir> [--start start.png]
writes the fixed frames (same names) and <fixed>/light.json (the gain at the frame's centre per frame)
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
from minimax_chain import LOW, correct, shrink  # noqa: E402

BORDER = 140   # as clip_check.py: the wall at both sides and at the top


def wall_room(w, h):
    lw, lh = w // LOW, h // LOW
    b = BORDER // LOW
    room = np.zeros((lh, lw), bool)
    room[:, :b] = room[:, -b:] = True
    room[:b, :] = True
    room[:, :2] = room[:, -2:] = room[:2] = room[-2:] = False   # the very edges are blurred by the shrinking
    return room


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("fixed")
    ap.add_argument("--start", default=os.path.join(HERE, "..", "start", "start.png"))
    args = ap.parse_args()
    paths = sorted(os.path.join(args.raw, f) for f in os.listdir(args.raw) if f[:4].isdigit() and f.endswith(".png"))
    start = Image.open(args.start).convert("RGB")
    w, h = start.size
    ref = shrink(start, w, h)[None]
    gains, kept = correct(paths, args.fixed, [0] * len(paths), ref, wall_room(w, h))
    json.dump(dict(start=os.path.abspath(args.start), wall_pixels_used=round(kept, 3),
                   gain_at_centre=gains.round(4).tolist()), open(os.path.join(args.fixed, "light.json"), "w"))
    print(f"{len(paths)} frames: light x{gains[0].round(3).tolist()} (first) .. x{gains[-1].round(3).tolist()} (last), "
          f"wall pixels used {kept:.0%}")


if __name__ == "__main__":
    main()
