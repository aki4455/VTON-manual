"""Hides the joins of a joined pass: each join lies in the middle of a stop, where she stands still. The video model
re-draws the fine pattern of the robe in each piece's first frame and makes her about 3% darker (the wall is kept by
light_fix.py), which shows as a jump in one frame (change 4.6-5.2 against 0.8 between the frames around it; she does
not move: 0.25 px). So the frames after the join, while the stop lasts (at most --blend), are faded in from the join's
frame (the piece before's last frame, which is the new piece's first): the change is spread over those frames.

Run by run_pass.py after joining (rtv env):
  ~/miniconda3/envs/rtv/bin/python join_seams.py <pass dir> [--piece 124] [--blend 12]
changes <pass dir>/frames/ in place (run_pass.py joins them again from the pieces each time) and writes
<pass dir>/joins.json (for each join: the frames faded in, the change at the join before and after).
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def load(p):
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pass_dir")
    ap.add_argument("--piece", type=int, default=124)
    ap.add_argument("--blend", type=int, default=12)
    a = ap.parse_args()
    tj = json.load(open(os.path.join(a.pass_dir, "control", "turn.json")))
    turn, arms = tj["turn"], tj["arms_down"]
    frames = os.path.join(a.pass_dir, "frames")
    path = lambda i: os.path.join(frames, f"{i:04d}.png")
    step = a.piece - 1
    joins = []
    for s in range(step, tj["frames"] - 1, step):
        n = 0   # frames after the join that are still in the same stop
        while n < a.blend and s + n + 1 < tj["frames"] and turn[s + n + 1] == turn[s] and arms[s + n + 1] == arms[s]:
            n += 1
        base = load(path(s))
        before = float(np.abs(load(path(s + 1)) - base).mean())
        for j in range(1, n + 1):
            w = j / (n + 1)
            im = load(path(s + j))
            Image.fromarray(np.clip(np.round((1 - w) * base + w * im), 0, 255).astype(np.uint8)).save(path(s + j))
        after = float(np.abs(load(path(s + 1)) - base).mean())
        joins.append(dict(join=s, faded=[s + 1, s + n] if n else None, change_before=round(before, 2),
                          change_after=round(after, 2)))
        print(f"join at frame {s}: frames {s + 1}-{s + n} faded in from it (change in the first frame "
              f"{before:.2f} -> {after:.2f}, whole picture)")
    json.dump(dict(blend=a.blend, joins=joins), open(os.path.join(a.pass_dir, "joins.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
