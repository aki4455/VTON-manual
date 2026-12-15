"""From a turning test's results.json: the pattern's jumps while the person stands half-turned or sideways and nearly
still (the body's turn changes by less than 1 degree from the frame before and to the frame after), per version; and
the doubled pattern and the stretched sleeves per turn group.

    ~/miniconda3/envs/rtv/bin/python still_jumps.py <turning test folder> [<another> ...]
"""
import json
import sys

import numpy as np

for folder in sys.argv[1:]:
    r = json.load(open(folder + "/results.json"))
    print(folder)
    for name in r["keys"]:
        still, moving = [], []
        for clip in r["clips"].values():
            fr = clip["frames"][name]
            for i in range(1, len(fr) - 1):
                a, b, c = fr[i - 1], fr[i], fr[i + 1]
                if not (a.get("robe") and b.get("robe") and c.get("robe")) or b.get("jump") is None:
                    continue
                if not 30 <= abs(b["turn"]) < 120:
                    continue
                d1 = abs((b["turn"] - a["turn"] + 180) % 360 - 180)
                d2 = abs((c["turn"] - b["turn"] + 180) % 360 - 180)
                (still if max(d1, d2) < 1.0 else moving).append(b["jump"])
        t = r["table"][name]
        print(f"  {name:>24}: jumps standing half-turned or sideways {np.mean(still):.2f} ({len(still)} frames), "
              f"turning {np.mean(moving):.2f} ({len(moving)}) | doubled half/side/back "
              + "/".join(f"{t[b]['double']:.2f}" for b in ("half-turned", "side", "back"))
              + " | sleeve stretched all " + (f"{t['all']['stretch']:.3f}" if t["all"].get("stretch") is not None else "-"))
