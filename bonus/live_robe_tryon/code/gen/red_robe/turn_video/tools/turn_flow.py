"""Her real turn in every frame of a pass, from how fast the robe's surface moves (task 6 cuts the robe pictures by it).

The stops are exact (every stop is pinned to its picture), so only the frames between two stops need measuring. There
she turns about the upright line through her middle; the robe's surface in that line (the part nearest the camera)
moves sideways by (turn speed) x (the trunk's radius towards the camera). So the turn of each frame is: the optical flow
on a strip of the trunk around that line (chest to hips, median), divided by the radius at the turn reached (an
ellipse: half-width 74 px across the shoulders' line, half-depth 52 px front to back, from gen/tools/puppet_views.py's
BODY), added up from one stop to the next and scaled so that the quarter turn is exactly 90 degrees.

usage: ~/miniconda3/envs/rtv/bin/python turn_flow.py <pass dir> [--strip 22]
writes <pass dir>/turn_measured.json: turn (every frame, degrees, as control/turn.json), planned, and per quarter turn
the difference from the plan; prints the summary
"""
import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import cv2
import numpy as np

HALF_W, HALF_D = 74.0, 52.0
ROWS = (400, 600)          # chest to hips (frame rows)


def radius(turn_deg):
    """The trunk's radius towards the camera when she has turned this far (ellipse, pixels)."""
    t = np.radians(turn_deg)
    return 1.0 / np.sqrt((np.sin(t) / HALF_W) ** 2 + (np.cos(t) / HALF_D) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pass_dir")
    ap.add_argument("--strip", type=int, default=22, help="half width of the strip around her middle (pixels)")
    a = ap.parse_args()
    tj = json.load(open(os.path.join(a.pass_dir, "control", "turn.json")))
    plan = np.array(tj["turn"], float)
    n = len(plan)
    frame = lambda i: cv2.imread(os.path.join(a.pass_dir, "frames", f"{i:04d}.png"), cv2.IMREAD_GRAYSCALE)
    # her middle: from the whole-video check (the belt's row), else the picture's middle
    cj = os.path.join(a.pass_dir, "check", "check.json")
    centre = float(np.nanmedian([r["centre"] for r in json.load(open(cj))["frames"]])) if os.path.exists(cj) else 416.0
    x0, x1 = int(round(centre - a.strip)), int(round(centre + a.strip)) + 1
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    # the quarter turns: runs of frames where the plan changes, from the last frame of one stop to the first of the next
    moving = np.r_[False, np.diff(plan) != 0]
    quarters, i = [], 1
    while i < n:
        if moving[i]:
            j = i
            while j + 1 < n and moving[j + 1]:
                j += 1
            quarters.append((i - 1, j))     # frames i-1 (still) .. j (arrived)
            i = j + 1
        else:
            i += 1
    turn = plan.copy()
    out = []
    prev = None
    for qa, qb in quarters:
        t0, t1 = plan[qa], plan[qb]
        speeds = []
        prev = frame(qa)
        for k in range(qa + 1, qb + 1):
            cur = frame(k)
            flow = dis.calc(prev, cur, None)
            u = flow[ROWS[0]:ROWS[1], x0:x1, 0]
            speeds.append(float(np.median(u)))
            prev = cur
        speeds = np.array(speeds)
        sign = -1.0 if t1 > t0 else 1.0     # turning to her right, the part nearest the camera moves to the picture's left
        # turn reached, worked out twice (the radius depends on the turn)
        est = plan[qa:qb + 1].copy()
        for _ in range(3):
            step = np.maximum(sign * speeds, 0) / radius(est[1:])
            cum = np.r_[0, np.cumsum(step)]
            est = t0 + (t1 - t0) * cum / max(cum[-1], 1e-6)
        turn[qa:qb + 1] = est
        d = est - plan[qa:qb + 1]
        mid = qa + int(np.argmin(np.abs(plan[qa:qb + 1] - (t0 + t1) / 2)))
        out.append(dict(frames=[qa, qb], turn=[float(t0), float(t1)], largest_diff=round(float(d[np.argmax(np.abs(d))]), 1),
                        mean_abs_diff=round(float(np.abs(d).mean()), 1), at_middle=round(float(turn[mid] - plan[mid]), 1),
                        speed_px=dict(mean=round(float(np.abs(speeds).mean()), 2), max=round(float(np.abs(speeds).max()), 2),
                                      backwards=int((sign * speeds < 0).sum()))))
        print(f"quarter {t0:.0f} -> {t1:.0f} (frames {qa}-{qb}): largest difference from the plan {out[-1]['largest_diff']} deg, "
              f"in the middle {out[-1]['at_middle']}, mean {out[-1]['mean_abs_diff']}; frames moving backwards: "
              f"{out[-1]['speed_px']['backwards']}", flush=True)
    json.dump(dict(method="optical flow on her middle, scaled to the stops", centre=centre, quarters=out,
                   turn=[round(float(t), 2) for t in turn], planned=[round(float(t), 2) for t in plan]),
              open(os.path.join(a.pass_dir, "turn_measured.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
