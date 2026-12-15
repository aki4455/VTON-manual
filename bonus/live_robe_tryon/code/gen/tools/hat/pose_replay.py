"""The turban's placement (live_hat.HeadPose) replayed offline on dumped turning clips (dump_points.py: joints, head
masks) with the body's turn and size from a turning test's results.json: how steady it is, without drawing anything.

    ~/miniconda3/envs/rtv/bin/python pose_replay.py <dump folder> <turning test results.json> [--code <folder>] [--key <label>]

Per clip and all together (lower is better):
  shake   |a(t) - (a(t-1) + a(t+1)) / 2| of the turban's middle (the skull's: 1.4 eye distances behind the eyes, so a
          jump of the turn counts too), % of the head's size (eye distance); near: within 2
          frames of the face being found or lost; else: elsewhere
  jump    |ln size(t) - ln size(t-1)| x 100, near and elsewhere
  off     the turban's middle (the skull's: behind the eyes) away from the head mask's middle, sideways, % of the
          mask's width (no face only)
  missing frames with a head in the mask but no placement (%)
The head mask: the parser's head and hair above the shoulders' line (as the turning test)."""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

ROOT = "/home/user/projects/VTON-advanced"
ap = argparse.ArgumentParser()
ap.add_argument("dump")
ap.add_argument("results")
ap.add_argument("--code", default="")
ap.add_argument("--key", default="key 14 new turban")
ap.add_argument("--only", default="")
ap.add_argument("--steady", type=int, default=0, help="1: HeadPose(steady=True) (the code given by --code must have it)")
a = ap.parse_args()
sys.path.insert(0, ROOT + "/RTV")
if a.code:
    sys.path.insert(0, os.path.abspath(a.code))
import live_hat  # noqa: E402

print("live_hat from", live_hat.__file__)
res = json.load(open(a.results))


class Pts:
    def __init__(self, xy, sc):
        self.xy, self.score = xy, sc


def head_blob(m, pts, shape):
    """(middle x, top y, width) of the head mask above the shoulders' line (frame pixels), or None."""
    head = m["head"] > 128
    f = head.shape[0] / shape[0]
    if min(pts.score[5], pts.score[6]) > 0.3:
        y = int((pts.xy[5][1] + pts.xy[6][1]) / 2 * f)
        head = head.copy()
        head[max(y, 0):] = False
    ys, xs = np.nonzero(head)
    if len(xs) < 30:
        return None
    x10, x90 = np.percentile(xs, [10, 90])
    return float((x10 + x90) / 2 / f), float(np.percentile(ys, 5) / f), float(max(x90 - x10, 1) / f)


allrows = []
for clip in sorted(os.listdir(a.dump)):
    if a.only and clip not in a.only.split(","):
        continue
    d = os.path.join(a.dump, clip)
    if not os.path.isfile(d + "/points.npz") or clip not in res["clips"]:
        continue
    z = np.load(d + "/points.npz")
    fr = res["clips"][clip]["frames"][a.key]
    pose = live_hat.HeadPose(steady=True) if a.steady else live_hat.HeadPose()
    shape = cv2.imread(d + "/0000.jpg").shape[:2]
    rows = []
    for i in range(min(len(z["t"]), len(fr))):
        xy, sc = z["xy"][i], z["score"][i]
        if not np.isfinite(xy).all():
            rows.append(None)
            pose.reset()
            continue
        pts = Pts(xy.astype(np.float64), sc.astype(np.float64))
        m = dict(np.load(f"{d}/{i:04d}_m.npz"))
        f = fr[i]
        turn = f.get("turn") if f.get("robe") else None
        tl = f.get("tl") if f.get("robe") else None
        try:
            got = pose(pts, turn, tl, float(z["t"][i]), masks=m, shape=shape)
        except TypeError:
            got = pose(pts, turn, tl, float(z["t"][i]))
        blob = head_blob(m, pts, shape)
        rows.append(dict(got=got, blob=blob, turn=turn))
    # measures
    out = dict(shake_near=[], shake_else=[], jump_near=[], jump_else=[], off=[], missing=[])
    faces = [r["got"][4] if r and r["got"] else None for r in rows]
    for i in range(1, len(rows) - 1):
        r0, r1, r2 = rows[i - 1], rows[i], rows[i + 1]
        if r1 is None:
            continue
        if r1["blob"] is not None and r1["blob"][2] > 20:
            out["missing"].append(0.0 if r1["got"] else 100.0)
        if not (r0 and r1 and r2 and r0["got"] and r1["got"] and r2["got"]):
            continue
        near = any(faces[j] is not None and faces[j - 1] is not None and faces[j] != faces[j - 1] for j in range(max(i - 2, 1), min(i + 3, len(rows))))
        # (the turban's middle: the skull's, 1.4 eye distances behind the eyes: a jump of the turn moves it too)
        A = [np.asarray(r["got"][0], float) + np.array([1.4 * math.sin(math.radians(r["got"][2])) * r["got"][1], 0.0]) for r in (r0, r1, r2)]
        size = r1["got"][1]
        sh = float(np.linalg.norm(A[1] - (A[0] + A[2]) / 2) / size * 100)
        jp = abs(math.log(r1["got"][1]) - math.log(r0["got"][1])) * 100
        out["shake_near" if near else "shake_else"].append(sh)
        out["jump_near" if near else "jump_else"].append(jp)
        if not r1["got"][4] and r1["blob"] is not None:
            yaw = math.radians(r1["got"][2])
            cx = r1["got"][0][0] + 1.4 * math.sin(yaw) * size  # (the skull's middle: 1.4 eye distances behind the eyes)
            out["off"].append(abs(cx - r1["blob"][0]) / r1["blob"][2] * 100)
    allrows.append((clip, out))
    print(f"{clip:>18}: " + "  ".join(f"{k} {np.mean(v):6.2f}" if v else f"{k}    -  " for k, v in out.items()), flush=True)
tot = {k: sum((o[k] for _, o in allrows), []) for k in allrows[0][1]}
print(f"{'ALL':>18}: " + "  ".join(f"{k} {np.mean(v):6.2f}" for k, v in tot.items()))
