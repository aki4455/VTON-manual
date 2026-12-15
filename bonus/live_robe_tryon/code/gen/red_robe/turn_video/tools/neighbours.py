"""How well neighbouring side and back pictures of a puppet folder (views.npz) match: for each pair of neighbours (in
turn order, all the way round) the second picture is moved onto the first with optical flow (DIS), then what still
differs is measured (L* difference, 0-100) on the robe's inside, separately for the belt, the hem band and the whole
robe; and how much the outline changes (mean of |left edge change| and |right edge change| over the outline's rows,
pixels). The baked pictures are 1280 x 400 with the robe's rows in the same place in every picture (collar 292,
belt 519-564, hem band from 948, hem 1125), so the zones are fixed rows.

    ~/miniconda3/envs/rtv/bin/python neighbours.py <puppet folder> [--every 2] [--out numbers.json]
--every 2: only every second view (to compare 48 views at the step of the old 24).
"""
import argparse
import json

import cv2
import numpy as np

ZONES = dict(belt=(505, 580), hem_band=(940, 1130), robe=(290, 1130))


def lab_L(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[..., 0]


def pair(p, q, dis):
    """p, q: BGRA uint8. Returns per zone the mean L* difference after moving q onto p, the share of pixels differing
    by more than 10, and the median flow length."""
    gp = cv2.cvtColor(p[..., :3], cv2.COLOR_BGR2GRAY)
    gq = cv2.cvtColor(q[..., :3], cv2.COLOR_BGR2GRAY)
    flow = dis.calc(gp, gq, None)
    h, w = gp.shape
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fx, fy = mx + flow[..., 0], my + flow[..., 1]
    qw = cv2.remap(q, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    inside = cv2.erode(((p[..., 3] > 250) & (qw[..., 3] > 250)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    d = np.abs(lab_L(p[..., :3]) - lab_L(qw[..., :3]))
    out = {}
    for name, (y0, y1) in ZONES.items():
        m = inside.copy()
        m[:y0] = False
        m[y1:] = False
        if m.sum() < 200:
            out[name] = None
            continue
        out[name] = dict(diff=round(float(d[m].mean()), 2), over10=round(float((d[m] > 10).mean()), 3),
                         flow=round(float(np.median(np.hypot(flow[..., 0], flow[..., 1])[m])), 1))
    return out


def outline_change(d, i, j):
    le, ri = d["left"], d["right"]
    ok = np.isfinite(le[i]) & np.isfinite(le[j]) & np.isfinite(ri[i]) & np.isfinite(ri[j])
    if not ok.any():
        return None
    return round(float(np.mean(np.abs(le[j][ok] - le[i][ok]) + np.abs(ri[j][ok] - ri[i][ok])) / 2), 2)


def measure(folder, every=1):
    d = np.load(f"{folder}/views.npz")
    pics, ang = d["pictures"], d["angles"]
    order = np.argsort(np.mod(ang, 360))[::every]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    pairs = []
    for k in range(len(order)):
        i, j = int(order[k]), int(order[(k + 1) % len(order)])
        r = pair(pics[i], pics[j], dis)
        r.update(turns=[float(ang[i]), float(ang[j])], outline=outline_change(d, i, j))
        pairs.append(r)
    summary = {}
    for name in ZONES:
        v = [p[name] for p in pairs if p[name]]
        summary[name] = dict(diff_mean=round(float(np.mean([x["diff"] for x in v])), 2),
                             diff_worst=round(float(np.max([x["diff"] for x in v])), 2),
                             over10_mean=round(float(np.mean([x["over10"] for x in v])), 3))
    oc = [p["outline"] for p in pairs if p["outline"] is not None]
    summary["outline"] = dict(mean=round(float(np.mean(oc)), 2), worst=round(float(np.max(oc)), 2))
    step = float(np.median(np.diff(np.sort(np.mod(ang[order], 360)))))
    return dict(folder=folder, views=len(order), step=step, summary=summary, pairs=pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()
    r = measure(a.folder, a.every)
    print(f"{a.folder}: {r['views']} views, step {r['step']:g} deg")
    for k, v in r["summary"].items():
        print(f"  {k:9s} {v}")
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
