"""For every pair of neighbouring side and back views of a puppet folder (views.npz, in the live robe's order: by angle,
all the way round), where each point of one view's pattern lies in the other view: optical flow (DIS) both ways, kept
where the two ways agree (forward-backward check) and inside both robes, filled smoothly elsewhere, smoothed.
The live robe (live_puppet.py) uses it to move the two views it mixes onto each other, so the pattern does not double.

    ~/miniconda3/envs/rtv/bin/python view_flow.py <puppet folder> [--scale 4]

writes <folder>/views_flow.npz:
  angles     (K)                 the views' angles, sorted (as live_puppet.py sorts them)
  flow_next  (K, h/s, w/s, 2)    from view k to view k+1 (the last to the first), picture pixels (x, y), float16
  flow_prev  (K, h/s, w/s, 2)    from view k to view k-1
  sure_next, sure_prev (K, h/s, w/s)  0..1: where the flow was found (both ways agree, inside both robes)
  scale      s
"""
import argparse
import os

import cv2
import numpy as np


def push_pull(img, weight, levels=8):
    """img (h x w x c) where weight is 1; elsewhere a smooth continuation of it."""
    pyr = [(img.astype(np.float32) * weight[..., None], weight.astype(np.float32))]
    for _ in range(levels):
        c, a = pyr[-1]
        if min(c.shape[:2]) < 4:
            break
        pyr.append((cv2.pyrDown(c), cv2.pyrDown(a)))
    c, a = pyr[-1]
    cur = c / np.maximum(a, 1e-6)[..., None]
    for c, a in pyr[-2::-1]:
        up = cv2.pyrUp(cur, dstsize=(c.shape[1], c.shape[0]))
        k = np.minimum(a * 4, 1)[..., None]
        cur = np.where(a[..., None] > 1e-3, c / np.maximum(a, 1e-3)[..., None], 0) * k + up * (1 - k)
    return cur


def light(p):
    """The picture's brightness (L*, 0-255) on a mid grey outside the robe (so the outline does not pull the flow)."""
    L = cv2.cvtColor(p[..., :3], cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    a = p[..., 3].astype(np.float32) / 255
    return (L * a + 128 * (1 - a)).astype(np.uint8)


def flows(a, b, dis):
    """Flow a -> b and b -> a (full size, float32) and where each is sure."""
    la, lb = light(a), light(b)
    fab, fba = dis.calc(la, lb, None), dis.calc(lb, la, None)
    h, w = la.shape
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = []
    for f, g, pa, pb in ((fab, fba, a, b), (fba, fab, b, a)):
        back = cv2.remap(g, mx + f[..., 0], my + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(1e3, 1e3))
        agree = np.hypot(*(f + back).transpose(2, 0, 1)) < 1.5
        inside_b = cv2.remap(pb[..., 3], mx + f[..., 0], my + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 250
        sure = (agree & (pa[..., 3] > 250) & inside_b).astype(np.float32)
        sure = cv2.erode(sure, np.ones((3, 3), np.uint8))
        filled = push_pull(f, sure)
        filled = cv2.GaussianBlur(filled, (0, 0), 3.0)
        out.append((filled, cv2.GaussianBlur(sure, (0, 0), 3.0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--scale", type=int, default=4)
    a = ap.parse_args()
    d = np.load(os.path.join(a.folder, "views.npz"))
    order = np.argsort(d["angles"])
    angles, pics = d["angles"][order], d["pictures"][order]
    K, h, w = pics.shape[:3]
    s = a.scale
    small = lambda f: cv2.resize(f, (w // s, h // s), interpolation=cv2.INTER_AREA)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    nxt = np.zeros((K, h // s, w // s, 2), np.float16)
    prv = np.zeros_like(nxt)
    sure_n = np.zeros((K, h // s, w // s), np.float16)
    sure_p = np.zeros_like(sure_n)
    for k in range(K):
        j = (k + 1) % K
        (fkj, skj), (fjk, sjk) = flows(pics[k], pics[j], dis)
        nxt[k], sure_n[k] = small(fkj), small(skj)
        prv[j], sure_p[j] = small(fjk), small(sjk)
        inside = pics[k][..., 3] > 250
        print(f"{angles[k]:+7.1f} -> {angles[j]:+7.1f}: sure {float(skj[inside].mean()):.2f}, "
              f"median shift {float(np.median(np.hypot(*fkj[inside].T))):.1f} px", flush=True)
    out = os.path.join(a.folder, "views_flow.npz")
    np.savez_compressed(out, angles=angles, flow_next=nxt, flow_prev=prv, sure_next=sure_n, sure_prev=sure_p, scale=s)
    print("wrote", out, f"({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
