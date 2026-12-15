"""The turban's 3D shape carved from its outlines in the turning video (task 5's video: the camera stands still, the
woman turns in place): every voxel outside the turban's outline in any of the frames is cut away (a "visual hull"),
then each surface point gets the colour of the frames that see it most squarely. Written like a TRELLIS model
(vertices, faces, vertex_attrs = RGB 0-1), so hat_views.py places it on the head as it does TRELLIS's.

    ~/miniconda3/envs/rtv/bin/python turban_hull.py <out npz> [--step 15] [--pass apart] [--sheet <jpg>]

Orthographic camera (the turban is small in the frame); the turning axis: the middle of the outlines of opposite
views (x 399.5 +- 2.4 px in the apart pass); which way she turns: the way that fits all outlines best."""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import turban_cut as tc  # noqa: E402

ROOT = "/home/user/projects/VTON-advanced"


def carve(masks, angles, axis, sign, X, Y, Z):
    """Voxels (Y x X x Z grid, pixels) inside every outline; masks: frame-size uint8."""
    keep = np.ones((len(Y), len(X), len(Z)), bool)
    xx, zz = np.meshgrid(X, Z, indexing="ij")
    for m, a in zip(masks, angles):
        t = math.radians(a)
        u = axis + xx * math.cos(t) + sign * zz * math.sin(t)  # (frame column of each (x, z))
        ui = np.clip(np.round(u).astype(int), 0, m.shape[1] - 1)
        inside = (m[np.clip(Y, 0, m.shape[0] - 1)][:, ui] > 127)  # Y x X x Z
        keep &= inside
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--step", type=float, default=15.0)
    ap.add_argument("--pass", dest="pas", default="apart")
    ap.add_argument("--sheet", default="")
    a = ap.parse_args()
    P = f"{ROOT}/gen/red_robe/turn_video/passes/{a.pas}"
    turn = np.array(json.load(open(P + "/turn_measured.json"))["turn"], float)
    angles, frames, masks, imgs, tmasks, pmasks = [], [], [], [], [], []
    for ang in np.arange(0, 360, a.step):
        i = int(np.argmin(np.abs((turn - ang + 180) % 360 - 180)))
        img = cv2.imread(f"{P}/frames/{i:04d}.png")
        m = tc.cut(img)
        if m is None:
            continue
        angles.append(float(turn[i])); frames.append(i); imgs.append(img)
        tmasks.append(m)
        # carving: the turban's outline, and below its top edge whatever is not the wall (the face, the hair and the
        # neck hide parts of the turban behind them: they do not carve; the head's own surface is dropped after: not
        # turban-coloured). Above the top edge everything carves (the plume too: it is not the turban)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        wall = ((hsv[..., 1] < 40) & (hsv[..., 2] > 150)).astype(np.uint8)
        wall = cv2.morphologyEx(wall, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        on = m > 127
        top = np.where(on.any(0), on.argmax(0), 10 ** 6)
        # (the plume's foot leaves a notch in the top edge of the front views: bridged by the highest edge within 14 px)
        top = np.array([top[max(x - 14, 0):x + 15].min() for x in range(len(top))])
        bottom = int(np.nonzero(on.any(1))[0].max())
        rows = np.arange(m.shape[0])[:, None]
        below = (rows > top[None]) | ((top[None] == 10 ** 6) & (rows > bottom))
        masks.append(((on | ((wall == 0) & below)) * 255).astype(np.uint8))
        # the plume's foot in front of the turban's top (the turban is there behind it: kept, coloured from other frames)
        H_, S_, V_ = (hsv[..., k].astype(np.int16) for k in range(3))
        pale = (S_ < 85) & (V_ > 150) & (H_ < 33)
        pmasks.append(pale & (wall == 0) & (rows <= top[None] + 25) & (rows >= top[None] - 60))
    print(f"{len(masks)} outlines, angles {angles[0]:.0f}..{angles[-1]:.0f}", flush=True)
    # the turning axis: the middle of opposite views' outlines
    cen = []
    for k, ak in enumerate(angles):
        j = int(np.argmin([abs((aj - ak - 180 + 180) % 360 - 180) for aj in angles]))
        xs_k, xs_j = np.nonzero(tmasks[k].any(0))[0], np.nonzero(tmasks[j].any(0))[0]
        cen.append(((xs_k.min() + xs_k.max()) / 2 + (xs_j.min() + xs_j.max()) / 2) / 2)
    axis = float(np.median(cen))
    ys = np.nonzero(np.any([m.any(1) for m in tmasks], 0))[0]
    half = max(max(np.nonzero(m.any(0))[0].max() - axis, axis - np.nonzero(m.any(0))[0].min()) for m in tmasks) + 4
    X = np.arange(-half, half + 1, 1.0)
    Z = np.arange(-half, half + 1, 1.0)
    Y = np.arange(ys.min() - 2, ys.max() + 3)
    print(f"axis x {axis:.1f}; grid {len(X)} x {len(Y)} x {len(Z)}", flush=True)
    # which way she turns: outlines alone cannot tell (a mirrored outline is an outline); the right way makes the
    # frames that see a surface point agree on its colour
    best = None
    for sign in (1.0, -1.0):
        keep = carve(masks, angles, axis, sign, X, Y, Z)
        vol = gaussian_filter(keep.astype(np.float32), 1.2)
        vv, ff, nn, _ = marching_cubes(vol, 0.5, step_size=3)
        y_, x_, z_ = Y[0] + vv[:, 0], X[0] + vv[:, 1], Z[0] + vv[:, 2]
        n_ = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
        if np.mean(np.sum((np.stack([y_, x_, z_], 1) - [y_.mean(), x_.mean(), z_.mean()]) * n_, 1)) < 0:
            n_ = -n_
        samples, weights = [], []
        for img, tm, ang in zip(imgs, tmasks, angles):
            t = math.radians(ang)
            w = np.clip(n_[:, 1] * sign * math.sin(t) - n_[:, 2] * math.cos(t), 0, 1) ** 4
            u = (axis + x_ * math.cos(t) + sign * z_ * math.sin(t)).astype(np.float32)
            q = cv2.remap(cv2.GaussianBlur(img, (0, 0), 1.5), u[:, None], y_.astype(np.float32)[:, None], cv2.INTER_LINEAR)[:, 0].astype(np.float32)
            inside = tm[np.clip(np.round(y_).astype(int), 0, tm.shape[0] - 1), np.clip(np.round(u).astype(int), 0, tm.shape[1] - 1)] > 127
            samples.append(q); weights.append(w * inside)
        S_, W_ = np.array(samples), np.array(weights)
        mean = (S_ * W_[..., None]).sum(0) / np.maximum(W_.sum(0), 1e-6)[:, None]
        spread = (np.abs(S_ - mean[None]).mean(-1) * W_).sum(0) / np.maximum(W_.sum(0), 1e-6)
        ok = W_.sum(0) > 0.3
        score = float(spread[ok].mean())
        print(f"turning sign {sign:+.0f}: voxels {int(keep.sum())}, colour disagreement between frames {score:.2f}", flush=True)
        if best is None or score < best[0]:
            best = (score, sign, keep)
    _, sign, keep = best
    vol = gaussian_filter(keep.astype(np.float32), 1.2)
    verts, faces, normals, _ = marching_cubes(vol, 0.5, step_size=1)
    # grid index -> pixels: (Y, X, Z)
    Yp = Y[0] + verts[:, 0]
    Xp = X[0] + verts[:, 1]
    Zp = Z[0] + verts[:, 2]
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)  # (Y, X, Z) order, pointing out?
    # marching_cubes' normals point towards lower values (outside): make sure they point outwards
    c = np.array([Yp.mean(), Xp.mean(), Zp.mean()])
    if np.mean(np.sum((np.stack([Yp, Xp, Zp], 1) - c) * n, 1)) < 0:
        n = -n
    ny, nx, nz = n[:, 0], n[:, 1], n[:, 2]
    # colours: each frame where the point faces the camera, weighted by how squarely (to the 4th power), best 3
    cols = np.zeros((len(verts), 3)); wsum = np.zeros(len(verts))
    W = []
    for img, ang in zip(imgs, angles):
        t = math.radians(ang)
        # the camera looks along +z in the frame's view: a point faces it when its normal, turned into the view, has z < 0
        nzv = -nx * sign * math.sin(t) + nz * math.cos(t)
        W.append(np.clip(-nzv, 0, 1) ** 4)
    W = np.array(W)  # views x points
    top3 = np.argsort(-W, 0)[:5]
    for r in range(5):
        k = top3[r]
        for v_ in np.unique(k):
            sel = k == v_
            t = math.radians(angles[v_])
            u = axis + Xp[sel] * math.cos(t) + sign * Zp[sel] * math.sin(t)
            q = cv2.remap(imgs[v_], u.astype(np.float32)[:, None], Yp[sel].astype(np.float32)[:, None], cv2.INTER_LINEAR)[:, 0]
            core = cv2.erode(tmasks[v_], np.ones((5, 5), np.uint8))
            ui, yi = np.clip(np.round(u).astype(int), 0, core.shape[1] - 1), np.clip(np.round(Yp[sel]).astype(int), 0, core.shape[0] - 1)
            w = W[v_, sel] * (0.02 + (core[yi, ui] > 127))  # (rim points: from the frames that see them inside the turban)
            w = w * np.where(pmasks[v_][yi, ui], 0.01, 1.0)  # (not from a frame that sees the plume there)
            cols[sel] += q[:, ::-1] / 255.0 * w[:, None]
            wsum[sel] += w
    cols = cols / np.maximum(wsum, 1e-6)[:, None]
    # points no frame sees squarely (the rim's underside, facing down: a webcam below the head sees it) had no colour
    # (black): the colour of their nearest well-seen points, a little darker (the underside is in shade)
    from scipy.spatial import cKDTree
    seen = wsum > 0.05
    if (~seen).any() and seen.sum() > 10:
        P3 = np.stack([Xp, Yp, Zp], 1)
        dist, idx = cKDTree(P3[seen]).query(P3[~seen], k=6)
        w_ = 1.0 / np.maximum(dist, 0.5)
        cols[~seen] = 0.7 * (cols[seen][idx] * w_[..., None]).sum(1) / w_.sum(1, keepdims=True)
        print(f"colour from neighbours: {int((~seen).sum())} of {len(cols)} corners (no frame sees them squarely)", flush=True)
    # turban or not (the head, the hair, the plume): in the turban's outline in the frames that see it best
    tw = np.zeros(len(verts)); tsum = np.zeros(len(verts))
    for r in range(3):
        k = top3[r]
        for v_ in np.unique(k):
            sel = k == v_
            t = math.radians(angles[v_])
            u = np.clip(np.round(axis + Xp[sel] * math.cos(t) + sign * Zp[sel] * math.sin(t)).astype(int), 0, imgs[v_].shape[1] - 1)
            w = W[v_, sel]
            yi = np.clip(np.round(Yp[sel]).astype(int), 0, imgs[v_].shape[0] - 1)
            tw[sel] += ((tmasks[v_][yi, u] > 127) | pmasks[v_][yi, u]) * w
            tsum[sel] += w
    is_t = tw / np.maximum(tsum, 1e-6) > 0.5
    faces = faces[is_t[faces].all(1)]
    used = np.unique(faces)
    remap = np.full(len(verts), -1); remap[used] = np.arange(len(used))
    faces = remap[faces]
    Xp, Yp, Zp, cols = Xp[used], Yp[used], Zp[used], cols[used]
    print(f"turban surface: {len(used)} of {len(verts)} corners", flush=True)
    # TRELLIS's way round ("z up": x right, y into the picture, z up), centred, about 0.3 across like its models
    s = 0.3 / (2 * half)
    V = np.stack([Xp, Zp * 1.0, -(Yp - Yp.mean())], 1) * s
    V[:, 0] -= 0.0
    # the triangles' winding: normals (by the right-hand rule, as hat_views.py computes them) pointing outwards
    e1, e2 = V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]]
    fn = np.cross(e1, e2)
    if np.mean(np.sum((V[faces].mean(1) - V.mean(0)) * fn, 1)) < 0:
        faces = faces[:, ::-1]
    np.savez_compressed(a.out, vertices=V.astype(np.float32), faces=faces.astype(np.int32),
                        vertex_attrs=np.concatenate([cols, np.zeros((len(cols), 3))], 1).astype(np.float32),
                        axis=axis, sign=sign, angles=np.array(angles), frames=np.array(frames))
    print(f"wrote {a.out}: {len(V)} corners, {len(faces)} faces; turning sign {sign:+.0f}; size x {np.ptp(Xp):.0f} "
          f"y {np.ptp(Yp):.0f} z {np.ptp(Zp):.0f} px (depth / width {np.ptp(Zp) / np.ptp(Xp):.2f})", flush=True)


if __name__ == "__main__":
    main()
