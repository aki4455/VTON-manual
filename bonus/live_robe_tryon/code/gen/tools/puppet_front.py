"""The red robe's front parts for the cut-out renderer (RTV/live_puppet.py), from the garment photo (4096 px high, RGBA,
headless figure, arms hanging): trunk, two red over-sleeves, two lilac sleeves, without turban, hands and shoes.

    ~/miniconda3/envs/rtv/bin/python gen/tools/puppet_front.py
writes gen/red_robe/puppet/front/{trunk,up_l,up_r,low_l,low_r}.png (half the photo's size, all in the same picture
coordinates) and front.json (joints found by DWPose in the photo, in the same coordinates).

The lines (where the hands, shoes and sleeve ends are) were drawn by hand on this photo, in the photo's own pixels.
l / r: the wearer's own left / right (l is on the picture's right side).
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "gen", "red_robe", "puppet", "front")
F = 0.5
# lower edge of the red over-sleeves (the blue trim's lower edge), left to right in the picture
HEM_R = [(556, 1500), (562, 1512), (570, 1530), (585, 1541), (620, 1568), (660, 1583), (700, 1600), (740, 1615), (775, 1623),
         (800, 1635), (815, 1639), (834, 1632)]
HEM_L = [(1424, 1612), (1440, 1636), (1455, 1649), (1480, 1646), (1520, 1638), (1560, 1626), (1600, 1610), (1640, 1590),
         (1670, 1570), (1690, 1551), (1705, 1530)]
CUFF_R = [(590, 2184), (604, 2184), (645, 2187), (688, 2152), (742, 2130)]  # lower edge of the lilac sleeves
CUFF_L = [(1470, 2120), (1500, 2140), (1558, 2182), (1615, 2189)]
CUT_R = [(836, 900), (836, 1480), (835, 1530), (833, 1640)]  # trunk | over-sleeve (shoulder, then the crease)
CUT_L = [(1435, 900), (1435, 1480), (1426, 1560), (1422, 1625)]
EDGE_R = [(789, 1900), (745, 2142), (681, 2367), (631, 2700)]  # the skirt's side where the hands hide it
EDGE_L = [(1437, 1900), (1479, 2121), (1529, 2392), (1575, 2700)]
HAND_R = [(590, 2165), (645, 2175), (690, 2140), (742, 2110), (775, 2170), (784, 2320), (768, 2400), (705, 2385), (640, 2330),
          (600, 2240)]
HAND_L = [(1470, 2100), (1500, 2125), (1560, 2170), (1615, 2180), (1612, 2310), (1570, 2350), (1500, 2385), (1440, 2405),
          (1425, 2320), (1445, 2200)]
# the hem's lower edge above the shoes
SHOE_R = [(600, 3490), (640, 3512), (700, 3545), (747, 3543), (790, 3553), (822, 3575), (855, 3602), (915, 3616), (930, 3616)]
SHOE_L = [(1180, 3612), (1235, 3617), (1302, 3611), (1358, 3583), (1413, 3550), (1469, 3540), (1524, 3536), (1560, 3512), (1600, 3480)]


def line_x(line, ys):
    p = np.array(line, float)
    return np.interp(ys, p[:, 1], p[:, 0])


def line_y(line, xs):
    p = np.array(line, float)
    return np.interp(xs, p[:, 0], p[:, 1], left=1e9, right=1e9)


def poly(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.int32(pts)], 255)
    return m


def load_photo():
    path = [f for f in glob.glob(os.path.join(ROOT, "garments", "Fin4*"))][0]
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    return im[:, :, :3].copy(), im[:, :, 3].copy()


def remove_hand(bgr, alpha, hand, edge, side, ramp=150):
    """The skirt behind a hand: the cloth beside the hand, mirrored at the hand's inner side (the folds are nearly
    vertical), a little darker towards the skirt's side line. Above and below the hand it fades into the photo."""
    h, w = alpha.shape
    ys = np.arange(h)
    ex = line_x(edge, ys)
    m = cv2.dilate(hand, np.ones((31, 31), np.uint8)) > 0
    rows = np.nonzero(m.any(1))[0]
    inner = np.array([np.nonzero(m[y])[0].max() if side < 0 else np.nonzero(m[y])[0].min() for y in rows], float)
    # how far inside the side line the seam lies: the same in every row (the widest the hand needs), so it runs along
    # the folds
    depth_px = np.max(np.abs(inner - ex[rows])) + 12
    xs = np.arange(w)
    src_bgr, src_a = bgr.copy(), alpha.copy()
    for y in range(rows[0] - ramp, rows[-1] + ramp):
        if not edge[0][1] < y < edge[-1][1]:
            continue
        weight = np.clip(min((y - (rows[0] - ramp)) / ramp, ((rows[-1] + ramp) - y) / ramp), 0, 1)
        weight = weight * weight * (3 - 2 * weight)
        xi = ex[y] + depth_px if side < 0 else ex[y] - depth_px
        sel = (xs <= xi) & (xs >= ex[y] - 2) if side < 0 else (xs >= xi) & (xs <= ex[y] + 2)
        x = xs[sel]
        src = np.clip(2 * xi - x, 0, w - 1.001)
        i = src.astype(int)
        f = (src - i)[:, None]
        val = src_bgr[y, i] * (1 - f) + src_bgr[y, i + 1] * f
        depth = np.clip(1 - np.abs(x - ex[y]) / depth_px, 0, 1)
        val = val * (1 - 0.35 * depth[:, None] ** 2)
        ok = (src_a[y, x] > 200) & ~m[y, x]  # the photo's own pixels, usable
        k = np.where(ok, weight, 1.0)[:, None]
        if rows[0] <= y <= rows[-1]:
            k[:] = 1.0
        new = np.clip(val * k + src_bgr[y, x] * (1 - k), 0, 255).astype(np.uint8)
        inside_row = rows[0] <= y <= rows[-1]
        take = np.ones(len(x), bool) if inside_row else src_a[y, x] > 0
        bgr[y, x[take]] = new[take]
        if inside_row:
            alpha[y, x] = 255
        out = xs < ex[y] - 2 if side < 0 else xs > ex[y] + 2
        alpha[y, out & m[y]] = 0
    return bgr, alpha


def main():
    os.makedirs(OUT, exist_ok=True)
    bgr, a = load_photo()
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W]
    a[:900] = 0  # the turban
    # sleeves: their own pictures, taken before the hands are removed
    hem = np.minimum(line_y(HEM_R, np.arange(W)), line_y(HEM_L, np.arange(W)))[None]
    cuff = np.minimum(line_y(CUFF_R, np.arange(W)), line_y(CUFF_L, np.arange(W)))[None]
    cut_r, cut_l = line_x(CUT_R, np.arange(H))[:, None], line_x(CUT_L, np.arange(H))[:, None]
    parts = {}
    up_r = (xx < cut_r) & (yy <= hem) & (yy < 1645) & (xx > 540)
    up_l = (xx > cut_l) & (yy <= hem) & (yy < 1655) & (xx < 1720)
    # At the shoulder the over-sleeves and the trunk overlap (the same pixels in both, the sleeve's edge soft), so no gap
    # opens when the arm turns.
    over = np.interp(yy[:, 0], [0, 1300, 1480, 1520, H], [64, 64, 30, 0, 0])[:, None]
    under = np.interp(yy[:, 0], [0, 1200, 1480, 1560, H], [56, 56, 10, 0, 0])[:, None]
    soft_r = np.clip(1 - (xx - cut_r) / np.maximum(over, 1), 0, 1) * (over > 0)
    soft_l = np.clip(1 - (cut_l - xx) / np.maximum(over, 1), 0, 1) * (over > 0)
    core_r, core_l = up_r.copy(), up_l.copy()  # what belongs to the sleeves alone
    up_r = up_r | ((xx >= cut_r) & (xx < cut_r + over) & (yy < 1520))
    up_l = up_l | ((xx <= cut_l) & (xx > cut_l - over) & (yy < 1520))
    low_r = (xx < 835) & (xx > 570) & (yy > hem) & (yy <= cuff) & (yy > 1500) & (yy < 2200)
    low_l = (xx > 1424) & (xx < 1680) & (yy > hem) & (yy <= cuff) & (yy > 1500) & (yy < 2200)
    # the lilac sleeves end at the gap beside the trunk and skirt
    low_r &= xx < np.interp(yy[:, 0], [1500, 1645, 1700, 1800, 1900, 2000, 2110, 2200], [835, 812, 800, 788, 775, 762, 742, 742])[:, None]
    low_l &= xx > np.interp(yy[:, 0], [1500, 1650, 1700, 1800, 1900, 2000, 2110, 2200], [1424, 1452, 1455, 1462, 1470, 1474, 1474, 1474])[:, None]
    for name, m in (("up_r", up_r), ("up_l", up_l), ("low_r", low_r), ("low_l", low_l)):
        al = np.where(m, a, 0).astype(np.uint8)
        if name in ("up_r", "up_l"):
            own, soft = (core_r, soft_r) if name == "up_r" else (core_l, soft_l)
            al = np.where(own, al, al * soft * soft * (3 - 2 * soft)).astype(np.uint8)
        n, l, st, _ = cv2.connectedComponentsWithStats((al > 100).astype(np.uint8))
        big = 1 + int(np.argmax(st[1:, 4]))
        al = np.where(cv2.dilate((l == big).astype(np.uint8), np.ones((5, 5) if name.startswith("low") else (75, 75), np.uint8)) > 0, al, 0)
        parts[name] = np.dstack([bgr, al.astype(np.uint8)])
    # the trunk: without sleeves, hands, shoes
    tb, ta = bgr.copy(), a.copy()
    keep = ((xx >= cut_r - under) & (xx < cut_r)) | ((xx <= cut_l + under) & (xx > cut_l))
    ta[((core_r | core_l) & ~keep) | low_r | low_l] = 0
    tb, ta = remove_hand(tb, ta, poly(a.shape, HAND_R), EDGE_R, -1)
    tb, ta = remove_hand(tb, ta, poly(a.shape, HAND_L), EDGE_L, 1)
    # what is left of the arms beside the trunk
    left = np.interp(yy[:, 0], [0, 1480, 1530, 1640, 1660, 1680, 1900, 2142, 2367, 2700, 3000, H], [836, 836, 835, 833, 840, 835, 780, 738, 672, 600, 0, 0]) - under[:, 0]
    right = np.interp(yy[:, 0], [0, 1480, 1560, 1625, 1660, 1900, 2121, 2392, 2700, 3000, H], [1435, 1435, 1426, 1422, 1412, 1446, 1486, 1538, 1610, W, W]) + under[:, 0]
    ta[(xx < left[:, None]) | (xx > right[:, None])] = 0
    # shoes
    shoe = np.minimum(line_y(SHOE_R, np.arange(W)), line_y(SHOE_L, np.arange(W)))[None]
    ta[(yy > shoe) & (yy > 3480)] = 0
    ta[3640:] = 0
    n, l, st, _ = cv2.connectedComponentsWithStats((ta > 100).astype(np.uint8))
    big = 1 + int(np.argmax(st[1:, 4]))
    ta = np.where(cv2.dilate((l == big).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, ta, 0).astype(np.uint8)
    # inside fully solid (no pinholes)
    holes = cv2.morphologyEx((ta > 127).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    ta = np.where((holes > 0) & (cv2.erode(holes, np.ones((7, 7), np.uint8)) > 0), 255, ta).astype(np.uint8)
    parts["trunk"] = np.dstack([tb, ta])
    for name, im in parts.items():
        pm = im.astype(np.float32)
        pm[:, :, :3] *= pm[:, :, 3:] / 255
        sm = cv2.resize(pm, None, fx=F, fy=F, interpolation=cv2.INTER_AREA)
        sm[:, :, :3] = sm[:, :, :3] / np.maximum(sm[:, :, 3:], 1e-3) * 255
        cv2.imwrite(os.path.join(OUT, name + ".png"), np.clip(sm, 0, 255).astype(np.uint8))
    joints = json.load(open(os.path.join(OUT, "photo_joints.json")))
    info = {"size": [int(W * F), int(H * F)], "scale": F, "joints": {k: [v[0] * F, v[1] * F] for k, v in joints.items()},
            "hem_r": [[x * F, y * F] for x, y in HEM_R], "hem_l": [[x * F, y * F] for x, y in HEM_L],
            "cuff_r": [[x * F, y * F] for x, y in CUFF_R], "cuff_l": [[x * F, y * F] for x, y in CUFF_L],
            "cut_r": [[x * F, y * F] for x, y in CUT_R], "cut_l": [[x * F, y * F] for x, y in CUT_L]}
    json.dump(info, open(os.path.join(OUT, "front.json"), "w"), indent=1)
    bg = np.array([200, 160, 160])
    view = [(q[:, :, :3] * (q[:, :, 3:] / 255.0) + bg * (1 - q[:, :, 3:] / 255.0)).astype(np.uint8)[900:3720, 480:1760] for q in
            (parts["trunk"], parts["up_r"], parts["low_r"], parts["up_l"], parts["low_l"])]
    cv2.imwrite(os.path.join(OUT, "view.jpg"), cv2.resize(np.concatenate(view, 1), None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main()
