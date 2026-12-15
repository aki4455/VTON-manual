"""Cuts the robe's TRUNK (collar, chest, belt, skirt; no sleeves, no head, no hands) out of the turn video (task 5), one
picture every 7.5 degrees of turn, for the live puppet (task 6). Twice as many as gen/tools/puppet_views.py's 24 (every
15 degrees), from a video made for it: one slow turn on a plain wall, with stops.

TURN as puppet_views.py: 0 = facing the camera, + = HER LEFT side comes to the front, 180 = the back.

The new video has the old video's framing (its start picture was made from it): belt's upper edge on row ~501,
shoulders on row ~394, the same trunk. So puppet_views.py's hand-made geometry is used, fitted to this video:
  - the trunk's outline above the belt: its body shape BODY (silhouette(); on the near arm's side with the armhole,
    trunk_edge()), made wider and deeper for this video (fit_scale(): from the rows where both edges are seen), around
    the trunk's middle;
  - the sleeve is cut off at that armhole, and where an arm lies in front of the trunk the cloth is painted in
    (paint(): the velvet's broad light from around it, the skirt's folds carried up from below the hand, grain).
What its hand marks gave per frame is found in the frames here: the trunk's middle from its seen edges (else from
DWPose's hips or the skirt's middle), the belt's rows by its yellow, the collar's upper edge (the step from smooth skin
or hair to the collar's small checks), the arms from DWPose (pose_frames.py) and the sleeves' lilac, their beige
pattern and the hands' skin colour, the skirt's outline and the hem from the person's outline and the robe's colours,
the hem band's upper edge from its gold. Every view comes from the frame whose MEASURED turn (turn_flow.py) is
nearest, from the pass (arms apart / arms down) in which the arms hide less of the trunk, but neighbours stay in the
same pass unless the other one hides clearly less (choose_passes()).

usage: ~/miniconda3/envs/rtv/bin/python turn_views.py --out <views dir> [--passes apart,down] [--only 90,97.5] [--step 7.5]
       [--frames: only print the frames each pass may give, for pose_frames.py]
writes <out>/turn_+097.5.png ... (BGRA, twice the frame's size), views.json (for gen/tools/puppet_views_bake.py --views),
sheet.jpg, and check/<view>.jpg (the frame with what was found drawn on it)
"""
import argparse
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter1d, median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
TV = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TV, "..", "..", "tools"))
sys.path.insert(0, HERE)
import puppet_views as pv  # noqa: E402
import clip_check as cc    # noqa: E402
import match_look as ml    # noqa: E402

YB, SHOULDER = pv.YB, pv.SHOULDER          # the old video's rows (the belt's upper edge, the shoulders)
COLLAR = 343.4                             # the collar's top as in the old views (their collar_top 34.8 = frame row 343.4)
FIT = ("belt_top", "belt_bottom", "hem_band_top", "hem_bottom")   # rows smoothed over the turn (see smooth_rows)
Y0, Y1 = 300, 990                          # the rows kept (frame pixels)
HALF = 170                                 # half the width kept around the belt's middle
UP_R = 34.0                                # the over-sleeve's half width at the shoulder (frame pixels)
R_SHO, R_ELB, R_WRI, L_SHO, L_ELB, L_WRI = 2, 3, 4, 5, 6, 7


def frame(pdir, i):
    return cv2.imread(os.path.join(pdir, "frames", f"{i:04d}.png"))


def seg(px, py, a, b):
    """Distance of the pixels to the segment a-b, and where along it they are (0..1)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / max(d @ d, 1e-6), 0, 1)
    return np.hypot(px - a[0] - t * d[0], py - a[1] - t * d[1]), t


def colours(lab):
    """Masks by colour (Lab as puppet_views.to_lab: L 0..100)."""
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    c, hue = np.hypot(A, B), np.degrees(np.arctan2(B, A))
    m = cv2.blur(L, (5, 5))
    red, gold = pv.robe_colours(lab)
    return dict(red=red, gold=gold,
                sleeve=((c < 16) & (L > 15) | (A < 12) & (B > 5) & (B < 27) & (c < 28) & (L > 38) & (hue > 50) & (hue < 95))
                & ~((B > 24) & (c > 24)) & ~((A > 16) & (hue < 48)),                   # the long sleeves (lilac, beige pattern)
                skin=(L > 30) & (A > 7) & (A < 19) & (B > 10) & (B < 28) & (hue > 40) & (hue < 72),
                hair=(L < 22) & (c < 16),
                yellow=(A < 17) & (B > 16),                                            # the belt (and the collar)
                # the collar's small checks (yellow-olive, grey-blue) and the robe's red and gold below it
                garment=(L > 24) & (L < 78) & ((((hue > 66) & (hue < 112)) | (hue < -60)) & (c > 4) | (A > 18) & (c > 18) & (hue < 70)),
                tex=np.sqrt(np.maximum(cv2.blur(L * L, (5, 5)) - m * m, 0)))            # small-scale texture


SCALE = dict(width=1.0, depth=1.0)          # the body shape's size in this video (fit_scale): across, front to back


def silhouette(t, y):
    """puppet_views.silhouette with the body shape's width and depth scaled for this video."""
    a, b, z = [np.interp(y, pv.BODY[:, 0], pv.BODY[:, k]) for k in (1, 2, 3)]
    c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
    half = pv.SIZE * np.hypot(SCALE["width"] * a * c, SCALE["depth"] * b * s)
    return -SCALE["depth"] * z * s - half, -SCALE["depth"] * z * s + half


pv.silhouette = silhouette                     # (trunk_edge uses it too)


def body_outline(t, rows):
    """puppet_views.py's trunk outline above the belt (from the belt's middle), scaled: left and right X for the rows."""
    sl, sr = silhouette(t, rows)
    side = pv.arm_side(t)
    if side:
        e = pv.trunk_edge(t, rows)
        sl, sr = (e, sr) if side < 0 else (sl, e)
    return sl, sr


EDGE_ROWS = np.arange(420, 501, 4)


def usable_rows(t):
    """Which EDGE_ROWS show the trunk's own edges: from the front and back the wide over-sleeves touch its sides down
    to about row 488; from the side they hang in front of it or behind it."""
    return (EDGE_ROWS >= 488) | (abs(np.sin(np.radians(t))) > 0.7)


def person_of(img):
    """clip_check.person_mask, but a gap of wall the arm closes off (more than 300 pixels) stays wall."""
    h, w = img.shape[:2]
    im = img[..., ::-1].astype(np.float32)
    full = cc.person_mask(im, cc.fit_wall(im, cc.wall_zone(h, w)))
    d = im - cc.fit_wall(im, cc.wall_zone(h, w))
    bright = d.mean(2)
    m = (np.abs(d - bright[..., None]).max(2) > 16) | (np.abs(bright) > 40)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
    holes = full & ~m
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
    big = np.isin(lab, 1 + np.nonzero(st[1:, cv2.CC_STAT_AREA] > 300)[0])
    return full & ~big


def look(img, t, pose, x_guess):
    """What is measured in a frame before cutting: the person, colours, arms, and the trunk's outline where no arm or
    sleeve is next to it (rows EDGE_ROWS: left, right; nan where hidden), DWPose's hips, the skirt's middle."""
    h, w = img.shape[:2]
    lab = pv.to_lab(img)
    col = colours(lab)
    person = person_of(img)
    upper, lowers, hands, sleeves = arm_zones(pose, t, (h, w))
    # an arm counts where it is seen (a third of its place has the sleeves' or skin's colours; from the side the far
    # arm is behind her and DWPose only guesses it); then also the sleeve's beige pattern, and gaps up to about 20
    # pixels in it closed; a hand with its whole outline
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(B, A))
    skinish = (A > 5) & (A < 24) & (hue > 38) & (hue < 78) & (L > 18) & (np.hypot(A, B) > 8)
    looks = col["sleeve"] | col["skin"]
    arm, lower = np.zeros((h, w), bool), np.zeros((h, w), bool)
    for z in lowers:
        zp = z & person
        if zp.sum() and (zp & looks).sum() / zp.sum() >= 0.3:
            arm |= zp & (looks | skinish)
            lower |= z
    arm = cv2.morphologyEx(arm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    arm = (cv2.morphologyEx(arm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0) & lower
    for hm in hands:
        hp = hm & person
        if hp.sum() and (hp & skinish).sum() / hp.sum() >= 0.3:
            arm |= hp
            lower |= hm
    arm = cv2.dilate(arm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    hidden = sleeves | upper | (cv2.dilate(lower.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    edges = []
    for y in EDGE_ROWS:
        xs = np.nonzero(person[y])[0]
        runs = [r for r in np.split(xs, np.nonzero(np.diff(xs) > 2)[0] + 1) if len(r) > 20]
        if not runs:
            edges.append((np.nan, np.nan))
            continue
        r = min(runs, key=lambda r: 0 if r[0] <= x_guess <= r[-1] else min(abs(r[0] - x_guess), abs(r[-1] - x_guess)) + 1000)
        le = float(r[0]) if not hidden[y, max(r[0] - 3, 0):r[0] + 4].any() else np.nan
        ri = float(r[-1] + 1) if not hidden[y, r[-1] - 3:r[-1] + 4].any() else np.nan
        edges.append((le, ri))
    b = pose["body"] if pose else [None] * 18
    hips = [b[k][0] for k in (8, 11) if b[k]]
    skirt = []
    for y in range(660, 761, 10):
        xs = np.nonzero(person[y])[0]
        runs = [r for r in np.split(xs, np.nonzero(np.diff(xs) > 2)[0] + 1) if len(r) > 40]
        if runs:
            r = min(runs, key=lambda r: abs((r[0] + r[-1]) / 2 - x_guess))
            skirt.append((r[0] + r[-1] + 1) / 2)
    return dict(lab=lab, col=col, person=person, upper=upper, arm=arm, edges=np.array(edges),
                hips=float(np.mean(hips)) if hips else np.nan, skirt=float(np.median(skirt)) if skirt else np.nan)


def fit_scale(seen):
    """The body shape's width and depth for this video, from the rows where both edges of the trunk were seen:
    half width^2 = (width a cos t)^2 + (depth b sin t)^2 (puppet_views' BODY a, b)."""
    A, y2 = [], []
    for t, e in seen:
        c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
        for row, (le, ri), use in zip(EDGE_ROWS, e, usable_rows(t)):
            if use and np.isfinite(le) and np.isfinite(ri):
                a, b = [np.interp(row, pv.BODY[:, 0], pv.BODY[:, k]) for k in (1, 2)]
                if abs((ri - le) / 2 / (pv.SIZE * np.hypot(a * c, b * s)) - 1) > 0.3:
                    continue                    # not the trunk (an arm, a sleeve next to it)
                A.append([(pv.SIZE * a * c) ** 2, (pv.SIZE * b * s) ** 2])
                y2.append(((ri - le) / 2) ** 2)
    A, y2 = np.array(A), np.array(y2)
    keep = np.ones(len(y2), bool)
    for _ in range(3):
        k, *_ = np.linalg.lstsq(A[keep], y2[keep], rcond=None)
        res = np.abs(np.sqrt(np.maximum(A @ k, 1)) - np.sqrt(y2))
        keep = res < 3 * np.median(res[keep]) + 1
    return float(np.sqrt(max(k[0], 0.25))), float(np.sqrt(max(k[1], 0.25))), int(keep.sum()), round(float(np.median(res[keep])), 2)


def middle_from_edges(t, edges):
    """The belt's middle from the trunk's seen edges and the (scaled) body shape: one guess per seen edge; their
    median, and how many there were."""
    sl, sr = silhouette(t, EDGE_ROWS.astype(float))
    use = usable_rows(t)
    g = np.r_[(edges[:, 0] - sl)[use], (edges[:, 1] - sr)[use]]
    g = g[np.isfinite(g)]
    if len(g):
        g = g[np.abs(g - np.median(g)) < 6]       # (an edge that is a sleeve's)
    return (float(np.median(g)), len(g), float(np.median(np.abs(g - np.median(g))))) if len(g) else (np.nan, 0, np.nan)


def belt_rows(col, hide, mid, width):
    """The belt's upper and lower row: the longest run of rows near YB where most of the trunk's middle (no arm) is
    yellow (the belt is light gold at the front, olive gold at the back; the cloth around it is red)."""
    half = int(0.46 * (width if np.isfinite(width) else 110))
    a, b = int(mid) - half, int(mid) + half + 1
    rows = np.arange(int(YB) - 12, int(YB) + 33)
    use = ~hide[rows, a:b]
    share = np.where(use.sum(1) >= 10, (col["yellow"][rows, a:b] & use).sum(1) / np.maximum(use.sum(1), 1), 0)
    on = np.r_[False, share > 0.5, False]
    starts, ends = np.nonzero(np.diff(on.astype(int)) == 1)[0], np.nonzero(np.diff(on.astype(int)) == -1)[0]
    if not len(starts) or (ends - starts).max() < 6:
        return float(YB), float(YB + 20)
    k = int(np.argmax(ends - starts))
    return float(rows[starts[k]]), float(rows[ends[k] - 1] + 1)


def collar_line(col, x_lo, x_hi):
    """The collar's upper edge in the columns x_lo..x_hi (frame rows, nan: not found): going down, the step from the
    neck (skin, hair, wall) to the collar's small checks (or the robe's red and gold)."""
    g = cv2.blur(col["garment"].astype(np.float32), (5, 3))
    w = g.shape[1]
    top = np.full(w, np.nan)
    for x in range(max(x_lo, 0), min(x_hi, w - 1) + 1):
        a = g[300:400, x]
        s = np.array([a[y:y + 8].mean() - a[y - 8:y].mean() for y in range(26, 78)])
        if s.max() > 0.35:
            top[x] = 326 + int(np.argmax(s))
    ok = np.nonzero(np.isfinite(top))[0]
    if len(ok) > 8:
        top[ok] = gaussian_filter1d(median_filter(top[ok], 15, mode="nearest"), 2.0, mode="nearest")
    return top


def arm_zones(pose, t, shape):
    """From DWPose: the over-sleeve of the arm in front of the trunk (it is robe-coloured: only its place tells it from
    the trunk; from 50 to 145 degrees of turn, where the near arm lies over the trunk's side: up to 145 because her arms
    are a little apart, from 150 on her near over-sleeve hangs beside the trunk); for each arm where its lower arm and hand can be, and each hand's outline (their
    colours tell whether they are seen: look()); both over-sleeves, wide."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    b = pose["body"] if pose else [None] * 18
    upper = np.zeros((h, w), bool)
    if 50 <= abs(t) <= 145:
        sho, elb = (L_SHO, L_ELB) if np.sin(np.radians(t)) > 0 else (R_SHO, R_ELB)
        if b[sho] and b[elb]:
            S, E = np.array(b[sho]), np.array(b[elb])
            d, k = seg(xx, yy, S + (E - S) * 0.12, E)
            upper = d < UP_R - 6 * k
    lowers = []
    for sho, elb, wri in ((R_SHO, R_ELB, R_WRI), (L_SHO, L_ELB, L_WRI)):
        if not b[elb]:
            continue
        E = np.array(b[elb])
        if b[wri]:
            W_ = np.array(b[wri])
        elif b[sho]:                                  # no wrist: the forearm goes on as the upper arm
            W_ = E + (E - np.array(b[sho])) * 0.9
        else:
            continue
        z = seg(xx, yy, E, W_)[0] < 34
        z |= seg(xx, yy, W_, W_ + (W_ - E) / max(np.linalg.norm(W_ - E), 1) * 34)[0] < 34
        lowers.append(z)
    hands = []
    for hd in (pose or {}).get("hands", []):
        pts = np.array([p for p in hd if p], np.float32)
        if len(pts) >= 5:
            m = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(pts.astype(np.int32)), 1)
            hands.append(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0)
    every = np.zeros((h, w), bool)
    for sho, elb in ((R_SHO, R_ELB), (L_SHO, L_ELB)):
        if b[sho] and b[elb]:
            S, E = np.array(b[sho]), np.array(b[elb])
            d, k = seg(xx, yy, S, E)
            every |= d < UP_R + 8 - 6 * k
    return upper, lowers, hands, every


def edges_known(mask, bad, y0, y1, pick_x):
    """Left and right edge of mask's run nearest pick_x in rows y0..y1-1; an edge next to `bad` (an arm, a hand) is not
    known there and is taken from the rows around it. Smooth."""
    n = y1 - y0
    left, right = np.full(n, np.nan), np.full(n, np.nan)
    for k, y in enumerate(range(y0, y1)):
        xs = np.nonzero(mask[y])[0]
        if len(xs) < 10:
            continue
        runs = np.split(xs, np.nonzero(np.diff(xs) > 2)[0] + 1)
        r = min(runs, key=lambda r: 0 if r[0] <= pick_x <= r[-1] else min(abs(r[0] - pick_x), abs(r[-1] - pick_x)) + 1000)
        if not bad[y, max(r[0] - 3, 0):r[0]].any():
            left[k] = r[0]
        if not bad[y, r[-1] + 1:r[-1] + 4].any():
            right[k] = r[-1] + 1
    i = np.arange(n)
    for e in (left, right):
        ok = np.isfinite(e)
        if ok.sum() < 5:
            return None
        e[:] = np.interp(i, i[ok], e[ok])
        e[:] = gaussian_filter1d(median_filter(e, 15, mode="nearest"), 3.0, mode="nearest")
    return left, right


def trunk(img, t, seen, mid):
    """The trunk in a frame: soft mask, what the arms hide of it, rows found. Frame pixels. seen: look()."""
    h, w = img.shape[:2]
    lab, col, person, upper, arm = seen["lab"], seen["col"], seen["person"], seen["upper"], seen["arm"]
    yy = np.mgrid[0:h, 0:w][0].astype(np.float32)
    xs = np.arange(w)
    width = float(np.nanmedian(seen["edges"][-3:, 1] - seen["edges"][-3:, 0])) if np.isfinite(seen["edges"][-3:]).all(1).any() else np.nan
    b_top, b_bottom = belt_rows(col, arm | upper, mid, width)
    # ---- above the belt: the body shape (and the armhole on the near arm's side), on the belt's middle
    rows = np.arange(320, int(YB) + 33, dtype=float)
    sl, sr = body_outline(t, rows)
    shape = np.zeros((h, w), bool)
    for y, a, b in zip(rows.astype(int), sl, sr):
        shape[y, int(np.ceil(mid + a)):int(np.floor(mid + b)) + 1] = True
    shape[:int(YB) + 31] &= person[:int(YB) + 31]
    # ---- the collar's upper edge
    neck = np.nonzero(shape[338])[0]
    top = collar_line(col, int(neck[0]) - 6, int(neck[-1]) + 6) if len(neck) else np.full(w, np.nan)
    if np.isfinite(top).sum() < 8:
        top[:] = 343.0
    ok = np.isfinite(top)
    top = np.interp(xs, xs[ok], top[ok])
    shape &= yy >= np.ceil(top)[None]
    # ---- the hem: the robe's lowest row per column (over the front opening: as its neighbours)
    hem = pv.hem_line(img, {})
    hx = np.nonzero(np.isfinite(hem))[0]
    full = np.interp(xs, hx, hem[hx])
    med = median_filter(full, 41, mode="nearest")
    full = np.where(full < med - 12, med, full)
    below = yy > full[None] + pv.TRIM
    # ---- below the belt: the skirt's own outline (the person without arms and hands; low down only the robe's
    # colours: no shadow on the floor, no shoes)
    L, c = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    robe = person & np.where(yy > 760, col["red"] | col["gold"] | (c > 7) | (L < 28), True)
    skirt = binary_fill_holes(pv.biggest(robe & ~below | (arm & person))) & ~below
    y_a, y_b = int(YB) + 10, int(np.nanmax(full)) + 4
    e = edges_known(skirt & ~arm, arm, y_a, y_b, mid)
    if e is not None:
        left, right = e
        y_low = 690                                          # below every hand
        if y_b > y_low + 2:
            k_low = y_low - y_a
            for edge, start, sign in ((left, mid + sl[y_a - 320], -1), (right, mid + sr[y_a - 320], 1)):
                line = start + (edge[k_low] - start) * np.arange(k_low + 1) / k_low
                over = sign * (edge[:k_low + 1] - line) > 8
                edge[:k_low + 1] = np.where(over, line + sign * 8, edge[:k_low + 1])
        for k, y in enumerate(range(y_a, y_b)):
            if y < YB + 31:                                   # from the body shape's outline into the skirt's own
                f = (y - y_a) / (YB + 31 - y_a)
                a = (sl[y - 320] + mid) * (1 - f) + left[k] * f
                b = (sr[y - 320] + mid) * (1 - f) + right[k] * f
            else:
                a, b = left[k], right[k]
            shape[y] = False
            shape[y, int(np.ceil(a)):int(np.floor(b))] = True
    shape &= ~below & (skirt | (yy < YB + 31))
    shape = binary_fill_holes(pv.biggest(shape))
    cover = binary_fill_holes(cv2.morphologyEx((shape & (upper | arm)).astype(np.uint8), cv2.MORPH_CLOSE,
                                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0) & shape
    soft = np.clip(cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 0.8), 0, 1)
    return dict(alpha=soft, shape=shape, cover=cover, hem=full, top=top, mid=mid, width=width, belt=(b_top, b_bottom),
                col=col, lab=lab, upper=upper, arm=arm)


def paint(img, r, seed=0):
    """The picture with the parts the arms hide painted as velvet (log brightness in layers, frame pixels):
      - the broad light (wider than about 18 pixels): carried across smoothly from the velvet around;
      - below the belt the skirt's folds: carried straight up from the first velvet below the hidden part, weaker
        toward the belt (the folds start there) and with the distance;
      - grain as strong as the velvet's own; the colour the velvet's own for that brightness.
    Above the belt (bodice, yoke and belt under the arm) plain velvet with grain, as puppet_views.py's "fill"."""
    h, w = img.shape[:2]
    cover = (cv2.dilate(r["cover"].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0) & r["shape"]
    if not cover.any():
        return img.astype(np.float32)
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    red, _ = ml.classes(lab, np.full((h, w), 255, np.uint8), "new")
    near = cv2.dilate(cover.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    known = r["shape"] & (red > 0.6) & ~near
    if known.sum() < 500:
        return img.astype(np.float32)
    k = known.astype(np.float32)
    lg = np.log(np.maximum(lab[..., 0], 0.5))

    def mb(x, sx, sy=None):
        sy = sy or sx
        return cv2.GaussianBlur(x * k, (0, 0), sx, sigmaY=sy) / np.maximum(cv2.GaussianBlur(k, (0, 0), sx, sigmaY=sy), 1e-3)

    b18, b15 = mb(lg, 18), mb(lg, 1.5)
    broad = cv2.GaussianBlur(pv.push_pull(np.dstack([b18] * 3), k)[..., 0], (0, 0), 6)
    # the folds, carried up column by column (from velvet at least 4 rows under the belt)
    fv = mb(b15 - b18, 0.7, 5)
    yy = np.arange(h)
    folds = np.zeros((h, w), np.float32)
    ys, xs = np.nonzero(cover)
    low_belt = r["belt"][1] + 4
    for x in np.unique(xs):
        rows_h = ys[xs == x]
        kr = np.nonzero(known[:, x] & (yy > low_belt))[0]
        if not len(kr):
            continue
        j = np.searchsorted(kr, rows_h)
        ok = j < len(kr)
        src = kr[np.minimum(j, len(kr) - 1)]
        folds[rows_h, x] = np.where(ok, fv[src, x] * np.exp(-np.maximum(src - rows_h, 0) / 300.0), 0)
    folds *= pv.smoothstep((yy[:, None] - (low_belt + 2)) / 70.0).astype(np.float32)
    # grain: as strong as the velvet's usual grain (the median, so deep shadows and fold edges do not count)
    fine = (lg - b15)[known & (lab[..., 0] > 8)]
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 0.8)
    g *= 1.4826 * float(np.median(np.abs(fine))) / max(float(g.std()), 1e-6)
    Lf = np.clip(np.exp(broad + folds + g), 0.5, 95)
    # the colour by brightness, the velvet's own
    kl = lab[known]
    bins = np.arange(0, 101, 2.0)
    which = np.digitize(kl[:, 0], bins)
    mids, am, bm = [], [], []
    for b_ in np.unique(which):
        q = which == b_
        if q.sum() > 40:
            mids.append(float(np.median(kl[q, 0])))
            am.append(float(np.median(kl[q, 1])))
            bm.append(float(np.median(kl[q, 2])))
    filled = np.dstack([Lf, np.interp(Lf, mids, am), np.interp(Lf, mids, bm)]).astype(np.float32)
    filled = np.clip(cv2.cvtColor(filled, cv2.COLOR_LAB2BGR) * 255, 0, 255)
    wgt = cv2.GaussianBlur(cover.astype(np.float32), (0, 0), 1.5)[..., None]
    return img.astype(np.float32) * (1 - wgt) + filled * wgt


def key_rows(r):
    """The rows puppet_views_bake.py needs (frame pixels)."""
    shape, mid = r["shape"], r["mid"]
    xs = np.nonzero(shape[int(YB) + 60])[0]
    inner = slice(int(xs[0] + 0.2 * (xs[-1] - xs[0])), int(xs[-1] - 0.2 * (xs[-1] - xs[0])) + 1)
    hem_bottom = float(np.percentile(r["hem"][inner], 80)) + pv.TRIM
    # the hem band's upper edge: its first gold line (going down the red skirt, the first 3 rows where a fifth of the
    # trunk's middle is gold; the front opening's gold trims are less)
    gold = r["col"]["gold"] & ~r["arm"]
    m = int(round(mid))
    k0 = int(YB) + 250
    share = np.array([gold[y, m - 45:m + 46].mean() for y in range(k0, int(hem_bottom))])
    run = np.convolve((share >= 0.2).astype(float), np.ones(3), "valid")
    first = np.nonzero(run >= 3)[0]
    band = float(k0 + first[0]) if len(first) else float("nan")
    return dict(collar_top=COLLAR, mid_shoulder=float(SHOULDER), belt_top=r["belt"][0], belt_bottom=r["belt"][1],
                hem_band_top=band, hem_bottom=hem_bottom)


def check_picture(img, r, rows, pose, t):
    """The frame with what was found: outline (green), painted-in parts (magenta), collar edge (yellow), belt rows
    (cyan), band top and hem (blue), arm points (white)."""
    out = img.copy()
    m = r["cover"]
    out[m] = (0.5 * out[m] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    cnt, _ = cv2.findContours(r["shape"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnt, -1, (0, 255, 0), 1)
    x0, x1 = int(r["mid"]) - 110, int(r["mid"]) + 110
    pts = np.stack([np.arange(x0, x1), r["top"][x0:x1]], 1).astype(np.int32)
    cv2.polylines(out, [pts], False, (0, 255, 255), 1)
    for key, colr in (("belt_top", (255, 255, 0)), ("belt_bottom", (255, 255, 0)), ("hem_band_top", (255, 0, 0)), ("hem_bottom", (255, 0, 0))):
        y = int(round(rows[key]))
        cv2.line(out, (x0, y), (x0 + 20, y), colr, 1)
        cv2.line(out, (x1 - 20, y), (x1, y), colr, 1)
    if np.isfinite(r["width"]):
        cv2.line(out, (int(r["mid"] - r["width"] / 2), int(r["belt"][0]) - 3), (int(r["mid"] + r["width"] / 2), int(r["belt"][0]) - 3), (255, 255, 0), 1)
    cv2.line(out, (int(r["mid"]), int(r["belt"][0]) - 8), (int(r["mid"]), int(r["belt"][0]) + 2), (255, 255, 0), 1)
    if pose:
        for p in pose["body"][2:8]:
            if p:
                cv2.circle(out, (int(p[0]), int(p[1])), 3, (255, 255, 255), -1)
    out = out[Y0 - 10:Y1, int(r["mid"]) - HALF:int(r["mid"]) + HALF]
    cv2.putText(out, f"{t:+.1f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return out


def smooth_rows(views):
    """The belt's, the band's and the hem's rows change slowly with the turn (she does not move up or down; the hem is
    higher from the side): every one is fitted with cos/sin of the turn and twice the turn, without outliers. The seen
    rows are kept as <name>_seen."""
    t = np.radians([v["turn"] for v in views])
    A = np.stack([np.ones_like(t), np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t)], 1)
    out = {}
    for key in FIT:
        y = np.array([v.get(key + "_seen", v[key]) for v in views], float)
        keep = np.isfinite(y)
        for _ in range(4):
            k, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
            res = np.abs(y - A @ k)
            mad = np.median(res[keep]) + 0.5
            keep = np.isfinite(y) & (res < 3.5 * mad)
        fit = A @ k
        for v, yi, fi, ki in zip(views, y, fit, keep):
            v[key + "_seen"] = None if not np.isfinite(yi) else round(float(yi), 1)
            v[key] = round(float(fi), 1)
        out[key] = dict(outliers=[v["turn"] for v, ki in zip(views, keep) if not ki],
                        largest_change=round(float(np.nanmax(np.abs(np.where(keep, y - fit, np.nan)))), 1))
    return out


def pick(measured, t, skip):
    """The frame of each pass whose measured turn is nearest to t (at a stop: its middle frame)."""
    out = []
    for name, m in measured.items():
        d = np.abs(((m - t) + 180) % 360 - 180)
        d[:skip.get(name, 0)] = 999
        best = np.nonzero(d <= d.min() + 1e-6)[0]
        out.append((name, int(best[len(best) // 2]), float(d.min())))
    return out


def choose_passes(shares, penalty=0.03):
    """Which pass each angle is cut from: as little of the trunk hidden by the arms as possible, but neighbours from the
    same pass (its frames follow each other, so the skirt's folds match) unless the other pass hides more than
    `penalty` (a share of the trunk) less. shares: {turn: {pass: share hidden}}. Best path around the whole circle
    (dynamic programming, every start pass tried)."""
    ts = sorted(shares, key=lambda t: t % 360)
    names = sorted({n for d in shares.values() for n in d})
    inf = float("inf")
    cost_of = lambda t, n: shares[t].get(n, inf)
    best = (inf, None)
    for start in names:
        cost = {n: cost_of(ts[0], n) if n == start else inf for n in names}
        back = []
        for t in ts[1:]:
            new, ptr = {}, {}
            for n in names:
                prev = min(names, key=lambda m: cost[m] + (penalty if m != n else 0))
                new[n] = cost[prev] + (penalty if prev != n else 0) + cost_of(t, n)
                ptr[n] = prev
            back.append(ptr)
            cost = new
        end = min(names, key=lambda n: cost[n] + (penalty if n != start else 0))
        total = cost[end] + (penalty if end != start else 0)
        if total < best[0]:
            path = [end]
            for ptr in reversed(back):
                path.append(ptr[path[-1]])
            best = (total, path[::-1])
    return dict(zip(ts, best[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", default="apart,down")
    ap.add_argument("--step", type=float, default=7.5)
    ap.add_argument("--only")
    ap.add_argument("--frames", action="store_true", help="only print the frames each pass may give (for pose_frames.py)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "check"), exist_ok=True)
    names = a.passes.split(",")
    pdirs = {n: os.path.join(TV, "passes", n) for n in names}
    tm = {n: json.load(open(os.path.join(pdirs[n], "turn_measured.json"))) for n in names}
    measured = {n: np.array(tm[n]["turn"]) for n in names}
    skip = {"down": 30}       # its first second: the arms are being lowered
    if a.frames:
        every = [k * a.step for k in range(int(round(360 / a.step)))]
        for n in names:
            print(n, " ".join(str(i) for i in sorted({i for t in every for name, i, _ in pick(measured, t, skip) if name == n})))
        return
    poses = {n: json.load(open(os.path.join(pdirs[n], "poses.json"))) for n in names}
    x_guess = float(np.median([tm[n]["centre"] for n in names]))
    angles = [k * a.step for k in range(int(round(360 / a.step)))]
    angles = [t - 360 if t > 180 else t for t in angles]
    if a.only:
        angles = [float(x) for x in a.only.split(",")]
    views, tiles = [], []
    old = os.path.join(a.out, "views.json")
    if a.only and os.path.exists(old):        # only some views made again: the others stay
        views = [v for v in json.load(open(old))["views"] if v["turn"] not in angles]
    # 1. both passes' frames for every angle (all angles: the body shape's size is fitted on all of them)
    every = [k * a.step for k in range(int(round(360 / a.step)))]
    every = [t - 360 if t > 180 else t for t in every]
    cand = {}
    for t in sorted(set(every) | set(angles)):
        for name, i, err in pick(measured, t, skip):
            sn = look(frame(pdirs[name], i), t, poses[name].get(str(i)), x_guess)
            cand.setdefault(t, []).append(dict(name=name, i=i, err=err, edges=sn["edges"], hips=sn["hips"], skirt=sn["skirt"]))
    # 2. the body shape's size in this video
    SCALE["width"], SCALE["depth"], n_rows, res = fit_scale([(t, c["edges"]) for t, cs in cand.items() for c in cs])
    print(f"body shape scaled: width x{SCALE['width']:.3f}, depth x{SCALE['depth']:.3f} ({n_rows} rows with both edges seen, "
          f"usual miss {res} px)", flush=True)
    # 3. the belt's middle: from the seen edges; where an arm hides them, from DWPose's hips and the skirt's middle
    # (each with its usual distance to the middle where both were seen)
    for t, cs in cand.items():
        for c in cs:
            c["mid"], c["n_edges"], c["spread"] = middle_from_edges(t, c["edges"])
    good = [c for cs in cand.values() for c in cs if c["n_edges"] >= 6 and c["spread"] < 3]
    off_hips = float(np.nanmedian([c["hips"] - c["mid"] for c in good]))
    off_skirt = float(np.nanmedian([c["skirt"] - c["mid"] for c in good]))
    spread = lambda k, off: float(np.nanmedian([abs(c[k] - off - c["mid"]) for c in good]))
    print(f"belt middle from the seen edges in {len(good)} of {sum(len(cs) for cs in cand.values())} frames; elsewhere from "
          f"hips - {off_hips:.1f} (usual miss {spread('hips', off_hips):.1f} px) and skirt - {off_skirt:.1f} "
          f"(usual miss {spread('skirt', off_skirt):.1f} px)", flush=True)
    for t, cs in cand.items():
        for c in cs:
            from_skirt = c["skirt"] - off_skirt if np.isfinite(c["skirt"]) else c["hips"] - off_hips
            if c["n_edges"] < 10 and abs(c["mid"] - from_skirt) > 8:
                c["n_edges"] = 0                    # a few edges that do not agree with the skirt: an arm's
            if not (c["n_edges"] >= 3 and c["spread"] < 4):
                c["how"] = "skirt" if np.isfinite(c["skirt"]) else "hips"
                c["mid"] = c["skirt"] - off_skirt if np.isfinite(c["skirt"]) else c["hips"] - off_hips
            else:
                c["how"] = f"{c['n_edges']} seen edges"
    # 4. how much of the trunk the arms hide in each candidate; the pass of each angle (choose_passes)
    shares = {}
    for t, cs in cand.items():
        if t not in every:
            continue
        for c in cs:
            img = frame(pdirs[c["name"]], c["i"])
            r = trunk(img, t, look(img, t, poses[c["name"]].get(str(c["i"])), x_guess), c["mid"])
            c["share"] = float(r["cover"].sum() / max(r["shape"].sum(), 1))
            shares.setdefault(t, {})[c["name"]] = c["share"]
    chosen = choose_passes(shares)
    order = sorted(chosen, key=lambda t: t % 360)
    switches = sum(chosen[order[k]] != chosen[order[k - 1]] for k in range(len(order)))
    extra = sum(shares[t][chosen[t]] - min(shares[t].values()) for t in order)
    print(f"passes chosen: {switches} changes of pass around the turn; painted {extra / len(order) * 100:.2f}% of the "
          f"trunk more on average than always taking the pass that hides less", flush=True)
    # 5. the cut
    for t in angles:
        c = next((c for c in cand[t] if c["name"] == chosen.get(t)), None) or min(cand[t], key=lambda c: c.get("share", 1))
        pose = poses[c["name"]].get(str(c["i"]))
        img = frame(pdirs[c["name"]], c["i"])
        r = trunk(img, t, look(img, t, pose, x_guess), c["mid"])
        share = float(r["cover"].sum() / max(r["shape"].sum(), 1))
        name, i, err, how = c["name"], c["i"], c["err"], c["how"]
        pic = paint(img, r, seed=int(round(abs(t) * 2)) + 7)
        rows = key_rows(r)
        x0 = int(round(r["mid"])) - HALF
        mx, my = np.meshgrid((np.arange(4 * HALF) + 0.5) / 2 - 0.5 + x0, (np.arange(2 * (Y1 - Y0)) + 0.5) / 2 - 0.5 + Y0)
        bgr = np.clip(pv.sample(pic, mx, my), 0, 255)
        alpha = np.clip(pv.sample(r["alpha"], mx, my, cv2.INTER_LINEAR), 0, 1)
        out = np.dstack([bgr, alpha * 255]).astype(np.uint8)
        fname = f"turn_{t:+06.1f}.png"
        cv2.imwrite(os.path.join(a.out, fname), out)
        cv2.imwrite(os.path.join(a.out, "check", fname.replace(".png", ".jpg")), check_picture(img, r, rows, pose, t), [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved = lambda y: round((y - Y0) * 2 + 0.5, 1)
        v = dict(file=fname, turn=float(t), **{k: saved(y) for k, y in rows.items()}, frame=i, video=name,
                 measured_turn_error=round(err, 2), covered_share=round(share, 3), belt_middle_x=round(r["mid"], 1),
                 belt_middle_from=how)
        views.append(v)
        print(f"turn {t:+7.1f}: {name} frame {i} (turn off by {err:.1f}), painted {share:.3f}, belt middle {r['mid']:.1f} "
              f"({how}), rows " + ", ".join(f"{k} {y:.0f}" for k, y in rows.items()), flush=True)
    views.sort(key=lambda v: v["turn"] % 360)
    fitted = smooth_rows(views) if len(views) >= 16 else None
    if fitted:
        print("rows smoothed over the turn (saved pixels):", fitted)
    json.dump(dict(note="turn: 0 = facing the camera, + = her LEFT side comes to the front, 180 = back. Rows in the saved "
                        "pictures' pixels (2x the frame's: frame row = 300 + (row - 0.5) / 2).", body_scale=SCALE,
                   belt_middle_offsets=dict(hips=round(off_hips, 2), skirt=round(off_skirt, 2)), smoothed=fitted, views=views),
              open(old, "w"), indent=1)
    for v in views:
        p = cv2.imread(os.path.join(a.out, v["file"]), cv2.IMREAD_UNCHANGED)
        al = p[:, :, 3:] / 255.0
        tile = cv2.resize((p[:, :, :3] * al + np.array([150, 130, 110]) * (1 - al)).astype(np.uint8), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"{v['turn']:g}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        tiles.append(tile)
    n = (len(tiles) + 1) // 2
    tiles += [tiles[-1] * 0] * (2 * n - len(tiles))
    cv2.imwrite(os.path.join(a.out, "sheet.jpg"), np.concatenate([np.concatenate(tiles[:n], 1), np.concatenate(tiles[n:], 1)], 0),
                [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
