"""Brings the robe's side and back pictures (gen/red_robe/puppet/views, made by puppet_views.py) into the front picture's
rows, for RTV/live_puppet.py: gen/red_robe/puppet/front/views.npz.

    ~/miniconda3/envs/rtv/bin/python gen/tools/puppet_views_bake.py [--sheet]

For every view: rows moved so that the collar, shoulders, belt, hem band and hem lie at the same heights as in the front
photo (puppet_front.py), the trunk centred in every row, colours matched to the photo. Saved (arrays per view and ring):
angles, left, right, cx (front-picture pixels), pictures (K x h x w x 4), scale (picture pixels per front-picture pixel),
depth (per ring: the trunk's depth from front to back as a share of its width, measured in the views from the side).
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VIEWS = os.path.join(ROOT, "gen", "red_robe", "puppet", "views")
FRONT = os.path.join(ROOT, "gen", "red_robe", "puppet", "front")
SCALE = 0.625
ROW = 8
# rows of the front picture (half the photo's size)
KEY = dict(collar_top=467.0, shoulder=583.0, belt_top=830.0, belt_bottom=903.0, band_top=1517.0, hem=1800.0)
H, W = 2048, 1143
BAKE_W = 400  # baked picture's width (the trunk is centred in it)


def get(view, *names):
    for n in names:
        if n in view:
            return view[n]
    raise KeyError(names)


def load(view):
    im = cv2.imread(os.path.join(VIEWS, view["file"]), cv2.IMREAD_UNCHANGED)
    return im


def keys_of(v):
    """The view's key rows, in its own pixels."""
    y = lambda p: float(p[1]) if isinstance(p, (list, tuple)) else float(p)
    if "hem_band_top_5" in v:  # (five places across the skirt: the front slit's trim and the sides differ)
        v = dict(v, hem_band_top=float(np.median([t for t in v["hem_band_top_5"] if t is not None])))  # (none: the front opening)
    if "hem_bottom_5" in v:
        v = dict(v, hem_bottom=float(np.max(v["hem_bottom_5"])))
    return dict(collar_top=y(get(v, "collar_top", "collar_top_y")), shoulder=y(get(v, "mid_shoulder", "shoulder_mid")),
                belt_top=y(get(v, "belt_top", "belt_top_y")), belt_bottom=y(get(v, "belt_bottom", "belt_bottom_y")),
                band_top=y(get(v, "hem_band_top", "band_top", "hem_band_top_y")), hem=y(get(v, "hem_bottom", "hem", "hem_bottom_y")))


def bake(view):
    im = load(view)
    k = keys_of(view)
    names = list(KEY)
    dst, src = np.array([KEY[n] for n in names]), np.array([k[n] for n in names])
    ys = np.arange(int(round(H * SCALE)))
    y_front = (ys + 0.5) / SCALE - 0.5
    row = np.interp(y_front, dst, src)
    below, above = y_front > dst[-1], y_front < dst[0]
    s = (dst[-2] - dst[1]) / (src[-2] - src[1])  # front-picture pixels per view pixel
    row[below] = src[-1] + (y_front[below] - dst[-1]) / s
    row[above] = src[0] + (y_front[above] - dst[0]) / s
    al = im[:, :, 3] > 127
    left, right = np.full(len(ys), np.nan), np.full(len(ys), np.nan)
    for i, r in enumerate(row):
        r = int(round(r))
        if 0 <= r < len(al):
            x = np.nonzero(al[r])[0]
            if len(x) > 8:
                left[i], right[i] = x[0], x[-1] + 1
    ok = ~np.isnan(left)
    left, right = [np.interp(np.arange(len(ys)), np.nonzero(ok)[0], e[ok]) for e in (left, right)]
    # below the hem's side corners the edge is the hem's curve: the skirt's sides go straight on
    wide = right - left
    last = int(np.nonzero(ok)[0][-1])
    lowest = [i for i in range(len(ys)) if ok[i] and y_front[i] > 1560]
    w_max = max(wide[i] for i in lowest)
    corner = max(i for i in lowest if wide[i] > 0.965 * w_max)
    corner = min(corner, last - int(12 * SCALE))
    n = np.arange(len(ys)) - corner
    run = int(120 * SCALE)
    for e in (left, right):
        slope = (e[corner] - e[corner - run]) / run
        e[corner + 1:] = e[corner] + slope * n[corner + 1:]
    sigma = 2.0 * ROW * SCALE
    low = y_front > 900
    left_s, right_s = gaussian_filter1d(left, sigma), gaussian_filter1d(right, sigma)
    left, right = np.where(low, left_s, gaussian_filter1d(left, 2.0)), np.where(low, right_s, gaussian_filter1d(right, 2.0))
    centre, half = (left + right) / 2, (right - left) / 2
    centre = gaussian_filter1d(centre, sigma)
    x = np.arange(BAKE_W)
    mx = (centre[:, None] + (x[None] + 0.5 - BAKE_W / 2) / (SCALE * s)).astype(np.float32) - 0.5
    my = np.repeat(row[:, None], BAKE_W, 1).astype(np.float32)
    pm = im.astype(np.float32)
    pm[:, :, :3] *= pm[:, :, 3:] / 255
    shrink = SCALE * s
    if shrink < 1:
        pm = cv2.GaussianBlur(pm, (0, 0), 0.45 * np.sqrt(max(1 / shrink ** 2 - 1, 1e-4)))
    out = cv2.remap(pm, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = np.clip(out[:, :, 3:], 0, 255)
    bgr = np.clip(out[:, :, :3] * 255 / np.maximum(a, 1), 0, 255)
    pic = np.concatenate([bgr, a], 2)
    return pic, half * s, y_front, corner


def solid(pic, half_px, y_front, corner):
    """No holes inside the trunk's outline above the hem: filled from the nearest robe pixels in the row's direction."""
    a = pic[:, :, 3]
    h, w = a.shape
    x = np.arange(w) + 0.5 - w / 2
    inside = np.abs(x)[None] < (half_px * SCALE)[:, None] - 1.0
    rows = (np.arange(h) < corner) & (y_front > KEY["shoulder"])
    hole = inside & rows[:, None] & (a < 250)
    if hole.any():
        good = (a >= 250).astype(np.uint8)
        fill = cv2.inpaint(np.clip(pic[:, :, :3], 0, 255).astype(np.uint8), (hole | (good == 0)).astype(np.uint8) * 255 *
                           cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)), 3, cv2.INPAINT_TELEA)
        pic = pic.copy()
        pic[hole, :3] = fill[hole]
        pic[hole, 3] = 255
    return pic, int(hole.sum())


# ---------------------------------------------------------------- one light for the photo and all views
def lab_of(bgr):
    return cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def bgr_of(lab):
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR) * 255, 0, 255)


def cloth_weight(lab, alpha):
    """1 on the plain red cloth, 0 on gold, belt, trims."""
    L, a, b = cv2.split(lab)
    ramp = lambda x, lo, hi: np.clip((x - lo) / (hi - lo), 0, 1)
    hue = np.degrees(np.arctan2(b, a))
    return (ramp(a, 22, 34) * ramp(-hue, -52, -45) * (alpha > 250)).astype(np.float32)


def low(lab, w, sx, sy):
    blur = lambda m: cv2.GaussianBlur(m, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REPLICATE)
    n = blur(w)
    return blur(lab * w[:, :, None]) / np.maximum(n, 1e-3)[:, :, None], n


def across(half_px, w, scale):
    """Every pixel's place across the trunk: -1 left edge .. 1 right edge."""
    x = np.arange(w) + 0.5 - w / 2
    return np.clip(x[None] / np.maximum(half_px * scale, 1)[:, None], -1, 1).astype(np.float32)


def target_light(photo_lab, w, y_photo, x_photo):
    """The photo's plain cloth: its brightness by height (smooth), and its colour by brightness (bright velvet is more
    colourful than dark velvet)."""
    mid = np.abs(x_photo) < 0.62
    ww = w * mid
    n = ww.sum(1)
    L = (photo_lab[:, :, 0] * ww).sum(1) / np.maximum(n, 1e-3)
    ok = n > 25
    rows = np.arange(len(L))
    L = np.interp(rows, rows[ok], L[ok])
    L = gaussian_filter1d(L, 70) * 1.07  # (the bright folds count more than the dark ones)
    sel = ww > 0.8
    l, aa, bb = photo_lab[:, :, 0][sel], photo_lab[:, :, 1][sel], photo_lab[:, :, 2][sel]
    edges = np.arange(8, 58, 2.5)
    mids, ca, cb = [], [], []
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        m = (l >= lo_) & (l < hi_)
        if m.sum() > 300:
            mids.append((lo_ + hi_) / 2)
            ca.append(np.median(aa[m]))
            cb.append(np.median(bb[m]))
    print("photo cloth, brightness -> a, b:", [(round(float(m), 1), round(float(x)), round(float(y))) for m, x, y in zip(mids, ca, cb)][::3])
    ca, cb = gaussian_filter1d(np.array(ca), 1.0), gaussian_filter1d(np.array(cb), 1.0)
    return lambda y: np.interp(y, y_photo, L), lambda v: np.interp(v, mids, ca), lambda v: np.interp(v, mids, cb)


def shade(x):
    return 1 - 0.30 * np.abs(x) ** 2.6


def relight(pic, x, y_front, target, sx, sy, strength):
    """Slow changes of the cloth's light (patches, another lamp, dark sides) replaced by the same gentle shading
    everywhere; folds, weave and embroidery stay. strength: 0..1 per pixel."""
    L_of, ta, tb = target
    lab = lab_of(pic[:, :, :3])
    w = cloth_weight(lab, pic[:, :, 3])
    lo, n = low(lab, w, sx, sy)
    belt = np.clip((y_front - 812) / 12, 0, 1) * np.clip((918 - y_front) / 12, 0, 1)  # (the belt keeps its own light)
    trust = np.clip(n / 0.12, 0, 1) * strength * (1 - belt[:, None]).astype(np.float32)
    Lt = (L_of(y_front)[:, None] * shade(x)).astype(np.float32)
    gain = np.clip(Lt / np.maximum(lo[:, :, 0], 4), 0.55, 1.9) ** trust
    out = lab.copy()
    out[:, :, 0] = lab[:, :, 0] * gain
    k = trust * w
    # colour: the cloth's own by its new brightness, as in the photo
    newL = out[:, :, 0]
    out[:, :, 1] = lab[:, :, 1] + k * (ta(newL) - lab[:, :, 1]) * 0.8
    out[:, :, 2] = lab[:, :, 2] + k * (tb(newL) - lab[:, :, 2]) * 0.8
    res = pic.copy()
    res[:, :, :3] = bgr_of(out)
    return res


def lift_patches(pic, x, y_front, target):
    """Dark patches on the chest's and back's plain cloth (the arm's shadow, and where the arm was painted out) get the
    cloth's normal brightness; folds and weave stay."""
    L_of, ta, tb = target
    rows = np.clip((y_front - 548) / 30, 0, 1) * np.clip((826 - y_front) / 8, 0, 1)
    lab = lab_of(pic[:, :, :3])
    L = lab[:, :, 0]
    Lt = (L_of(y_front)[:, None] * shade(x)).astype(np.float32)
    solid = (pic[:, :, 3] > 200).astype(np.float32)
    # an edge-keeping smooth brightness (guided filter by itself)
    r = (19, 19)
    n = np.maximum(cv2.blur(solid, r), 1e-3)
    m1, m2 = cv2.blur(L * solid, r) / n, cv2.blur(L * L * solid, r) / n
    k = np.maximum(m2 - m1 * m1, 0)
    k = k / (k + 14.0)
    base = cv2.blur(k * solid, r) / n * L + cv2.blur((1 - k) * m1 * solid, r) / n
    hue = np.degrees(np.arctan2(lab[:, :, 2], lab[:, :, 1]))
    red = ((hue < 50) | (L < 14)) & (lab[:, :, 2] < 52)
    red = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    red = cv2.GaussianBlur(red.astype(np.float32), (0, 0), 1.2)
    dark = np.clip((0.90 * Lt - base) / (0.22 * Lt), 0, 1) * red * rows[:, None] * solid
    dark = cv2.GaussianBlur(dark, (0, 0), 1.0)
    gain = 1 + dark * (np.clip(0.94 * Lt / np.maximum(base, 4), 1, 5) - 1)
    out = lab.copy()
    out[:, :, 0] = L * gain
    out[:, :, 1] += dark * (ta(out[:, :, 0]) - out[:, :, 1])
    out[:, :, 2] += dark * (tb(out[:, :, 0]) - out[:, :, 2])
    res = pic.copy()
    res[:, :, :3] = bgr_of(out)
    return res


BELT_MID, BELT_W, BELT_D = 546.0, 152.0, 0.71  # in the photo: the belt's middle column, half its width; depth / width of the waist
BELT_Y, BELT_SLOPE, BELT_HALF = 864.5, 0.055, 24.5  # the middle row of the belt at that column, its slope, half its height
BELT_FROM, BELT_TO = 29.0, 46.5  # the repeated piece: from the small stud to the middle of the disc (degrees round the waist), and back


def belt_strip(photo):
    """The photo's belt (stud, disc, stud) unrolled, one period wide: rows = offset from the belt's middle -32 ... 32."""
    t = np.radians(np.linspace(BELT_FROM, BELT_TO, 400))
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.cos(t[1:]), BELT_D * np.sin(t[1:])) * np.diff(t))]) * BELT_W
    half = int(round(arc[-1]))
    xs = BELT_MID + BELT_W * np.sin(np.interp(np.arange(half) + 0.5, arc, t))
    dy = np.arange(-32, 33)
    ys = BELT_Y + dy[:, None] + (xs - BELT_MID)[None] * BELT_SLOPE
    one = cv2.remap(photo[:, :, :3].astype(np.float32), np.broadcast_to(xs, ys.shape).astype(np.float32), ys.astype(np.float32), cv2.INTER_CUBIC)
    return np.clip(np.concatenate([one, one[:, ::-1]], 1), 0, 255)


def clean_belt(pics, angles, halves, y_front, depth_rows, photo):
    """The belt at the robe's sides and back: the photo's own belt, repeated (green, small studs and discs), instead of
    the blurred, thicker one of the AI views. The photo itself covers up to about 65 degrees round."""
    rows = np.nonzero((y_front > 806) & (y_front < 922))[0]
    i0, i1 = np.searchsorted(y_front, 806), np.searchsorted(y_front, 922)
    strip = belt_strip(photo)
    tt = np.radians(np.linspace(0, 180, 1801))
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.cos(tt[1:]), BELT_D * np.sin(tt[1:])) * np.diff(tt))]) * BELT_W
    start = float(np.interp(np.radians(BELT_FROM), tt, arc))
    n = max(int(round((arc[-1] - start) / strip.shape[1])), 1)  # whole periods up to the middle of the back
    per = (arc[-1] - start) / n
    print("belt: period", strip.shape[1], "px, fits", round((arc[-1] - start) / strip.shape[1], 2), "times")
    for k, ang in enumerate(angles):
        pic = pics[k]
        w = pic.shape[1]
        x = np.arange(w) + 0.5 - w / 2
        above, below = pic[i0 - 3:i0 + 1, :, :3].mean(0), pic[i1 - 1:i1 + 3, :, :3].mean(0)
        above, below = [cv2.GaussianBlur(v[None].astype(np.float32), (0, 0), 2.5, borderType=cv2.BORDER_REPLICATE)[0] for v in (above, below)]
        rng = np.random.default_rng(7)
        for i in rows:
            hd = halves[k][i] * SCALE
            d = depth_rows[i]
            delta = np.arctan2(d * np.sin(np.radians(ang)), np.cos(np.radians(ang)))
            xn = np.clip(x / hd, -1, 1)
            phi = (np.degrees(np.arcsin(xn) + delta) + 180) % 360 - 180
            away = np.abs(phi)
            m = np.clip((away - 46) / 6, 0, 1) * (np.abs(x) < hd - 0.5)
            if m.max() <= 0:
                continue
            y = y_front[i]
            dy = y - (BELT_Y + BELT_SLOPE * BELT_W * np.sin(np.radians(phi)))  # (the photo's belt hangs a little lower on one side)
            t = np.clip((y - 806) / (922 - 806), 0, 1)
            cloth = above * (1 - t) + below * t + rng.normal(0, 2.0, (w, 1))
            cloth *= (1 - 0.35 * np.clip(1 - (np.abs(dy) - BELT_HALF) / 7, 0, 1))[:, None]  # the belt's shadow on the cloth
            u = (np.interp(np.radians(away), tt, arc) - start) / per * strip.shape[1]
            xs = np.mod(u, strip.shape[1])
            tile = cv2.remap(strip, np.minimum(xs, strip.shape[1] - 1).astype(np.float32)[None], (dy + 32).astype(np.float32)[None],
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
            on = np.clip((BELT_HALF - np.abs(dy)) / 1.5 + 0.5, 0, 1)[:, None]
            line = cloth * (1 - on) + tile * shade(xn)[:, None] * on
            pic[i, :, :3] = pic[i, :, :3] * (1 - m[:, None]) + line * m[:, None]
            pic[i, :, 3] = np.where(m > 0.5, 255, pic[i, :, 3])
    return pics


def main():
    global VIEWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--views", default=VIEWS, help="the view pictures and views.json (puppet_views.py --out)")
    ap.add_argument("--out", default=FRONT, help="where trunk_lit.png and views.npz are written")
    ap.add_argument("--keep-light", type=float, default=0.0,
                    help="0 = every view's slow light replaced by the photo's gentle shading (for a video with patchy "
                         "light); 1 = the video's own light kept")
    a = ap.parse_args()
    VIEWS = a.views
    os.makedirs(a.out, exist_ok=True)
    info = json.load(open(os.path.join(VIEWS, "views.json")))
    views = info["views"] if isinstance(info, dict) and "views" in info else info
    if isinstance(views, dict):
        views = [dict(v, file=v.get("file", k)) for k, v in views.items()]
    views = sorted(views, key=lambda v: float(get(v, "turn", "angle")))
    front = json.load(open(os.path.join(FRONT, "front.json")))
    trunk = cv2.imread(os.path.join(FRONT, "trunk.png"), cv2.IMREAD_UNCHANGED)
    rows = np.nonzero((trunk[:, :, 3] > 127).any(1))[0]
    ring_y = np.arange(rows[0] + 2, rows[-1] + 1, ROW)  # (as live_puppet.Garment.ys)
    # the photo's own light, and the photo with its dark sides evened out (seen when the person turns)
    ph = trunk.astype(np.float32)
    yy = np.arange(H, dtype=np.float32)
    al = trunk[:, :, 3] > 127
    cx0 = float((front["joints"]["l_shoulder"][0] + front["joints"]["r_shoulder"][0]) / 2)
    half0 = np.array([max(cx0 - np.nonzero(r)[0][0], np.nonzero(r)[0][-1] - cx0) if r.any() else 200.0 for r in al])
    half0 = gaussian_filter1d(half0, 12)
    x0 = np.clip((np.arange(W)[None] - cx0) / half0[:, None], -1, 1).astype(np.float32)
    lab0 = lab_of(ph[:, :, :3])
    target = target_light(lab0, cloth_weight(lab0, ph[:, :, 3]), yy, x0)
    wrap = np.degrees(np.arcsin(np.abs(x0)))
    side = np.clip((wrap - 34) / 14, 0, 1)
    lit = relight(ph, x0, yy, target, sx=27, sy=42, strength=(side * side * (3 - 2 * side)).astype(np.float32))
    cv2.imwrite(os.path.join(a.out, "trunk_lit.png"), np.clip(lit + 0.5, 0, 255).astype(np.uint8))
    angles, L, R, C, pics = [], [], [], [], []
    full_halves = []
    halves = {}
    for v in views:
        pic, half, y_front, corner = bake(v)
        pic, holes = solid(pic, half, y_front, corner)
        turn = float(get(v, "turn", "angle"))
        if turn <= -180:
            turn += 360
        x = across(half, pic.shape[1], SCALE)
        pic = relight(pic, x, y_front, target, sx=17, sy=26, strength=np.full(pic.shape[:2], 1 - a.keep_light, np.float32))
        pic = pic * a.keep_light + lift_patches(pic, x, y_front, target) * (1 - a.keep_light)
        full_halves.append(half)
        hr = np.interp(ring_y, y_front, half)
        halves[turn] = hr
        angles.append(turn)
        L.append(hr)
        R.append(hr)
        C.append(np.full(len(ring_y), (BAKE_W / 2 - 0.5) / SCALE))
        pics.append(np.clip(pic + 0.5, 0, 255).astype(np.uint8))
        print(f"turn {turn:+6.0f}: half-widths at chest, waist, hips, hem: " +
              ", ".join(f"{np.interp(y, ring_y, hr):.0f}" for y in (680, 865, 1000, 1650)) + f"; filled {holes} px", flush=True)
    # the trunk's depth: its width from the side (about +-90) against the front and back
    near = lambda t: [halves[k] for k in halves if abs((k - t + 180) % 360 - 180) <= 8]
    fb = near(0) + near(180)
    sd = near(90) + near(-90)
    depth = np.median(sd, axis=0) / np.median(fb, axis=0)
    depth = np.clip(gaussian_filter1d(depth, 4.0), 0.45, 1.05)
    print("depth / width at chest, waist, hips, knees, hem:", [round(float(np.interp(y, ring_y, depth)), 2) for y in (680, 865, 1000, 1389, 1650)])
    depth_rows = np.interp(y_front, ring_y, depth)
    pics = clean_belt([p.astype(np.float32) for p in pics], angles, full_halves, y_front, depth_rows, trunk)
    pics = [np.clip(p + 0.5, 0, 255).astype(np.uint8) for p in pics]
    out = os.path.join(a.out, "views.npz")
    np.savez_compressed(out, angles=np.array(angles), left=np.array(L), right=np.array(R), cx=np.array(C), pictures=np.stack(pics),
                        scale=SCALE, depth=depth, ring_y=ring_y)
    print(out, np.stack(pics).shape, f"{os.path.getsize(out) / 1e6:.1f} MB")
    if a.sheet:
        row = []
        for p in pics:
            al = p[:, :, 3:] / 255.0
            row.append(cv2.resize((p[:, :, :3] * al + np.array([150, 130, 110]) * (1 - al)).astype(np.uint8)[280:1140], None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA))
        n = (len(row) + 1) // 2
        row += [row[-1] * 0] * (2 * n - len(row))
        cv2.imwrite(os.path.join(VIEWS if a.out == FRONT else a.out, "baked.jpg"),
                    np.concatenate([np.concatenate(row[:n], 1), np.concatenate(row[n:], 1)], 0), [1, 92])


if __name__ == "__main__":
    main()
