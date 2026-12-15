"""A garment's cut-out pictures for the live puppet (RTV/live_puppet.py, keys 7 and 8 and after) made automatically from the
dressed mannequin (tools/garment_mannequin.py, tools/garment_dress.py), in the same files and scale as the red robe's
hand-made ones (RTV/assets/puppets/red_robe):
    trunk.png, up_l.png, up_r.png, low_l.png, low_r.png   RGBA, 1143 x 2048: the garment's body part (cut straight down at
                       the shoulders), the sleeves above and below the elbow (l / r: the wearer's own; l is on the right)
    front.json         joints (the live server's own detector on the dressed front), size, and what kind of garment it is
    views.npz          the body part seen from other sides (front, back, ...): every row centred, rows lined up with the
                       front picture's (shoulders and hem), and the body's depth per ring (from the mannequin)
    ~/miniconda3/envs/rtv/bin/python gen/tools/garment_build.py <garment> <build dir> [--out RTV/assets/puppets/<garment>]
<build dir> holds the mannequin's pictures (body_, parts_, mannequin.json) and the teacher's (dressed_, seg_, labels.json).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "RTV"))
CANVAS_W, CANVAS_H = 1143, 2048  # the red robe's front picture (half its 4K photo)
SHOULDER_W, SHOULDER_C = 300.0, (568.5, 583.0)  # its shoulder width and the shoulders' middle: the live code's sizes
ROW = 8.0  # live_puppet.Garment.ROW
VIEW_SCALE, VIEW_W = 0.625, 400  # views.npz: picture pixels per front pixel, picture width (as the red robe's)
PART = dict(wall=0, head=1, trunk=2, up_l=3, up_r=4, low_l=5, low_r=6, hand_l=7, hand_r=8, leg_l=9, leg_r=10)
COCO = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
        "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]


def load_view(d, key, size):
    """dressed picture, garment mask, mannequin parts: all in the dressed picture's pixels (576 x 864)"""
    im = cv2.imread(os.path.join(d, f"dressed_{key}.png"))
    seg = cv2.imread(os.path.join(d, f"seg_{key}.png"), cv2.IMREAD_GRAYSCALE)
    lab = json.load(open(os.path.join(d, "labels.json")))
    g = np.isin(seg, [lab["ids"][k] for k in lab["garment"]])
    parts = cv2.resize(cv2.imread(os.path.join(d, f"parts_{key}.png"), cv2.IMREAD_GRAYSCALE), (im.shape[1], im.shape[0]),
                       interpolation=cv2.INTER_NEAREST)
    return im, clean(g), parts


def clean(m):
    """the garment mask: small specks away, small holes filled"""
    m = m.astype(np.uint8)
    n, ids, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, bool)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        keep[1:] = st[1:, cv2.CC_STAT_AREA] > 0.02 * big
    m = keep[ids].astype(np.uint8)
    inv = 1 - m
    n, ids, st, _ = cv2.connectedComponentsWithStats(inv)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 400:
            m[ids == k] = 1
    return m > 0


def bleed(im, garment, reach=14):
    """The garment's own colours carried a few pixels outwards (and over its outermost pixel, which mixes in the wall):
    soft edges then fade the garment, not into the wall's colour."""
    core = cv2.erode(garment.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if not core.any():
        return im
    dist, lab = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(core)
    lut = np.zeros((lab.max() + 1, 3), np.uint8)
    lut[lab[ys, xs]] = im[ys, xs]
    out = im.copy()
    fill = ~core & (dist < reach)
    out[fill] = lut[lab[fill]]
    return out


def largest(m):
    """only the biggest connected piece of a mask"""
    n, ids, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return ids == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 2 else m.astype(bool)


def nearest_part(parts, groups):
    """for every pixel: which group of the mannequin's parts is nearest (index into groups)"""
    dist = []
    for g in groups:
        m = np.isin(parts, [PART[n] for n in g])
        dist.append(cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) if m.any() else np.full(parts.shape, 1e9, np.float32))
    return np.argmin(np.stack(dist), 0)


def joints_of(im):
    """the live server's joint detector (DWPose, TensorRT) on a picture: name -> (x, y, score)"""
    import live_pose

    pose = live_pose.Pose()
    big = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)  # (as a camera picture of a near person)
    pts = pose(big)
    if pts is None:
        raise RuntimeError("no person found in the dressed front picture")
    return {n: (float(pts.xy[i, 0]) / 2, float(pts.xy[i, 1]) / 2, float(pts.score[i])) for i, n in enumerate(COCO)}


def warp(img, M, interp=cv2.INTER_LANCZOS4):
    return cv2.warpAffine(img, M, (CANVAS_W, CANVAS_H), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def rgba(im, alpha):
    out = np.dstack([im, np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)])
    out[alpha <= 0.002] = 0
    return out


def soft(mask_canvas, k):
    """a soft edge of about one dressed-picture pixel"""
    return np.clip(cv2.GaussianBlur(mask_canvas.astype(np.float32), (0, 0), 0.6 * k), 0, 1)


def depth_rows(mq, ring_y, M, part_trunk_rows):
    """the body's depth from front to back as a share of its width, per ring (from the 3D mannequin): how round the
    garment's tube is. ring_y: front picture rows."""
    import garment_mannequin as GM

    V, J, F, label = GM.body()
    keep = label == PART["trunk"]
    V = V[keep]
    info = json.load(open(os.path.join(mq, "mannequin.json")))
    j0 = np.array(info["views"]["+000"]["joints"])  # mannequin picture pixels (1024 x 1536)
    # mannequin picture row -> height in metres: from two joints (pelvis 0, neck 12)
    (ya, ha), (yb, hb) = (j0[0, 1], J[0, 1]), (j0[12, 1], J[12, 1])
    s = (yb - ya) / (hb - ha)  # rows per metre (negative: up is smaller rows)
    k_dress = 864 / 1536  # mannequin picture -> dressed picture
    ratio = []
    for y in ring_y:
        yd = (y - M[1, 2]) / M[1, 1]  # canvas row -> dressed picture row
        ym = yd / k_dress
        h = ha + (ym - ya) / s
        near = V[np.abs(V[:, 1] - h) < 0.02]
        if len(near) < 30:
            ratio.append(np.nan)
            continue
        w = np.percentile(near[:, 0], 98) - np.percentile(near[:, 0], 2)
        d = np.percentile(near[:, 2], 98) - np.percentile(near[:, 2], 2)
        ratio.append(d / max(w, 1e-3))
    r = np.array(ratio)
    ok = ~np.isnan(r)
    r = np.interp(np.arange(len(r)), np.nonzero(ok)[0], r[ok]) if ok.any() else np.full(len(r), 0.7)
    # loose cloth is rounder than the body below it: a little towards 0.75, never flatter than 0.5
    return np.clip(gaussian_filter1d(0.8 * r + 0.2 * 0.75, 3.0), 0.5, 1.0)


def bake_view(im_c, al_c, y_shoulder, hem_front, out_w=VIEW_W):
    """one view of the body part into views.npz's form: rows of the front picture (shoulders and hem lined up), each row
    centred, at VIEW_SCALE. Returns (picture h x out_w x 4, half-widths per front row). The rows' left and right ends
    are smoothed over the rows first: where the sleeves were cut off they jump, and each row stretched to its own ends
    gave streaks (2026-12-05, a blouse with puffy sleeves)."""
    # the hem: the last row that is still a fair share of the body part's usual width (not a stray bit below it)
    width = (al_c > 0.5).sum(1)
    rows = np.nonzero(width > 0.4 * np.median(width[width > 0]))[0]
    hem_view = rows[-1]
    H = int(round(CANVAS_H * VIEW_SCALE))
    y_front = (np.arange(H) + 0.5) / VIEW_SCALE - 0.5
    # front row -> this view's row: the same above the shoulders, stretched between shoulders and hem
    k = (hem_view - y_shoulder) / max(hem_front - y_shoulder, 1.0)
    src = np.where(y_front <= y_shoulder, y_front, y_shoulder + (y_front - y_shoulder) * k)
    ends = np.full((H, 2), np.nan)
    for i, r in enumerate(src):
        r0 = int(np.floor(r))
        if not 0 <= r0 < CANVAS_H - 1:
            continue
        a = al_c[r0] * (1 - (r - r0)) + al_c[r0 + 1] * (r - r0)
        x = np.nonzero(a > 0.5)[0]
        if len(x) >= 6:
            ends[i] = x[0], x[-1] + 1
    ok = np.nonzero(~np.isnan(ends[:, 0]))[0]
    if len(ok) > 12:  # (runs of rows: median then a light blur, each end on its own)
        import scipy.ndimage as ndi

        for c in range(2):
            v = ndi.median_filter(ends[ok, c], size=9, mode="nearest")
            ends[ok, c] = ndi.gaussian_filter1d(v, 2.0, mode="nearest")
    pic = np.zeros((H, out_w, 4), np.float32)
    half = np.full(H, np.nan)
    cx = out_w / 2 - 0.5
    for i in ok:
        r = src[i]
        r0 = int(np.floor(r))
        x0, x1 = ends[i]
        hw = (x1 - x0) / 2
        half[i] = hw
        n = int(round(hw * VIEW_SCALE)) * 2
        if n < 4 or n > out_w - 2:
            continue
        a = al_c[r0] * (1 - (r - r0)) + al_c[r0 + 1] * (r - r0)
        line = im_c[r0].astype(np.float32) * (1 - (r - r0)) + im_c[r0 + 1].astype(np.float32) * (r - r0)
        xs = np.linspace(x0, x1 - 1, n)
        vals = np.stack([np.interp(xs, np.arange(CANVAS_W), line[:, c]) for c in range(3)], 1)
        al = np.interp(xs, np.arange(CANVAS_W), a)
        s0 = int(round(cx - n / 2 + 0.5))
        pic[i, s0:s0 + n, :3] = vals
        pic[i, s0:s0 + n, 3] = np.clip(al, 0, 1) * 255
    return np.clip(pic + 0.5, 0, 255).astype(np.uint8), half, y_front


def thumbnail(photo, out_path, size=(300, 400)):
    """The live page's tile: the garment's front photo cropped to the garment (what differs from the corners' colour),
    on white, 3:4."""
    im = cv2.imread(photo, cv2.IMREAD_UNCHANGED)
    if im.ndim == 3 and im.shape[2] == 4:  # (transparent: on white)
        a = im[:, :, 3:] / 255.0
        im = (im[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    elif im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    corners = np.concatenate([im[:8, :8].reshape(-1, 3), im[:8, -8:].reshape(-1, 3), im[-8:, :8].reshape(-1, 3), im[-8:, -8:].reshape(-1, 3)])
    diff = np.abs(im.astype(int) - np.median(corners, 0)).max(2) > 24
    diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    x, y, w, h = cv2.boundingRect(diff)
    if w < 20 or h < 20:
        x, y, w, h = 0, 0, im.shape[1], im.shape[0]
    m = int(0.06 * max(w, h))
    crop = cv2.copyMakeBorder(im, m, m, m, m, cv2.BORDER_REPLICATE)[y:y + h + 2 * m, x:x + w + 2 * m]
    k = min(size[0] / crop.shape[1], size[1] / crop.shape[0])
    crop = cv2.resize(crop, (max(int(crop.shape[1] * k), 1), max(int(crop.shape[0] * k), 1)), interpolation=cv2.INTER_AREA)
    tile = np.full((size[1], size[0], 3), 255, np.uint8)
    y0, x0 = (size[1] - crop.shape[0]) // 2, (size[0] - crop.shape[1]) // 2
    tile[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    cv2.imwrite(out_path, tile, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("garment")
    ap.add_argument("build")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.join(ROOT, "RTV", "assets", "puppets", a.garment)
    os.makedirs(out, exist_ok=True)
    d = a.build
    info = json.load(open(os.path.join(d, "mannequin.json")))
    # (views from the side are left out: there the arm hides the body part's side; the live code wraps the front and the
    # back around the body for the sides)
    keys = sorted([k for k in info["views"] if os.path.exists(os.path.join(d, f"dressed_{k}.png"))
                   and not 35 <= abs(info["views"][k]["angle"]) <= 145], key=lambda k: info["views"][k]["angle"])
    im0, g0, p0 = load_view(d, "+000", None)
    J = joints_of(im0)
    sw = J["l_shoulder"][0] - J["r_shoulder"][0]
    k = SHOULDER_W / sw
    mx, my = (J["l_shoulder"][0] + J["r_shoulder"][0]) / 2, (J["l_shoulder"][1] + J["r_shoulder"][1]) / 2
    M = np.float32([[k, 0, SHOULDER_C[0] - k * mx], [0, k, SHOULDER_C[1] - k * my]])
    # joints the detector does not see well (legs below the picture): the mannequin's own, moved to the detector's hips
    jm = np.array(info["views"]["+000"]["joints"]) * (864 / 1536)
    smpl = {"l_knee": 4, "r_knee": 5, "l_ankle": 7, "r_ankle": 8, "l_hip": 1, "r_hip": 2}
    for n in ("l_knee", "r_knee", "l_ankle", "r_ankle"):
        x, y, s = J[n]
        if s < 0.5 or not (0 <= y < im0.shape[0]):
            hip = "l_hip" if n.startswith("l") else "r_hip"
            off = np.array(J[hip][:2]) - jm[smpl[hip]]
            J[n] = (*(jm[smpl[n]] + off), 0.0)
    joints = {n: [float(M[0, 0] * x + M[0, 2]), float(M[1, 1] * y + M[1, 2])] for n, (x, y, s) in J.items()}
    # the front: which part every garment pixel belongs to (nearest of the mannequin's parts)
    groups = [("trunk", "head", "leg_l", "leg_r"), ("up_l",), ("up_r",), ("low_l", "hand_l"), ("low_r", "hand_r")]
    near = nearest_part(p0, groups)
    names = ["trunk", "up_l", "up_r", "low_l", "low_r"]
    imc = warp(bleed(im0, g0), M)
    alphas = {}
    own = {n: g0 & (near == i) for i, n in enumerate(names)}
    # small overlaps, so that no gap opens at the seams when the arms move: the upper sleeves reach a little into the
    # body part, the lower sleeves a little into the upper ones (the live code draws them over each other)
    ring = lambda m, r: cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    for side in "lr":
        own["up_" + side] = own["up_" + side] | (ring(own["up_" + side], 6) & own["trunk"])
        own["low_" + side] = own["low_" + side] | (ring(own["low_" + side], 6) & own["up_" + side])
    own["trunk"] = largest(own["trunk"])
    for n in names:
        alphas[n] = soft(warp(own[n].astype(np.uint8) * 255, M, cv2.INTER_LINEAR) / 255.0 > 0.5, k)
    # a sleeve part that is only a few pixels (short sleeves: nothing below the elbow) is left out
    for n in names[1:]:
        if alphas[n].sum() < 0.08 * max(alphas["up_l"].sum(), alphas["up_r"].sum(), 1) and n.startswith("low"):
            alphas[n][:] = 0
    for n in names:
        cv2.imwrite(os.path.join(out, n + ".png"), rgba(imc, alphas[n]))
    tr = alphas["trunk"] > 0.5
    rows = np.nonzero(tr.any(1))[0]
    width = tr.sum(1)
    hem = float(np.nonzero(width > 0.4 * np.median(width[width > 0]))[0][-1])  # (as in bake_view)
    sleeves = "long" if alphas["low_l"].sum() > 0 and alphas["low_r"].sum() > 0 else ("short" if alphas["up_l"].sum() > 0 else "none")
    import garment_spec

    category = garment_spec.load(a.garment).category
    front = dict(size=[CANVAS_W, CANVAS_H], scale=float(k), joints=joints, made_by="tools/garment_build.py",
                 garment=a.garment, category=category,
                 # what of the person it covers (live_parser.COVER: which own clothes are hidden)
                 cover={"tops": "upper", "bottoms": "lower", "one-pieces": "full"}[category],
                 sleeves=sleeves, hem_y=hem,
                 # rows where the hem's side corners are (live_puppet: below them the edge is the hem's curve)
                 hem_corner_y=float(hem - 0.03 * (hem - rows[0])), belt=None, collar_top_y=float(rows[0]))
    json.dump(front, open(os.path.join(out, "front.json"), "w"), indent=1)
    # the views: the body part from every dressed side, its rows lined up with the front's
    # (the rings exactly as live_puppet.Garment makes them from trunk.png: otherwise it ignores the depth below)
    al_written = cv2.imread(os.path.join(out, "trunk.png"), cv2.IMREAD_UNCHANGED)[:, :, 3] > 127
    wr = np.nonzero(al_written.any(1))[0]
    ring_y = np.arange(wr[0] + 2, wr[-1] + 1, ROW)
    y_sh = SHOULDER_C[1]
    angles, L, R, C, pics = [], [], [], [], []
    for key in keys:
        ang = float(info["views"][key]["angle"])
        if key == "+000":
            imv, alv = imc, alphas["trunk"]
        else:
            im, g, p = load_view(d, key, None)
            nr = nearest_part(p, groups)
            m = largest(g & (nr == 0)).astype(np.uint8) * 255
            imv, alv = warp(bleed(im, m > 0), M), soft(warp(m, M, cv2.INTER_LINEAR) / 255.0 > 0.5, k)
        pic, half, y_front = bake_view(imv, alv, y_sh, hem)
        ok = ~np.isnan(half)
        half = np.interp(np.arange(len(half)), np.nonzero(ok)[0], half[ok])
        hr = np.interp(ring_y, y_front, half)
        angles.append(ang if ang > -180 else ang + 360)
        L.append(hr)
        R.append(hr)
        C.append(np.full(len(ring_y), (VIEW_W / 2 - 0.5) / VIEW_SCALE))
        pics.append(pic)
        print(f"view {ang:+5.0f}: half-widths at chest, waist, hem: "
              + ", ".join(f"{np.interp(y, ring_y, hr):.0f}" for y in (y_sh + 100, (y_sh + hem) / 2, hem - 10)), flush=True)
    depth = depth_rows(d, ring_y, M, None)
    np.savez_compressed(os.path.join(out, "views.npz"), angles=np.array(angles), left=np.array(L), right=np.array(R),
                        cx=np.array(C), pictures=np.stack(pics), scale=VIEW_SCALE, depth=depth, ring_y=ring_y)
    print("depth / width at chest, waist, hem:", [round(float(np.interp(y, ring_y, depth)), 2) for y in (y_sh + 100, (y_sh + hem) / 2, hem - 10)])
    spec = garment_spec.load(a.garment)
    if spec.path("front"):
        thumbnail(spec.path("front"), os.path.join(out, "thumb.jpg"))
    print("written", out, "sleeves:", sleeves, "hem row", int(hem), "scale", round(k, 3))


if __name__ == "__main__":
    main()
