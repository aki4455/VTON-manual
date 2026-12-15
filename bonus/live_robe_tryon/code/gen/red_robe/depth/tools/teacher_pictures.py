"""The AI teacher's two garment pictures for a robe with depth (keys 11 and 12), so that their networks can be trained the
way of key 8 (gen/tools/ai_teacher.py dresses the training people with them):
  front: the product photo with the same deeper folds as the key's front pictures (front_folds.py), and for key 12 the
         same deeper red (make_palette.py);
  back:  the new AI video's frame 398 (key 8's back picture was the old video's frame 398), brought to the look of the
         key's own back view (views.npz, the picture at 180 degrees): the red cloth brighter as with a longer exposure
         (the gold and the belt are as bright as the view's already), its folds' shadows deepened until they are as
         deep as the view's, its bright half and the red's colour set to the view's; for key 12 the same deeper red on
         top. The video's sheen is not made stronger: a shiny back picture makes the AI teacher draw satin.

    python teacher_pictures.py <puppet folder> <out folder> --ridge 0.2                (key 11: puppet_v2)
    python teacher_pictures.py <puppet folder> <out folder> --ridge 0.45 --deep        (key 12: puppet_v2_sheen, the
                                                                                       pictures before the deeper red)
writes <out folder>/front.png (RGBA, the photo's size), back.png, and check.jpg (old and new pictures side by side).
"""
import argparse, os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import front_folds, make_palette  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
PHOTO = os.path.join(ROOT, "garments", "Fin4KUlugbek копия (7).png")
PARTS = os.path.join(ROOT, "RTV", "assets", "puppets", "red_robe")  # (up_l.png, up_r.png: where the over-sleeves are)
OLD_BACK = os.path.join(ROOT, "gen", "red_robe", "minimax", "chain", "frames", "0398.png")
NEW_BACK = os.path.join(ROOT, "gen", "red_robe", "depth", "frames_new", "0398.png")
DEEP = dict(light=0.8, contrast=1.15, colour=0.9)  # key 12's deeper red (README, step 6)


def lab_of(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def bgr_of(lab):
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)


def linear(bgr):
    x = bgr.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.clip(np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255).astype(np.uint8)


def cloth(bgr, alpha=None):
    """The red cloth's numbers: the pixels (weight > 0.8), and their L*'s 10%, 50%, 90% points, colourfulness, a, b."""
    lab = lab_of(bgr)
    sel = front_folds.red_weight(lab, np.full(bgr.shape[:2], 255, np.uint8) if alpha is None else alpha) > 0.8
    L = lab[..., 0][sel]
    return dict(sel=sel, p=np.percentile(L, [10, 50, 90, 98]), c=float(np.median(np.hypot(lab[..., 1], lab[..., 2])[sel])),
                a=float(np.median(lab[..., 1][sel])), b=float(np.median(lab[..., 2][sel])))


def exposure(bgr, k, mask):
    """bgr with k times the light (a longer exposure) where mask is 1."""
    lin = linear(bgr)
    return srgb(lin * (1 + mask[..., None] * (k - 1)))


def back_picture(frame, view, ridge, soft=0.6):
    """The video's frame with its robe in the look of the key's back view (view: RGBA)."""
    want = cloth(view[..., :3], view[..., 3])
    lab = lab_of(frame)
    red = front_folds.red_weight(lab, np.full(frame.shape[:2], 255, np.uint8))
    # the robe: the red cloth with the gold, belt and trims it encloses (not the lilac sleeves, hands, hair, room)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    big = cv2.morphologyEx((red > 0.3).astype(np.uint8), cv2.MORPH_CLOSE, k)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(big)
    keep = np.isin(lbl, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 800])
    # (not the room seen between a sleeve and the body: grey and light; and not the robe's outermost pixels, which are
    # mixed with the room: brighter, they would be a light rim)
    room = (np.hypot(lab[..., 1], lab[..., 2]) < 12) & (lab[..., 0] > 30)
    keep = cv2.erode((keep & ~room).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(np.float32)
    robe = np.minimum(cv2.GaussianBlur(keep, (0, 0), 1.2), cv2.dilate(keep, np.ones((3, 3), np.uint8)))
    sel = cloth(frame)["sel"] & (keep > 0)
    # (the light is added to the red cloth only: the frame's gold and belt are as bright as the view's already)
    robe = robe * cv2.GaussianBlur(red, (0, 0), 0.7)
    if soft < 1:  # the video's fine sheen (bright streaks a few pixels wide), a little calmer: a single frame has more
        # of it than the views, which are made from many frames
        L = np.maximum(lab[..., 0], 0.5)
        w0 = red * keep
        calm = cv2.GaussianBlur(np.log(L) * w0, (0, 0), 1.5) / np.maximum(cv2.GaussianBlur(w0, (0, 0), 1.5), 1e-3)
        fine = (np.log(L) - calm) * np.clip(cv2.GaussianBlur(w0, (0, 0), 1.5) / 0.6, 0, 1) * w0
        lab2 = lab.copy()
        lab2[..., 0] = L * np.exp(-(1 - soft) * fine)
        frame = bgr_of(lab2)
    Y = lambda im: (linear(im) * np.float32([0.0722, 0.7152, 0.2126])).sum(-1)
    out, gain = frame, 1.0
    for _ in range(3):  # (the light, then the folds, then the light again: the folds move the middle a little)
        now = np.median(Y(out)[sel])
        target = np.median(Y(view[..., :3])[want["sel"]])
        gain *= float(target / max(now, 1e-4))
        out = exposure(frame, gain, robe)
        # the folds: as front_folds.py deepens the views (their two sizes; the frame is half the photo's size), as much
        # as brings the shadows (the darkest tenth) down to the view's
        best = (1e9, 1.0, out)
        for boost in np.arange(1.0, 3.01, 0.25):
            rgba = np.dstack([out, np.full(out.shape[:2], 255, np.uint8)])
            got = front_folds.folds(rgba, float(boost), frame.shape[0] / front_folds.PHOTO_H, 56.0, 8.0, 0.0)[..., :3]
            L = lab_of(got)[..., 0][sel]
            miss = abs(np.log(np.percentile(L, 10) / np.median(L)) - np.log(want["p"][0] / want["p"][1]))
            if miss < best[0]:
                best = (miss, float(boost), got)
        out = best[2]
    # the bright half of the cloth: the view's (its middle, bright tenth and brightest fiftieth): no stronger sheen
    lab = lab_of(out)
    L = np.maximum(lab[..., 0], 0.5)
    have = np.percentile(L[sel], [50, 90, 98])
    xs, ys = np.log(have), np.log(want["p"][1:])
    f = np.interp(np.log(L), [xs[0] - 5, *xs, xs[2] + 5], [ys[0] - 5, *ys, ys[2] + 5 * (ys[2] - ys[1]) / max(xs[2] - xs[1], 1e-3)])
    w = front_folds.red_weight(lab, np.full(frame.shape[:2], 255, np.uint8)) * keep
    lab[..., 0] = L * np.exp(w * (f - np.log(L)))
    out = bgr_of(lab)
    # the red's colour: the view's colourfulness and hue
    lab = lab_of(out)
    now = cloth(out)
    turn = np.arctan2(want["b"], want["a"]) - np.arctan2(now["b"], now["a"])
    c, s = np.cos(turn), np.sin(turn)
    A, B = lab[..., 1] * c - lab[..., 2] * s, lab[..., 1] * s + lab[..., 2] * c
    kc = want["c"] / max(now["c"], 1e-3)
    w = front_folds.red_weight(lab, np.full(frame.shape[:2], 255, np.uint8)) * keep  # (the red cloth as it is now, brighter)
    lab[..., 1], lab[..., 2] = lab[..., 1] + w * (A * kc - lab[..., 1]), lab[..., 2] + w * (B * kc - lab[..., 2])
    return bgr_of(lab), gain, best[1], want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("puppet"); ap.add_argument("out")
    ap.add_argument("--boost", type=float, default=2.0)
    ap.add_argument("--sleeve-boost", type=float, default=1.6)
    ap.add_argument("--ridge", type=float, default=0.2)
    ap.add_argument("--soft", type=float, default=0.6, help="the back frame's fine sheen: 1 = as in the video, 0.6 = calmer")
    ap.add_argument("--deep", action="store_true", help="key 12: the deeper red on top (make_palette.py --light 0.8 --contrast 1.15 --colour 0.9)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # ---- the front: the photo, treated as the key's front pictures were
    photo = cv2.imread(PHOTO, cv2.IMREAD_UNCHANGED)
    h, w = photo.shape[:2]
    sc = h / front_folds.PHOTO_H
    body = front_folds.folds(photo, a.boost, sc, 34.0, 2.5, a.ridge)
    sleeve = front_folds.folds(photo, a.sleeve_boost, sc, 34.0, 2.5, a.ridge)
    m = np.maximum(*(cv2.imread(os.path.join(PARTS, n), cv2.IMREAD_UNCHANGED)[..., 3] for n in ("up_l.png", "up_r.png")))
    m = cv2.GaussianBlur(cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255, (0, 0), 3)[..., None]
    front = photo.copy()
    front[..., :3] = np.clip(body[..., :3] * (1 - m) + sleeve[..., :3] * m + 0.5, 0, 255).astype(np.uint8)
    # ---- the back: the new video's frame in the look of the key's own back view
    frame = cv2.imread(NEW_BACK)
    v = np.load(os.path.join(a.puppet, "views.npz"))
    view = v["pictures"][int(np.argmin(np.abs(v["angles"] - 180)))]
    back, gain, boost, want = back_picture(frame, view, a.ridge, a.soft)
    got = cloth(back)
    print("back: exposure x%.2f, folds x%.2f | red cloth L* (dark tenth, middle, bright tenth, brightest fiftieth), colourfulness: the key's view %.1f %.1f %.1f %.1f, %.1f | the picture %.1f %.1f %.1f %.1f, %.1f"
          % (gain, boost, *want["p"], want["c"], *got["p"], got["c"]))
    if a.deep:
        front = make_palette.deepen(front, **DEEP)
        back = make_palette.deepen(np.dstack([back, np.full(back.shape[:2], 255, np.uint8)]), **DEEP)[..., :3]
    cv2.imwrite(os.path.join(a.out, "front.png"), front)
    cv2.imwrite(os.path.join(a.out, "back.png"), back)
    # ---- a sheet to look at: old front | new front | old back | the new video's frame | new back | the key's back view
    white = lambda im: (im[..., :3] * (im[..., 3:] / 255.0) + 255 * (1 - im[..., 3:] / 255.0)).astype(np.uint8)
    fit = lambda im: cv2.resize(im, (int(im.shape[1] * 1024 / im.shape[0]), 1024), interpolation=cv2.INTER_AREA)
    if a.deep:
        view = make_palette.deepen(view, **DEEP)
    sheet = np.hstack([fit(white(photo)), fit(white(front)), fit(cv2.imread(OLD_BACK)), fit(frame), fit(back), fit(white(view))])
    cv2.imwrite(os.path.join(a.out, "check.jpg"), sheet, [1, 90])
    print("wrote", a.out, "(front.png, back.png, check.jpg)")


if __name__ == "__main__":
    main()
