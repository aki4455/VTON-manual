"""A copy of a puppet folder (live_puppet.py's pictures) whose red velvet has deeper folds. The folds are the pictures'
own: their light and shade is made stronger (a fold's shadow darker, its ridge a little brighter); gold, belt, trims,
lilac sleeves and the cloth's broad light are not changed.
  - the FRONT pictures (the product photo's parts): trunk.png and trunk_lit.png by --boost, the red over-sleeves up_l.png
    and up_r.png by --sleeve-boost;
  - the side and back pictures (views.npz, cut from the AI video) by --views-boost (1 = copied as they are).
    python front_folds.py <puppet folder> <new folder> [--boost 2.0] [--sleeve-boost 1.6] [--views-boost 1.0]
                          [--ridge 0.45] [--size 34] [--fine 2.5] [--views-size 56] [--views-fine 8]
boost: factor on the folds' contrast; ridge: the most a fold's top may get brighter (0.45 = 1.57 times; 0.2 = 1.22 times:
softer highlights, the depth then comes from the darker shadows); size: folds wider than about this many pixels (of the
2048 pixel high photo) count as broad light and stay; fine: detail finer than this (weave, noise) is not boosted. The
views have their own two sizes (also in the photo's pixels): the video's folds are broader, and its fine grain must not
be made stronger."""
import argparse, os, shutil
import cv2, numpy as np

def red_weight(lab, alpha):
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(B, A)); C = np.hypot(A, B)
    w = np.clip((A - 12) / 10, 0, 1) * np.clip((48 - hue) / 10, 0, 1) * np.clip((hue + 15) / 10, 0, 1) * np.clip((C - 15) / 10, 0, 1)
    return (w * (alpha > 250)).astype(np.float32)


def folds(rgba, boost, scale=1.0, size=34.0, fine_=2.5, ridge=0.45):
    """rgba: h x w x 4 uint8 (BGR + alpha); scale: the picture's size against the photo's (the views are smaller);
    size, fine_, ridge: as the options --size, --fine, --ridge."""
    if boost == 1:
        return rgba
    bgr = rgba[..., :3].astype(np.float32) / 255.0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = np.maximum(lab[..., 0], 0.5)
    w = red_weight(lab, rgba[..., 3])
    logL = np.log(L)
    blur = lambda m, s: cv2.GaussianBlur(m, (0, 0), s, borderType=cv2.BORDER_REPLICATE)

    def low(s):  # the cloth's own light at scale s (gold and trims do not count)
        n = blur(w, s)
        return blur(logL * w, s) / np.maximum(n, 1e-3), n

    broad, n1 = low(size * scale)
    fine, n2 = low(max(fine_ * scale, 0.8))
    band = (fine - broad) * np.clip(n1 / 0.25, 0, 1) * np.clip(n2 / 0.6, 0, 1)  # the folds: between fine and broad
    gain = np.exp(np.clip((boost - 1) * band, -0.9, ridge))  # (shadows may deepen more than ridges brighten)
    we = cv2.GaussianBlur(w, (0, 0), 1.0)
    k = 1 + we * (gain - 1)
    out = lab.copy()
    out[..., 0] = L * k
    kc = 1 + (k - 1) * 0.6  # the colour follows the brightness in part (dark velvet is less colourful)
    out[..., 1] = lab[..., 1] * kc
    out[..., 2] = lab[..., 2] * kc
    res = rgba.copy()
    res[..., :3] = np.clip(cv2.cvtColor(out.astype(np.float32), cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)
    return res


PHOTO_H = 2048.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--boost", type=float, default=2.0)
    ap.add_argument("--sleeve-boost", type=float, default=1.6)
    ap.add_argument("--views-boost", type=float, default=1.0)
    ap.add_argument("--size", type=float, default=34.0)
    ap.add_argument("--fine", type=float, default=2.5)
    ap.add_argument("--views-size", type=float, default=56.0)
    ap.add_argument("--views-fine", type=float, default=8.0)
    ap.add_argument("--ridge", type=float, default=0.45, help="the most a fold's ridge may get brighter (natural log: 0.45 = x1.57)")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    parts = {"trunk": a.boost, "trunk_lit": a.boost, "up_l": a.sleeve_boost, "up_r": a.sleeve_boost}
    for name in sorted(os.listdir(a.src)):
        p, q = os.path.join(a.src, name), os.path.join(a.dst, name)
        if os.path.lexists(q):
            os.remove(q)
        if name.endswith(".jpg"):
            continue
        if name.endswith(".png") and name[:-4] in parts:
            im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            cv2.imwrite(q, folds(im, parts[name[:-4]], im.shape[0] / PHOTO_H, a.size, a.fine, a.ridge))
            print("folds x%.2f:" % parts[name[:-4]], q, flush=True)
        elif name == "views.npz" and a.views_boost != 1:
            d = dict(np.load(p))
            sc = float(d["scale"]) if "scale" in d else d["pictures"].shape[1] / PHOTO_H  # (the views' size against the photo's)
            d["pictures"] = np.stack([folds(x, a.views_boost, sc, a.views_size, a.views_fine, a.ridge) for x in d["pictures"]])
            np.savez_compressed(q, **d)
            print("folds x%.2f (scale %.3f):" % (a.views_boost, sc), q, flush=True)
        else:
            shutil.copy(os.path.realpath(p), q)


if __name__ == "__main__":
    main()
