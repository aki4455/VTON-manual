"""A copy of a puppet folder (live_puppet.py's pictures) whose red velvet is deeper: darker, a little more contrast and
less colourful, like the robe in the new AI video under room light. Gold, belt, lining and skin are not changed.
    python make_palette.py <puppet folder> <new folder> [--light 0.75] [--contrast 1.15] [--colour 0.85]
light: the red cloth's brightness factor (at its middle brightness); contrast: >1 makes the folds' shadows deeper than its
bright parts; colour: factor on the red's colourfulness."""
import argparse, os, shutil
import cv2, numpy as np

MID = 25.0  # the photo's red cloth: middle brightness (L*)


def deepen(rgba, light=0.75, contrast=1.15, colour=0.85):
    """rgba: h x w x 4 uint8 (BGR + alpha). Returns the same with the red cloth deepened (light, contrast, colour: as
    the options)."""
    bgr = rgba[..., :3].astype(np.float32) / 255.0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(B, A)); C = np.hypot(A, B)
    # red cloth: red hue, colourful (gold's hue is about 60-70 degrees, the lilac's is negative)
    w = np.clip((A - 12) / 10, 0, 1) * np.clip((48 - hue) / 10, 0, 1) * np.clip((hue + 15) / 10, 0, 1) * np.clip((C - 15) / 10, 0, 1)
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 0.8)
    Ln = MID * light * np.power(np.maximum(L, 0.1) / MID, contrast)
    Ln = np.minimum(Ln, L)  # never brighter
    k = colour * Ln / np.maximum(L, 0.1)  # the colour follows the brightness, times the colour factor
    out = np.stack([L + w * (Ln - L), A + w * (A * k - A), B + w * (B * k - B)], -1)
    res = rgba.copy()
    res[..., :3] = np.clip(cv2.cvtColor(out.astype(np.float32), cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--light", type=float, default=0.75)
    ap.add_argument("--contrast", type=float, default=1.15)
    ap.add_argument("--colour", type=float, default=0.85)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    deep = lambda x: deepen(x, a.light, a.contrast, a.colour)
    for name in sorted(os.listdir(a.src)):
        p = os.path.join(a.src, name)
        q = os.path.join(a.dst, name)
        if os.path.lexists(q):
            os.remove(q)
        if name.endswith(".png"):
            im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            cv2.imwrite(q, deep(im) if im.ndim == 3 and im.shape[2] == 4 else im)
        elif name == "views.npz":
            d = dict(np.load(p))
            d["pictures"] = np.stack([deep(x) for x in d["pictures"]])
            np.savez_compressed(q, **d)
        elif name.endswith(".jpg"):
            continue
        else:
            shutil.copy(os.path.realpath(p), q)
        print("wrote", q, flush=True)


if __name__ == "__main__":
    main()
