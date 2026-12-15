"""How much light and shade the robe's red cloth has in comparison videos (views_compare.py's <clip>.mp4: columns
camera | key ... side by side). Per column: the cloth's fold contrast (how strongly its brightness goes up and down over
a few pixels: the folds; in % of the brightness) and its brightness range (dark 5% to bright 5%, as a ratio).
    python flatness.py <folder with the mp4s> --names "camera,key 10,key 11,key 12" [--every 5]"""
import argparse, glob, json, os
import cv2, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--names", required=True); ap.add_argument("--every", type=int, default=5)
a = ap.parse_args(); names = a.names.split(",")


def red(lab):
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(B, A)); C = np.hypot(A, B)
    return (np.clip((A - 12) / 10, 0, 1) * np.clip((48 - hue) / 10, 0, 1) * np.clip((hue + 15) / 10, 0, 1) * np.clip((C - 15) / 10, 0, 1)).astype(np.float32)


out = {}
for p in sorted(glob.glob(os.path.join(a.folder, "*.mp4"))):
    cap = cv2.VideoCapture(p); k = 0; acc = {n: [] for n in names[1:]}
    while True:
        ok, f = cap.read()
        if not ok:
            break
        k += 1
        if k % a.every:
            continue
        w = f.shape[1] // len(names)
        for i, n in enumerate(names):
            if i == 0:
                continue
            im = f[30:, i * w:(i + 1) * w].astype(np.float32) / 255  # (below the label strip)
            lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB); m = red(lab)
            if m.sum() < 2000:
                continue
            Y = np.maximum(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 0.004); lg = np.log(Y)
            blur = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
            low = lambda s: blur(lg * m, s) / np.maximum(blur(m, s), 1e-3)
            band = (low(1.5) - low(9.0)) * (blur(m, 9.0) > 0.7)
            sel = (m > 0.8) & (blur(m, 9.0) > 0.7)
            if sel.sum() < 1500:
                continue
            v = Y[sel]
            acc[n].append((float(np.sqrt((band[sel] ** 2).mean())) * 100, float(np.percentile(v, 95) / max(np.percentile(v, 5), 1e-3))))
    out[os.path.basename(p)[:-4]] = {n: [round(float(np.mean([x[j] for x in v])), 2) for j in (0, 1)] if v else None for n, v in acc.items()}
    print(os.path.basename(p)[:-4], out[os.path.basename(p)[:-4]], flush=True)
mean = {n: [round(float(np.mean([c[n][j] for c in out.values() if c[n]])), 2) for j in (0, 1)] for n in names[1:]}
print("MEAN (fold contrast %, bright/dark ratio):", mean)
json.dump({"clips": out, "mean": mean}, open(os.path.join(a.folder, "flatness.json"), "w"), indent=1)
