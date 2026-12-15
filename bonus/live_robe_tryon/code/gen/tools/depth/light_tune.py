"""Offline: the 3D light with several settings on recorded frames (k8run.py rec_*.npz). python tune.py out.jpg rec_dir:frame ..."""
import sys, os, numpy as np, cv2, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_shade as LS
VARIANTS = [
    ("key 8", None),
    ("now", dict()),
    ("stronger", dict(AMBIENT=0.25, WRAP=0.25, STRENGTH=1.0, LIGHT=(-0.45, -0.50, 0.9), TRUNK_ROUND=0.18)),
    ("front light", dict(AMBIENT=0.20, WRAP=0.20, STRENGTH=1.0, LIGHT=(0.0, -0.35, 1.0), TRUNK_ROUND=0.20)),
]
base = {k: getattr(LS, k) for k in ("AMBIENT", "WRAP", "STRENGTH", "LIGHT", "TRUNK_ROUND", "SLEEVE_ROUND", "CONTACT", "CONTACT_SIZE")}
rows = []
for spec in sys.argv[2:]:
    d, k = spec.split(":")
    z = np.load(f"{d}/rec_{int(k):04d}.npz")
    res, a, top, cov, tl = z["res"].astype(np.float32), z["alpha"].astype(np.float32) / 255, z["top"].astype(np.float32) / 255, z["cov"], float(z["tl"])
    H, W = res.shape[:2]
    ys, xs = np.nonzero(a > 0.5)
    y0, y1 = max(ys.min() - 20, 0), min(ys.max() + 20, H); x0, x1 = max(xs.min() - 20, 0), min(xs.max() + 20, W)
    tiles = []
    for name, v in VARIANTS:
        if v is None:
            out = res
        else:
            for kk, vv in base.items(): setattr(LS, kk, vv)
            for kk, vv in v.items(): setattr(LS, kk, vv)
            sh = LS.Shader()
            with torch.no_grad():
                c = torch.from_numpy(cov).cuda()[None]
                s = sh.shade(c[:, :1], c[:, 1:2], torch.tensor([tl * H / 4], device="cuda"))
                s = F.interpolate(s, size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            m = 1 + (np.clip(s, 1e-3, None) ** 0.4545 - 1) * a * (1 - top)
            out = np.clip(res * m[..., None], 0, 255)
        t = out[y0:y1, x0:x1].astype(np.uint8)
        t = cv2.resize(t, (int(t.shape[1] * 520 / t.shape[0]), 520), interpolation=cv2.INTER_AREA)
        cv2.putText(t, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(t)
    rows.append(np.hstack(tiles))
w = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite(sys.argv[1], np.vstack(rows), [1, 88])
