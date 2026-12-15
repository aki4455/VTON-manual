"""The turban against the real head on dumped test clips (dump_points.py), for some versions: hair left showing above
the eyebrows (outside the turban), turban beyond the head (overhang), its lowest point in the middle (the band), and
its top against the head's top beside the feather. Units: eye distances (areas: squared).
python hat_metrics.py name:views_folder:focal:seen|usual ...  (usual: the nod against the person's usual nod, as before)"""
import math, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_hat
S = os.environ.get("HAT_DIR", "/home/user/projects/VTON-advanced/gen/out/hat/turban")  # (its dump/: dump_points.py)
T = "/home/user/projects/VTON-advanced/gen/out/hat/turban"
CLIPS = ["sweater_webcam", "broad_man_talking", "woman_big_hair", "zumba_longhair", "woman_hoodie_behind_head", "woman_curly"]
VARIANTS = [(a.split(":")[0], a.split(":")[1], float(a.split(":")[2]), a.split(":")[3]) for a in sys.argv[1:]] or [
    ("old", T + "/v1_deployed/views", 0.0, "usual"), ("new", T + "/views", 1.25, "seen")]

class P:
    def __init__(self, xy, sc): self.xy, self.score = xy, sc

def turn_of(xy, sc):
    if min(sc[5], sc[6]) < 0.3: return None, None
    d = float(xy[5][0] - xy[6][0])
    tl = float(np.linalg.norm((xy[5] + xy[6] - xy[11] - xy[12]) / 2)) if min(sc[11], sc[12]) > 0.3 else None
    if tl is None or tl < 1.0 * np.linalg.norm(xy[5] - xy[6]): tl = 1.2 * float(np.linalg.norm(xy[5] - xy[6]))
    return None, tl

res = {}
for vname, folder, focal, mode in VARIANTS:
    live_hat.FOCAL = focal
    hat = live_hat.Hat(folder)
    hat.ready()
    if mode == "usual":
        hat.drawer.models[hat.key]["nod"] = None
    else:
        hat.drawer.models[hat.key]["nod"] = float(np.load(os.path.join(folder, "hat3d.npz"))["photo_nod"]) if "photo_nod" in np.load(os.path.join(folder, "hat3d.npz")).files else 2.9
        hat.pose.nod_ref = hat.drawer.models[hat.key]["nod"]
    for name in CLIPS:
        z = np.load(f"{S}/dump/{name}/points.npz")
        hat.reset()
        rows = []
        for i in range(len(z["t"])):
            xy, sc = z["xy"][i].astype(float), z["score"][i].astype(float)
            if not np.isfinite(xy).all() or sc[5:7].min() < 0.2: continue
            pts = P(xy, sc)
            _, tl = turn_of(xy, sc)
            fr_shape = (1024, 576)
            job = hat.start(dict(points=pts), dict(turn=None, tl=tl), float(z["t"][i]), fr_shape)
            got = job.result() if job is not None else None
            if got is None or i % 3: continue
            g = live_hat.HeadPose().face(pts)
            if g is None or abs(g[2]) > 15: continue
            q = xy[23:91]; er, el = q[36:42].mean(0), q[42:48].mean(0); m = (er + el) / 2; dd = el - er
            iod = float(np.hypot(*dd))
            if abs(math.degrees(math.atan2(dd[1], dd[0]))) > 10: continue
            cls = np.load(f"{S}/dump/{name}/{i:04d}_m.npz")["cls"]
            cls = cv2.resize(cls, (fr_shape[1], fr_shape[0]), interpolation=cv2.INTER_NEAREST)
            headm = np.isin(cls, (1, 2, 9)).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(headm)
            c = lab[min(int(m[1]), fr_shape[0] - 1), min(int(m[0]), fr_shape[1] - 1)]
            if c == 0: continue
            headm = lab == c
            hair = headm & (cls == 2)
            pic, x0, y0 = got
            al = np.zeros(fr_shape, bool)
            al[y0:y0 + pic.shape[0], x0:x0 + pic.shape[1]] = pic[:, :, 3] > 128
            yy = np.arange(fr_shape[0])[:, None]
            above = yy < m[1] - 0.3 * iod  # (above the eyebrows)
            hair_out = (hair & above & ~al).sum() / iod ** 2
            over = (al & ~headm).sum() / iod ** 2
            col = al[:, int(round(m[0]))]
            ys = np.nonzero(col[:int(m[1])])[0]
            band = (ys.max() - m[1]) / iod if len(ys) else np.nan
            tops = []
            for sx in (-0.6, 0.6):  # (beside the feather: the turban's own top, and the head's, in these columns)
                cx = int(round(m[0] + sx * iod))
                if not 0 <= cx < fr_shape[1]: continue
                a_ = np.nonzero(al[:, cx])[0]; h_ = np.nonzero(headm[:, cx])[0]
                if len(a_) and len(h_): tops.append(((a_.min() - m[1]) / iod, (h_.min() - m[1]) / iod))
            ttop = max(t[0] for t in tops) if tops else np.nan
            htop = min(t[1] for t in tops) if tops else np.nan
            rows.append((hair_out, over, band, ttop, htop, iod))
        r = np.median(np.array(rows), 0) if rows else [np.nan] * 6
        res[(vname, name)] = r
        print(f"{vname:>4} {name:>25}: n {len(rows):3d}  hair showing {r[0]:.2f}  overhang {r[1]:.2f}  band {r[2]:+.2f}  top at x+-0.6: turban {r[3]:+.2f} head {r[4]:+.2f}  (iod {r[5]:.0f}px)", flush=True)
