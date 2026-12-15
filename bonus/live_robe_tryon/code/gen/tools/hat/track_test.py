"""The turban on the dumped test clips (dump_points.py): the head tracker and the drawing of live_hat, offline.
python track_test.py <views folder> <out folder> clip,clip,..."""
import glob, os, sys, math
import cv2, numpy as np
S = os.environ.get("HAT_DIR", "/home/user/projects/VTON-advanced/gen/out/hat/turban")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_hat
if os.environ.get("HAT_FOCAL"):  # (perspective: the camera's focal length in picture heights; 0: none)
    live_hat.FOCAL = float(os.environ["HAT_FOCAL"])
views, out, names = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
os.makedirs(out, exist_ok=True)
J = dict(nose=0, l_eye=1, r_eye=2, l_ear=3, r_ear=4, l_shoulder=5, r_shoulder=6, l_hip=11, r_hip=12)


class P:
    def __init__(self, xy, sc):
        self.xy, self.score = xy, sc
    def __getitem__(self, k):
        return self.xy[J[k]]
    def s(self, k):
        return float(self.score[J[k]])


def points_turn(pts):  # (live_puppet.points_turn)
    if min(pts.s("l_shoulder"), pts.s("r_shoulder")) < 0.3:
        return None
    d = float(pts["l_shoulder"][0] - pts["r_shoulder"][0])
    facing = np.mean([pts.s("nose"), pts.s("l_eye"), pts.s("r_eye")]) > 0.45
    if d <= 0 and not facing:
        return 180.0
    tl = None
    if min(pts.s("l_hip"), pts.s("r_hip")) > 0.3:
        tl = float(np.linalg.norm((pts["l_shoulder"] + pts["r_shoulder"] - pts["l_hip"] - pts["r_hip"]) / 2))
    if tl is None:
        tl = abs(d) / 0.70
    c = float(np.clip(d / max(0.72 * tl, 1), -1, 1))
    angle = float(np.degrees(np.arccos(c)))
    mid = (pts["l_shoulder"][0] + pts["r_shoulder"][0]) / 2
    return angle if pts["nose"][0] < mid else -angle


import time
hat = live_hat.Hat(views)
spent = []
for name in names:
    d = os.path.join(S, "dump", name)
    pz = np.load(os.path.join(d, "points.npz"))
    hat.reset()
    frames, track = [], []
    n = len(pz["t"])
    video = cv2.VideoWriter(os.path.join(out, name + ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (576, 1024))
    for i in range(n):
        f = cv2.imread(os.path.join(d, f"{i:04d}.jpg"))
        m = np.load(os.path.join(d, f"{i:04d}_m.npz"))
        xy, sc = pz["xy"][i], pz["score"][i]
        o = f.copy()
        if np.isfinite(xy).all() and sc[5:7].min() > 0.2:
            pts = P(xy, sc)
            tl = None
            if min(sc[11], sc[12]) > 0.3:
                tl = float(np.linalg.norm((xy[5] + xy[6] - xy[11] - xy[12]) / 2))
            if tl is None or tl < 1.0 * np.linalg.norm(xy[5] - xy[6]):
                tl = 1.2 * float(np.linalg.norm(xy[5] - xy[6]))
            fit = dict(turn=points_turn(pts), tl=tl)
            masks = dict(points=pts, hands=m["hands"])
            t0 = time.perf_counter()
            hat.put_on(o, masks, fit, float(pz["t"][i]))
            spent.append(time.perf_counter() - t0)
            track.append(hat.pose.last)
        else:
            track.append(None)
        video.write(o)
        frames.append(o)
    video.release()
    pick = np.linspace(0, n - 1, 8).astype(int)
    tiles = []
    for i in pick:
        t = frames[i]
        if track[i] is not None:
            at, size, turn, tilt, face, nod = track[i]
            cv2.putText(t, "%s turn %d nod %d tilt %d" % ("face" if face else "body", turn, nod, tilt), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(cv2.resize(t, (288, 512), interpolation=cv2.INTER_AREA))
    cv2.imwrite(os.path.join(out, name + ".jpg"), np.hstack(tiles), [1, 88])
    ok = [x for x in track if x is not None]
    if len(ok) > 5:
        at = np.array([x[0] for x in ok]); sz = np.array([x[1] for x in ok])
        jit = np.median(np.linalg.norm(np.diff(at, axis=0), axis=1) / sz[1:])
        print(f"{name:>26}: {len(ok)}/{n} frames with a turban, face seen in {np.mean([x[4] for x in ok]):.0%}, median move per frame {jit:.3f} eye distances", flush=True)
    else:
        print(name, "too few", len(ok))
print("put_on: median %.1f ms, 95%% %.1f ms" % (1000 * np.median(spent[5:]), 1000 * np.percentile(spent[5:], 95)))
