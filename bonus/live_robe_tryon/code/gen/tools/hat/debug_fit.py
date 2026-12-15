"""The head fit on chosen frames of a dumped clip: face points (green), ears (magenta), the average face placed by the
raw fit (yellow), the head's ellipsoids at the smoothed pose (skull cyan, face blue, neck white), and the turban.
python debug_fit.py clip i,i,i out.jpg"""
import os, sys, math
import cv2, numpy as np
S = os.environ.get("HAT_DIR", "/home/user/projects/VTON-advanced/gen/out/hat/turban")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_hat
J = dict(nose=0, l_eye=1, r_eye=2, l_ear=3, r_ear=4, l_shoulder=5, r_shoulder=6, l_hip=11, r_hip=12)


class P:
    def __init__(self, xy, sc):
        self.xy, self.score = xy, sc
    def __getitem__(self, k):
        return self.xy[J[k]]
    def s(self, k):
        return float(self.score[J[k]])


def points_turn(pts):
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


def outline(c, r, R, at, size):
    p, _, _ = live_hat.ellipsoid(c, r, 64)
    q = (at + size * (p @ R.T)[:, :2]).astype(np.float32)
    return cv2.convexHull(q).astype(np.int32)


if __name__ == "__main__":
    name, want, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
    d = os.path.join(S, "dump", name)
    pz = np.load(os.path.join(d, "points.npz"))
    hat = live_hat.Hat(os.path.join(S, "views"))
    tiles = []
    for i in range(max(want) + 1):
        xy, sc = pz["xy"][i], pz["score"][i]
        if not (np.isfinite(xy).all() and sc[5:7].min() > 0.2):
            continue
        pts = P(xy, sc)
        tl = None
        if min(sc[11], sc[12]) > 0.3:
            tl = float(np.linalg.norm((xy[5] + xy[6] - xy[11] - xy[12]) / 2))
        if tl is None or tl < 1.0 * np.linalg.norm(xy[5] - xy[6]):
            tl = 1.2 * float(np.linalg.norm(xy[5] - xy[6]))
        fit = dict(turn=points_turn(pts), tl=tl)
        if i not in want:
            hat.pose(pts, fit["turn"], fit["tl"], float(pz["t"][i]))
            continue
        f = cv2.imread(os.path.join(d, f"{i:04d}.jpg"))
        m = np.load(os.path.join(d, f"{i:04d}_m.npz"))
        o = f.copy()
        hat.put_on(o, dict(points=pts, hands=m["hands"]), fit, float(pz["t"][i]))
        at, size, turn, tilt, face, nod = hat.pose.last
        R = live_hat.rotation(turn, nod, tilt)
        g = f.copy()
        for (c, r), col in (((live_hat.FACE_C, live_hat.FACE_R), (255, 80, 0)), ((live_hat.NECK_C, live_hat.NECK_R), (255, 255, 255)),
                            (((0.0, -0.45, 1.4), (1.18, 1.35, 1.5)), (255, 255, 0))):
            cv2.polylines(g, [outline(c, r, R, at, size)], True, col, 1, cv2.LINE_AA)
        q = xy[23:91]
        for k in range(68):
            cv2.circle(g, (int(q[k, 0]), int(q[k, 1])), 1, (0, 255, 0) if sc[23 + k] > 0.5 else (0, 0, 255), -1)
        for k in (3, 4):
            cv2.circle(g, (int(xy[k, 0]), int(xy[k, 1])), 3, (255, 0, 255) if sc[k] > 0.4 else (80, 0, 80), -1)
        if hat.pose.fitted is not None:
            p = hat.pose.fitted
            Rf = live_hat.rotation(p[3], p[4], p[5])
            X = np.array(list(live_hat.TEMPLATE.values()))
            u = p[:2] + math.exp(p[2]) * (X @ Rf.T)[:, :2]
            for x_, y_ in u:
                cv2.drawMarker(g, (int(x_), int(y_)), (0, 255, 255), cv2.MARKER_CROSS, 7, 1)
        cv2.putText(g, "%s turn %d nod %d size %.0f" % ("face" if face else "body", turn, nod, size), (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cx, cy = int(at[0]), int(at[1])
        r = int(3.2 * size)
        x0, y0 = max(cx - r, 0), max(cy - int(3.2 * size), 0)
        x1, y1 = min(cx + r, f.shape[1]), min(cy + int(2.6 * size), f.shape[0])
        a, b = cv2.resize(g[y0:y1, x0:x1], (300, int(300 * (y1 - y0) / (x1 - x0)))), cv2.resize(o[y0:y1, x0:x1], (300, int(300 * (y1 - y0) / (x1 - x0))))
        tiles.append(np.vstack([a, b]))
    hmax = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((hmax - t.shape[0], t.shape[1], 3), np.uint8)]) for t in tiles]
    cv2.imwrite(out, np.hstack(tiles), [1, 90])
