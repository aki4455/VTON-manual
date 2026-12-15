"""A headdress (the red robe's turban) on the person's head, frame by frame.

Key 8's AI teacher (FASHN VTON 1.5) dresses only the body: it never puts on a hat, so a headdress is not learnt like
key 8's garments. It is a stiff thing: a 3D model of it (TRELLIS, made from the robe's photo; where the photo sees it,
the photo's own pixels) is drawn with OpenGL each frame at the head's place, size, turn, nod and tilt, as a webcam
sees it (perspective: its nearer parts bigger; FOCAL) (gen/tools/hat/hat_views.py -> assets/hats/<name>/hat3d.npz).
An average head (ellipsoids: skull, face, neck) hides the parts behind it; the real hands stay in front.

The head: an average face (TEMPLATE: eyes, nose, mouth corners, ears in 3D) fitted to the joint detector's face points
gives its place, size, turn, nod and tilt (the nod as seen, against the photo's own: a camera below the eyes sees the
head and so the headdress from below; a turned face's size counts less); seen from behind or far aside (no face): the
ears or the shoulders, the body's turn and the person's usual nod. Smoothed over time.
The pose and the drawing run on the drawer's own thread while the robe is placed (WithHat.draw starts them,
WithHat.compose blends the result): about 1.5 ms more per frame on the frame's own path.
Head units: the distance between the two eyes' middles ("eye distance"); head axes: x to the person's left, y down,
z backwards (from the face to the back of the head), the eyes' middle at 0. Turn angle as in live_puppet: 0 facing the
camera, +90 with the person's left side to the camera (the nose points to the picture's left), 180 from behind.

Use: make(LiveClass, folder) -> a live_puppet.LivePuppet (or live_ai) class that also draws the headdress.
"""
import ctypes
import json
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import cv2
import numpy as np

FACE = 23  # the 68 face points' first index among the joint detector's 133
K_YAW = 1.45  # (first guess) the nose tip's offset from the cheeks' middle, over half their width = K_YAW * sin(turn)
# An average face in head units (eye distances; adult averages): which face point, where in 3D. The joint detector's
# face points: eyes (36-41, 42-47: their middles), nose tip 30, nose base 33, mouth corners 48 / 54, chin 8; and the
# ears (its body points 3 / 4). x to the person's left, y down, z backwards; the eyes' middle at 0.
TEMPLATE = dict(r_eye=(-0.5, 0.0, 0.0), l_eye=(0.5, 0.0, 0.0), nose=(0.0, 0.51, -0.35), nose_base=(0.0, 0.71, -0.13),
                r_mouth=(-0.40, 1.06, 0.19), l_mouth=(0.40, 1.06, 0.19), chin=(0.0, 1.75, 0.03),
                l_ear=(1.14, 0.24, 1.35), r_ear=(-1.14, 0.24, 1.35))
# (the chin is left out: it drops when the mouth opens, which would look like a nod)
WEIGHT = dict(r_eye=1.0, l_eye=1.0, nose=1.0, nose_base=0.8, r_mouth=0.3, l_mouth=0.3, chin=0.0, l_ear=0.7, r_ear=0.7)


def rotation(turn, nod, tilt):
    """head axes -> picture axes (x right, y down, z away), as the neck moves: the turn (about the upright axis), then
    the nod (down +) about the head's own ear-to-ear axis, then the tilt about the head's own front-to-back axis. (So a
    nod is a nod at every turn: seen from the side it tips the face in the picture.)"""
    a, b, c = (math.radians(v) for v in (turn, nod, tilt))
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return ry @ rx @ rz


def fit_head(xy, w, X, start, iters=12):
    """The head pose that puts the average face's points X (n x 3) on the picture's points xy (n x 2), weights w: the
    picture is taken as seen from far (no perspective): xy = at + size * (R X)[:2]. start: (x, y, log size, turn, nod,
    tilt). Damped Gauss-Newton with a robust weight (points far off, like a hidden eye guessed at the nose, count less)."""
    p = np.array(start, float)
    lam = 1e-2

    def res(q):
        R = rotation(q[3], q[4], q[5])
        return ((q[:2] + math.exp(q[2]) * (X @ R.T)[:, :2] - xy) * np.sqrt(w)[:, None]).ravel()

    scale = math.exp(p[2])
    r = res(p)
    for _ in range(iters):
        robust = 1.0 / np.sqrt(1.0 + (r.reshape(-1, 2) ** 2).sum(1) / (0.12 * scale) ** 2)  # (soft L1)
        rw = np.repeat(np.sqrt(robust), 2)
        J = np.empty((len(r), 6))
        for k, h in enumerate((0.5, 0.5, 1e-3, 0.3, 0.3, 0.3)):
            q = p.copy()
            q[k] += h
            J[:, k] = (res(q) - r) / h
        Jw, rw_r = J * rw[:, None], r * rw
        A = Jw.T @ Jw
        g = Jw.T @ rw_r
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-6), -g)
        q = p + step
        q[4] = float(np.clip(q[4], -45, 45))
        r2 = res(q)
        if (r2 * rw) @ (r2 * rw) < rw_r @ rw_r:
            p, r, lam = q, r2, lam * 0.3
            if np.abs(step).max() < 1e-3:
                break
        else:
            lam *= 10
    return p, float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2, 0).sum()) / math.exp(p[2]))
EARS = (0.15, 1.25)  # the ears' middle below and behind the eyes' middle (eye distances)
NECK = 1.3  # the neck's turning axis behind the eyes (eye distances)


class OneEuro:
    """The One Euro filter (Casiez 2012), as live_puppet's: steady when still, quick when moving."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x = self.dx = self.t = None

    @staticmethod
    def alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, x, t, scale=1.0):
        x = np.asarray(x, float)
        if self.x is None or t - self.t > 1.0 or t <= self.t:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return self.x
        dt = t - self.t
        dx = (x - self.x) / dt / scale
        self.dx = self.dx + self.alpha(self.d_cutoff, dt) * (dx - self.dx)
        a = self.alpha(self.min_cutoff + self.beta * float(np.linalg.norm(self.dx)), dt)
        self.x = self.x + a * (x - self.x)
        self.t = t
        return self.x


def wrap(a):
    """degrees into (-180, 180]"""
    return (a + 180.0) % 360.0 - 180.0 if a != 180.0 else 180.0


class HeadPose:
    """The head's place (the eyes' middle, in the picture), size (eye distance in pixels), turn and tilt (degrees)."""

    def __init__(self, nod_ref=0.0, steady=False):
        self.steady = steady  # (task 8-9's headdress options: the steadier way, _steady; else as before)
        self.f_at, self.f_size = OneEuro(1.2, 1.5), OneEuro(0.6, 0.8)
        self.f_turn, self.f_tilt, self.f_nod = OneEuro(1.0, 0.03), OneEuro(0.8, 0.03), OneEuro(0.8, 0.03)
        self.nod_ref = nod_ref  # (the nod of the headdress's photo, measured the same way: until a face is seen)
        self.reset()

    def reset(self):
        for f in (self.f_at, self.f_size, self.f_turn, self.f_tilt, self.f_nod):
            f.reset()
        self.nose_h = None  # this person's eyes-to-nose-base height, in eye distances (learnt while they face the camera)
        self.per_tl = None  # their eye distance in torso lengths
        self.above = None  # their eyes above the shoulders' middle, in eye distances
        self.turn = None
        self.last = None
        self.fitted = None
        self.nod0 = None  # this person's usual nod (with the camera's height: a webcam below the eyes sees it from below)
        self.nods = 0
        # (the steadier way: what the head mask and the other anchors say, learnt against the face while it is seen)
        self.k_top, self.k_w = None, None  # the eyes' middle below the head mask's top; the mask's width; in eye distances
        self.off, self.ratio = np.zeros(2), 0.0  # the face's place and size against the other anchors' (eye distances; log)
        self.yaw_off = 0.0  # the head's turn against the body's (degrees), learnt while the face is seen
        self.last_t, self.face_t, self.lost_t = None, None, None
        self.out = None  # the last placement before the filters (at, size)
        self.s_mask = None  # the size by the head mask's width, followed slowly

    def face(self, pts):
        """(eyes' middle, eye distance px, turn, tilt, nod) from the face points, or None (no face)."""
        q, sc = pts.xy[FACE:FACE + 68], pts.score[FACE:FACE + 68]
        if float(np.mean(sc[36:48])) < 0.5 or float(np.mean(sc[27:36])) < 0.5 or float(np.mean(sc[[1, 2, 14, 15]])) < 0.35:
            return None
        er, el = q[36:42].mean(0), q[42:48].mean(0)  # (the picture's left eye: the person's right one)
        m, d = (er + el) / 2, el - er
        iod = float(np.hypot(*d))
        if iod < 4:
            return None
        tilt = math.atan2(d[1], d[0])
        c, s = math.cos(tilt), math.sin(tilt)
        u = lambda p: np.array([c * (p[0] - m[0]) + s * (p[1] - m[1]), -s * (p[0] - m[0]) + c * (p[1] - m[1])])
        xl, xr = (u(q[1])[0] + u(q[2])[0]) / 2, (u(q[14])[0] + u(q[15])[0]) / 2
        if xr - xl < 1.2 * iod:
            return None
        n = (u(q[30])[0] - (xl + xr) / 2) / ((xr - xl) / 2)
        turn = -math.degrees(math.asin(float(np.clip(n / K_YAW, -1, 1))))
        size = iod / max(math.cos(math.radians(turn)), 0.5)
        if self.fitted is not None:  # (last frame's pose, when it was a face too: the fit starts there)
            start = self.fitted
        else:
            start = (m[0], m[1], math.log(size), turn, 0.0, math.degrees(tilt))
        names = list(TEMPLATE)
        pick = dict(r_eye=er, l_eye=el, nose=q[30], nose_base=q[33], r_mouth=q[48], l_mouth=q[54], chin=q[8],
                    r_ear=pts.xy[4], l_ear=pts.xy[3])
        conf = dict(r_eye=float(np.mean(sc[36:42])), l_eye=float(np.mean(sc[42:48])), nose=sc[30], nose_base=sc[33],
                    r_mouth=sc[48], l_mouth=sc[54], chin=sc[8], r_ear=pts.score[4], l_ear=pts.score[3])
        use = [k for k in names if conf[k] > (0.4 if "ear" in k else 0.3) and WEIGHT[k] > 0]
        xy = np.array([pick[k] for k in use], float)
        X = np.array([TEMPLATE[k] for k in use], float)
        w = np.array([WEIGHT[k] * conf[k] for k in use], float)
        p, err = fit_head(xy, w, X, start)
        if err > 0.35 or not np.isfinite(p).all():  # (the face points do not fit a face: not used)
            self.fitted = None
            return None
        self.fitted = p
        return p[:2].copy(), math.exp(p[2]), float(p[3]), float(p[5]), float(p[4])

    def __call__(self, pts, turn, tl, t, masks=None, shape=None):
        """(eyes' middle xy, eye distance px, turn, tilt, from the face?, nod as seen) smoothed, or None (no head)."""
        if self.steady:
            return self._steady(pts, turn, tl, t, masks, shape)
        sh = [pts.xy[5], pts.xy[6]] if min(pts.score[5], pts.score[6]) > 0.3 else None
        ms = (sh[0] + sh[1]) / 2 if sh is not None else None
        got = self.face(pts)
        if got is None:
            self.fitted = None
        if got is not None:
            at, size, yaw, tilt, nod = got
            if abs(yaw) < 35:  # (the mean so far, then slowly: about 6 s)
                self.nods += 1
                self.nod0 = nod if self.nod0 is None else self.nod0 + max(1.0 / self.nods, 0.007) * float(np.clip(nod - self.nod0, -15, 15))
            # the nod as seen (a camera below the eyes sees the head from below: the headdress too); a small face's
            # own nod is unsure: towards the person's usual one
            base = self.nod0 if self.nod0 is not None else nod
            nod = base + float(np.clip(nod - base, -25, 25)) * float(np.clip((size - 20.0) / 25.0, 0.0, 1.0))
            if abs(yaw) < 30 and tl:
                r = size / tl
                self.per_tl = r if self.per_tl is None else self.per_tl + 0.1 * (r - self.per_tl)
                if ms is not None:
                    a = (ms[1] - at[1]) / size
                    self.above = a if self.above is None else self.above + 0.1 * (a - self.above)
        else:  # from behind or the side: the body's turn, the ears or the shoulders
            if turn is None and self.turn is None:
                return None
            yaw = float(turn if turn is not None else self.turn)
            if self.per_tl is not None and tl:
                size = self.per_tl * tl
            elif self.last is not None:
                size = self.last[1]
            elif tl:
                size = 0.42 * tl
            else:
                return None
            sy = math.sin(math.radians(yaw))
            tilt = self.last[3] if self.last is not None else 0.0
            nod = self.nod0 if self.nod0 is not None else self.nod_ref  # (no face: the person's usual nod)
            if min(pts.score[3], pts.score[4]) > 0.4:
                e = (pts.xy[3] + pts.xy[4]) / 2
                at = e - size * np.array([EARS[1] * sy, EARS[0]])
            elif ms is not None:
                at = ms - size * np.array([NECK * sy, self.above or 3.1])
            else:
                return None
        if self.turn is not None:  # (no jump over +-180)
            yaw = self.turn + wrap(yaw - self.turn)
        if got is not None and self.last is not None:  # a face seen from aside: its size counts less (from the face's
            # height and the ear, which differ more between people than the eye distance does)
            sure = float(np.clip(math.cos(math.radians(yaw)) ** 3, 0.02, 1.0))
            size = math.exp(math.log(self.last[1]) + sure * (math.log(size) - math.log(self.last[1])))
        at = self.f_at(at, t, size)
        size = float(np.exp(self.f_size(math.log(size), t)))
        yaw = float(self.f_turn(yaw, t, 30.0))
        tilt = float(self.f_tilt(tilt, t, 30.0))
        nod = float(self.f_nod(nod, t, 30.0))
        self.turn = yaw
        self.last = (at, size, yaw, tilt, got is not None, nod)
        return self.last

    @staticmethod
    def _blob(masks, pts, shape):
        """(middle x, top y, width) of the parser's head-and-hair mask above the shoulders' line, frame pixels, or None."""
        if masks is None or masks.get("head") is None or shape is None:
            return None
        head = masks["head"]
        f = head.shape[0] / shape[0]
        top_rows = head.shape[0]
        if min(pts.score[5], pts.score[6]) > 0.3:
            top_rows = int(max((pts.xy[5][1] + pts.xy[6][1]) / 2 * f, 0))
        sub = head[:top_rows] > 128
        if sub.sum() < 30:
            return None
        cols, rows = np.nonzero(sub.any(0))[0], np.nonzero(sub.any(1))[0]
        xs = np.nonzero(sub)[1]
        x10, x90 = np.percentile(xs, [10, 90])
        return float((x10 + x90) / 2 / f), float(np.percentile(np.nonzero(sub)[0], 5) / f), float(max(x90 - x10, 1) / f)

    BLOB_SIZE_W = 0.5  # (how much the head mask's width counts in the size without a face, against the body's length)

    def _steady(self, pts, turn, tl, t, masks, shape):
        """As __call__, steadier when the face comes and goes (from the side, from behind): the other anchors (the head
        mask's top and middle, the ears, the shoulders) give a place and size all the time; while the face is seen,
        how far its place and size are from theirs is learnt, and carried on (fading in 1.5 s) when it is lost; when it
        comes back the placement goes over to it in 0.3 s; the size changes by at most 4% a frame without a face."""
        dt = 0.04 if self.last_t is None else float(np.clip(t - self.last_t, 0.0, 0.5))
        self.last_t = t
        sh = [pts.xy[5], pts.xy[6]] if min(pts.score[5], pts.score[6]) > 0.3 else None
        ms = (sh[0] + sh[1]) / 2 if sh is not None else None
        got = self.face(pts)
        if got is None:
            self.fitted = None
        yaw_body = float(turn) if turn is not None else (self.turn if self.turn is not None else None)
        # the other anchors' place and size
        # size: the body's length (as learnt against the face) and the head mask's width (as learnt, else the usual
        # 2.1 eye distances: measured on the turning clips, 1.7-3.3); a person never seen facing: the mask's alone (the
        # body's length gave a turban far too big in close views from behind)
        blob = self._blob(masks, pts, shape)
        s_body = self.per_tl * tl if (self.per_tl is not None and tl) else None
        s_mask = blob[2] / (self.k_w if self.k_w is not None else 2.1) if blob is not None else None
        if s_mask is not None:  # (the mask's width changes from frame to frame with the hair: followed slowly)
            self.s_mask = s_mask if self.s_mask is None else math.exp(math.log(self.s_mask) + 0.25 * (math.log(s_mask) - math.log(self.s_mask)))
            s_mask = self.s_mask
        if s_body is not None and s_mask is not None:
            wb = self.BLOB_SIZE_W
            size_b = math.exp((1 - wb) * math.log(s_body) + wb * math.log(s_mask))
        else:
            size_b = s_body if s_body is not None else s_mask
        if size_b is None:
            size_b = self.out[1] if self.out is not None else (0.42 * tl if tl else None)
        at_b = None
        # (always by the body's turn when there is one: then what is learnt against the face holds when it is lost)
        yaw_ref = yaw_body if yaw_body is not None else (got[2] if got is not None else None)
        if size_b is not None and yaw_ref is not None:
            sy = math.sin(math.radians(yaw_ref))
            if blob is not None:
                at_b = np.array([blob[0] - 1.4 * sy * size_b, blob[1] + (self.k_top if self.k_top is not None else 1.6) * size_b])
            elif min(pts.score[3], pts.score[4]) > 0.4:
                e = (pts.xy[3] + pts.xy[4]) / 2
                at_b = e - size_b * np.array([EARS[1] * sy, EARS[0]])
            elif ms is not None:
                at_b = ms - size_b * np.array([NECK * sy, self.above or 3.1])
        if got is not None:
            at, size, yaw, tilt, nod = got
            if abs(yaw) < 35:
                self.nods += 1
                self.nod0 = nod if self.nod0 is None else self.nod0 + max(1.0 / self.nods, 0.007) * float(np.clip(nod - self.nod0, -15, 15))
            base = self.nod0 if self.nod0 is not None else nod
            lim = 25.0 + 20.0 * float(np.clip((size - 45.0) / 30.0, 0.0, 1.0))  # (a big face's nod is sure: up to 45, a head tilted far back)
            nod = base + float(np.clip(nod - base, -lim, lim)) * float(np.clip((size - 20.0) / 25.0, 0.0, 1.0))
            if self.out is not None:  # (a face seen from aside: its size counts less)
                sure = float(np.clip(math.cos(math.radians(yaw)) ** 3, 0.02, 1.0))
                size = math.exp(math.log(self.out[1]) + sure * (math.log(size) - math.log(self.out[1])))
            if abs(yaw) < 30 and tl:
                r = size / tl
                self.per_tl = r if self.per_tl is None else self.per_tl + 0.1 * (r - self.per_tl)
                if ms is not None:
                    a_ = (ms[1] - at[1]) / size
                    self.above = a_ if self.above is None else self.above + 0.1 * (a_ - self.above)
                if blob is not None:
                    kt, kw = (at[1] - blob[1]) / size, blob[2] / size
                    if 0.8 < kt < 3.0 and 1.2 < kw < 5.0:
                        self.k_top = kt if self.k_top is None else self.k_top + 0.1 * (kt - self.k_top)
                        self.k_w = kw if self.k_w is None else self.k_w + 0.1 * (kw - self.k_w)
            if at_b is not None:  # how the face's place and size differ from the other anchors' (for when it is lost)
                self.off += 0.2 * ((at - at_b) / size - self.off)
                self.ratio += 0.2 * (math.log(size / size_b) - self.ratio)
            if yaw_body is not None:
                self.yaw_off += 0.2 * (wrap(yaw - yaw_body) - self.yaw_off)
            if self.face_t is None:
                self.face_t = t
            if self.lost_t is not None and self.out is not None:  # (back after a while: over to the face in 0.3 s)
                w = float(np.clip((t - self.face_t) / 0.3, 0.0, 1.0))
                at = self.out[0] + w * (at - self.out[0])
                size = math.exp(math.log(self.out[1]) + w * (math.log(size) - math.log(self.out[1])))
                yaw = self.out[2] + w * wrap(yaw - self.out[2])
                if w >= 1.0:
                    self.lost_t = None
        else:
            self.face_t = None
            if self.lost_t is None:
                self.lost_t = t
            if at_b is None or yaw_body is None:
                if self.last is not None and self.out is not None and t - self.lost_t < 0.5:
                    return self.last  # (nothing to go by: the last placement, for half a second)
                return None
            fade = math.exp(-dt / 1.5)
            self.off *= fade
            self.ratio *= fade
            self.yaw_off *= fade
            yaw = yaw_body + self.yaw_off
            size = size_b * math.exp(self.ratio)
            at = at_b + self.off * size
            tilt = self.last[3] if self.last is not None else 0.0
            nod = self.nod0 if self.nod0 is not None else self.nod_ref
            if self.out is not None:  # (no face: the size changes slowly)
                d = float(np.clip(math.log(size) - math.log(self.out[1]), -0.04, 0.04))
                size = math.exp(math.log(self.out[1]) + d)
        if self.turn is not None:  # (no jump over +-180)
            yaw = self.turn + wrap(yaw - self.turn)
        self.out = (np.asarray(at, float).copy(), float(size), float(yaw))
        at = self.f_at(at, t, size)
        size = float(np.exp(self.f_size(math.log(size), t)))
        yaw = float(self.f_turn(yaw, t, 30.0))
        tilt = float(self.f_tilt(tilt, t, 30.0))
        nod = float(self.f_nod(nod, t, 30.0))
        self.turn = yaw
        self.last = (at, size, yaw, tilt, got is not None, nod)
        return self.last


# the average head that hides the headdress's parts behind it (head units; the skull comes with the headdress's file)
FACE_C, FACE_R = (0.0, 0.7, 0.9), (1.0, 1.3, 1.1)
NECK_C, NECK_R = (0.0, 2.2, 1.35), (0.75, 1.5, 0.75)
CLOTH_Y = -1.1  # the skull above this (head y) is drawn as cloth where it shows (holes in the headdress's top)
# the camera's focal length in picture heights (for the perspective: nearer parts bigger). The page sends the middle of
# the webcam's picture as a 9:16 portrait: a usual laptop webcam (about 70 degrees across its 16:9 picture) sees about
# 44 degrees from top to bottom of it: a focal length of about 1.25 picture heights. (0: no perspective)
FOCAL = 1.25
RTV = "/home/user/projects/VTON-advanced/RTV"  # (OffscreenRenderer: the EGL context, as live_puppet's painter)

MESH_VS = """#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 nrm;
layout(location = 2) in vec3 col;
layout(location = 3) in float kind;
uniform mat3 R;
uniform vec3 place;  // the eyes' middle in the drawing (pixels), pixels per eye distance
uniform vec2 view;   // the drawing's size (pixels)
uniform float dist;  // the camera's distance from the eyes (eye distances; 0: seen from far)
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_col;
out float v_kind;
void main() {
    vec3 q = R * pos;
    float k = dist > 0.0 ? dist / max(dist + q.z, 0.3 * dist) : 1.0;  // (nearer: bigger)
    vec2 s = place.xy + place.z * k * q.xy;
    gl_Position = vec4(2.0 * s.x / view.x - 1.0, 2.0 * s.y / view.y - 1.0, clamp(q.z / 8.0, -1.0, 1.0), 1.0);
    v_pos = pos;
    v_nrm = nrm;
    v_col = col;
    v_kind = kind;
}"""
MESH_FS = """#version 330 core
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_col;
in float v_kind;
uniform sampler2D photo;  // the photo of the headdress, BGRA, colour times alpha
uniform sampler2D front;  // the model's depth where the photo sees it (eye distances; far away elsewhere)
uniform vec3 pmap;        // photo pixel = pmap.xy + pmap.z * head xy
uniform vec2 psize;       // the photo's size (pixels)
uniform float lod;        // photo pixels per drawn pixel (log2)
uniform vec4 cloth;       // BGR of the cloth seen through holes on top; w: above this height (head y) only
uniform vec4 light;       // the room's light: gain per channel (BGR), saturation
layout(location = 0) out vec4 o;
vec3 lit(vec3 c) {
    vec3 g = c * light.rgb;
    float grey = dot(g, vec3(0.114, 0.587, 0.299));
    return grey + light.w * (g - grey);
}
void main() {
    if (v_kind < 0.5) {  // the head: hides what is behind it (on top: the cloth, as through a hole in the turban)
        float shade = 0.75 + 0.3 * clamp(-normalize(v_nrm).y, 0.0, 1.0);
        o = (v_kind > -0.5 && v_pos.y < cloth.w) ? vec4(lit(cloth.rgb * shade), 1.0) : vec4(0.0);
        return;
    }
    vec2 uv = (pmap.xy + pmap.z * v_pos.xy + 0.5) / psize;
    vec3 c = v_col;
    if (uv.x >= 0.0 && uv.y >= 0.0 && uv.x <= 1.0 && uv.y <= 1.0) {
        float seen = abs(v_pos.z - textureLod(front, uv, 0.0).r) < 0.06 ? 1.0 : 0.0;
        float facing = clamp((-normalize(v_nrm).z - 0.1) / 0.45, 0.0, 1.0);
        vec4 p = textureLod(photo, uv, lod);
        c = c * (1.0 - seen * facing * p.a) + seen * facing * p.rgb;
    }
    o = vec4(lit(c), 1.0);
}"""
QUAD_VS = """#version 330 core
layout(location = 0) in vec2 corner;
uniform vec3 place;
uniform vec2 view;
uniform vec3 foot;  // the feather's foot, turned (head units)
uniform vec4 box;   // its picture's width, height; the foot in it from its top left (head units)
uniform vec2 roll;  // cos, sin of the head's tilt
uniform float dist;
out vec2 uv;
void main() {
    vec2 o = corner * box.xy - box.zw;
    o = vec2(roll.x * o.x - roll.y * o.y, roll.y * o.x + roll.x * o.y);
    float k = dist > 0.0 ? dist / max(dist + foot.z, 0.3 * dist) : 1.0;
    vec2 s = place.xy + place.z * k * (foot.xy + o);
    gl_Position = vec4(2.0 * s.x / view.x - 1.0, 2.0 * s.y / view.y - 1.0, clamp(foot.z / 8.0, -1.0, 1.0), 1.0);
    uv = corner;
}"""
QUAD_FS = """#version 330 core
in vec2 uv;
uniform sampler2D tex;
uniform float lod;
uniform vec4 light;
layout(location = 0) out vec4 o;
void main() {
    vec4 p = textureLod(tex, uv, lod);  // (colour times alpha: the light's gain and saturation work on it the same)
    vec3 g = p.rgb * light.rgb;
    float grey = dot(g, vec3(0.114, 0.587, 0.299));
    o = vec4(grey + light.w * (g - grey), p.a);
}"""


def ellipsoid(c, r, n=48):
    """corners, faces, normals (unit sphere's) of an ellipsoid"""
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n // 2))
    p = np.stack([np.cos(u) * np.sin(v), -np.cos(v), np.sin(u) * np.sin(v)], -1).reshape(-1, 3)
    f = [[i * n + j, i * n + j + 1, i * n + j + n] for i in range(n // 2 - 1) for j in range(n - 1)]
    f += [[i * n + j + 1, i * n + j + 1 + n, i * n + j + n] for i in range(n // 2 - 1) for j in range(n - 1)]
    return (p * np.asarray(r) + np.asarray(c)).astype(np.float32), np.array(f, np.int64), p.astype(np.float32)


def premultiply(bgra):
    a = bgra[:, :, 3:4].astype(np.float32) / 255
    return np.ascontiguousarray(np.concatenate([np.round(bgra[:, :, :3] * a), bgra[:, :, 3:4]], 2).astype(np.uint8))


class Drawer:
    """Draws headdresses in 3D with OpenGL on a thread of its own (its own OpenGL context; the robe's painter keeps
    its own on the finishing thread). One for the whole server: Drawer.get()."""
    _one = None
    _lock = threading.Lock()

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._one is None:
                cls._one = cls()
            return cls._one

    def __init__(self, side=1024, samples=4):
        self.side, self.samples = side, samples
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hat-gl")
        self.models = {}
        self.pool.submit(self._start).result()

    def _start(self):
        from OpenGL import GL as gl
        from OpenGL.GL import shaders
        try:
            from OffscreenRenderer.gl_utils import create_opengl_context
        except ImportError:
            sys.path.append(RTV)
            from OffscreenRenderer.gl_utils import create_opengl_context
        self.gl = gl
        self.ctx = create_opengl_context((16, 16))
        prog = lambda vs, fs: shaders.compileProgram(shaders.compileShader(vs, gl.GL_VERTEX_SHADER),
                                                     shaders.compileShader(fs, gl.GL_FRAGMENT_SHADER), validate=False)
        self.mesh_prog, self.quad_prog = prog(MESH_VS, MESH_FS), prog(QUAD_VS, QUAD_FS)
        self.mloc = {k: gl.glGetUniformLocation(self.mesh_prog, k)
                     for k in ("R", "place", "view", "dist", "photo", "front", "pmap", "psize", "lod", "cloth", "light")}
        self.qloc = {k: gl.glGetUniformLocation(self.quad_prog, k) for k in ("place", "view", "dist", "foot", "box", "roll", "tex", "lod", "light")}
        n, k = self.side, self.samples
        self.fbo = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        cb, db = gl.glGenRenderbuffers(2)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, cb)
        gl.glRenderbufferStorageMultisample(gl.GL_RENDERBUFFER, k, gl.GL_RGBA8, n, n)
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_RENDERBUFFER, cb)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, db)
        gl.glRenderbufferStorageMultisample(gl.GL_RENDERBUFFER, k, gl.GL_DEPTH_COMPONENT24, n, n)
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_RENDERBUFFER, db)
        self.res = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.res)
        rb = gl.glGenRenderbuffers(1)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, rb)
        gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_RGBA8, n, n)
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_RENDERBUFFER, rb)
        self.quad = gl.glGenVertexArrays(1)
        gl.glBindVertexArray(self.quad)
        qb = gl.glGenBuffers(1)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, qb)
        corners = np.float32([0, 0, 1, 0, 0, 1, 1, 1])
        gl.glBufferData(gl.GL_ARRAY_BUFFER, corners.nbytes, corners, gl.GL_STATIC_DRAW)
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 2, gl.GL_FLOAT, gl.GL_FALSE, 8, ctypes.c_void_p(0))
        gl.glBindVertexArray(0)

    def _texture(self, data, mip=True):
        gl = self.gl
        t = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, t)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        h, w = data.shape[:2]
        if data.dtype == np.float32:
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R32F, w, h, 0, gl.GL_RED, gl.GL_FLOAT, np.ascontiguousarray(data))
            filt = (gl.GL_NEAREST, gl.GL_NEAREST)
        else:
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, w, h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, np.ascontiguousarray(data))
            gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
            filt = (gl.GL_LINEAR_MIPMAP_LINEAR, gl.GL_LINEAR)
        for k, v in ((gl.GL_TEXTURE_MIN_FILTER, filt[0]), (gl.GL_TEXTURE_MAG_FILTER, filt[1]),
                     (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE), (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, k, v)
        return t

    def load(self, folder):
        """The headdress of this folder (hat3d.npz) onto the GPU, once; returns its key for draw()."""
        key = os.path.abspath(folder)
        if key not in self.models:
            self.models[key] = self.pool.submit(self._load, key).result()
        return key

    def _load(self, folder):
        gl = self.gl
        d = np.load(os.path.join(folder, "hat3d.npz"))
        v, sk = d["v"], d["skull"]
        parts = [(v, d["n"], d["col"], d["f"], 1.0)]
        for c, r, kind in ((sk[:3], sk[3:], 0.0), (FACE_C, FACE_R, -1.0), (NECK_C, NECK_R, -1.0)):
            p, f, n = ellipsoid(c, r)
            parts.append((p, n, np.zeros_like(p), f, kind))
        data, idx, base = [], [], 0
        for p, n, c, f, kind in parts:
            data.append(np.hstack([p, n, c, np.full((len(p), 1), kind)]).astype(np.float32))
            idx.append(f.astype(np.uint32) + base)
            base += len(p)
        data, idx = np.ascontiguousarray(np.vstack(data)), np.ascontiguousarray(np.vstack(idx))
        vao = gl.glGenVertexArrays(1)
        gl.glBindVertexArray(vao)
        vbo, ebo = gl.glGenBuffers(2)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, data.nbytes, data, gl.GL_STATIC_DRAW)
        gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, ebo)
        gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, gl.GL_STATIC_DRAW)
        for k, (cnt, off) in enumerate(((3, 0), (3, 3), (3, 6), (1, 9))):
            gl.glEnableVertexAttribArray(k)
            gl.glVertexAttribPointer(k, cnt, gl.GL_FLOAT, gl.GL_FALSE, 40, ctypes.c_void_p(4 * off))
        gl.glBindVertexArray(0)
        lo, hi = v.min(0), v.max(0)
        m = dict(vao=vao, count=int(idx.size), photo=self._texture(premultiply(d["photo"])), front=self._texture(d["front"]),
                 pmap=d["pmap"].astype(float), psize=(d["photo"].shape[1], d["photo"].shape[0]),
                 cloth=tuple(float(x) for x in d["cloth"]) + (float(d["cloth_y"]) if "cloth_y" in d.files else CLOTH_Y,),
                 nod=float(d["photo_nod"]) if "photo_nod" in d.files else None,
                 box=np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]))
        if "feather" in d.files:
            m.update(feather=self._texture(premultiply(d["feather"])), foot=d["feather_foot"].astype(float),
                     fbox=d["feather_box"].astype(float))
        return m

    def draw(self, key, at, size, R, tilt, shape, light=(1.0, 1.0, 1.0, 1.0), dist=0.0):
        """The headdress key at this pose (R: head -> picture axes; at: the eyes' middle, pixels; size: pixels per eye
        distance; tilt: degrees) on a picture of this shape (h, w), in the room's light (gain B, G, R, saturation), seen
        from dist eye distances (0: from far): (BGRA uint8, colour times alpha, x0, y0) or None."""
        return self.pool.submit(self._draw, key, at, size, R, tilt, shape, light, dist).result()

    def _draw(self, key, at, size, R, tilt, shape, light=(1.0, 1.0, 1.0, 1.0), dist=0.0):
        gl, m = self.gl, self.models[key]
        c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
        near = lambda z: dist / np.maximum(dist + z, 0.3 * dist) if dist > 0 else np.ones_like(z)  # (as the shaders)
        bq = m["box"] @ R.T
        q = at + size * bq[:, :2] * near(bq[:, 2])[:, None]
        if "feather" in m:
            f = R @ m["foot"]
            fb = m["fbox"]
            o = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * fb[:2] - fb[2:]
            o = np.stack([c * o[:, 0] - s * o[:, 1], s * o[:, 0] + c * o[:, 1]], 1)
            q = np.vstack([q, at + size * near(np.float64(f[2])) * (f[:2] + o)])
        h, w = shape
        x0, y0 = int(max(math.floor(q[:, 0].min()) - 2, 0)), int(max(math.floor(q[:, 1].min()) - 2, 0))
        x1, y1 = int(min(math.ceil(q[:, 0].max()) + 2, w)), int(min(math.ceil(q[:, 1].max()) + 2, h))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        k = min(1.0, self.side / max(x1 - x0, y1 - y0))  # (a very near head: drawn smaller, then made bigger)
        W, H = max(int(math.ceil((x1 - x0) * k)), 1), max(int(math.ceil((y1 - y0) * k)), 1)
        px, py, pz = (at[0] - x0) * k, (at[1] - y0) * k, size * k
        lod = max(0.0, math.log2(max(m["pmap"][2] / pz, 1e-6)))
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glViewport(0, 0, W, H)
        gl.glClearColor(0, 0, 0, 0)
        gl.glClearDepth(1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDepthFunc(gl.GL_LESS)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glUseProgram(self.mesh_prog)
        L = self.mloc
        gl.glUniformMatrix3fv(L["R"], 1, gl.GL_TRUE, np.ascontiguousarray(R, np.float32))
        gl.glUniform3f(L["place"], px, py, pz)
        gl.glUniform2f(L["view"], W, H)
        gl.glUniform1f(L["dist"], float(dist))
        gl.glUniform3f(L["pmap"], *m["pmap"])
        gl.glUniform2f(L["psize"], *m["psize"])
        gl.glUniform1f(L["lod"], lod)
        gl.glUniform4f(L["cloth"], *m["cloth"])
        gl.glUniform4f(L["light"], *light)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, m["photo"])
        gl.glUniform1i(L["photo"], 0)
        gl.glActiveTexture(gl.GL_TEXTURE1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, m["front"])
        gl.glUniform1i(L["front"], 1)
        gl.glBindVertexArray(m["vao"])
        gl.glDrawElements(gl.GL_TRIANGLES, m["count"], gl.GL_UNSIGNED_INT, None)
        if "feather" in m:  # a flat picture facing the camera, behind what is nearer than its foot
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glDepthMask(gl.GL_FALSE)
            gl.glUseProgram(self.quad_prog)
            L = self.qloc
            gl.glUniform3f(L["place"], px, py, pz)
            gl.glUniform2f(L["view"], W, H)
            gl.glUniform1f(L["dist"], float(dist))
            gl.glUniform3f(L["foot"], *f)
            gl.glUniform4f(L["box"], *m["fbox"])
            gl.glUniform2f(L["roll"], c, s)
            gl.glUniform1f(L["lod"], lod)
            gl.glUniform4f(L["light"], *light)
            gl.glActiveTexture(gl.GL_TEXTURE0)
            gl.glBindTexture(gl.GL_TEXTURE_2D, m["feather"])
            gl.glUniform1i(L["tex"], 0)
            gl.glBindVertexArray(self.quad)
            gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)
            gl.glDepthMask(gl.GL_TRUE)
            gl.glDisable(gl.GL_BLEND)
        gl.glBindVertexArray(0)
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, self.fbo)
        gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, self.res)
        gl.glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.GL_COLOR_BUFFER_BIT, gl.GL_NEAREST)
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, self.res)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        pic = np.frombuffer(gl.glReadPixels(0, 0, W, H, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE), np.uint8).reshape(H, W, 4)
        if k < 1.0:
            pic = cv2.resize(pic, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        return pic, x0, y0


class Hat:
    """A headdress (a folder with hat3d.npz) and how it is put on: the head's pose, then the 3D drawing, both on the
    drawer's thread (start: while the robe is placed), then blended onto the frame (blend)."""

    def __init__(self, folder):
        self.folder = folder
        self.drawer = self.key = None
        path = os.path.join(folder, "options.json")  # (task 9: {"steady": true}; without it as before)
        self.options = json.load(open(path)) if os.path.isfile(path) else {}
        self.pose = HeadPose(steady=bool(self.options.get("steady")))  # (only the drawer's thread uses it)
        self.broken = False

    def ready(self):
        """The GPU part (once): False if it cannot be drawn."""
        if self.drawer is None and not self.broken:
            try:
                self.drawer = Drawer.get()
                self.key = self.drawer.load(self.folder)
                if self.drawer.models[self.key]["nod"] is not None:
                    self.pose.nod_ref = self.drawer.models[self.key]["nod"]
            except Exception:
                import logging
                logging.getLogger("live_hat").exception("the headdress cannot be drawn; the garment goes on without it")
                self.broken = True
        return not self.broken

    def reset(self):
        self.pose.reset()

    def start(self, masks, fit, t, shape, reset=False):
        """Starts this frame's headdress on the drawer's thread: a future of (BGRA picture, colour times alpha, x0, y0)
        or None (no head)."""
        pts = masks.get("points") if masks is not None else None
        if pts is None or not self.ready():
            return None
        lt = fit.get("light")
        light = (1.0, 1.0, 1.0, 1.0) if lt is None else tuple(float(g) for g in lt["gain"]) + (float(lt.get("saturation", 1.0)),)
        head_mask = {"head": masks.get("head")} if self.pose.steady and masks is not None else None
        return self.drawer.pool.submit(self._job, pts, fit.get("turn"), fit.get("tl"), t, shape, reset, light, head_mask)

    def _job(self, pts, turn, tl, t, shape, reset, light, head_mask=None):
        try:
            if reset:
                self.pose.reset()
            head = self.pose(pts, turn, tl, t, head_mask, shape) if self.pose.steady else self.pose(pts, turn, tl, t)
            if head is None:
                return None
            at, size, turn, tilt, _, nod = head
            ref = self.drawer.models[self.key]["nod"]
            if ref is None:  # (a headdress made before its photo's nod was kept: against the person's usual nod)
                ref = self.pose.nod0 if self.pose.nod0 is not None else nod
            lim = 45 if self.pose.steady else 30
            nod = float(np.clip(nod - ref, -lim, lim))  # (the headdress turned from how its photo shows it)
            dist = FOCAL * max(shape) / max(float(size), 1.0)
            return self.drawer._draw(self.key, np.asarray(at, float), float(size), rotation(turn, nod, tilt), tilt, shape, light, dist)
        except Exception:
            import logging
            logging.getLogger("live_hat").exception("the headdress cannot be drawn; the garment goes on without it")
            self.broken = True
            return None

    @staticmethod
    def blend(out, got, masks, fit=None):
        """The headdress picture (in the room's light already) onto out (BGR uint8, the frame with the robe; changed in
        place), the real hands in front."""
        pic, x0, y0 = got
        h, w = pic.shape[:2]
        rgb, a = np.ascontiguousarray(pic[:, :, :3]), np.ascontiguousarray(pic[:, :, 3])
        hands = masks.get("hands")
        if hands is not None:  # (half the frame's size: only this region, made full size)
            fy, fx = hands.shape[0] / out.shape[0], hands.shape[1] / out.shape[1]
            hx0, hy0 = int(x0 * fx), int(y0 * fy)
            hx1, hy1 = min(int(math.ceil((x0 + w) * fx)) + 1, hands.shape[1]), min(int(math.ceil((y0 + h) * fy)) + 1, hands.shape[0])
            part = hands[hy0:hy1, hx0:hx1]
            if part.size and part.max() > 0:
                # (the region's pixel u, v -> the cut-out's pixel, centres lined up as cv2.resize does)
                m = np.float32([[fx, 0, (x0 + 0.5) * fx - 0.5 - hx0], [0, fy, (y0 + 0.5) * fy - 0.5 - hy0]])
                hh = cv2.warpAffine(part, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                keep = cv2.subtract(np.full_like(hh, 255), hh)
                rgb = cv2.multiply(rgb, cv2.cvtColor(keep, cv2.COLOR_GRAY2BGR), scale=1 / 255)
                a = cv2.multiply(a, keep, scale=1 / 255)
        region = out[y0:y0 + h, x0:x0 + w]
        behind = cv2.multiply(region, cv2.cvtColor(cv2.subtract(np.full_like(a, 255), a), cv2.COLOR_GRAY2BGR), scale=1 / 255)
        region[:] = cv2.add(rgb, behind)
        return out

    def put_on(self, out, masks, fit, t):
        """All at once (tests): the headdress onto out (BGR uint8; changed in place)."""
        job = self.start(masks, fit, t, out.shape[:2])
        got = job.result() if job is not None else None
        return self.blend(out, got, masks, fit) if got is not None else out


def make(base, folder):
    """base: the live garment class (live_puppet.LivePuppet, or live_ai.make's); folder: the headdress's (hat3d.npz)."""

    class WithHat(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.hat = Hat(folder)
            self.hat_epoch = None
            self.hat.ready()  # (the GPU part now, not at the first frame with somebody in it)

        def draw(self, frame, hints, masks, t):
            r = super().draw(frame, hints, masks, t)
            if r is None:
                return r
            robe, m, fit = r
            reset = m.get("epoch") != self.hat_epoch  # another person or camera
            self.hat_epoch = m.get("epoch")
            job = self.hat.start(m, fit, t, frame.shape[:2], reset)  # (drawn while the robe is placed)
            return robe, m, dict(fit, t=t, hat_job=job)

        def compose(self, frame, drawn, masks=None):
            out = super().compose(frame, drawn, masks)
            job = drawn[2].get("hat_job") if drawn is not None else None
            if job is None:
                return out
            try:
                got = job.result(timeout=1.0)
            except Exception:
                return out
            return self.hat.blend(out, got, drawn[1], drawn[2]) if got is not None else out

    return WithHat
