"""The cut-out robe: live try-on without a garment network. The robe's own sharp pixels (a garment photo, and pictures of
its sides and back) are bent onto the person, frame by frame.

Why: the earlier garments (keys 3-6) were drawn by a network that saw one slim woman in one small video: the robe came
out blurred (576 px crop), in her size, and half see-through where the network was unsure. Here
- the pattern is the picture's own (no network repaints it);
- the size comes from the person in the frame: the joints (live_pose.py), and the outline of the person with their own
  clothes (live_parser.py): the robe is at least as wide as what it must cover;
- it is solid: no soft mask.

Parts (all in the photo's coordinates, at half the photo's size; gen/tools/puppet_front.py):
- trunk: collar, chest, belt, skirt. A tube with one ring per picture row. Drawn as its visible half, seen from the
  person's turn angle; its picture is taken from the view(s) nearest to that angle (front photo, side and back views).
- up_l / up_r: the red over-sleeves, turned about the shoulder; near the trunk they stay with it.
- low_l / low_r: the lilac sleeves, from inside the over-sleeve along the forearm to the wrist.

Use: Garment(folder), Fitter(garment) (one per stream: smoothing, the person's size, the skirt's sway), Painter(garment)
(one per thread: its own OpenGL context). fitter.fit(...) -> parts; painter.draw(parts) -> BGRA picture.
Turn angle: 0 facing the camera, +90 with the person's left side to the camera, 180 from behind.
l / r: the person's own left / right.
"""
import ctypes
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter as scipy_median

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
ROOT = os.path.dirname(os.path.abspath(__file__))
J = dict(nose=0, l_eye=1, r_eye=2, l_ear=3, r_ear=4, l_shoulder=5, r_shoulder=6, l_elbow=7, r_elbow=8, l_wrist=9,
         r_wrist=10, l_hip=11, r_hip=12, l_knee=13, r_knee=14, l_ankle=15, r_ankle=16)


def step(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def few_median(v):
    """The median of a few numbers (np.median takes far longer for so few)."""
    v = sorted(v)
    return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2


def grid_faces(rows, cols):
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    # (cell by cell, row by row: where a mesh folds over itself the later rows lie over the earlier ones)
    return np.stack([a, b, c, b, d, c], 1).reshape(-1, 3).astype(np.uint32)


# --------------------------------------------------------------------------- the garment
class Garment:
    ROW = 8.0  # picture rows per ring of the trunk
    # the photo covers the robe up to this many degrees round from its front: all that is seen when the person faces the
    # camera (turned by up to PHOTO_TURN[0] degrees), less when they turn (its sides are seen from the edge there)
    PHOTO_TURN, PHOTO_TO, PHOTO_SEAM = (8.0, 34.0), (104.0, 57.0), 15.0
    COLS = 41  # columns across the trunk's visible half

    def __init__(self, folder):
        self.folder = folder
        info = json.load(open(os.path.join(folder, "front.json")))
        # options of this garment (options.json, all off without it): view_morph (move the two mixed side views onto
        # each other: needs views_flow.npz), view_deadband (degrees of the turn's small shake that do not move the side
        # views), sleeve_fix (a strongly bent arm's lilac sleeve: two straight pieces instead of one twisted ribbon; a
        # row of the lilac sleeve right where its picture is mirrored)
        path = os.path.join(folder, "options.json")
        self.options = json.load(open(path)) if os.path.isfile(path) else {}
        self.joints = {k: np.array(v, float) for k, v in info["joints"].items()}
        self.info = info
        self.parts = {n: cv2.imread(os.path.join(folder, n + ".png"), cv2.IMREAD_UNCHANGED)
                      for n in ("trunk", "up_l", "up_r", "low_l", "low_r")}
        lit = cv2.imread(os.path.join(folder, "trunk_lit.png"), cv2.IMREAD_UNCHANGED)
        if lit is not None:  # with the photo's dark sides evened out (gen/tools/puppet_views_bake.py)
            self.parts["trunk"] = lit
        self.h, self.w = self.parts["trunk"].shape[:2]
        j = self.joints
        self._even_light(("low_l", "low_r"), 0.75, 24)
        self._even_light(("up_l", "up_r"), 0.35, 40)
        mid = lambda n: (j["l_" + n] + j["r_" + n]) / 2
        self.cx = float(mid("shoulder")[0])
        self.shoulder_y, self.hip_y, self.knee_y, self.ankle_y = [float(mid(n)[1]) for n in ("shoulder", "hip", "knee", "ankle")]
        self.shoulder_w = float(j["l_shoulder"][0] - j["r_shoulder"][0])
        # the trunk's rings: one per ROW picture rows, with the cloth's left and right edge
        al = self.parts["trunk"][:, :, 3] > 127
        rows = np.nonzero(al.any(1))[0]
        self.ys = np.arange(rows[0] + 2, rows[-1] + 1, self.ROW)
        left, right = [], []
        for y in self.ys:
            x = np.nonzero(al[int(y)])[0]
            left.append(x[0])
            right.append(x[-1])
        left, right = np.array(left, float), np.array(right, float)
        low = self.ys > self.hip_y - 120  # the skirt: smooth edges (the hem's corners fold in and out)
        hem = self.ys > 1715  # below the side corners of the hem the edge is the hem's curve, not the skirt's side
        k = int(np.nonzero(hem)[0][0])
        grow = np.arange(len(self.ys)) - k
        slope = lambda e: (e[k - 1] - e[k - 25]) / 24
        left, right = np.where(hem, left[k - 1] + slope(left) * (grow + 1), left), np.where(hem, right[k - 1] + slope(right) * (grow + 1), right)
        left, right = [np.where(low, gaussian_filter1d(e, 2.0), e) for e in (left, right)]
        self.left, self.right = self.cx - left, right - self.cx  # half-widths, picture pixels
        self.half = (self.left + self.right) / 2
        # depth of the tube (front to back) as a share of its width: chest, waist, hips, hem
        self.depth = np.interp(self.ys, [470, 585, 800, 1000, 1400, 1800], [0.55, 0.62, 0.72, 0.76, 0.86, 0.92])
        self.belt_rows = step((self.ys - 806) / 16.0) * step((924 - self.ys) / 16.0)
        self.s = np.linspace(-np.pi / 2, np.pi / 2, self.COLS)
        self.faces = grid_faces(len(self.ys), self.COLS)
        self.row_v = (self.ys + 0.5) / self.h
        self.sleeves = {s: self._sleeve(s) for s in "lr"}
        self._collar()
        self._load_views()

    def _even_light(self, names, strength, sigma):
        """Evens out the photo's light and shade over both sleeves (arms move: a sleeve dark on one side, or a left and a
        right one of different brightness, look wrong elsewhere). Folds and pattern stay (only slow changes are evened)."""
        fields, total, n = {}, 0.0, 0.0
        for k in names:
            im = self.parts[k].astype(np.float32)
            a = (im[:, :, 3] > 200).astype(np.float32)
            lum = cv2.cvtColor(im[:, :, :3] / 255, cv2.COLOR_BGR2GRAY) * 255
            near = cv2.GaussianBlur(a, (0, 0), sigma)
            f = cv2.GaussianBlur(lum * a, (0, 0), sigma) / np.maximum(near, 1e-3)
            fields[k] = np.where(near > 0.02, f, 0)
            total, n = total + float((f * a).sum()), n + float(a.sum())
        target = total / max(n, 1) * 1.06
        for k in names:
            im = self.parts[k].astype(np.float32)
            f = np.where(fields[k] > 0, np.maximum(fields[k], 12), target)
            g = np.clip((target / f) ** strength, 0.75, 2.2)
            im[:, :, :3] = np.clip(im[:, :, :3] * g[:, :, None], 0, 255)
            self.parts[k] = (im + 0.5).astype(np.uint8)

    def _collar(self):
        """The opening between the collar's wings, per row of the picture: (row, left, right) from the trunk's centre."""
        al = self.parts["trunk"][:, :, 3] > 127
        self.collar = []
        for y in range(int(self.ys[0]), int(self.shoulder_y), 4):
            row = al[y]
            x = np.nonzero(row)[0]
            if len(x) == 0:
                continue
            c = int(self.cx)
            if row[c]:
                break  # the neckline: the opening ends
            l, r = x[x < c], x[x > c]
            if len(l) and len(r):
                self.collar.append((y, l[-1] - 3 - self.cx, r[0] + 3 - self.cx))
        rgb = self.parts["trunk"][:, :, :3]
        ring = np.zeros(al.shape, bool)
        for y, a, b in self.collar:
            ring[y, int(self.cx + a) - 16:int(self.cx + a) - 3] = True
            ring[y, int(self.cx + b) + 3:int(self.cx + b) + 16] = True
        ring &= al
        self.collar_colour = (np.median(rgb[ring], axis=0) * 0.45) if ring.any() else np.array([40.0, 40, 40])

    def _load_views(self):
        """Pictures of the trunk's sides and back (gen/tools/puppet_views_bake.py): angle, half-widths per ring, picture
        in the front picture's rows. Without them the front is used for every angle (mirrored behind)."""
        self.views = []
        path = os.path.join(self.folder, "views.npz")
        if os.path.isfile(path):
            d = np.load(path)
            for k in range(len(d["angles"])):
                self.views.append(dict(angle=float(d["angles"][k]), left=d["left"][k].astype(float),
                                       right=d["right"][k].astype(float), cx=d["cx"][k].astype(float)))
            self.view_pictures = d["pictures"]  # K x h x w x 4
            self.view_scale = float(d["scale"])  # picture pixels per front-picture pixel
            self.views.sort(key=lambda v: v["angle"])
            order = np.argsort(d["angles"])
            self.view_pictures = self.view_pictures[order]
            if "depth" in d and len(d["depth"]) == len(self.ys):
                self.depth = d["depth"].astype(float)
        # where each view's pattern lies in its neighbours (view_flow.py)
        self.view_flow = None
        path = os.path.join(self.folder, "views_flow.npz")
        if self.views and self.options.get("view_morph") and os.path.isfile(path):
            f = np.load(path)
            if len(f["angles"]) == len(self.views) and np.allclose(f["angles"], [v["angle"] for v in self.views], atol=0.01):
                self.view_flow = {k: f[k].astype(np.float32) for k in ("flow_next", "flow_prev", "sure_next", "sure_prev")}
                self.view_flow["scale"] = float(f["scale"])

    def _sleeve(self, side):
        """Meshes of one arm: the over-sleeve (grid over its picture) and the lilac sleeve (a ribbon along the forearm)."""
        j, out = self.joints, {}
        S, E, W = j[side + "_shoulder"], j[side + "_elbow"], j[side + "_wrist"]
        sign = 1.0 if side == "l" else -1.0  # the outer side in the photo: picture right for the left arm
        al = self.parts["up_" + side][:, :, 3]
        yy, xx = np.nonzero(al > 30)
        gx, gy = np.arange(xx.min() - 6, xx.max() + 13, 7.0), np.arange(yy.min() - 6, yy.max() + 13, 7.0)
        P = np.stack(np.meshgrid(gx, gy), 2).reshape(-1, 2)
        d1 = (E - S) / np.linalg.norm(E - S)
        L1 = np.linalg.norm(E - S)
        q = P - S
        t, out_x = q @ d1, (P[:, 0] - S[0]) * sign  # along the arm; outwards from the trunk's cut line
        # share of the arm's turn this point makes: 0 at the trunk, 1 outside and towards the sleeve's end
        share = np.maximum(step((out_x + 10) / 105.0), step((t - 0.50 * L1) / (0.40 * L1)))
        # how far the sleeve's middle lies outwards of the line shoulder - elbow, along the arm
        n1 = np.array([-d1[1], d1[0]])
        pq = np.stack([xx, yy], 1)[al[yy, xx] > 127] - S
        pt, ps = pq @ d1, pq @ n1
        rows_ = np.arange(pt.min() + 4, pt.max() - 2, 8.0)
        mid = [np.percentile(ps[np.abs(pt - r) < 4], [2, 98]).mean() if (np.abs(pt - r) < 4).sum() > 20 else np.nan for r in rows_]
        ok = ~np.isnan(mid)
        middle = gaussian_filter1d(np.interp(rows_, rows_[ok], np.array(mid)[ok]), 2.0)
        outer = ps[(pt > 0.05 * L1) & (pt < 0.35 * L1)] * (1.0 if n1[0] * sign > 0 else -1.0)
        out["cap"] = float(np.percentile(outer, 97))  # how far the sleeve's top reaches outwards
        out["up"] = dict(P=P, q=q, t=t, share=share, uv=(P + 0.5) / [self.w, self.h], faces=grid_faces(len(gy), len(gx)),
                         S=S, E=E, L1=L1, a1=np.arctan2(d1[1], d1[0]), middle=np.interp(t, rows_, middle) * n1[0])
        # the lilac sleeve: half-widths on both sides of the line elbow -> wrist
        low = self.parts["low_" + side][:, :, 3] > 127
        L2 = np.linalg.norm(W - E)
        d2 = (W - E) / L2
        n2 = np.array([d2[1], -d2[0]]) * sign  # outwards
        ts = np.linspace(-0.10, 1.30, 57)
        inner, outer = [], []
        for k in ts:
            c = E + (W - E) * k
            r = np.arange(-90, 91)
            p = np.round(c + r[:, None] * n2).astype(int)
            ok = (p[:, 0] >= 0) & (p[:, 0] < self.w) & (p[:, 1] >= 0) & (p[:, 1] < self.h)
            hit = np.zeros(len(r), bool)
            hit[ok] = low[p[ok, 1], p[ok, 0]]
            inner.append(-r[hit][0] if hit.any() else np.nan)
            outer.append(r[hit][-1] if hit.any() else np.nan)
        inner, outer = np.array(inner, float), np.array(outer, float)
        good = ~np.isnan(inner) & ~np.isnan(outer)
        full = np.nanmedian(outer + inner)
        good &= (outer + inner) > 0.72 * full
        first = ts[good][0]
        last = ts[good][-1]
        inner, outer = [np.interp(ts, ts[good], a[good]) for a in (inner, outer)]
        inner, outer = gaussian_filter1d(inner, 1.5), gaussian_filter1d(outer, 1.5)
        # (the sleeve's top edge and the cuff are slanted: full width from a little inside them)
        t_top, t_end = first + 0.08, last
        tt = np.linspace(-0.42, t_end + 0.02, 44)  # a little above the elbow, inside the over-sleeve
        if self.options.get("sleeve_fix"):
            tt[int(np.argmin(np.abs(tt - t_top)))] = t_top  # (a row where the picture is mirrored: no row stretched across it)
        t_src = np.where(tt < t_top, 2 * t_top - tt, tt)  # above the picture's top: its mirror image
        iw, ow = np.interp(np.maximum(tt, t_top), ts, inner), np.interp(np.maximum(tt, t_top), ts, outer)
        si, so = np.interp(t_src, ts, inner), np.interp(t_src, ts, outer)
        u = np.linspace(-1, 1, 13)
        off_src = np.where(u[None] < 0, u[None] * si[:, None], u[None] * so[:, None]) * 1.06
        src = E + t_src[:, None, None] * (W - E) + off_src[..., None] * n2
        out["low"] = dict(t=tt, u=u, inner=iw * 1.06, outer=ow * 1.06, uv=((src + 0.5) / [self.w, self.h]).reshape(-1, 2),
                          faces=grid_faces(len(tt), len(u)), L2=L2, t_end=t_end)
        first_row = int(np.searchsorted(tt, 0.0))
        f = out["low"]["faces"]
        out["low"]["fore_faces"] = f[f.min(1) >= first_row * len(u)]  # the part below the elbow
        out["low"]["elbow_faces"] = f[f.min(1) >= int(np.searchsorted(tt, -0.14)) * len(u)]  # and the elbow
        out["low"]["face_row"] = f.min(1) // len(u)
        return out


# --------------------------------------------------------------------------- smoothing
class OneEuro:
    """The One Euro filter (Casiez 2012): steady when still, quick when moving. Values in pixels, scale: pixels per
    body unit (so that speed is judged relative to the person's size)."""

    def __init__(self, min_cutoff=1.6, beta=5.0, d_cutoff=1.2):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    def reset(self):
        self.x = self.dx = self.t = None

    @staticmethod
    def alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t, scale=1.0):
        x = np.asarray(x, float)
        if not np.isfinite(x).all():
            return np.nan_to_num(x) if self.x is None else self.x
        if self.x is None or self.x.shape != x.shape or t - self.t > 1.0 or t <= self.t:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt / scale
        self.dx += self.alpha(self.d_cutoff, dt) * (dx - self.dx)
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True) if x.ndim > 1 else np.abs(self.dx)
        a = self.alpha(self.min_cutoff + self.beta * speed, dt)
        self.x = self.x + a * (x - self.x)
        self.t = t
        return self.x


# --------------------------------------------------------------------------- fitting
class Fitter:
    MARGIN = 0.02  # the robe is this much (of the torso's length) wider than the person
    MAX_STRETCH = 1.10  # the robe is widened by the person's own clothes up to this (the AI's pictures: 1.0 to 1.1)
    QUICK_STRETCH = 1.10  # up to this at once, beyond it slowly (only what stays: not an object that passes by)
    SLEEVE_STRETCH = 1.15
    MIN_LATERAL = 0.80  # narrow shoulders: the robe's width is at least this share of its natural width for the height
    SKIRT = 0.90  # the skirt's width below the hips, against the photo's
    LIFT_MAX = 0.06  # thick clothes lift the robe's shoulders by this much (torso lengths) at most
    wide_by = 1.0  # the page's "robe width" (the server sets it on the class)

    def __init__(self, garment):
        self.g = garment
        self.reset()

    def reset(self):
        self.filter = OneEuro()
        self.turn_filter = OneEuro(min_cutoff=0.9, beta=0.6)
        self.turn_filter2 = OneEuro(min_cutoff=2.6, beta=1.2)
        self.view_turn = None  # the turn the side views are chosen and mixed by (_view_turn)
        self.ratio = None  # the person's shoulder width / torso length
        self.ratio_n = 0
        self.size, self.size_t = None, 0.0  # the shoulder width in the picture (pixels), followed slowly
        self.lean = None
        self.leg_trust = None
        self.young = 0
        self.cover = None  # per ring and side: how much wider than natural the robe is drawn
        self.cover_turn = None
        self.sleeve_cover = {}
        self.reach = {}
        self.lift = None
        self.lift_hair = [False, False]  # known only from the clothes below the hair
        self.sway = None
        self.was_seen = None
        self.held = {}  # elbows and wrists: where they last were, and when
        self.behind = {}  # arm parts drawn behind the trunk
        self.upper = 0.50  # the person's upper arm / torso length
        self.width = self.torso = self.hip_trust = None  # shoulder width (pixels), torso length / shoulder width
        self.tilt = {}
        self.shoulder_tilt = 0.0
        self.last_t = None
        self.last_turn = None
        self.last = {}
        self.last_tl = None

    # ---- joints
    def joints(self, pts, t, fallback=None, shape=(1024, 576), c=1.0):
        """Smoothed joints (17 x 2) and which ones are really seen. Missing ones: from the body model (fallback, 17 x 2,
        in frame pixels), else a plain guess below."""
        xy, sc = pts.xy[:17].astype(float).copy(), pts.score[:17].copy()
        seen = sc > 0.35
        seen[[0, 1, 2, 3, 4]] = sc[:5] > 0.3
        if self.was_seen is not None:  # (a joint that was found stays found until it is really lost)
            seen |= self.was_seen & (sc > 0.22)
        # one arm found twice (the other one is outside the picture): both elbows and both wrists lie on the same places
        size = self.last_tl if self.last_tl is not None else float(np.linalg.norm((xy[5] + xy[6] - xy[11] - xy[12]) / 2))
        if abs(c) > 0.6 and all(np.linalg.norm(xy[k] - xy[k + 1]) < 0.10 * size for k in (7, 9)):
            held = 0.0 if self.was_seen is None else 0.3 * (float(self.was_seen[8]) - float(self.was_seen[7]))
            k = 0 if sc[7] + sc[9] < sc[8] + sc[10] + held else 1  # (the one dropped last stays dropped)
            seen[[7 + k, 9 + k]] = False
        self.was_seen = seen.copy()
        if fallback is not None:
            xy[~seen] = fallback[~seen]
        self._beyond(xy, sc, shape[1], c)
        # (both shoulders really seen: inside the picture, or near the camera at both borders; not both on the one that is seen)
        gap = float(np.linalg.norm(pts.xy[5] - pts.xy[6]))
        apart = gap > 0.38 * max(abs(c), 0.5) * float(np.linalg.norm((pts.xy[5] + pts.xy[6] - pts.xy[11] - pts.xy[12]) / 2))
        inside = gap > 0.72 * shape[1] or all(0.02 * shape[1] < pts.xy[k, 0] < 0.98 * shape[1] for k in (5, 6))
        self.whole = bool(apart and inside and min(sc[5], sc[6]) > 0.45)
        self._hips(xy, sc, seen, shape[0], c, self.whole)
        torso = np.linalg.norm((xy[5] + xy[6]) / 2 - (xy[11] + xy[12]) / 2)
        # an elbow or wrist that is not seen although its guess lies in the picture is a wrong guess: the arm hangs down
        h, w = shape
        for k in (7, 8, 9, 10):  # one at the picture's border that suddenly jumps is a guess, too: wait 0.3 s before following
            old = self.held.get(k)
            border = not (0.05 * w < xy[k, 0] < 0.95 * w and xy[k, 1] < 0.95 * h)
            if old is not None and border and seen[k] and np.linalg.norm(xy[k] - old[0]) > 0.25 * torso and 0 <= t - old[1] < 0.3:
                xy[k] = old[0]
            elif seen[k]:
                self.held[k] = (xy[k].copy(), t)
        for sh, el, wr in ((5, 7, 9), (6, 8, 10)):
            out = np.sign(xy[sh, 0] - (xy[5, 0] + xy[6, 0]) / 2) * 0.06 * torso
            inside = lambda q: -4 < q[0] < w + 4 and -4 < q[1] < h + 4
            if not seen[el] and seen[wr]:  # only the wrist is seen: the elbow from the arm's length, bent outwards
                d = xy[wr] - xy[sh]
                n, bone = max(float(np.linalg.norm(d)), 1.0), 0.9 * self.upper * torso
                side = np.array([d[1], -d[0]]) / n
                side = side if side[0] * out >= 0 else -side
                xy[el] = xy[sh] + d / 2 + side * np.sqrt(max(bone ** 2 - (n / 2) ** 2, 0.0))
            elif not seen[el] and (fallback is None or inside(xy[el])):
                xy[el] = xy[sh] + [out, 0.58 * torso]
                if not seen[wr]:
                    xy[wr] = xy[el] + [out * 0.5, 0.52 * torso]
            elif not seen[wr] and (fallback is None or inside(xy[wr]) or not (0.12 * torso < xy[el, 0] < w - 0.12 * torso)):
                d = xy[el] - xy[sh]
                n = max(float(np.linalg.norm(d)), 1.0)
                xy[wr] = xy[el] + (d / n * 0.5 + [0.0, 0.5]) * 0.52 * torso  # on along the upper arm, falling
            arm, v = xy[wr] - xy[sh], xy[el] - xy[sh]
            far = float(np.linalg.norm(arm))
            if far > 0.5 * torso:  # a straight arm's elbow lies near its middle (a blurred one is often misplaced)
                r = float(v @ arm) / far ** 2
                straight = far / float(np.linalg.norm(v) + np.linalg.norm(xy[wr] - xy[el]))
                xy[el] += arm * (np.clip(r, 0.38, 0.60) - r) * float(step((straight - 0.92) / 0.05))
        self.young += 1
        if self.young < 25 and self.last_tl is not None and abs(torso / self.last_tl - 1) > 0.1:
            self.filter = OneEuro()
        xy = self.filter(xy, t, max(torso, 20.0))
        return xy, seen

    def _beyond(self, xy, sc, w, c):
        """A shoulder (or hip) beyond the picture's left or right border is guessed at the border by the joint detector: the
        robe came out too narrow and beside the neck. Then its place is the other shoulder's plus the known width."""
        tl = self.last_tl if self.last_tl is not None else float(np.linalg.norm((xy[5] + xy[6] - xy[11] - xy[12]) / 2))
        wide = float(np.clip(self.ratio if self.ratio is not None else 1 / self.TORSO, 0.45, 1.1)) * tl * max(abs(c), 0.15)
        for (a, b), width in (((5, 6), wide), ((11, 12), 0.62 * wide)):
            mid = (xy[a, 0] + xy[b, 0]) / 2
            sgn = -1.0 if mid < 0.5 * w else 1.0
            far, near = (a, b) if (sgn > 0) == (c >= 0) else (b, a)  # (seen from the front the left shoulder is on the right)
            if not 0.04 * w <= xy[near, 0] <= 0.96 * w or abs(mid - 0.5 * w) < 0.22 * w:
                continue
            gap = (xy[far, 0] - xy[near, 0]) * sgn
            if gap < width and (xy[far, 0] < 0.04 * w or xy[far, 0] > 0.96 * w or gap < 0.5 * width):
                xy[far, 0] = xy[near, 0] + sgn * width

    TORSO = 1.50  # torso length (shoulders to hips) / shoulder width of most people

    def _hips(self, xy, sc, seen, h, c, whole=True):
        """Hips below the picture's edge (a person near the camera) are guessed at the edge by the joint detector: the torso
        came out too short and the robe squashed. Then the torso's length comes from the shoulders' width (this person's
        own ratio if their hips were seen before), along the line to the guess. Changes xy in place; soft over time."""
        ms, mh = (xy[5] + xy[6]) / 2, (xy[11] + xy[12]) / 2
        d = mh - ms
        n = float(np.linalg.norm(d))
        good = 0.0
        if seen[11] and seen[12]:
            good = float(step((0.965 * h - max(xy[11, 1], xy[12, 1])) / (0.03 * h)) * step((min(sc[11], sc[12]) - 0.30) / 0.14))
        wide = float(np.linalg.norm(xy[5] - xy[6])) / max(abs(c), 0.5)
        if seen[5] and seen[6] and whole:
            if self.width is None:
                self.width = wide
            elif abs(c) > 0.8:
                # (it shrinks slowly: turning and blur make the shoulders look narrow for a moment)
                self.width += (0.25 if wide > self.width else 0.04) * (wide - self.width)
            if good > 0.95 and abs(c) > 0.8:
                r = float(np.clip(n / max(wide, 1.0), 1.15, 1.9))
                self.torso = r if self.torso is None else self.torso + 0.04 * (r - self.torso)
        self.hip_trust = good if self.hip_trust is None else self.hip_trust + 0.12 * (good - self.hip_trust)
        width = self.width
        if width is None and seen[5] and seen[6]:  # (one shoulder beyond the border: the person is at least this wide)
            width = max(wide, n / self.TORSO)
        if width is None or self.hip_trust > 0.999:
            return
        want = width * (self.torso if self.torso is not None else self.TORSO)
        # (hips outside the picture are only guessed, sometimes 35 degrees off: a small lean, followed slowly)
        lean = float(np.clip(d[0] / d[1], -0.2, 0.2)) if n > 0.2 * want and d[1] > 0.3 * n else 0.0
        self.lean = lean if self.lean is None else self.lean + 0.12 * (lean - self.lean)
        d = np.array([self.lean, 1.0]) / np.hypot(self.lean, 1.0)
        xy[11:13] += (ms + d * want - mh) * (1 - self.hip_trust)

    def fit(self, pts, turn, masks, shape, t, fallback=None, depth=None):
        """pts: live_pose.Points; turn: the person's turn angle in degrees; masks: live_parser's (needs 'background');
        shape: (h, w) of the frame; t: seconds. depth: per joint (17), towards the camera positive, in torso lengths.
        Returns {'parts': [...], ...} or None."""
        g, (h, w) = self.g, shape
        turn = self.last_turn = self._turn(turn, t, pts)
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        xy, seen = self.joints(pts, t, fallback, shape, c)
        p = {n: xy[i] for n, i in J.items()}
        ms, mh = (p["l_shoulder"] + p["r_shoulder"]) / 2, (p["l_hip"] + p["r_hip"]) / 2
        tl = float(np.linalg.norm(mh - ms))
        if tl < 24 or not (seen[5] or seen[6]):
            return None
        self.last_tl = tl
        ky = tl / (g.hip_y - g.shoulder_y)
        # the person's shoulder width: measured when they face the camera (or turn their back), kept while turned
        wide = float(np.linalg.norm(p["l_shoulder"] - p["r_shoulder"]))
        if abs(c) > 0.8 and self.whole:
            r = float(np.clip(wide / abs(c) / tl, 0.45, 1.1))
            self.ratio_n += 1
            self.ratio = r if self.ratio is None else self.ratio + max(0.08, 1.0 / self.ratio_n) * (r - self.ratio)
        ratio = float(np.clip(self.ratio if self.ratio is not None else 1.0 / self.TORSO, 0.45, 1.1))
        kx = self._size(ratio * tl, t) / g.shoulder_w
        # ---- rings: centres
        # (ankles at the picture's lower border are guessed there: the feet are outside, the skirt came out too short)
        legs = seen[13:17].all() and max(pts.xy[15, 1], pts.xy[16, 1]) < 0.965 * h and min(pts.score[15:17]) > 0.38
        self.leg_trust = float(legs) if self.leg_trust is None else self.leg_trust + 0.2 * (float(legs) - self.leg_trust)
        mk, ma = (p["l_knee"] + p["r_knee"]) / 2, (p["l_ankle"] + p["r_ankle"]) / 2
        want = self.last.get("leg", (g.ankle_y - g.hip_y) * 0.92 / (g.hip_y - g.shoulder_y))  # hip to feet, in torso lengths
        if legs:  # (the hem follows the lower foot: a lifted foot does not pull it up)
            want = self.last["leg"] = max(max(p["l_ankle"][1], p["r_ankle"][1]) - mh[1], 0.5 * tl) / tl
        elif seen[13] and seen[14] and mk[1] < 0.965 * h:
            want = max(want, 1.85 * (mk[1] - mh[1]) / tl)
        shown = self.last.get("leg_shown")
        if shown is not None:  # (0.9 torso lengths per second at most: no jump when the feet come into view or leave it)
            most = 0.9 * float(np.clip(t - self.last["leg_t"], 0.0, 0.2)) + 0.02
            want = shown + float(np.clip(want - shown, -most, most))
        self.last["leg_shown"], self.last["leg_t"] = want, t
        leg = want * tl
        u = self.leg_trust if self.leg_trust > 0.02 else 0.0
        mk, ma = mh + (mk - mh) * u, mh + (ma - mh) * u
        axis = (mh - ms) / tl
        kl = leg / (g.ankle_y - g.hip_y)
        ys = g.ys
        C = np.zeros((len(ys), 2))
        up = ys < g.hip_y
        C[up] = ms + (mh - ms) * ((ys[up] - g.shoulder_y) / (g.hip_y - g.shoulder_y))[:, None]
        k = np.clip((ys[~up] - g.hip_y) / (g.ankle_y - g.hip_y), 0, 1.3)
        C[~up, 1] = mh[1] + (ys[~up] - g.hip_y) * kl
        kn, an = (mk[0] - mh[0]) * 0.6, (ma[0] - mh[0]) * 0.75  # a long skirt hangs from the hips, drawn along by the legs
        C[~up, 0] = mh[0] + np.interp(k, [0, 0.5, 1.0, 1.3], [0, kn, an, an * 1.15])
        C[:, 0] = gaussian_filter1d(C[:, 0], 3.0)
        C[~up, 0] += self._sway(mh, tl, t) * np.clip(k, 0, 1.2) ** 1.7
        # ---- rings: widths
        lateral = np.interp(ys, [g.shoulder_y, g.hip_y], [kx, max(kx, self.MIN_LATERAL * ky)])
        lateral = np.where(ys < g.shoulder_y, kx, lateral)
        lateral = lateral * np.interp(ys, [g.hip_y - 60, g.hip_y, g.hip_y + 0.35 * (g.ankle_y - g.hip_y), g.ankle_y], [1.0, 0.5 + 0.5 * self.SKIRT, self.SKIRT, self.SKIRT])
        front = abs(c) if c >= 0 else abs(c)
        half, deep = g.half * lateral, g.half * g.depth * lateral
        natural = np.sqrt((half * c) ** 2 + (deep * s) ** 2)
        skew = (g.right - g.left) / 2 * lateral * c  # the photo's own left/right difference
        wl, wr = natural - skew, natural + skew
        cov = self._coverage(masks, p, seen, C, wl, wr, tl, h, w, abs(s), turn)
        wl, wr = wl * cov[:, 0], wr * cov[:, 1]
        if self.wide_by != 1.0:  # (the page's "robe width": the collar stays, the shoulders get half of it)
            by = 1 + (self.wide_by - 1) * np.interp(ys, [g.shoulder_y - 30, g.shoulder_y, 0.7 * g.shoulder_y + 0.3 * g.hip_y], [0, 0.5, 1])
            wl, wr = wl * by, wr * by
        # ring directions: along the shoulders at the top, level from the hips down
        # the trunk's tilt: across its axis
        across = np.array([-axis[1], axis[0]])
        across = across if across[0] > 0 else -across
        tt = step((ys - g.shoulder_y) / (g.hip_y - g.shoulder_y))[:, None]
        # the line of the shoulders (one may be raised), seen from the front or behind
        line = (p["l_shoulder"] - p["r_shoulder"]) * (1.0 if c >= 0 else -1.0)
        tilt = 0.0
        if line[0] > 0.2 * tl:
            tilt = np.arctan2(across[0] * line[1] - across[1] * line[0], across @ line)
            tilt = float(np.clip(tilt, -0.42, 0.42)) * float(step((abs(c) - 0.45) / 0.3))
        self.shoulder_tilt += 0.5 * (tilt - self.shoulder_tilt)
        a_ = self.shoulder_tilt * (1 - step((ys - g.shoulder_y) / 150.0)) * np.interp(ys, [g.shoulder_y - 90, g.shoulder_y], [0.65, 1.0])
        top = np.stack([across[0] * np.cos(a_) - across[1] * np.sin(a_), across[0] * np.sin(a_) + across[1] * np.cos(a_)], 1)
        R = top * (1 - tt) + np.array([1.0, 0.0]) * tt
        R /= np.linalg.norm(R, axis=1, keepdims=True)
        lift = self._shoulder_lift(masks, p, seen, C, wl, wr, R, c, tl, h, w)
        sn = np.sin(g.s)
        off = np.where(sn[None] < 0, sn[None] * wl[:, None], sn[None] * wr[:, None])
        XY = C[:, None] + off[..., None] * R[:, None]
        # raised at the shoulders (by side and place along the shoulder line), fading out down to the chest
        row = 1 - step((ys - g.shoulder_y - 5) / 130.0)
        span = [max(abs(float(p[n][0] - ms[0])), 0.12 * tl) for n in (("r_shoulder", "l_shoulder") if c >= 0 else ("l_shoulder", "r_shoulder"))]
        at = np.concatenate([[0.0], self.LIFT_AT])
        raised = lambda k, d: np.interp(d / span[k], at, np.concatenate([[0.35 * lift[k, 0]], lift[k]]))
        k_ = row > 0  # (only the rows near the shoulders)
        d_ = np.abs(off[k_])
        XY[k_, :, 1] -= np.where(off[k_] < 0, raised(0, d_), raised(1, d_)) * row[k_, None]
        trunk = dict(kind="trunk", xy=XY.reshape(-1, 2), tex=self._trunk_tex(turn, half, deep, c, s), faces=g.faces)
        # ---- sleeves
        back = c < 0
        parts_behind, parts_front = [], []
        ease = {}
        for side in "lr":
            near = 1.0 if side == "l" else -1.0
            S2, E2, W2 = p[side + "_shoulder"], p[side + "_elbow"], p[side + "_wrist"]
            S2 = S2 - [0.0, 0.85 * (lift[1, -1] if (side == "l") == (c >= 0) else lift[0, -1])]
            dz_up = 0.0 if depth is None else float(depth[J[side + "_elbow"]] - depth[J[side + "_shoulder"]])
            mesh = self._sleeve(side, S2, E2, W2, c, s, kx, ky, tl, masks, seen, h, w, dz_up)
            dz_e, dz_w = (0.0, 0.0) if depth is None else (depth[J[side + "_elbow"]], depth[J[side + "_wrist"]])
            # (an arm held out sideways does not cross the trunk: in front, with the soft seam at the shoulder)
            out = (E2[0] - S2[0]) * np.sign(S2[0] - ms[0]) / tl
            # (what was behind stays behind until that is clearly over, and the other way round: no flicker)
            was_up, was_low = self.behind.get(side + "up", False), self.behind.get(side + "low", False)
            far_up, far_low = near * s < (-0.32 if was_up else -0.38), near * s < (-0.32 if was_low else -0.38)
            behind_up = far_up or (dz_e < (-0.38 if was_up else -0.52) and out < (0.20 if was_up else 0.12))
            behind_low = (far_low and (dz_w < (0.40 if was_low else 0.10) or abs(s) > (0.72 if was_low else 0.78))) or (dz_w < (-0.38 if was_low else -0.52) and behind_up)
            self.behind[side + "up"], self.behind[side + "low"] = behind_up, behind_low
            # a sleeve is only drawn near the person: far-side arms (often guessed) must not stick out beside the body
            for n, hidden in (("up", behind_up), ("low", behind_low), ("low2", behind_low), ("fore", behind_low)):
                if n in mesh:
                    mesh[n]["limit"] = 0.012 * tl + 1 if hidden else 0.14 * tl + 3
            low_parts = [mesh["low"]] + ([mesh["low2"]] if "low2" in mesh else [])
            group_low, group_up = (parts_behind if behind_low else parts_front), (parts_behind if behind_up else parts_front)
            if group_low is group_up and (mesh["bend"] > 0.95 or mesh["tilt"] > 0.45) and not behind_low:
                # the forearm lies in front of the upper arm: its part below the elbow is drawn over the over-sleeve
                group_up += low_parts
                group_up.append(mesh["up"])
                group_up.append(mesh["fore"])
            elif behind_up and not behind_low:
                # (only the forearm with the elbow comes to the front: its upper end stays inside the over-sleeve)
                parts_behind += [dict(p, limit=mesh["up"]["limit"]) for p in low_parts] + [mesh["up"]]
                parts_front.append(dict(mesh["fore"], faces=g.sleeves[side]["low"]["elbow_faces"]) if "low2" not in mesh else
                                   dict(mesh["fore"], faces=mesh["fore"]["faces_elbow"]))
            else:
                group_low += low_parts
                group_up.append(mesh["up"])
            ease[side] = mesh
        parts = parts_behind + [trunk] + parts_front
        wing = np.stack([raised(0, wl * 0.3) * row, raised(1, wr * 0.3) * row], 1)
        collar = self._collar_inside(C, wl, wr, R, c, wing)
        return dict(parts=parts, joints=p, seen=seen, turn=turn, tl=tl, centre=C, left=wl, right=wr, sleeves=ease,
                    cover=cov, kx=kx, ky=ky, kl=kl, behind=len(parts_behind), collar=collar,
                    collar_colour=g.collar_colour, lift=lift, neck=self._neck(pts, p, ms, tl) if c > 0.1 else None,
                    ears=self._ears(pts))

    SIZE_RATE = 1.5  # per second

    def _size(self, raw, t):
        """The person's shoulder width in the picture, followed slowly (0.7 s): a body does not change its size, only its
        distance, and the joints wobble; large differences (somebody steps to the camera) quicker."""
        if self.size is None or self.young < 12:
            self.size, self.size_t = raw, t
            return raw
        dt, self.size_t = float(np.clip(t - self.size_t, 0.0, 0.2)), t
        d = float(np.log(raw / self.size))
        rate = self.SIZE_RATE + 6.0 * float(step((abs(d) - 0.10) / 0.15))
        self.size *= float(np.exp(d * (1 - np.exp(-rate * dt))))
        return self.size

    LIFT_AT = np.array([0.30, 0.45, 0.60, 0.75, 0.90])  # places along the line from the neck to the shoulder joint

    def _shoulder_lift(self, masks, p, seen, C, wl, wr, R, c, tl, h, w):
        """By how much the person's own shoulders (with their clothes) are above the robe's shoulder line: 2 x places, for
        the picture's left and right side, in pixels, followed slowly. Only seen from the front or behind, arm down."""
        g = self.g
        if self.lift is None:
            self.lift = np.zeros((2, len(self.LIFT_AT)))
        if abs(c) < 0.6:
            for k in (0, 1):
                self.lift[k] *= 0.9 if self.lift_hair[k] else 1.0
            return self.lift * tl
        bg, head = masks["background"], masks["head"]
        sy, sx = bg.shape[0] / h, bg.shape[1] / w
        ms = (p["l_shoulder"] + p["r_shoulder"]) / 2
        top = (g.ys > 478) & (g.ys < g.shoulder_y + 60)
        for k, (sgn, widths) in enumerate(((-1.0, wl), (1.0, wr))):
            side = "l" if (sgn > 0) == (c >= 0) else "r"
            S, E = p[side + "_shoulder"], p[side + "_elbow"]
            if E[1] < S[1] + 0.12 * tl or (S[0] - ms[0]) * sgn < 0.1 * tl or np.linalg.norm(E - S) < 0.28 * tl:
                self.lift[k] *= 0.97
                continue
            ox, oy = C[top, 0] + sgn * widths[top] * R[top, 0], C[top, 1] + sgn * widths[top] * R[top, 1]  # the robe's outline (before lifting)
            order = np.argsort(ox * sgn)
            line = (ox * sgn)[order], oy[order]
            y0, y1 = int(max(S[1] - 0.45 * tl, 0) * sy), int(min(S[1] + 0.25 * tl, h - 1) * sy)
            needs, hair, hairy = np.full(len(self.LIFT_AT), np.nan), False, []
            for i, f in enumerate(self.LIFT_AT):
                got = []
                for d in (-0.05, 0.0, 0.05):
                    x = ms[0] + (S[0] - ms[0]) * (f + d)
                    y_robe = float(np.interp(x * sgn, *line))
                    col = int(x * sx)
                    if not 0 <= col < bg.shape[1] or y1 - y0 < 4:
                        continue
                    own = np.nonzero(bg[y0:y1, col] < 128)[0]
                    if len(own) and head[y0 + own[0], col] > 90:  # hair on it (not beside the neck: a collar may be there)
                        if abs(x - ms[0]) >= 0.16 * tl:
                            hairy.append((i, col, y_robe))
                        continue
                    if len(own) == 0 or own[0] == 0:
                        continue
                    got.append(y_robe - (y0 + own[0]) / sy + 0.012 * tl)
                if got:
                    needs[i] = few_median(got)
            least = self._below_hair(masks, hairy, y0, y1, sy, tl)
            for i in range(len(needs)):
                if np.isnan(needs[i]) and len(least[i]) > 1:  # at least as high as the clothes below the hair
                    v = few_median(least[i])
                    if self.lift_hair[k] or v > self.lift[k, i] * tl:
                        needs[i], hair = v, True
            if hair and np.isnan(needs[0]):  # (the collar stays where it is)
                needs[0] = 0.0
            ok = ~np.isnan(needs)
            if ok.sum() >= 2:
                i = np.arange(len(needs))
                full = np.clip(np.interp(i, i[ok], needs[ok]) / tl, 0.0, self.LIFT_MAX)
                full = np.convolve(np.pad(full, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
                self.lift[k] += np.where(full > self.lift[k], 0.25, 0.08) * (full - self.lift[k])
                self.lift_hair[k] = hair
            elif self.lift_hair[k]:  # (not seen any more: back to normal)
                self.lift[k] *= 0.9
        return self.lift * tl

    def _below_hair(self, masks, hairy, y0, y1, sy, tl):
        """Columns with hair on the shoulder, (place, column, height of the robe's shoulder there): how far the clothes below
        the hair lie above the robe's shoulder, per place (a list each)."""
        least = [[] for _ in self.LIFT_AT]
        n = max(int(0.04 * tl * sy), 3)  # (a solid run of clothes, no single pixels)
        if not hairy or y1 - y0 <= n:
            return least
        cols = np.array([q[1] for q in hairy])
        z = masks["hide"].shape[0] // masks["background"].shape[0]
        dressed = (masks["hide"][z * y0:z * y1:z, z * cols] > 150) & (masks["torso"][y0:y1, cols] < 100)
        count = np.zeros((len(dressed) + 1, len(cols)), np.int32)
        np.cumsum(dressed, axis=0, out=count[1:])
        whole = count[n:] - count[:-n] == n
        for j in np.nonzero(whole.any(0))[0]:  # (hide reaches 4 pixels farther than the clothes)
            i, _, y_robe = hairy[j]
            least[i].append(y_robe - (y0 + whole[:, j].argmax()) / sy - 4 + 0.012 * tl)
        return least

    def _collar_inside(self, C, wl, wr, R, c, rise):
        """The area between the collar's two wings (frame pixels): there the inside of the collar shows behind the neck.
        Its upper edge runs from one wing's tip down behind the neck to the other's. None when the person is turned away.
        rise: how far every ring is raised at the wings (pixels)."""
        g = self.g
        if c < 0.25 or len(g.collar) < 4:
            return None
        pts = []
        for y, xl, xr in g.collar:
            i = min(max((y - g.ys[0]) / g.ROW, 0), len(g.ys) - 1.001)
            k, f = int(i), i - int(i)
            m = C[k] * (1 - f) + C[k + 1] * f
            a, b = wl[k] * (1 - f) + wl[k + 1] * f, wr[k] * (1 - f) + wr[k + 1] * f
            up = rise[k] * (1 - f) + rise[k + 1] * f
            la, lb = np.interp(y, g.ys, g.left), np.interp(y, g.ys, g.right)
            pts.append((m + R[k] * (xl / la * a) - [0, up[0]], m + R[k] * (xr / lb * b) - [0, up[1]]))
        left, right = np.array([q[0] for q in pts]), np.array([q[1] for q in pts])
        # the back edge: a curve that hangs by a little (it stands behind the neck)
        u = np.linspace(0, 1, 13)[:, None]
        back = left[0] * (1 - u) + right[0] * u
        back[:, 1] += 0.09 * np.linalg.norm(right[0] - left[0]) * 4 * (u * (1 - u))[:, 0]
        return np.concatenate([left, right[::-1], back[::-1]])

    @staticmethod
    def _neck(pts, p, ms, tl):
        """The neck in the picture, from the face's points: (top, bottom, half-width at the top, at the bottom) or None
        (seen from behind, or no face)."""
        xy, sc = pts.xy[23:91].astype(float), pts.score[23:91]
        if np.median(sc[:17]) < 0.35 or np.median(sc[27:36]) < 0.35:
            return None
        chin, bridge = xy[8], xy[27]
        jaw = float(np.linalg.norm(xy[16] - xy[0]))
        face = max(jaw, 1.12 * float(np.linalg.norm(chin - bridge)))
        if face < 10:
            return None
        top = xy[3:14].mean(0)
        down = ms - top
        n = float(np.linalg.norm(down))
        if n < 4 or down[1] < 0:
            return None
        bottom = ms + down / n * 0.10 * tl
        return top, bottom, 0.42 * face, 0.54 * face

    @staticmethod
    def _ears(pts):
        """The jaw line's two ends, a little outwards (left one first), or None (no face seen)."""
        xy, sc = pts.xy[23:40].astype(float), pts.score[23:40]
        if np.median(sc) < 0.5 or min(sc[0], sc[16]) < 0.35:
            return None
        a, b = (xy[0], xy[16]) if xy[0, 0] < xy[16, 0] else (xy[16], xy[0])
        return a + (a - b) * 0.10, b + (b - a) * 0.10

    def _turn(self, turn, t, pts):
        """The turn angle, smooth over time. The body model is one or two frames late and sometimes 40 degrees off; the
        distance between the shoulders in this frame tells how far the person really is turned: the two must agree (else
        the trunk is thin and the sleeves stand beside it)."""
        c, s = self.turn_filter(np.array([[np.cos(np.radians(turn)), np.sin(np.radians(turn))]]), t)[0]
        n = max(float(np.hypot(c, s)), 1e-6)
        c, s = c / n, s / n
        ratio = self.ratio if self.ratio is not None else 1 / self.TORSO
        if self.last_tl and min(pts.s("l_shoulder"), pts.s("r_shoulder")) > 0.45:
            c2 = float(np.clip((pts["l_shoulder"][0] - pts["r_shoulder"][0]) / (ratio * self.last_tl), -1, 1))
            side = np.sign(c2) if abs(c2) > 0.12 else (np.sign(c) or 1.0)
            c = side * float(np.clip(abs(c), 0.95 * abs(c2), min(abs(c2) / 0.7 + 0.10, 1.0)))
            s = (np.sign(s) or 1.0) * float(np.sqrt(max(1 - c * c, 0.0)))
        c, s = self.turn_filter2(np.array([[c, s]]), t)[0]
        return float(np.degrees(np.arctan2(s, c)))

    def _sway(self, mh, tl, t):
        """The skirt's side swing: a damped spring that lags behind the hips. Returns the hem's offset in pixels."""
        x = float(mh[0])
        if self.sway is None or self.last_t is None or t - self.last_t > 0.5 or t <= self.last_t:
            self.sway, self.last_t = [x, 0.0], t
            return 0.0
        dt, self.last_t = min(t - self.last_t, 0.12), t
        pos, vel = self.sway
        w0, z = 2 * np.pi * 1.35, 0.42
        n = max(int(dt / 0.01), 1)
        for _ in range(n):
            acc = w0 * w0 * (x - pos) - 2 * z * w0 * vel
            vel += acc * dt / n
            pos += vel * dt / n
        self.sway = [pos, vel]
        return float(np.clip(pos - x, -0.22 * tl, 0.22 * tl))

    # ---- what the robe must cover
    def _coverage(self, masks, p, seen, C, wl, wr, tl, h, w, sideways=0.0, turn=0.0):
        """Per ring and side: how much wider than natural the robe must be to cover the person (with their own clothes),
        from the parser's person mask without the arms. Smooth over rows and time. sideways: 0 from the front or behind,
        1 from the side (then also the rows up to the shoulders: the upper arm lies in front of the trunk)."""
        sideways = float(step((sideways - 0.6) / 0.25))
        g = self.g
        bg = masks["background"]
        q = cv2.resize(bg, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        person = (q < 128).astype(np.uint8)
        f = 0.25
        arm = np.zeros_like(person)
        pt = lambda v: (int(round(v[0] * f * 16)), int(round(v[1] * f * 16)))
        for side in "lr":
            S, E, W = p[side + "_shoulder"], p[side + "_elbow"], p[side + "_wrist"]
            S = S + (E - S) * 0.30
            hand = W + (W - E) * 0.45
            cv2.line(arm, pt(S), pt(E), 1, max(int(0.30 * tl * f), 2), cv2.LINE_8, 4)
            cv2.line(arm, pt(E), pt(hand), 1, max(int(0.26 * tl * f), 2), cv2.LINE_8, 4)
        trunk = cv2.bitwise_and(person, 1 - arm)
        n, lab = cv2.connectedComponents(trunk, connectivity=4)
        core = np.zeros_like(person)
        ms, mh = (p["l_shoulder"] + p["r_shoulder"]) / 2, (p["l_hip"] + p["r_hip"]) / 2
        cv2.line(core, pt(ms), pt(mh), 1, max(int(0.10 * tl * f), 1), cv2.LINE_8, 4)
        for side in "lr":
            cv2.line(core, pt(p[side + "_hip"]), pt(p[side + "_knee"]), 1, 2, cv2.LINE_8, 4)
        keep = np.unique(lab[(core > 0) & (trunk > 0)])
        trunk = np.isin(lab, keep[keep > 0])
        qh, qw = trunk.shape
        any_row = trunk.any(1)
        left_x = np.where(any_row, trunk.argmax(1), 0)
        right_x = np.where(any_row, qw - 1 - trunk[:, ::-1].argmax(1), 0)
        r = np.clip((C[:, 1] * f).astype(int), 0, qh - 1)
        inside = (C[:, 1] >= 0) & (C[:, 1] < h - 2) & any_row[r]
        ys = g.ys
        # from the armpits down to a little above the ankles (the shoes are the person's own)
        sel = inside & (ys > g.shoulder_y + (0.33 - 0.31 * sideways) * (g.hip_y - g.shoulder_y)) & (ys < g.ankle_y - 0.03 * (g.ankle_y - g.hip_y))
        m = self.MARGIN * tl + 2
        need_l = np.where(sel, C[:, 0] - left_x[r] / f + m, 0)
        need_r = np.where(sel, (right_x[r] + 1) / f - C[:, 0] + m, 0)
        # (an arm in front of the trunk's edge hides how wide it is: at least this, else as in the rows around)
        arm_l = arm[r, np.maximum(left_x[r] - 1, 0)] > 0
        arm_r = arm[r, np.minimum(right_x[r] + 1, qw - 1)] > 0
        out, fresh = np.ones((len(ys), 2)), np.zeros((len(ys), 2))  # (fresh: the trunk's edge is seen near this ring)
        for k, (need, nat, hid) in enumerate(((need_l, wl, arm_l), (need_r, wr, arm_r))):
            least = np.where(sel, np.clip(need / np.maximum(nat, 1), 1.0, self.MAX_STRETCH), 1.0)
            ok = sel & ~hid
            ratio = np.maximum(np.interp(ys, ys[ok], least[ok]), least) if ok.sum() >= 3 else least
            fresh[:, k] = step(gaussian_filter1d(ok.astype(float), 6.0) / 0.5)
            if sel.any():
                fresh[:, k] = np.where(ys < ys[sel][0], fresh[sel, k][:8].mean(), fresh[:, k])
                ratio = np.where(ys < ys[sel][0], min(np.median(ratio[sel][:8]), self.QUICK_STRETCH), ratio)
                ratio = np.where(ys > ys[sel][-1], ratio[sel][-1], ratio)
            # rows around follow; the skirt never gets narrower than what it covers higher up (a straight fall)
            wide = np.maximum(gaussian_filter1d(ratio, 4.0), ratio) * nat
            low = ys > g.hip_y - 40
            wide = np.where(low, np.maximum.accumulate(np.where(low, wide, 0)), wide)
            out[:, k] = np.clip(gaussian_filter1d(wide / np.maximum(nat, 1), 4.0), 1.0, self.MAX_STRETCH)
            # above the armpits: fading into the natural shoulders
        fade = step((ys - g.shoulder_y - 10 + 60 * sideways) / ((0.36 - 0.20 * sideways) * (g.hip_y - g.shoulder_y)))[:, None]
        out = 1 + (out - 1) * fade
        # (beside somebody else: clothes that wide are wide on both sides, what is wide on one side only is the other person)
        if self._somebody_else(masks["head"], p, tl):
            out = np.minimum(out, np.maximum(out[:, ::-1] + 0.12, self.QUICK_STRETCH))
        if self.cover is None or self.cover.shape != out.shape:
            self.cover = np.minimum(out, self.QUICK_STRETCH)
        else:
            grow = out > self.cover
            k = 0.0 if self.cover_turn is None else float(np.clip(abs((turn - self.cover_turn + 180) % 360 - 180) / 8.0, 0, 1))  # (while turning: at once)
            quick = 0.04 if self.young > 20 else 0.3  # (slowly: the outline wobbles, and a robe that resizes looks pasted on)
            new = self.cover + np.where(grow, quick + 0.15 * k, 0.01 + 0.02 * fresh + 0.08 * k) * (out - self.cover)
            slow = np.maximum(self.cover + 0.05 * (out - self.cover), self.QUICK_STRETCH)
            self.cover = np.where(grow, np.minimum(new, slow), new)
        self.cover_turn = turn
        return self.cover

    @staticmethod
    def _somebody_else(head, p, tl):
        """Is there a second head beside the wearer's? head: the parser's mask (half size)."""
        q = cv2.resize(head, (head.shape[1] // 4, head.shape[0] // 4), interpolation=cv2.INTER_AREA)
        n, _, stats, centres = cv2.connectedComponentsWithStats(cv2.compare(q, 110, cv2.CMP_GT), connectivity=8)
        beside = np.abs(centres[1:, 0] - p["nose"][0] / 8) > 0.5 * tl / 8
        return bool((beside & (stats[1:, 4] > max(0.03 * (tl / 8) ** 2, 8))).any())

    # ---- the trunk's picture
    MORPH_MAX = 14.0  # the most a view's pattern is moved while two views are mixed (view pixels)

    def _view_turn(self, turn):
        """The turn the side views are chosen and mixed by: it follows the turn, but changes smaller than the garment's
        view_deadband back and forth (the body model's small shake while the person stands still) do not move it, so
        the mixing of two views does not go to and fro. At most that many degrees behind the turn."""
        band = float(self.g.options.get("view_deadband", 0.0))
        if self.view_turn is None or abs((turn - self.view_turn + 180) % 360 - 180) > 25:
            self.view_turn = turn
        else:
            d = (turn - self.view_turn + 180) % 360 - 180
            if abs(d) > band:
                self.view_turn += d - np.sign(d) * band
        self.view_turn = (self.view_turn + 180) % 360 - 180
        return self.view_turn

    def _morph(self, lay, vw, vh):
        """Moves the two mixed views onto each other (lay: [[view, uv N x 2, weight, facing] x 2], uv changed in place):
        at each vertex view a is read where view b's pattern point lies in a, and b where a's lies in b, each by how far
        the mixing has gone (the flows of view_flow.py; neighbours only). So both show the same pattern point, and the
        pattern slides from a's place to b's while the turn goes from a to b instead of fading (doubling) between them."""
        f = self.g.view_flow
        (a, uva, wa, _), (b, uvb, wb, _) = lay
        K = len(self.g.views)
        if (a + 1) % K == b:
            fab, fba, sab, sba = f["flow_next"][a], f["flow_prev"][b], f["sure_next"][a], f["sure_prev"][b]
        elif (a - 1) % K == b:
            fab, fba, sab, sba = f["flow_prev"][a], f["flow_next"][b], f["sure_prev"][a], f["sure_next"][b]
        else:
            return
        al = wb / max(wa + wb, 1e-6)  # how far the mixing has gone from a to b
        size = np.array([vw, vh], np.float32)
        pa, pb = uva * size - 0.5, uvb * size - 0.5  # (view pixels)
        sc = f["scale"]

        def at(field, p):
            q = ((p + 0.5) / sc - 0.5).astype(np.float32)
            return cv2.remap(field, q[:, :1], q[:, 1:], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(p), -1)

        def most(e):
            n = np.hypot(e[:, 0], e[:, 1])
            return e * np.minimum(1.0, self.MORPH_MAX / np.maximum(n, 1e-6))[:, None]

        # (a's pixels) where b's pattern point lies in a, from a's own place; only as far as the flow is sure there (both
        # ways agree, inside both robes): elsewhere the two views are faded as before (near the front the views show
        # the robe's flanks edge-on, where the flow is often wrong)
        ea = most(pb + at(fba, pb) - pa) * at(sba, pb)
        eb = most(pa + at(fab, pa) - pb) * at(sab, pa)
        lay[0][1] = (pa + al * ea + 0.5) / size
        lay[1][1] = (pb + (1 - al) * eb + 0.5) / size

    def _trunk_tex(self, turn, half, deep, c, s):
        """Which pictures the trunk is drawn with, and where each vertex lies in them: a list of up to 3 of
        (layer, uv N x 2, weight N); layer -1 is the front photo."""
        g = self.g
        ratio = deep / np.maximum(half, 1e-6)  # (per ring)
        delta = np.arctan2(ratio * s, c)  # ring angle that faces the camera
        phi = g.s[None] + delta[:, None]  # ring angle of every vertex (0 = front, +90 = the person's left side)

        def use(angle, left, right, cx, width, height, v):
            ca, sa = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            d = np.arctan2(g.depth * sa, ca)
            sk = phi - d[:, None]
            sk = (sk + np.pi) % (2 * np.pi) - np.pi
            facing = np.cos(sk)
            x = np.sin(np.clip(sk, -np.pi / 2, np.pi / 2)) * 0.985
            u = cx[:, None] + np.where(x < 0, x * left[:, None], x * right[:, None])
            uv = np.stack([(u + 0.5) / width, np.repeat(v[:, None], len(g.s), 1)], 2).reshape(-1, 2)
            return uv, facing

        cx0 = np.full(len(g.ys), g.cx)
        wrap = np.abs((phi + np.pi) % (2 * np.pi) - np.pi)  # how far round from the robe's front
        out = []
        uv, facing = use(0.0, g.left, g.right, cx0, g.w, g.h, g.row_v)
        if not g.views:
            uv2, facing2 = use(180.0, g.right, g.left, cx0, g.w, g.h, g.row_v)  # (mirrored front)
            uv2 = uv2.copy()
            uv2[:, 0] = 2 * (g.cx + 0.5) / g.w - uv2[:, 0]
            out = [[-1, uv, step((facing + 0.05) / 0.1) + 1e-3], [-1, uv2, step((facing2 + 0.05) / 0.1) + 1e-3]]
        else:
            # the photo stays on the robe's front (so the pattern does not change while turning), the views made from the
            # AI video cover the sides and the back; between them a narrow seam that stays in its place on the robe
            away = abs((turn + 180) % 360 - 180)
            to = float(np.interp(away, g.PHOTO_TURN, g.PHOTO_TO))
            to = to + max(80.0 - to, 0.0) * g.belt_rows[:, None]  # (the belt's round plates at the sides are the photo's)
            photo = step((np.radians(to) - wrap) / np.radians(g.PHOTO_SEAM)) * step((facing + 0.02) / 0.10)
            out.append([-1, uv, photo])
            vh, vw = g.view_pictures.shape[1:3]
            sc = g.view_scale
            vturn = self._view_turn(turn) if "view_deadband" in g.options else turn
            near = sorted(range(len(g.views)), key=lambda k: abs((g.views[k]["angle"] - vturn + 180) % 360 - 180))[:2]
            gap = max(abs((g.views[near[0]]["angle"] - g.views[near[1]]["angle"] + 180) % 360 - 180), 1.0)
            lay = []
            for k in near:
                v = g.views[k]
                uv, facing = use(v["angle"], v["left"] * sc, v["right"] * sc, v["cx"] * sc, vw, vh, g.row_v)
                d = abs((v["angle"] - vturn + 180) % 360 - 180)
                lay.append([k, uv, float(step((1 - d / gap - 0.2) / 0.6)), facing])
            if g.view_flow is not None:
                self._morph(lay, vw, vh)
            for k, uv, w, facing in lay:
                out.append([k, uv, (1 - photo) * (w + 0.004) * (step((facing - 0.10) / 0.25) + 0.003)])
        for o in out:
            o[2] = o[2].reshape(-1)
        total = np.maximum(sum(o[2] for o in out), 1e-6)
        for o in out:
            o[2] = o[2] / total
        return [tuple(o) for o in out if o[2].max() > 0.003]

    # ---- sleeves
    def _outline(self, masks, a, b, normal, limit, h, w, lo=0.25, hi=0.9, n=7):
        """How far the person reaches from the line a-b in the direction normal (median over places), pixels; nan where
        it never ends within limit (the arm lies against the body)."""
        bg = masks["background"]
        sy, sx = bg.shape[0] / h, bg.shape[1] / w
        k = np.linspace(lo, hi, n)[:, None]
        c = a + (b - a) * k
        r = np.arange(0, int(limit) + 2, 2.0)
        pts = c[:, None] + r[None, :, None] * normal
        x, y = (pts[..., 0] * sx).astype(int), (pts[..., 1] * sy).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < bg.shape[1]) & (y < bg.shape[0])
        free = np.zeros(x.shape, bool)
        free[ok] = bg[y[ok], x[ok]] > 128
        first = np.where(free.any(1), free.argmax(1) * 2.0, np.nan)
        good = first[~np.isnan(first)]
        if len(good) >= max(2, n // 3):
            return few_median(good.tolist())
        # (an arm cut off by the picture's left or right border: it reaches at least there)
        cut = ok[:, 0] & ~free.any(1) & ((x < 0) | (x >= bg.shape[1])).any(1)
        return -few_median(((~ok).argmax(1)[cut] * 2.0).tolist()) if cut.sum() >= max(2, n // 2) else np.nan

    def _tilt(self, side, l1, tl, seen, dz):
        """How much the upper arm points at the camera (+, up to 1) or away from it (-): from how short it looks."""
        r = l1 / tl
        if seen[J[side + "_elbow"]] and seen[J[side + "_shoulder"]]:
            self.upper += (0.2 if r > self.upper else 0.002) * (np.clip(r, 0.42, 0.62) - self.upper)
        z = float(np.sqrt(1 - min(r / (0.82 * self.upper), 1.0) ** 2)) * (-1.0 if dz < -0.12 else 1.0)
        old = self.tilt.get(side, z)
        self.tilt[side] = old + 0.4 * (z - old)
        return self.tilt[side]

    def _sleeve(self, side, S2, E2, W2, c, s, kx, ky, tl, masks, seen, h, w, dz=0.0):
        g = self.g
        m = g.sleeves[side]
        up, low = m["up"], m["low"]
        back = c < 0
        flip = -1.0 if back else 1.0
        lat = flip * max(abs(c), 0.62)  # the sleeve's width seen from this turn angle
        sideways = 1 - float(step(abs(c) / 0.5))  # (exactly from the side the picture is mirrored: both sides alike there)
        sign = (1.0 if side == "l" else -1.0) * flip  # its outer side: +1 picture right (arm hanging)
        v1 = E2 - S2
        l1 = float(np.linalg.norm(v1))
        # a joint that cannot be trusted: the arm hangs
        if l1 < 0.12 * tl:
            v1 = v1 if l1 > 1 else np.array([0.0, 1.0])
            v1 = v1 / max(np.linalg.norm(v1), 1) * 0.12 * tl
            l1 = 0.12 * tl
        v2 = W2 - E2
        l2 = float(np.linalg.norm(v2))
        if l2 < 0.08 * tl:
            v2 = (v2 if l2 > 1 else v1) / max(l2 if l2 > 1 else l1, 1) * 0.08 * tl
            l2 = 0.08 * tl
        # rest direction of the upper arm in the photo, mirrored seen from behind
        a0 = np.arctan2(np.sin(up["a1"]), lat * np.cos(up["a1"]))
        a1 = np.arctan2(v1[1], v1[0])
        tilt = self._tilt(side, l1, tl, seen, dz)
        da = (a1 - a0 + sign * 0.6 + np.pi) % (2 * np.pi) - np.pi - sign * 0.6  # (an arm straight up was raised outwards)
        da *= 1 - 0.6 * step((abs(tilt) - 0.35) / 0.5)  # (its direction in the picture says little then)
        bend = abs((np.arctan2(v2[1], v2[0]) - a1 + np.pi) % (2 * np.pi) - np.pi)
        size = np.sqrt(max(kx, 0.8 * ky) * ky)
        along = l1 / up["L1"] * (1 - 0.15 * step((bend - 0.5) / 1.1))
        # widths: at least what the person's own sleeve needs
        normal = np.array([v1[1], -v1[0]]) / l1 * sign
        key = side + "up"
        natural = 78 * size
        need = self._outline(masks, S2, E2, normal, natural * 2.2, h, w, 0.45, 0.95)
        cov_up = self._sleeve_cover(key, need, natural, tl)
        cap = m["cap"] * size
        cov_cap = self._sleeve_cover(side + "cap", self._outline(masks, S2, E2, normal, cap * 2.2, h, w, 0.05, 0.35), cap, tl, 0.0)  # (no margin: no puffed shoulders)
        q = up["q"] * np.array([lat, 1.0])
        q[:, 0] -= lat * up["middle"] * sideways
        # in the rest pose: along the arm scaled to this arm's length, across by the body's size
        e1, e2 = np.array([np.cos(a0), np.sin(a0)]), np.array([-np.sin(a0), np.cos(a0)])
        t_, s_ = q @ e1, q @ e2
        outward = np.array([e2[0], e2[1]]) @ np.array([sign, 0.0])
        s_out = s_ * (1.0 if outward > 0 else -1.0)
        loose = 1 + 0.7 * (self.wide_by - 1)
        wide = np.where(s_out > 0, size * np.interp(up["t"] / up["L1"], [-0.15, 0.08, 0.35, 0.6], [1.0, cov_cap, cov_cap, cov_up]), size) * loose
        ang = a0 + up["share"] * da
        f1, f2 = np.stack([np.cos(ang), np.sin(ang)], 1), np.stack([-np.sin(ang), np.cos(ang)], 1)
        # near the trunk the cloth keeps the trunk's scale; outside it follows the arm's length
        t_scale = ky * (1 - up["share"]) + along * up["share"]
        x_scale = kx * (1 - up["share"]) + wide * up["share"]
        # a strongly turned arm: the cloth between trunk and arm bunches up instead of fanning out
        bunch = 1 - 0.5 * step((abs(da) - 1.0) / 1.6) * np.sin(np.pi * up["share"])
        P_up = S2 + (t_ * t_scale * bunch)[:, None] * f1 + (s_ * x_scale * bunch)[:, None] * f2
        # ---- the lilac sleeve: a ribbon along the (rounded) line shoulder side - elbow - wrist
        tt = low["t"]
        more = self._to_hand(side, masks, W2, v2 / l2, tl, h, w) / l2 + 1 - low["t_end"]
        tl_ = tt + max(more, 0.0) * step((tt - 0.45) / 0.55)
        line = np.where(tt[:, None] >= 0, E2 + tl_[:, None] * v2, E2 + (tt * low["L2"] * ky / max(l1, 1))[:, None] * v1)
        line = np.stack([gaussian_filter1d(line[:, k], 1.6, mode="nearest") for k in (0, 1)], 1)
        # the direction turns evenly around the elbow (from the line itself it flips at strong bends: square corners)
        turn2 = (np.arctan2(v2[1], v2[0]) - a1 + np.pi) % (2 * np.pi) - np.pi
        at = a1 + turn2 * step((tt + 0.16) / 0.32)
        n = np.stack([np.sin(at), -np.cos(at)], 1) * sign
        n2 = np.array([v2[1], -v2[0]]) / l2 * sign
        nat_low = float(np.median(low["outer"])) * size
        cov_o = self._sleeve_cover(side + "low_o", self._outline(masks, E2, W2, n2, nat_low * 2.4, h, w, 0.2, 0.85), nat_low, tl)
        need_i = self._outline(masks, E2, W2, -n2, nat_low * 2.4, h, w, 0.2, 0.85)  # (towards the trunk: what the border cuts off says nothing)
        cov_i = self._sleeve_cover(side + "low_i", need_i if need_i >= 0 else np.nan, nat_low, tl)
        # full own-sleeve width in the middle, close at the wrist
        taper = np.interp(tt, [-0.42, 0.0, 0.6, 0.95, 1.2], [1.0, 1.0, 1.0, 0.45, 0.25])
        narrow = np.interp(tt, [-0.42, -0.12, 0.0], [0.62, 0.9, 1.0])  # (inside the over-sleeve)
        inner_narrow = np.interp(tt, [-0.42, -0.20, 0.0], [0.20, 0.55, 1.0])  # (no lilac in the armpit)
        wi = low["inner"] * size * (1 + (cov_i - 1) * taper) * inner_narrow
        wo = low["outer"] * size * (1 + (cov_o - 1) * taper) * narrow
        wi, wo = (wi + (wo - wi) * 0.5 * sideways) * loose, (wo + (wi - wo) * 0.5 * sideways) * loose
        u = low["u"]
        off = np.where(u[None] < 0, u[None] * wi[:, None], u[None] * wo[:, None])
        P_low = line[:, None] + off[..., None] * n[:, None]
        if not self.g.options.get("sleeve_fix"):
            fore_faces = low["elbow_faces"] if tilt > 0.45 else low["fore_faces"]
            return dict(up=dict(kind="up_" + side, xy=P_up, uv=up["uv"], faces=up["faces"]),
                        low=dict(kind="low_" + side, xy=P_low.reshape(-1, 2), uv=low["uv"], faces=low["faces"]),
                        fore=dict(kind="low_" + side, xy=P_low.reshape(-1, 2), uv=low["uv"], faces=fore_faces),
                        line=line, t=tt, widths=(wi, wo), normal=n, bend=bend, tilt=tilt)
        # a strongly bent arm: the ribbon's rows turning round the elbow fan out on its outer side (the picture
        # stretched 2-3 times: a bright blob) and fold over on its inner side. Instead the part above the elbow and the
        # forearm become two straight pieces (rows square to the upper arm, and to the forearm), each going on a little
        # beyond the elbow (below the over-sleeve), so they overlap there like a bent sleeve's two halves (the forearm's
        # drawn after: on top).
        # Gradually from a bend of 0.5 to 1.1 (radians); below 0.5 the two pieces are the ribbon's two halves.
        k = float(step((bend - 0.5) / 0.6))
        P_up_part, P_fore_part = P_low, P_low
        if k > 0:
            line_u = E2 + (tt * low["L2"] * ky / max(l1, 1))[:, None] * v1
            line_f = E2 + np.where(tt >= 0, tl_, tt)[:, None] * v2
            n_u = np.array([np.sin(a1), -np.cos(a1)]) * sign
            P_up_part = P_low + k * (line_u[:, None] + off[..., None] * n_u - P_low)
            P_fore_part = P_low + k * (line_f[:, None] + off[..., None] * n2 - P_low)
        F, rows = low["faces"], low["face_row"]  # (each face's top row)
        first, elbow = int(np.searchsorted(tt, 0.0)), int(np.searchsorted(tt, -0.14))  # (as fore_faces, elbow_faces)
        b0, b1 = (int(x) for x in np.searchsorted(tt, [-0.12 * k, 0.12 * k]))  # (each piece goes on beyond the elbow)
        part = lambda xy, faces: dict(kind="low_" + side, xy=xy.reshape(-1, 2), uv=low["uv"], faces=faces)
        return dict(up=dict(kind="up_" + side, xy=P_up, uv=up["uv"], faces=up["faces"]),
                    low=part(P_up_part, F[rows < max(first, b1)]), low2=part(P_fore_part, F[rows >= min(first, b0)]),
                    # (the forearm drawn over the over-sleeve starts where it did: the lilac picture's top rows are
                    # dark, in the over-sleeve's shadow in the photo; its part beyond the elbow stays below the over-sleeve)
                    fore=dict(part(P_fore_part, F[rows >= (elbow if tilt > 0.45 else first)]), faces_elbow=F[rows >= elbow]),
                    line=line, t=tt, widths=(wi, wo), normal=n, bend=bend, tilt=tilt, tubes=k)

    def _to_hand(self, side, masks, W2, d, tl, h, w):
        """How far the sleeve must go on beyond the wrist to meet the hand (pixels; own cuffs hide the wrist), or the head
        that hides the hand, smoothed."""
        hands, head = masks["hands"], masks["head"]
        sy, sx = hands.shape[0] / h, hands.shape[1] / w
        r = np.arange(0.0, 0.40 * tl, 2.0)
        need = 0.0
        for off in (0.0, -0.045, 0.045):  # (an own cuff's slanted edge: the farthest of three lines)
            p = W2 + r[:, None] * d + off * tl * np.array([-d[1], d[0]])
            x, y = (p[:, 0] * sx).astype(int), (p[:, 1] * sy).astype(int)
            ok = (x >= 0) & (y >= 0) & (x < hands.shape[1]) & (y < hands.shape[0])
            hit = np.zeros(len(r), bool)
            hit[ok] = ((hands[y[ok], x[ok]] > 110) & (r[ok] < 0.20 * tl)) | ((head[y[ok], x[ok]] > 110) & (off == 0))
            if hit.any():
                far = float(r[hit.argmax()]) + 0.025 * tl
                # (a fist or a bent wrist: a side line meets the hand only beyond its edge. Not farther than a cuff's slant)
                need = far if off == 0 else max(need, min(far, first + 0.03 * tl))
            if off == 0:
                first = need
            if off == 0 and not hit.any():
                break
        old = self.reach.get(side, 0.0) * tl
        new = old + (0.4 if need > old else 0.15) * (need - old)
        self.reach[side] = new / tl
        return new

    def _sleeve_cover(self, key, need, natural, tl, margin=0.7):
        old = self.sleeve_cover.get(key, 1.0)
        if np.isnan(need):
            return old
        new = float(np.clip((abs(need) + self.MARGIN * tl * margin + 1) / max(natural, 1), 1.0, self.SLEEVE_STRETCH))
        if need < 0 and new < old:  # (only known to reach at least so far)
            return old
        old += (0.3 if new > old else 0.06) * (new - old)
        self.sleeve_cover[key] = old
        return old


# --------------------------------------------------------------------------- drawing
VS = """#version 330 core
layout(location=0) in vec2 p; layout(location=1) in vec3 a; layout(location=2) in vec3 b; layout(location=3) in vec3 c;
uniform vec2 size; out vec3 ua; out vec3 ub; out vec3 uc;
void main(){ gl_Position = vec4(2.0*p.x/size.x-1.0, 2.0*p.y/size.y-1.0, 0.0, 1.0); ua = a; ub = b; uc = c; }"""
FS = """#version 330 core
in vec3 ua; in vec3 ub; in vec3 uc; out vec4 c;
uniform sampler2D front; uniform sampler2DArray views; uniform vec3 layers; uniform float bias; uniform vec4 light;
uniform sampler2D away; uniform float limit; uniform vec2 size;
vec4 pick(float layer, vec3 u){
  if (u.z <= 0.0) return vec4(0.0);
  return (layer < 0.0 ? texture(front, u.xy, bias) : texture(views, vec3(u.xy, layer), bias)) * u.z; }
void main(){
  float near_ = limit < 0.0 ? 1.0 : clamp((limit - texture(away, gl_FragCoord.xy / size).r * 127.5) / 2.5 + 0.5, 0.0, 1.0);
  if (near_ <= 0.0) discard;  // too far from the person
  vec4 t = pick(layers.x, ua) + pick(layers.y, ub) + pick(layers.z, uc);
  float l = dot(t.rgb, vec3(0.299, 0.587, 0.114));
  c = vec4(clamp((l + (t.rgb - l) * light.a) * light.rgb, 0.0, 1.0), t.a) * near_; }"""


# the last pass: wide half-transparent rims (the soft seam of a sleeve beside the trunk) become solid or nothing
VS2 = """#version 330 core
out vec2 uv; void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }"""
FS2 = """#version 330 core
in vec2 uv; out vec4 c; uniform sampler2D tex; uniform sampler2D shade; uniform vec3 grain;
float hash(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
void main(){ vec4 t = texture(tex, uv); float a = smoothstep(0.30, 0.72, t.a);
  vec3 rgb = t.a > 0.004 ? t.rgb / t.a * texture(shade, uv).r : vec3(0.0);
  if (grain.x > 0.0) { vec2 p = gl_FragCoord.xy + grain.yz;  // (soft grains, as a camera's)
    rgb = clamp(rgb + grain.x * (hash(p) + hash(p + vec2(1.0, 0.0)) + hash(p + vec2(0.0, 1.0)) + hash(p + vec2(1.0, 1.0)) - 2.0), 0.0, 1.0); }
  c = vec4(rgb, a); }"""


class Painter:
    """Draws the parts in painter's order into a BGRA picture (8 samples per pixel; colours not multiplied by alpha)."""

    def __init__(self, garment, w, h, samples=8):
        import OpenGL.EGL as egl
        from OpenGL import GL as gl
        from OpenGL.GL import shaders
        from OpenGL.GL.EXT.texture_filter_anisotropic import GL_TEXTURE_MAX_ANISOTROPY_EXT
        from OffscreenRenderer.gl_utils import create_opengl_context

        self.gl, self.egl, self.w, self.h, self.g = gl, egl, w, h, garment
        self.ctx = create_opengl_context((w, h))
        self.prog = shaders.compileProgram(shaders.compileShader(VS, gl.GL_VERTEX_SHADER),
                                           shaders.compileShader(FS, gl.GL_FRAGMENT_SHADER))
        self.fbo = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        rb = gl.glGenRenderbuffers(1)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, rb)
        gl.glRenderbufferStorageMultisample(gl.GL_RENDERBUFFER, samples, gl.GL_RGBA8, w, h)
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_RENDERBUFFER, rb)
        self.out = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.out)
        rb2 = gl.glGenRenderbuffers(1)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, rb2)
        gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_RGBA8, w, h)
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_RENDERBUFFER, rb2)
        self.resolved = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.resolved)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, w, h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
        self.mid = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.mid)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self.resolved, 0)
        self.shade = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.shade)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R8, w // 4, h // 4, 0, gl.GL_RED, gl.GL_UNSIGNED_BYTE, None)
        for k, v in ((gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR),
                     (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE), (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, k, v)
        self.away = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.away)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R8, w // 4, h // 4, 0, gl.GL_RED, gl.GL_UNSIGNED_BYTE, None)
        for k, v in ((gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR),
                     (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE), (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, k, v)
        self.prog2 = shaders.compileProgram(shaders.compileShader(VS2, gl.GL_VERTEX_SHADER),
                                            shaders.compileShader(FS2, gl.GL_FRAGMENT_SHADER), validate=False)
        self.loc2 = {n: gl.glGetUniformLocation(self.prog2, n) for n in ("tex", "shade", "grain")}
        self.empty_vao = gl.glGenVertexArrays(1)
        self.vao = gl.glGenVertexArrays(1)
        gl.glBindVertexArray(self.vao)
        self.vbo, self.ebo = gl.glGenBuffers(1), gl.glGenBuffers(1)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vbo)
        gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        for k, (n, at) in enumerate(((2, 0), (3, 2), (3, 5), (3, 8))):
            gl.glEnableVertexAttribArray(k)
            gl.glVertexAttribPointer(k, n, gl.GL_FLOAT, gl.GL_FALSE, 44, ctypes.c_void_p(4 * at))
        gl.glBindVertexArray(0)
        self.aniso = GL_TEXTURE_MAX_ANISOTROPY_EXT
        self.tex = {n: self._texture(im) for n, im in garment.parts.items()}
        self.views = self._array(garment.view_pictures) if garment.views else None
        self.loc = {n: gl.glGetUniformLocation(self.prog, n) for n in ("size", "front", "views", "layers", "bias", "light", "away", "limit")}

    @staticmethod
    def premultiply(bgra):
        a = bgra[:, :, 3:4].astype(np.float32) / 255
        rgb = bgra[:, :, [2, 1, 0]].astype(np.float32) * a
        return np.ascontiguousarray(np.concatenate([np.clip(rgb + 0.5, 0, 255), bgra[:, :, 3:4]], 2).astype(np.uint8))

    def _params(self, target):
        gl = self.gl
        gl.glGenerateMipmap(target)
        gl.glTexParameteri(target, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
        gl.glTexParameteri(target, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(target, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(target, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameterf(target, self.aniso, 8.0)

    def _texture(self, bgra):
        gl, pm = self.gl, self.premultiply(bgra)
        t = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, t)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, pm.shape[1], pm.shape[0], 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, pm)
        self._params(gl.GL_TEXTURE_2D)
        return t

    def _array(self, pictures):
        gl = self.gl
        pm = np.ascontiguousarray(np.stack([self.premultiply(p) for p in pictures]))
        t = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, t)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexImage3D(gl.GL_TEXTURE_2D_ARRAY, 0, gl.GL_RGBA8, pm.shape[2], pm.shape[1], pm.shape[0], 0, gl.GL_RGBA,
                        gl.GL_UNSIGNED_BYTE, pm)
        self._params(gl.GL_TEXTURE_2D_ARRAY)
        return t

    def current(self):
        egl = self.egl
        if egl.eglGetCurrentContext() != self.ctx[2]:
            egl.eglMakeCurrent(self.ctx[0], self.ctx[1], self.ctx[1], self.ctx[2])

    def release(self):
        """Another thread will draw from now on."""
        egl = self.egl
        egl.eglMakeCurrent(self.ctx[0], egl.EGL_NO_SURFACE, egl.EGL_NO_SURFACE, egl.EGL_NO_CONTEXT)

    def draw(self, parts, bias=-0.3, gain=1.0, saturation=1.0, shadow=None, away=None, noise=0.0):
        """parts as Fitter.fit gives them; gain and saturation: the camera's light (RobePlacer.light); shadow: h/4 x w/4
        uint8 (255 = none), soft shadows on the robe; away: h/4 x w/4 uint8, every place's distance from the person in half
        pixels (RobePlacer.away): parts with a 'limit' (pixels) are not drawn farther away than that. Returns the picture h x w x 4 (BGRA, uint8)."""
        gl = self.gl
        self.current()
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glViewport(0, 0, self.w, self.h)
        gl.glClearColor(0, 0, 0, 0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glEnable(gl.GL_MULTISAMPLE)
        gl.glUseProgram(self.prog)
        gl.glUniform2f(self.loc["size"], self.w, self.h)
        gl.glUniform1f(self.loc["bias"], bias)
        g = (gain,) * 3 if np.isscalar(gain) else gain  # (b, g, r)
        gl.glUniform1i(self.loc["front"], 0)
        gl.glUniform1i(self.loc["views"], 1)
        gl.glUniform1i(self.loc["away"], 2)
        if away is not None:
            gl.glActiveTexture(gl.GL_TEXTURE2)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.away)
            gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
            gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, self.w // 4, self.h // 4, gl.GL_RED, gl.GL_UNSIGNED_BYTE,
                               np.ascontiguousarray(away))
        if self.views is not None:
            gl.glActiveTexture(gl.GL_TEXTURE1)
            gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, self.views)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindVertexArray(self.vao)
        for p in parts:
            n = len(p["xy"])
            v = np.zeros((n, 11), np.float32)
            v[:, :2] = p["xy"]
            layers = [-1.0, -1.0, -1.0]
            if p["kind"] == "trunk":
                for k, (layer, uv, weight) in enumerate(p["tex"][:3]):
                    layers[k] = float(layer)
                    v[:, 2 + 3 * k:4 + 3 * k] = uv
                    v[:, 4 + 3 * k] = weight
            else:
                v[:, 2:4], v[:, 4] = p["uv"], 1.0
            gl.glUniform4f(self.loc["light"], *g[::-1], saturation)
            gl.glUniform3f(self.loc["layers"], *layers)
            gl.glUniform1f(self.loc["limit"], float(p.get("limit", -1.0)) if away is not None else -1.0)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex[p["kind"]])
            f = np.ascontiguousarray(p["faces"], np.uint32)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vbo)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, v.nbytes, v, gl.GL_STREAM_DRAW)
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
            gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER, f.nbytes, f, gl.GL_STREAM_DRAW)
            gl.glDrawElements(gl.GL_TRIANGLES, f.size, gl.GL_UNSIGNED_INT, None)
        gl.glBindVertexArray(0)
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, self.fbo)
        gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, self.mid)
        gl.glBlitFramebuffer(0, 0, self.w, self.h, 0, 0, self.w, self.h, gl.GL_COLOR_BUFFER_BIT, gl.GL_NEAREST)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.out)
        gl.glDisable(gl.GL_BLEND)
        gl.glUseProgram(self.prog2)
        gl.glUniform1i(self.loc2["tex"], 0)
        gl.glUniform1i(self.loc2["shade"], 1)
        gl.glUniform3f(self.loc2["grain"], noise / 255 / 0.577, *(float(v) for v in np.random.randint(0, 997, 2)))
        gl.glActiveTexture(gl.GL_TEXTURE1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.shade)
        if shadow is None:
            shadow = np.full((self.h // 4, self.w // 4), 255, np.uint8)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, self.w // 4, self.h // 4, gl.GL_RED, gl.GL_UNSIGNED_BYTE,
                           np.ascontiguousarray(shadow))
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.resolved)
        gl.glBindVertexArray(self.empty_vao)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
        gl.glBindVertexArray(0)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        data = gl.glReadPixels(0, 0, self.w, self.h, gl.GL_BGRA, gl.GL_UNSIGNED_BYTE)
        return np.frombuffer(data, np.uint8).reshape(self.h, self.w, 4)


# --------------------------------------------------------------------------- the person's turn and depth (body model)
def body_hints(smpl_param):
    """From BEV's result (RTV's SMPL_Regressor.forward): the turn angle in degrees, the depth of the 17 body points
    (towards the camera positive, in torso lengths) and their places in the frame. None without a person."""
    if smpl_param is None:
        return None
    k = int(smpl_param["cam_trans"][:, 2].argmin())  # the nearest person
    th = smpl_param["smpl_thetas"][k].float().cpu().numpy()
    R = cv2.Rodrigues(th[:3].astype(np.float64))[0]
    left = R[:, 0]
    turn = float(np.degrees(np.arctan2(-left[2], left[0])))
    j = smpl_param["joints"][k].float().cpu().numpy()
    xy = smpl_param["pj2d_org"][k].float().cpu().numpy()
    # SMPL joints for the COCO body points (the face's points: the head joint)
    idx = [15, 15, 15, 15, 15, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
    torso = max(np.linalg.norm((j[16] + j[17]) / 2 - (j[1] + j[2]) / 2), 1e-3)
    return dict(turn=turn, depth=-(j[idx, 2] - j[0, 2]) / torso, xy=xy[idx].astype(float))


# --------------------------------------------------------------------------- on the camera picture
from live_compose import Compositor, _HIDE_LUT, _ON_TOP_LUT, push_pull  # noqa: E402
import live_edges  # noqa: E402
import live_light  # noqa: E402

_UNIT_LUT = (np.arange(256, dtype=np.float32) / 255).reshape(1, 256)
_KNOWN_LUT = (step((np.arange(256, dtype=np.float32) / 255 - 0.5) / 0.5)).astype(np.float32).reshape(1, 256)
_K5 = np.ones((5, 5), np.uint8)
_K3 = np.ones((3, 3), np.uint8)
_K7 = np.ones((7, 7), np.uint8)


HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13),
              (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]


def three_colours(px):
    """The three main colours of the pixels px (n x 3): (which pixel belongs to which, the colours). Started from the order
    of brightness, not at random: nearly the same picture gives nearly the same colours (no flicker)."""
    start = np.empty(len(px), np.int32)
    start[np.argsort(px[:, 0], kind="stable")] = np.arange(len(px)) * 3 // len(px)
    _, which, centres = cv2.kmeans(px, 3, start[:, None], (cv2.TERM_CRITERIA_MAX_ITER, 8, 1.0), 1, cv2.KMEANS_USE_INITIAL_LABELS)
    return which, centres


def add_hands(frame, pts, on_top, tl, face=None, bare=None, hands=None):
    """The hands found by the joint detector, added to the parser's on_top mask (in place): the parser misses fast
    (blurred) hands and hands in front of the chest. Around the finger lines, the pixels of the hand's own colour.
    face, bare (the parser's bare arms and chest), hands (its hands): half-size masks."""
    h, w = on_top.shape
    skin = None
    if face is not None:  # the face's colour (half-size mask)
        ys_, xs_ = np.nonzero(face > 200)
        if len(ys_) > 60:
            k = max(len(ys_) // 400, 1)
            px = frame[np.minimum(ys_[::k] * 2, h - 1), np.minimum(xs_[::k] * 2, w - 1)]
            skin = np.median(cv2.cvtColor(px[None], cv2.COLOR_BGR2LAB)[0].astype(np.float32), axis=0)
    for first in (91, 112):
        sc = pts.score[first:first + 21]
        p = pts.xy[first:first + 21].astype(np.float64)
        size = float(np.linalg.norm(p.max(0) - p.min(0)))
        unsure = float(np.mean(sc)) < 0.5  # (hands together, blurred or near the camera)
        if unsure and (hands is None or float(np.mean(sc)) < 0.36) or not 0.10 * tl < size < 0.75 * tl:
            continue
        grow = 0.16 * size + 3
        x0, y0 = np.maximum(np.floor(p.min(0) - grow).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0) + grow).astype(int) + 1, [w, h])
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        # a big hand (near the camera): at half size
        z = 2 if size > 60 else 1
        rw, rh = (x1 - x0) // z, (y1 - y0) // z
        q = np.round((p - [x0, y0]) * 16 / z).astype(int)
        core = np.zeros((rh, rw), np.uint8)
        near = np.zeros_like(core)
        t_in, t_out = max(int(0.07 * size / z), 1), max(int(0.24 * size / z), 4)
        for a, b in HAND_BONES:
            if min(sc[a], sc[b]) > 0.3:
                cv2.line(core, tuple(int(v) for v in q[a]), tuple(int(v) for v in q[b]), 255, t_in, cv2.LINE_AA, 4)
                cv2.line(near, tuple(int(v) for v in q[a]), tuple(int(v) for v in q[b]), 255, t_out, cv2.LINE_AA, 4)
        palm = np.zeros_like(core)
        ring_ = np.array([q[0], q[1], 0.4 * q[1] + 0.6 * q[2], q[5], q[9], q[13], q[17]])  # wrist, thumb's root, knuckles
        cv2.fillPoly(palm, [np.round(ring_).astype(np.int32)], 255, cv2.LINE_AA, 4)
        cv2.max(core, palm, dst=core)
        roi = frame[y0:y0 + rh * z, x0:x0 + rw * z]
        part = on_top[y0:y0 + rh * z, x0:x0 + rw * z]
        if z > 1:
            roi = cv2.resize(roi, (rw, rh), interpolation=cv2.INTER_AREA)
        else:
            roi = cv2.GaussianBlur(roi, (3, 3), 0)
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        on = core > 200
        if on.sum() < 12:
            continue
        weak = False
        if unsure:  # (then the parser must see it too, or a hand near the camera must have the face's colour)
            here = cv2.resize(hands[y0 // 2:(y0 + rh * z + 1) // 2, x0 // 2:(x0 + rw * z + 1) // 2], (rw, rh), interpolation=cv2.INTER_LINEAR)
            weak = float(np.mean(here[on] > 100)) < (0.2 if size > 0.4 * w else 0.35)
            if weak and (size < 0.4 * w or skin is None or float(np.mean(sc)) < 0.42):
                continue
        # (the hand's colour from what the parser also calls hand: a finger point on the own cuff would add its colour)
        sure = on & (part[::z, ::z][:rh, :rw] > 100)
        mid = lab[sure if sure.sum() > max(40, 0.2 * on.sum()) else on]
        mid = np.median(mid[:: max(len(mid) // 1500, 1)], axis=0)
        scale = np.array([0.45, 1.6, 1.6], np.float32)  # colour counts more than light and shade
        # a hand? The parser must see most of it, else it must have the face's colour: a hand behind the leg is not drawn
        seen = float(np.mean(part[::z, ::z][:rh, :rw][on] > 100))
        blown = False
        if weak and (max(abs(mid[1] - skin[1]), abs(mid[2] - skin[2])) > 8 or abs(mid[0] - skin[0]) > 60 or seen > 0.6):
            continue
        if seen < 0.45:
            if skin is None:
                if seen < 0.25:
                    continue
            elif mid[0] > 236 and skin[0] > 215:  # (a too bright picture: hand and face are blown out, their colour is lost)
                blown = True
            elif max(abs(mid[1] - skin[1]), abs(mid[2] - skin[2])) > 13 + 30 * seen * (size > 0.4 * w) or abs(mid[0] - skin[0]) > 80:
                continue
        lab *= scale
        square = cv2.transform(cv2.multiply(lab, lab), np.ones((1, 3), np.float32))
        far = lambda c: cv2.add(cv2.transform(lab, np.float32([[-2 * c[0], -2 * c[1], -2 * c[2], np.dot(c, c)]])), square)  # the squared distance
        d = far(mid * scale)
        # the colours around the hand (own clothes, wall): a pixel nearer to one of those is not the hand
        g = 2 if rw * rh > 8000 else 1  # (a big hand: every second pixel is enough)
        ring = lab[::g, ::g][((cv2.dilate(near, _K5) == 0) | ((near > 0) & (d > 26 ** 2)))[::g, ::g]]
        other = np.full(d.shape, 1e6, np.float32)
        if len(ring) >= 24:
            _, centres = three_colours(ring[:: max(len(ring) // 240, 1)])
            for c in centres:
                # (not the hand itself, and not the arm's or neck's skin behind it)
                if np.linalg.norm(c - mid * scale) > 9 and np.linalg.norm((c - mid * scale)[1:]) > 8:
                    other = cv2.min(other, far(c))
        like = cv2.bitwise_and(cv2.compare(d, 22.0 ** 2, cv2.CMP_LT), cv2.compare(d, other * 0.85 ** 2, cv2.CMP_LT))
        like = cv2.morphologyEx(cv2.bitwise_and(like, near), cv2.MORPH_OPEN, _K3)
        if bare is not None and seen >= 0.45:  # (the bare arm or chest behind the hand has the hand's colour)
            here = cv2.resize(bare[y0 // 2:(y0 + rh * z + 1) // 2, x0 // 2:(x0 + rw * z + 1) // 2], (rw, rh), interpolation=cv2.INTER_LINEAR)
            like[here > 140] = 0
        m = cv2.max(like, cv2.bitwise_and(core, cv2.dilate(like, _K5)))
        if blown:  # (no colour to go by: only the fingers' own lines and the palm)
            m = palm.copy()
            for a, b in HAND_BONES:
                if min(sc[a], sc[b]) > 0.3:
                    cv2.line(m, tuple(int(v) for v in q[a]), tuple(int(v) for v in q[b]), 255, max(int(0.11 * size / z), 2), cv2.LINE_AA, 4)
        # (the palm itself is hand, also where it has the clothes' colour, when the parser sees most of it)
        inside = palm > 200
        if inside.sum() > 12 and float(sc[[0, 5, 9, 13, 17]].min()) > 0.4 and np.mean(part[::z, ::z][:rh, :rw][inside] > 100) > 0.5:
            # (only as far as the parser's hand goes: the wrist's end of the palm may be under the own cuff)
            k = max(int(0.4 * size / z), 2)
            got = cv2.copyMakeBorder(cv2.compare(part[::z, ::z][:rh, :rw], 100, cv2.CMP_GT), k, k, k, k, cv2.BORDER_CONSTANT)
            got = cv2.morphologyEx(got, cv2.MORPH_CLOSE, np.ones((2 * (k // 2) + 1,) * 2, np.uint8))[k:-k, k:-k]
            m = cv2.max(m, cv2.bitwise_and(palm, got))
        if size > 0.4 * w and seen < 0.85 and not blown:  # (near the camera: the dark sides of fingers, between its other parts)
            k = 2 * max(int(0.06 * size / z), 1) + 1
            closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
            m = cv2.max(m, cv2.bitwise_and(cv2.bitwise_and(closed, near), cv2.compare(other, 30.0 ** 2, cv2.CMP_GT)))
        if z > 1:
            m = cv2.resize(m, (rw * z, rh * z), interpolation=cv2.INTER_CUBIC)
        m = cv2.GaussianBlur(m, (0, 0), 0.9)
        np.maximum(part, m, out=part)
    return on_top


def fill_holes(on_top, frame, tl):
    """Holes inside the on_top mask (changed in place) where the picture has the colour around them (a lit palm the parser
    missed): the robe was seen through the hand."""
    h, w = on_top.shape
    on = cv2.compare(cv2.resize(on_top, (w // 2, h // 2), interpolation=cv2.INTER_AREA), 128, cv2.CMP_GT)
    bx, by, bw, bh = cv2.boundingRect(on)
    if bw < 4 or bh < 4:
        return on_top
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(on[by:by + bh, bx:bx + bw]), connectivity=4)
    for k in range(1, n):
        x, y, cw, ch, area = stats[k]
        if x == 0 or y == 0 or x + cw == bw or y + ch == bh or area < 2 or area > (0.11 * tl) ** 2:
            continue
        x0, y0, x1, y1 = max(x - 3, 0), max(y - 3, 0), min(x + cw + 3, bw), min(y + ch + 3, bh)
        here = (labels[y0:y1, x0:x1] == k).astype(np.uint8)
        ring = cv2.dilate(here, _K5) * (on[by + y0:by + y1, bx + x0:bx + x1] > 0)
        px = cv2.resize(frame[2 * (by + y0):2 * (by + y1), 2 * (bx + x0):2 * (bx + x1)], (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(px, cv2.COLOR_BGR2LAB).astype(np.float32)
        d = np.abs(np.median(lab[here > 0], axis=0) - np.median(lab[ring > 0], axis=0)) if ring.any() else [255, 255, 255]
        if d[0] < 70 and d[1] < 12 and d[2] < 14:
            part = on_top[2 * (by + y0):2 * (by + y1), 2 * (bx + x0):2 * (bx + x1)]
            grown = cv2.resize(cv2.dilate(here * 255, _K3), (part.shape[1], part.shape[0]), interpolation=cv2.INTER_LINEAR)
            np.maximum(part, grown, out=part)
    return on_top


def cut_neck(frame, pts, on_top, face, neck_skin, hands=None):
    """The parser sometimes takes the neck for the face (dark skin, beard, warm light); then the neck hid the collar.
    Below the joint detector's jaw line, skin of the face's colour is neck: taken out of on_top (frame size) and added to
    neck_skin (half size). A beard (other colour), hair and hands (the parser's, half size) stay. Changes both in place."""
    sc = pts.score[23:91]
    if float(np.mean(sc[:17])) < 0.5 or float(np.mean(sc)) < 0.55:
        return
    q = pts.xy[23:91].astype(np.float64) / 2
    chin, eyes = q[8], q[36:48].mean(0)
    up = eyes - chin
    fh = float(np.linalg.norm(up))
    if fh < 8:
        return
    down = -up / fh
    jaw = q[:17] + down * 0.14 * fh
    poly = np.concatenate([jaw, [jaw[-1] + down * 1.6 * fh, jaw[0] + down * 1.6 * fh]])
    h2, w2 = face.shape
    x0, y0 = np.maximum(np.floor(poly.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(poly.max(0)).astype(int) + 1, [w2, h2])
    if x1 - x0 < 6 or y1 - y0 < 6:
        return
    below = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(below, [np.round((poly - [x0, y0]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    part = cv2.bitwise_and(below, cv2.compare(face[y0:y1, x0:x1], 90, cv2.CMP_GT))
    if cv2.countNonZero(part) < 12:
        return
    # the cheeks' colour
    fx0, fy0 = np.maximum(np.floor(q[:17].min(0)).astype(int), 0)
    fx1, fy1 = np.minimum(np.ceil(q[:17].max(0)).astype(int) + 1, [w2, h2])
    if fx1 - fx0 < 4 or fy1 - fy0 < 4:
        return
    small = cv2.resize(frame[2 * fy0:2 * fy1, 2 * fx0:2 * fx1], (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_AREA)
    on = face[fy0:fy1, fx0:fx1] > 200
    if on.sum() < 20:
        return
    skin = np.median(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[on].astype(np.float32), axis=0)
    lab = cv2.cvtColor(cv2.resize(frame[2 * y0:2 * y1, 2 * x0:2 * x1], (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    like = (np.abs(lab[:, :, 1] - skin[1]) + np.abs(lab[:, :, 2] - skin[2]) < 16).astype(np.uint8) * 255
    part = cv2.bitwise_and(part, cv2.morphologyEx(cv2.morphologyEx(like, cv2.MORPH_OPEN, _K3), cv2.MORPH_CLOSE, _K5))
    # well below the jaw there is no face whatever the colour (an open shirt's chest, half taken for the face)
    jaw = q[:17] + down * 0.5 * fh
    poly = np.concatenate([jaw, [jaw[-1] + down * 1.6 * fh, jaw[0] + down * 1.6 * fh]])
    chest = np.zeros_like(below)
    cv2.fillPoly(chest, [np.round((poly - [x0, y0]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    part = cv2.bitwise_or(part, cv2.bitwise_and(chest, cv2.compare(face[y0:y1, x0:x1], 30, cv2.CMP_GT)))
    # what is left down there apart from the face: the chest near the camera, half taken for the face (somebody's face in
    # front is surer). Found at a quarter of the frame's size, down to 2.6 face heights below the jaw's ends
    q = face[y0:min(y0 + int((y1 - y0) * 1.6), h2) & ~1:2, x0:x1:2].copy()
    left = cv2.compare(q, 90, cv2.CMP_GT)
    if hands is not None:  # (a hand in front of the chest, half taken for a face, stays)
        left[cv2.dilate(cv2.compare(hands[y0:min(y0 + int((y1 - y0) * 1.6), h2) & ~1:2, x0:x1:2], 110, cv2.CMP_GT), _K5) > 0] = 0
    inner = left[:(y1 - y0 + 1) // 2]
    inner[part[::2, ::2][:inner.shape[0], :inner.shape[1]] > 127] = 0
    n, label, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(left, cv2.MORPH_OPEN, _K3), connectivity=4)
    if n > 2:
        real = below[::2, ::2] < 128
        real = real[:label.shape[0], :label.shape[1]]
        real[max(int(chin[1] + 0.14 * fh) - y0, 0) // 2:] = False
        own = set(np.unique(label[:real.shape[0], :real.shape[1]][real]).tolist())
        apart = np.zeros_like(left)
        for k in range(1, n):
            x, y, bw, bh, _ = stats[k]
            mine = label[y:y + bh, x:x + bw] == k
            if k not in own and y * 2 + y0 > chin[1] and float(q[y:y + bh, x:x + bw][mine].mean()) < 225:
                apart[y:y + bh, x:x + bw][mine] = 255
        if apart.any():
            apart = cv2.resize(cv2.dilate(apart, _K5), (2 * apart.shape[1], 2 * apart.shape[0]), interpolation=cv2.INTER_LINEAR)
            big = cv2.resize(apart, (2 * apart.shape[1], 2 * apart.shape[0]), interpolation=cv2.INTER_LINEAR)
            to = on_top[2 * y0:2 * y0 + big.shape[0], 2 * x0:2 * x0 + big.shape[1]]
            np.minimum(to, 255 - big[:to.shape[0], :to.shape[1]], out=to)
    part = cv2.GaussianBlur(part, (0, 0), 0.8)
    np.maximum(neck_skin[y0:y1, x0:x1], part, out=neck_skin[y0:y1, x0:x1])
    big = cv2.resize(part, (2 * (x1 - x0), 2 * (y1 - y0)), interpolation=cv2.INTER_LINEAR)
    top = on_top[2 * y0:2 * y1, 2 * x0:2 * x1]
    np.minimum(top, 255 - big[:top.shape[0], :top.shape[1]], out=top)


def drop_crumbs(on_top, tl):
    """Takes small separate pieces out of the on_top mask (in place): bits of skin floating on the robe."""
    h, w = on_top.shape
    q = cv2.compare(cv2.resize(on_top, (w // 4, h // 4), interpolation=cv2.INTER_AREA), 90, cv2.CMP_GT)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(q, connectivity=8)
    if n < 3:
        return on_top
    least = max((0.085 * tl / 4) ** 2, 3)
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if area < least:
            x0, y0, x1, y1 = max(x - 1, 0), max(y - 1, 0), min(x + bw + 1, q.shape[1]), min(y + bh + 1, q.shape[0])
            mine = cv2.dilate((labels[y0:y1, x0:x1] == k).astype(np.uint8), _K3)
            other = (labels[y0:y1, x0:x1] > 0) & (labels[y0:y1, x0:x1] != k)
            mine[other] = 0
            part = on_top[y0 * 4:y1 * 4, x0 * 4:x1 * 4]
            part[cv2.resize(mine, (part.shape[1], part.shape[0]), interpolation=cv2.INTER_NEAREST) > 0] = 0
    return on_top


def add_face(pts, on_top):
    """The face inside the joint detector's 68 face points, added to the parser's on_top mask (in place): with a lowered
    head the parser takes the chin for the neck, and the collar was drawn over it."""
    sc = pts.score[23:91]
    if float(np.mean(sc)) < 0.55 or (sc > 0.4).sum() < 50:
        return on_top
    h, w = on_top.shape
    p = pts.xy[23:91][sc > 0.4]
    hull = cv2.convexHull(p.astype(np.float32))[:, 0]
    size = float(np.linalg.norm(hull.max(0) - hull.min(0)))
    if size < 12:
        return on_top
    x0, y0 = np.maximum(np.floor(hull.min(0)).astype(int) - 4, 0)
    x1, y1 = np.minimum(np.ceil(hull.max(0)).astype(int) + 5, [w, h])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return on_top
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((hull - [x0, y0]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    m = cv2.GaussianBlur(m, (0, 0), max(size * 0.008, 0.6))
    np.maximum(on_top[y0:y1, x0:x1], m, out=on_top[y0:y1, x0:x1])
    return on_top


class RobePlacer(Compositor):
    """The drawn robe on the camera picture. The person's own clothes that still stick out above the robe's hem are
    hidden (the background behind them, learnt as Compositor does; the neck's own colour inside the collar); the real
    head and hands are in front, the cuffs over the wrists; soft shadows and the camera's light on the robe."""
    GAIN = (0.62, 1.04)
    PHOTO_SKIN = 118.0  # brightness of the hands in the garment photo
    SATURATION = 0.94

    def reset(self):
        super().reset()
        self.gain = self.drift = self.age = self.known = self.trunk_x = self.known_soft = None

    KNOWN = 4  # frames a place must be seen as background before it is trusted

    def update_background(self, frame, background):
        """The background behind the person, learnt from the frames (half size): as Compositor, but a place is only
        trusted after KNOWN frames, and the rim of the known area is not used (the blurred edge of a moving blouse was
        learnt there and showed as a pink ghost). Where it is not known: a smooth fill from around. Plus drift: how far
        the stored background is from what the camera shows now just around the person (the camera's brightness drifts,
        people cast soft shadows), spread smoothly over the hidden places."""
        h2, w2 = background.shape
        small = cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA)
        self.small = small
        sure_now = cv2.erode(cv2.compare(background, 242, cv2.CMP_GT), np.ones((11, 11), np.uint8))
        # below a body there is never wall to learn (the parser calls trousers cut off by the lower border "background")
        own = cv2.resize(background, (w2 // 4, h2 // 4), interpolation=cv2.INTER_AREA) < 128
        tall = own.sum(0) > 0.3 * own.shape[0]
        if self.trunk_x is not None:  # (only below the trunk: below an elbow there is wall)
            tall[:max(int(self.trunk_x[0] / 8), 0)] = False
            tall[max(int(np.ceil(self.trunk_x[1] / 8)), 0):] = False
        if tall.any():
            end = np.where(tall, own.shape[0] - own[::-1].argmax(0), own.shape[0])
            below = cv2.dilate((np.arange(own.shape[0])[:, None] >= end[None]).astype(np.uint8) * 255, np.ones((1, 7), np.uint8))
            sure_now = cv2.subtract(sure_now, cv2.resize(below, (w2, h2), interpolation=cv2.INTER_NEAREST))
        if self.bg is None or self.bg.shape[:2] != (h2, w2):
            self.bg, self.age = small.astype(np.float32), np.zeros((h2, w2), np.uint8)
            self.filled, self.known, self.frames, self.recent = None, None, 0, []
        sure = sure_now
        for earlier in self.recent:
            sure = cv2.bitwise_and(sure, earlier)
        self.recent = (self.recent + [sure_now])[-2:]
        # the first times quickly, then slowly
        first = cv2.bitwise_and(sure, cv2.compare(self.age, 0, cv2.CMP_EQ))
        young = cv2.bitwise_and(sure, cv2.bitwise_and(cv2.compare(self.age, 0, cv2.CMP_GT), cv2.compare(self.age, 6, cv2.CMP_LT)))
        old = cv2.bitwise_and(sure, cv2.compare(self.age, 5, cv2.CMP_GT))
        if cv2.countNonZero(first):
            cv2.copyTo(small.astype(np.float32), first, self.bg)
        if cv2.countNonZero(young):
            cv2.accumulateWeighted(small, self.bg, 0.5, mask=young)
        cv2.accumulateWeighted(small, self.bg, self.BG_RATE, mask=old)
        self.age = cv2.add(self.age, 1, mask=sure, dst=self.age.copy())
        if self.filled is None or self.frames % self.FILL_EVERY == 0 or self.frames < 12:
            # (in the first frames nothing has been seen KNOWN times yet: then everything seen at all counts)
            known = cv2.compare(self.age, min(self.KNOWN - 1, self.frames // 3), cv2.CMP_GT)
            known = cv2.erode(known, _K5)
            if cv2.countNonZero(known) < 200:
                known = cv2.compare(background, 128, cv2.CMP_GT)
            if cv2.countNonZero(known) < 50:
                known = np.full_like(known, 255)
            q = (w2 // 2, h2 // 2)
            weight = cv2.resize(known, q, interpolation=cv2.INTER_AREA)
            fill = push_pull(cv2.resize(self.bg, q, interpolation=cv2.INTER_AREA), cv2.compare(weight, 250, cv2.CMP_GT).astype(np.float32) * (1 / 255))
            filled = cv2.resize(np.clip(fill, 0, 255).astype(np.uint8), (w2, h2), interpolation=cv2.INTER_LINEAR)
            soft = cv2.LUT(cv2.blur(known, (5, 5)), _KNOWN_LUT)
            self.filled = cv2.blendLinear(np.clip(self.bg, 0, 255).astype(np.uint8), filled, soft, 1 - soft)
            self.known_soft = soft  # (0-1: where the background was really seen)
        self.frames += 1
        q = (w2 // 4, h2 // 4)
        weight = cv2.compare(cv2.resize(sure_now, q, interpolation=cv2.INTER_AREA), 250, cv2.CMP_GT).astype(np.float32) * (1 / 255)
        if weight.sum() > 40:
            now = cv2.resize(small, q, interpolation=cv2.INTER_AREA).astype(np.float32)
            kept = cv2.resize(self.filled, q, interpolation=cv2.INTER_AREA).astype(np.float32)
            d = cv2.GaussianBlur(push_pull(np.clip(now - kept, -40, 40), weight, levels=5), (0, 0), 1.0)
            self.drift = d if self.drift is None or self.drift.shape != d.shape else self.drift + 0.5 * (d - self.drift)

    def watch(self, frame, background):
        """Nobody wears the robe in this frame: only learn the background."""
        if self.reset_requested:
            self.reset()
        self.trunk_x = None
        self.update_background(frame, background)

    room, room_epoch = None, None

    def light(self, frame, masks, t=None):
        """The room's light for drawing the robe (live_light.RoomLight; its own state, only the drawing thread uses it)."""
        if self.room is None or masks.get("epoch") != self.room_epoch:  # another person or camera
            self.room, self.room_epoch = live_light.RoomLight(), masks.get("epoch")
        small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
        return self.room(small, masks, masks.get("points"), t)

    @staticmethod
    def away(background, pts, tl):
        """Every place's distance from the person, in half pixels of the frame (0-255), at a quarter of its size. The arms
        found by the joint detector count too (the parser misses fast, blurred arms, and their sleeves were cut off)."""
        h2, w2 = background.shape
        q = cv2.compare(cv2.resize(background, (w2 // 2, h2 // 2), interpolation=cv2.INTER_AREA), 128, cv2.CMP_GT)
        at = lambda k: (int(round(pts.xy[k, 0] * 4)), int(round(pts.xy[k, 1] * 4)))  # (a quarter of the size, 4 bits more)
        for a, b in ((5, 7), (7, 9), (6, 8), (8, 10)):
            if min(pts.score[a], pts.score[b]) > 0.45:
                cv2.line(q, at(a), at(b), 0, max(int(0.14 * tl / 4), 2), cv2.LINE_8, 4)
        if not cv2.countNonZero(cv2.bitwise_not(q)):
            return np.zeros(q.shape, np.uint8)
        return cv2.convertScaleAbs(cv2.GaussianBlur(cv2.distanceTransform(q, cv2.DIST_L2, 3), (0, 0), 1.5), alpha=8.0)  # 4 px x 2

    @staticmethod
    def shadow(on_top, tl):
        """Soft shadows of the head and hands on the robe, for Painter.draw (a quarter of the frame's size)."""
        h, w = on_top.shape
        q = (w // 8, h // 8)
        r = max(tl * 0.007, 0.8)
        st = cv2.warpAffine(cv2.resize(on_top, q, interpolation=cv2.INTER_AREA), np.float32([[1, 0, 0], [0, 1, r * 1.2]]), q)
        st = 255 - cv2.convertScaleAbs(cv2.GaussianBlur(st, (0, 0), r * 0.9), alpha=0.42)
        return cv2.resize(st, (w // 4, h // 4), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def cuffs(fit, shape, pts=None):
        """Where the sleeve's end lies over the wrist (the hand's picture must not cover it). Not over the palm and the
        fingers that the joint detector found (an arm pointing at the camera: the sleeve's end lay across the hand)."""
        m = np.zeros(shape, np.uint8)
        p = fit["joints"]
        for side, other, first in (("l", "r", 91), ("r", "l", 112)):
            s = fit["sleeves"][side]
            E, W, W2, E2 = p[side + "_elbow"], p[side + "_wrist"], p[other + "_wrist"], p[other + "_elbow"]
            hand2 = W2 + (W2 - E2) * 0.35
            near = min(np.linalg.norm(W - W2), np.linalg.norm(W - hand2))
            if near < 0.28 * fit["tl"]:
                continue  # the other hand may lie on this cuff
            sel = (s["t"] > 0.45) & (s["t"] < 1.04)
            c, n, (wi, wo) = s["line"][sel], s["normal"][sel], s["widths"]
            poly = np.concatenate([c + n * wo[sel, None] * 1.1, (c - n * wi[sel, None] * 1.1)[::-1]])
            cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            if pts is not None and float(np.mean(pts.score[first:first + 21])) > 0.45:
                q = pts.xy[first:first + 21].astype(np.float64)
                size = float(np.linalg.norm(q.max(0) - q.min(0)))
                if 0.08 * fit["tl"] < size < 0.9 * fit["tl"]:
                    ends = np.round((q[0] + 0.3 * (q[[5, 9, 13, 17]] - q[0])) * 16).astype(np.int32)
                    q = np.round(np.clip(q, -2000, 4000) * 16).astype(np.int32)
                    thick = max(int(0.17 * size), 2)
                    cv2.fillPoly(m, [np.concatenate([ends, q[[17, 13, 9, 5]]])], 0, cv2.LINE_AA, 4)
                    for a, b in HAND_BONES:
                        if a:
                            cv2.line(m, tuple(q[a].tolist()), tuple(q[b].tolist()), 0, thick, cv2.LINE_AA, 4)
                    for a, b in zip(ends, q[[5, 9, 13, 17]]):
                        cv2.line(m, tuple(a.tolist()), tuple(b.tolist()), 0, thick, cv2.LINE_AA, 4)
        return m

    @staticmethod
    def keep_neck(hide, masks, fit, x0, y0, x1, y1):
        """Between the chin and the collar the person's own skin stays (the parser's masks protect only 40 px below the
        head: too little for a person near the camera). Changes hide in place."""
        p, tl = fit["joints"], fit["tl"]
        ms = (p["l_shoulder"] + p["r_shoulder"]) / 2
        top = p["nose"]
        up = ms - top
        n = np.linalg.norm(up)
        if n < 8:
            return
        a, b = top + up * 0.35, ms + up / n * 0.10 * tl
        half = np.clip(0.30 * np.linalg.norm(p["l_shoulder"] - p["r_shoulder"]), 0.16 * tl, 0.30 * tl)
        poly = np.array([a - [0.20 * tl, 0], a + [0.20 * tl, 0], b + [half, 0], b - [half, 0]]) - [x0, y0]
        if fit.get("ears") is not None:  # from ear to ear down to the middle of both shoulders
            l, r = fit["ears"]
            side = sorted((p["l_shoulder"], p["r_shoulder"]), key=lambda q: q[0])
            wide = np.array([l, r, ms + (side[1] - ms) * 0.62, b + [half, 0], b - [half, 0], ms + (side[0] - ms) * 0.62]) - [x0, y0]
            poly = cv2.convexHull(np.concatenate([poly, wide]).astype(np.float32))[:, 0]
        bx, by, bw, bh = cv2.boundingRect(poly.astype(np.float32))
        bx0, by0, bx1, by1 = max(bx, 0) & ~1, max(by, 0) & ~1, min(bx + bw + 1, x1 - x0) & ~1, min(by + bh + 1, y1 - y0) & ~1
        if bx1 - bx0 < 4 or by1 - by0 < 4:
            return
        m = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        cv2.fillPoly(m, [np.round((poly - [bx0, by0]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        hs = np.s_[(y0 + by0) // 2:(y0 + by1) // 2, (x0 + bx0) // 2:(x0 + bx1) // 2]
        skin = cv2.resize(cv2.max(masks["neck_skin"][hs], masks["head"][hs]), (bx1 - bx0, by1 - by0), interpolation=cv2.INTER_LINEAR)
        hide[by0:by1, bx0:bx1] *= 1 - m.astype(np.float32) * (1 / 255) * cv2.LUT(skin, _HIDE_LUT)

    def collar_inside(self, bg, hide, masks, fit, x0, y0, x1, y1):
        """Between the collar's wings: in front of the neck the neck's own colour instead of the own collar, beside and
        behind it the collar's inside instead of the wall or the own collar. The neck's and head's own pixels stay.
        Changes bg (the region of the frame x0:x1, y0:y1, BGR) and hide in place."""
        poly = fit["collar"] - [x0, y0]
        neck = fit.get("neck")
        pts = [poly]
        band = None
        if neck is not None:
            top, bottom, a, b = neck
            d = bottom - top
            n = np.array([d[1], -d[0]]) / max(float(np.linalg.norm(d)), 1.0)
            n = n if n[0] > 0 else -n
            band = np.array([top - n * a, top + n * a, bottom + n * b, bottom - n * b]) - [x0, y0]
            pts.append(band)
        bx, by, bw, bh = cv2.boundingRect(np.concatenate(pts).astype(np.float32))
        bx0, by0, bx1, by1 = max(bx - 2, 0) & ~1, max(by - 2, 0) & ~1, min(bx + bw + 2, bg.shape[1]) & ~1, min(by + bh + 2, bg.shape[0]) & ~1
        if bx1 - bx0 < 8 or by1 - by0 < 8:
            return
        fill = lambda q: cv2.fillPoly(np.zeros((by1 - by0, bx1 - bx0), np.uint8), [np.round((q - [bx0, by0]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        s_ = np.s_[by0:by1, bx0:bx1]
        hs = np.s_[(y0 + by0) // 2:(y0 + by1) // 2, (x0 + bx0) // 2:(x0 + bx1) // 2]
        size = (bx1 - bx0, by1 - by0)
        # (2 pixels smaller at half size: else a rim of the own collar stays between the skin and what is painted)
        own = cv2.erode(cv2.max(masks["neck_skin"][hs], masks["head"][hs]), _K5)
        own = cv2.max(own, masks["face"][hs])
        inside = fill(poly).astype(np.float32) * (1 / 255)
        in_band = np.zeros_like(inside) if band is None else cv2.GaussianBlur(fill(band), (0, 0), max(0.012 * fit["tl"], 1.0)).astype(np.float32) * (1 / 255)
        if band is not None:
            # the throat in shadow, taken for the wall by the parser: it has the face's tint and does not look like the wall
            wall = cv2.compare(masks["background"][hs], 90, cv2.CMP_GT)
            face = masks["face"] > 200
            if cv2.countNonZero(wall) > 12 and face.sum() > 60:
                tint = np.median(cv2.cvtColor(self.small[face][None], cv2.COLOR_BGR2LAB)[0].astype(np.float32), 0)
                lab = cv2.cvtColor(self.small[hs], cv2.COLOR_BGR2LAB).astype(np.float32)
                like = np.abs(lab[:, :, 1] - tint[1]) + np.abs(lab[:, :, 2] - tint[2]) < 16
                differs = cv2.absdiff(self.small[hs], self.filled[hs]).max(2) > 30
                core = cv2.resize(in_band, (wall.shape[1], wall.shape[0]), interpolation=cv2.INTER_AREA) > 0.9
                throat = cv2.bitwise_and(wall, (like & differs & core).astype(np.uint8) * 255)
                own = cv2.max(own, cv2.GaussianBlur(cv2.morphologyEx(throat, cv2.MORPH_OPEN, _K3), (0, 0), 1.0))
        own = cv2.resize(own, size, interpolation=cv2.INTER_LINEAR)
        free = cv2.LUT(own, _ON_TOP_LUT)
        # (hide as it was without keep_neck: the rim around the kept skin is hidden again)
        zone = np.maximum(inside, in_band)
        before = cv2.LUT(masks["hide"][y0 + by0:y0 + by1, x0 + bx0:x0 + bx1], _HIDE_LUT)
        hide[s_] += zone * (np.maximum(before, hide[s_]) * (1 - free) - hide[s_])
        light = np.float32(fit["light"]["gain"]) if "light" in fit else 0.9
        # the collar's inside: darker towards the bottom
        shade = np.linspace(1.15, 0.7, size[1], dtype=np.float32)[:, None, None]
        paint = np.clip(fit["collar_colour"][None, None].astype(np.float32) * light * shade, 0, 255)
        paint = np.repeat(paint, size[0], 1)
        k = inside  # (where bg is painted; hide says where it shows)
        if band is not None:
            # the neck's colour, spread from its visible skin (else from the face's lower part, a little darker)
            small = self.small[hs].astype(np.float32)
            grey = cv2.cvtColor(self.small[hs], cv2.COLOR_BGR2GRAY)
            band_s = cv2.resize(in_band, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
            known = (masks["neck_skin"][hs] > 170) & (band_s > 0.5)
            known = cv2.erode(known.astype(np.uint8), _K3)
            colour = None
            if cv2.countNonZero(known) >= 24:
                med = float(np.median(grey[known > 0]))
                weight = known.astype(np.float32) * (grey > 0.55 * med)  # (not the hair's or the collar's shadow)
                if weight.sum() >= 24:
                    colour = push_pull(small, weight, levels=5)
            if colour is None:
                face = (masks["face"] > 200) & (masks["hands"] < 60)
                if face.sum() > 60:
                    rows = np.nonzero(face.any(1))[0]
                    face[:int(rows[0] + 0.55 * (rows[-1] - rows[0]))] = False
                if face.sum() > 60:
                    colour = np.broadcast_to(np.median(self.small[face], 0).astype(np.float32) * 0.85, small.shape).copy()
            if colour is not None:
                colour = cv2.resize(colour, size, interpolation=cv2.INTER_LINEAR)
                paint += (colour - paint) * in_band[..., None]
                k = np.maximum(k, in_band)
        bg[s_] = np.clip(bg[s_] * (1 - k[..., None]) + paint * k[..., None], 0, 255).astype(np.uint8)
        hide[s_] = np.maximum(hide[s_], inside * (1 - free))
        return s_, k

    @staticmethod
    def close_gaps(robe, hide, background, fit, y0):
        """Small gaps between the robe's parts where the person's own clothes or skin are and no wall is near (the armpit,
        between crossed arms): filled with the robe's darkened colours around, as a deep fold. robe: BGRA region, changed in place."""
        h, w = robe.shape[:2]
        q = (w // 4, h // 4)
        al = robe[2::4, 2::4, 3][:q[1], :q[0]].copy()
        solid = cv2.compare(al, 150, cv2.CMP_GT)
        own = cv2.compare(hide[2::4, 2::4][:q[1], :q[0]].copy(), 0.6, cv2.CMP_GT)
        holes = cv2.bitwise_and(own, cv2.bitwise_not(solid))
        if cv2.countNonZero(holes) < 2:
            return
        n = max(int(0.11 * fit["tl"] / 4), 3) | 1
        # (an octagon: two quick separable steps instead of one slow round one)
        k1, k2 = np.ones((1 + 2 * (n // 4), 1 + 2 * (n // 4)), np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        closed = cv2.dilate(cv2.dilate(solid, k1), k2, iterations=max(n // 2 - n // 4, 1))
        closed = cv2.erode(cv2.erode(closed, k2, iterations=max(n // 2 - n // 4, 1)), k1)
        gap = cv2.bitwise_and(closed, holes)
        wall = cv2.dilate(cv2.compare(background[1::2, 1::2][:q[1], :q[0]].copy(), 128, cv2.CMP_GT), np.ones((7, 7), np.uint8))
        gap = cv2.bitwise_and(gap, cv2.bitwise_not(wall))
        p = fit["joints"]
        top = int((min(p["l_shoulder"][1], p["r_shoulder"][1]) + 0.04 * fit["tl"] - y0) / 4)
        gap[:max(top, 0)] = 0
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(gap, _K5), connectivity=8)
        for k in sorted(range(1, n), key=lambda k: -stats[k, cv2.CC_STAT_AREA])[:10]:
            bx, by, bw, bh = [int(v) for v in stats[k, :4]]
            ax, ay, ex, ey = max(bx - 6, 0), max(by - 6, 0), min(bx + bw + 6, q[0]), min(by + bh + 6, q[1])
            mine = np.where(labels[ay:ey, ax:ex] == k, gap[ay:ey, ax:ex], 0).astype(np.uint8)
            if cv2.countNonZero(mine) < 2:
                continue
            at = np.s_[ay * 4:ey * 4, ax * 4:ex * 4]
            part = robe[at]
            small = cv2.resize(part[:, :, :3], (ex - ax, ey - ay), interpolation=cv2.INTER_AREA).astype(np.float32)
            fill = push_pull(small, solid[ay:ey, ax:ex].astype(np.float32) * (1 / 255), levels=4) * 0.62
            size = ((ex - ax) * 4, (ey - ay) * 4)
            m = cv2.GaussianBlur(cv2.dilate(mine, _K3), (0, 0), 1.3)
            m = cv2.resize(m, size, interpolation=cv2.INTER_CUBIC).astype(np.float32) * (1 / 255)
            m = np.clip((m - 0.3) / 0.35, 0, 1) * hide[at]
            fill = cv2.resize(fill, size, interpolation=cv2.INTER_LINEAR)
            old = part[:, :, 3].astype(np.float32) * (1 / 255)
            m *= 1 - old
            part[:, :, :3] = np.clip((part[:, :, :3] * old[..., None] + fill * m[..., None]) / np.maximum(old + m, 1e-3)[..., None], 0, 255)
            part[:, :, 3] = np.clip((old + m) * 255, 0, 255)

    EXTEND = 0.07  # the robe goes on over own clothes up to this far beyond its edge (torso lengths)

    @classmethod
    def extend(cls, robe, hide, taken, fit, x0, y0):
        """Own clothes around the shoulders that the drawn robe does not reach (a round or raised shoulder): the robe goes
        on there up to the person's outline, its colours mirrored at its edge, so that the person keeps their shoulders.
        Not above a line from the jaw down to the shoulder joints (a hood or a wide collar there is hidden as usual), and
        not where the gap is wide (wide own sleeves). robe: BGRA of the region at x0, y0 (changed in place); hide 0-1;
        taken: (slice, 0-1) already painted by collar_inside, or None."""
        p, tl = fit["joints"], fit["tl"]
        turned = abs((fit["turn"] + 180) % 360 - 180)
        if 60 < turned < 120:
            return
        h, w = robe.shape[:2]
        S = np.array([p["l_shoulder"], p["r_shoulder"]]) - [x0, y0]
        lo, hi = S.min(0) - [0.30 * tl, 0.34 * tl], S.max(0) + [0.30 * tl, 0.22 * tl]
        ax, ay = np.maximum(np.floor(lo / 4).astype(int) * 4, 0)
        bx, by = np.minimum(np.ceil(hi / 4).astype(int) * 4, [w, h])
        if bx - ax < 24 or by - ay < 24:
            return
        part, hid = robe[ay:by, ax:bx], hide[ay:by, ax:bx]
        al = part[::2, ::2, 3].copy()
        hs = hid[::2, ::2].copy()
        size = (al.shape[1], al.shape[0])
        # (hide reaches some pixels beyond the person: without that rim, else the robe got a hump there)
        own = cv2.erode(cv2.compare(hs, 0.5, cv2.CMP_GT), _K7)
        want = cv2.bitwise_and(own, cv2.compare(al, 200, cv2.CMP_LT))
        if cv2.countNonZero(want) < 12:
            return
        if taken is not None:
            s_, k = taken
            done = np.zeros((h, w), np.float32)
            done[s_] = k
            want[done[ay:by:2, ax:bx:2] > 0.5] = 0
        cv2.fillPoly(want, [np.round((cls.neck_zone(fit) - [x0 + ax, y0 + ay]) * 8).astype(np.int32)], 0, cv2.LINE_8, 4)
        near_s = np.zeros_like(want)  # only around the shoulders
        for q in S:
            cv2.circle(near_s, tuple(int(v) for v in np.round((q - [ax, ay]) / 2)), int(0.29 * tl / 2), 255, -1)
        mid = np.round((S - [ax, ay]) / 2).astype(int)
        cv2.line(near_s, tuple(int(v) for v in mid[0]), tuple(int(v) for v in mid[1]), 255, max(int(0.40 * tl / 2), 2))
        want = cv2.bitwise_and(want, near_s)
        # (a rim of a pixel or two is left to the background)
        want = cv2.bitwise_and(cv2.dilate(cv2.erode(want, _K3), _K5), want)
        reach = cls.EXTEND * tl / 2
        cx, cy, cw, ch = cv2.boundingRect(want)
        if cw * ch < 12:
            return
        pad = int(2 * reach) + 6  # only this part of the region from here on
        cx, cy, ex, ey = max(cx - pad, 0), max(cy - pad, 0), min(cx + cw + pad, size[0]), min(cy + ch + pad, size[1])
        want, own, al = want[cy:ey, cx:ex], own[cy:ey, cx:ex], al[cy:ey, cx:ex]
        part, hid = part[2 * cy:2 * ey, 2 * cx:2 * ex], hid[2 * cy:2 * ey, 2 * cx:2 * ex]
        ax, ay, size = ax + 2 * cx, ay + 2 * cy, (ex - cx, ey - cy)
        solid = cv2.compare(al, 200, cv2.CMP_GT)
        if cv2.countNonZero(solid) < 50 or cv2.countNonZero(want) < 12:
            return
        dist, lab = cv2.distanceTransformWithLabels(cv2.bitwise_not(solid), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        # only where the robe then reaches the person's outline (the gap is narrow there); towards wider gaps it tapers off
        gap = cv2.blur(cv2.add(dist, cv2.distanceTransform(own, cv2.DIST_L2, 3)), (5, 5))
        # (down the arm it ends: there it would only be a wide own sleeve's bumpy outline)
        line = np.interp(np.arange(size[0]) * 2.0, *(S[np.argsort(S[:, 0])] - [ax, ay]).T)  # the shoulder line, per column
        low = step((line[None] + 0.16 * tl - np.arange(size[1])[:, None] * 2.0) / (0.14 * tl)).astype(np.float32) * np.float32(reach)
        room = cv2.subtract(cv2.min(low, cv2.subtract(2 * reach, gap)), dist)
        fits = cv2.bitwise_and(want, cv2.compare(room, 0.0, cv2.CMP_GT))
        if cv2.countNonZero(fits) < 12:
            return
        grown = cv2.dilate(fits, _K5)
        wy, wx = np.nonzero(grown)
        ny, nx = np.divmod(np.flatnonzero(solid)[lab[wy, wx] - 1], size[0])  # the nearest robe pixel (labels are in reading order)
        k = 1 + 2.0 / np.maximum(dist[wy, wx], 1e-3)  # mirrored, 2 px inside the edge
        small = cv2.resize(part, size, interpolation=cv2.INTER_AREA)
        small[:, :, :3] = cv2.erode(small, _K5)[:, :, :3]  # (the red cloth in shade, without the gold threads)
        got = cv2.remap(small, (nx + (nx - wx) * k).astype(np.float32)[None], (ny + (ny - wy) * k).astype(np.float32)[None], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)[0]
        col = np.zeros((size[1], size[0], 3), np.uint8)
        col[wy, wx] = np.where(got[:, 3:] > 200, got, small[ny, nx])[:, :3]
        known = (cv2.max(grown, solid) > 0).astype(np.float32)  # (smoother: plain cloth, not a speckled pattern)
        col[solid > 0] = small[solid > 0][:, :3]
        col = np.clip(cv2.GaussianBlur(col.astype(np.float32), (0, 0), 1.6) / np.maximum(cv2.GaussianBlur(known, (0, 0), 1.6), 1e-3)[..., None], 0, 255).astype(np.uint8)
        # (its own outline: without every bump of the own clothes' outline)
        soft = cv2.GaussianBlur(cv2.max(fits, solid), (9, 9), 1.6).astype(np.float32) * (1 / 255)
        soft = np.clip((soft - 0.35) / 0.3, 0, 1) * (cv2.dilate(fits, _K3) > 0)
        full = (2 * size[0], 2 * size[1])
        m = cv2.resize(soft.astype(np.float32), full, interpolation=cv2.INTER_LINEAR)
        old = cv2.extractChannel(part, 3).astype(np.float32) * (1 / 255)
        m *= hid * (1 - old)  # (the person's soft outline)
        new_a = old + m
        share = cv2.divide(m, cv2.max(new_a, 1e-3))
        col = cv2.resize(col, full, interpolation=cv2.INTER_LINEAR)
        part[:, :, :3] = cv2.blendLinear(col, cv2.cvtColor(part, cv2.COLOR_BGRA2BGR), share, 1 - share)
        part[:, :, 3] = cv2.convertScaleAbs(new_a, alpha=255)

    @staticmethod
    def neck_zone(fit):
        """The area above the shoulders (frame pixels): between the jaw and both shoulder joints, and all above it."""
        p, tl, neck = fit["joints"], fit["tl"], fit.get("neck")
        ms, mh = (p["l_shoulder"] + p["r_shoulder"]) / 2, (p["l_hip"] + p["r_hip"]) / 2
        turned = abs((fit["turn"] + 180) % 360 - 180)
        S = sorted((p["l_shoulder"], p["r_shoulder"]), key=lambda q: q[0])
        high = ms[1] - 3 * tl
        if 60 < turned < 120:  # from the side: all above the shoulders
            y = min(S[0][1], S[1][1]) - 0.06 * tl
            return np.array([[ms[0] - 2 * tl, y], [ms[0] + 2 * tl, y], [ms[0] + 2 * tl, high], [ms[0] - 2 * tl, high]])
        top, bottom, a = (neck[0], neck[1], neck[2]) if neck is not None else (ms + (ms - mh) * 0.30, ms, 0.17 * tl)
        sides = []
        for q, sgn in ((S[0], -1), (S[1], 1)):
            e = q - [0, 0.06 * tl]
            N = top + (bottom - top) * 0.25 + [sgn * a * 0.95, 0]
            if (e[0] - N[0]) * sgn < 0.05 * tl:
                e = np.array([N[0] + sgn * 0.05 * tl, e[1]])
            m = np.array([N[0] + 0.22 * (e[0] - N[0]), q[1] - 0.03 * tl])
            u = np.linspace(0, 1, 9)[:, None]
            sides.append(N * (1 - u) ** 2 + 2 * m * u * (1 - u) + e * u ** 2)  # from the jaw to the shoulder
        return np.concatenate([sides[0][::-1], sides[1], [[sides[1][-1, 0], high], [sides[0][-1, 0], high]]])

    def __call__(self, frame, robe, masks, fit):
        """frame: BGR uint8; robe: Painter.draw's picture, the frame's size; masks: live_parser's of the frame."""
        if self.reset_requested:
            self.reset()
        xs = [fit["joints"][k][0] for k in ("l_shoulder", "r_shoulder", "l_hip", "r_hip")]
        self.trunk_x = (min(xs) - 0.12 * fit["tl"], max(xs) + 0.12 * fit["tl"])
        self.update_background(frame, masks["background"])
        out = frame.copy()
        h, w = frame.shape[:2]
        alpha = cv2.extractChannel(robe, 3)
        gx, gy, gw, gh = cv2.boundingRect(cv2.compare(alpha, 8, cv2.CMP_GT))
        if gw == 0:
            return out
        hide_full = self.near_robe(self.wearer_only(masks["hide"], alpha), alpha, masks, fit)
        if self.keep_bare_arms:
            hide_full = self.bare_arms(hide_full, alpha, masks, fit)
        hx, hy, hw, hh = cv2.boundingRect(cv2.compare(hide_full, 25, cv2.CMP_GT))
        if hw == 0:
            hx, hy, hw, hh = gx, gy, gw, gh
        # (multiples of 4: the steps at a quarter of the size are exact and quick)
        x0, y0 = max(min(gx, hx) - 8, 0) & ~3, max(min(gy, hy) - 8, 0) & ~3
        x1, y1 = min((max(gx + gw, hx + hw) + 11) & ~3, w & ~3), min((max(gy + gh, hy + hh) + 11) & ~3, h & ~3)
        rw, rh = x1 - x0, y1 - y0
        if rw < 16 or rh < 16:
            return out
        im = frame[y0:y1, x0:x1]
        al = alpha[y0:y1, x0:x1]
        hide = cv2.LUT(hide_full[y0:y1, x0:x1], _HIDE_LUT)
        # below the robe's hem the person's own trousers and shoes stay
        hem = fit["centre"][-1, 1] - y0
        first = int(max(hem - 0.5 * fit["tl"], 0))
        if first < rh:
            low_part = cv2.compare(al[first:], 128, cv2.CMP_GT)
            here = cv2.reduce(low_part, 0, cv2.REDUCE_MAX)[0] > 0
            above = cv2.reduce(al[:max(first, 1)], 0, cv2.REDUCE_MAX)[0] > 128
            bottom = np.where(here, rh - 1 - low_part[::-1].argmax(0), np.where(above, first - 1, hem - 0.25 * fit["tl"]))
            rows = np.arange(first, rh)[:, None]
            # only where the robe's hem is really above (columns under the skirt), else below the hem's height
            hide[first:][rows > np.minimum(bottom, hem)[None] + 1] = 0
        self.keep_neck(hide, masks, fit, x0, y0, x1, y1)
        # ---- base: own clothes hidden
        bg = self.filled[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
        if self.drift is not None:
            k = self.drift.shape[1] / self.filled.shape[1]  # (drift: a quarter of the background's size)
            m = np.array([[k, 0, (x0 // 2 + 0.5) * k - 0.5], [0, k, (y0 // 2 + 0.5) * k - 0.5]])
            big = cv2.warpAffine(self.drift, m, (rw // 2, rh // 2), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            bg = cv2.add(bg, big, dtype=cv2.CV_8U)
        if fit.get("ai_bg") is not None and self.known_soft is not None:  # (never seen yet: the network's guess)
            soft = np.ascontiguousarray(self.known_soft[y0 // 2:y1 // 2, x0 // 2:x1 // 2])
            bg = cv2.blendLinear(np.ascontiguousarray(bg), np.ascontiguousarray(fit["ai_bg"][y0 // 2:y1 // 2, x0 // 2:x1 // 2]), soft, 1 - soft)
        if fit.get("collar") is None:
            bg = self.neck_colour(bg, hide, masks, y0, y1, x0, x1)
        bg = cv2.resize(bg, (rw, rh), interpolation=cv2.INTER_LINEAR)
        robe = robe[y0:y1, x0:x1].copy()
        taken = None
        if fit.get("collar") is not None:
            taken = self.collar_inside(bg, hide, masks, fit, x0, y0, x1, y1)
        self.close_gaps(robe, hide, masks["background"][y0 // 2:y1 // 2, x0 // 2:x1 // 2], fit, y0)
        if fit.get("ai_bg") is None and not fit.get("ai"):  # (the AI robe's size is the network's)
            self.extend(robe, hide, taken, fit, x0, y0)
        al = cv2.extractChannel(robe, 3)
        base = cv2.blendLinear(bg, im, hide, 1 - hide)
        # ---- the robe (its light and the soft shadows of head and hands: Painter.draw), the real head and hands
        on_top = masks["on_top"][y0:y1, x0:x1]
        top = cv2.LUT(on_top, _ON_TOP_LUT)
        cuff = self.cuffs(fit, (h, w), masks.get("points"))[y0:y1, x0:x1]
        cx, cy, cw, ch = cv2.boundingRect(cuff)
        if cw > 1 and ch > 1:
            s_ = np.s_[cy:cy + ch, cx:cx + cw]
            hands = cv2.resize(masks["hands"][y0 // 2:y1 // 2, x0 // 2:x1 // 2], (rw, rh), interpolation=cv2.INTER_LINEAR)[s_]
            cut = cv2.bitwise_and(cuff[s_], cv2.compare(hands, 40, cv2.CMP_GT))
            cut = cv2.bitwise_and(cut, cv2.compare(al[s_], 100, cv2.CMP_GT))
            cut = cv2.GaussianBlur(cut, (0, 0), 1.0)
            top[s_] *= 1 - cut.astype(np.float32) * (1 / 255)
        a = cv2.LUT(al, _UNIT_LUT)
        res = cv2.blendLinear(cv2.cvtColor(robe, cv2.COLOR_BGRA2BGR), base, a, 1 - a)
        out[y0:y1, x0:x1] = self.put_on_top(im, res, top, hide, masks, x0, y0, x1, y1)
        return out

    keep_bare_arms = False  # key 10: bare arms the robe does not reach stay (bare_arms)

    @staticmethod
    def bare_arms(hide, alpha, masks, fit, gap=0.06):
        """Bare arms farther than gap torso lengths from the robe are not hidden: the real arm, not a guessed background
        (arms raised, seen from the side: the robe may have no sleeve there; 2026-12-07)."""
        arms = masks["arms"]  # (half the frame's size)
        skin = cv2.compare(arms, 110, cv2.CMP_GT)
        if not cv2.countNonZero(skin):
            return hide
        hh, hw = arms.shape
        a = cv2.resize(alpha, (hw, hh), interpolation=cv2.INTER_AREA)
        far = cv2.distanceTransform(cv2.compare(a, 128, cv2.CMP_LT), cv2.DIST_L2, 3)
        keep = cv2.bitwise_and(skin, cv2.compare(far, gap * fit["tl"] / 2, cv2.CMP_GT))
        if not cv2.countNonZero(keep):
            return hide
        keep = cv2.resize(cv2.GaussianBlur(keep, (0, 0), 1.0), (hide.shape[1], hide.shape[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.subtract(hide, keep)

    @staticmethod
    def near_robe(hide, alpha, masks, fit):
        """Clothes or skin far from the robe (0.30 to 0.45 torso lengths; below somebody else's head: 0.04 to 0.10) belong
        to a person beside the wearer: they stay."""
        h, w = hide.shape
        tl = fit["tl"] / 4
        far = cv2.resize(alpha, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        far = cv2.distanceTransform(cv2.compare(far, 60, cv2.CMP_LT), cv2.DIST_L2, 3)
        head = cv2.compare(cv2.resize(masks["head"], (w // 4, h // 4), interpolation=cv2.INTER_AREA), 140, cv2.CMP_GT)
        n, label, stats, middle = cv2.connectedComponentsWithStats(head, connectivity=8)
        near, gone = 0.30 * tl, 0.45 * tl
        if n > 2:
            own = fit["joints"]["nose"] / 4
            disc = np.zeros_like(head)
            cv2.circle(disc, (int(own[0]), int(own[1])), max(int(0.22 * tl), 1), 255, -1)
            mine = set(np.unique(label[disc > 0]).tolist())
            for k in range(1, n):
                x, y, bw, bh, area = stats[k]
                # (below the chin: a loose piece of the wearer's own hair is near, too)
                if k in mine or area < (0.06 * tl) ** 2 or np.linalg.norm(middle[k] - own) < (0.20 if middle[k][1] < own[1] + 0.15 * tl else 0.45) * tl:
                    continue
                if not isinstance(near, np.ndarray):
                    near, gone = np.full_like(far, near), np.full_like(far, gone)
                side = max(1.6 * bw, 0.45 * tl)
                s_ = np.s_[y:, int(max(middle[k][0] - side, 0)):int(max(middle[k][0] + side, 1))]
                near[s_], gone[s_] = 0.04 * tl, 0.10 * tl
        if not isinstance(near, np.ndarray) and float(far.max()) < near:
            return hide
        keep = np.clip((gone - far) / (gone - near), 0, 1)
        return cv2.min(hide, cv2.resize((keep * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR))

    def put_on_top(self, im, res, top, hide, masks, x0, y0, x1, y1):
        """The last step: the real head and hands (im, where top is 1) over the picture with the robe (res). All of the
        region x0:x1, y0:y1 (even numbers) of the frame; top and hide (the own clothes) float 0-1; masks: live_parser's,
        'on_top' and 'hide' in the frame's size, the others half its size."""
        return live_edges.blend_on_top(im, res, top, hide, masks, x0, y0, x1, y1)


# --------------------------------------------------------------------------- one garment in the live server
def points_turn(pts):
    """The turn angle guessed from the 2D points alone (when the body model does not find the person, for example when
    they are too near): from which shoulder is on which side and how far the nose is off the middle."""
    if pts is None or min(pts.s("l_shoulder"), pts.s("r_shoulder")) < 0.3:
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
    return angle if pts["nose"][0] < mid else -angle  # the face points to picture left: the left side is seen


def checked_turn(turn, pts):
    """The body model's turn angle, unless the 2D points clearly say the opposite (it sometimes takes front for back)."""
    if turn is None or min(pts.s("l_shoulder"), pts.s("r_shoulder")) < 0.5 or min(pts.s("l_hip"), pts.s("r_hip")) < 0.3:
        return turn
    tl = float(np.linalg.norm((pts["l_shoulder"] + pts["r_shoulder"] - pts["l_hip"] - pts["r_hip"]) / 2))
    d = float(pts["l_shoulder"][0] - pts["r_shoulder"][0]) / max(tl, 1.0)
    face = float(np.mean([pts.s("nose"), pts.s("l_eye"), pts.s("r_eye")]))
    c = np.cos(np.radians(turn))
    if face > 0.6 and d > 0.25 and c < -0.2:
        return points_turn(pts)
    if face < 0.35 and d < -0.25 and c > 0.2:
        return float(np.sign(np.sin(np.radians(turn))) * 180 - turn) if abs(np.sin(np.radians(turn))) > 0.1 else 180.0
    return turn


def same_person(xy, pts):
    """Whether the body model (it takes the nearest person) and the joint detector (it follows one) mean the same person:
    their joints lie within 0.6 torso lengths of each other (the body model's answer may be two frames old)."""
    use = [i for i in (0, 5, 6, 11, 12) if pts.score[i] > 0.45]
    if not use or not np.isfinite(xy).all():
        return bool(np.isfinite(xy).all())
    d = np.median(np.linalg.norm(xy[use] - pts.xy[use], axis=1))
    size = max(float(np.linalg.norm(xy[5:7].mean(0) - xy[11:13].mean(0))), 1.35 * float(np.linalg.norm(pts.xy[5] - pts.xy[6])), 40.0)
    return d < 0.6 * size


class LivePuppet:
    """A cut-out garment as the live server uses it. A frame passes four threads, in order:
    hints() (GPU thread), see() (parser thread: masks and joints), draw() (finishing thread: fit and draw; it owns the
    OpenGL context), compose() (composing thread). The body model (turn angle, arm depths; 25 to 50 ms) runs beside them in
    a thread of its own, on every HINT_EVERY-th frame at most: no frame waits for it, its answer is one or two frames old."""
    HINT_EVERY = 2
    came = 0  # frames in a row in which enough of the person is seen
    side_fixes = False  # key 10 (live_ai.make(..., depth=True)): no "behind a table" guess while the person is turned

    def __init__(self, folder, body, parser, w=576, h=1024):
        import live_pose

        self.garment = Garment(folder)
        self.body, self.parser = body, parser
        self.pose = live_pose.Pose()
        self.fitter = Fitter(self.garment)
        self.placer = RobePlacer()
        self.painter, self.size = None, (w, h)
        self.last_hints, self.count = None, 0
        self.forget_pose, self.owed = False, 0
        self.drawn_t, self.there = None, False
        self.desk, self.no_desk, self.desk_n = None, 0, 0
        self.last_place = None  # the wearer's neck and size in the last frame
        self.kept = None  # the last good joints, the person's size in the picture, for how many frames they were used again
        self.table_n, self.table_y, self.at_table = 0, None, False  # standing behind a table
        self.epoch = self.composed_epoch = 0  # grows with every other person or camera: which one a frame belongs to
        self.pool, self.running = ThreadPoolExecutor(1, thread_name_prefix="puppet-body"), None

    def warm_up(self, blank):
        """Run the networks once (any thread): the first live frame is not slower."""
        self.pose(blank, (0, 0, blank.shape[1], blank.shape[0]))
        self.pose.reset()
        self.parser.masks(blank, refine=True)
        self.painter = Painter(self.garment, *self.size)
        self.painter.draw([])
        self.painter.release()  # (the finishing thread takes it)

    # ---- GPU thread
    def hints(self, frame, reset=0):
        """The body model's latest turn angle and arm depths. reset: 1 the garment was just picked, 2 another person or
        camera (also the learnt background is forgotten); then this frame waits for its own."""
        reset = self.owed = max(reset, self.owed)  # (a reset whose frame failed is done with the next frame)
        if reset:
            self.count = 0
            self.forget_pose = True
            if reset > 1:
                self.epoch += 1
        if self.running is not None and (reset or self.running.done()):
            failed = self.running.exception()  # (waits for it when the person is new)
            if failed is None:
                self.last_hints = self.running.result()
            self.running = None
            if failed is not None and not reset:
                raise failed
        if reset:
            self.last_hints = None
            self.last_hints = self._body(frame)
            self.owed = 0
        elif self.running is None and self.count % self.HINT_EVERY == 0:
            self.running = self.pool.submit(self._body, frame)
        self.count += 1
        return dict(reset=reset, body=self.last_hints, epoch=self.epoch)

    def _body(self, frame):
        import torch

        with torch.no_grad():
            return body_hints(self.body.forward(frame, False))

    # ---- parser thread
    def see(self, frame):
        """The parser's masks with the joints in masks["points"] (None: nobody)."""
        masks = self.parser.masks(frame, refine=True)
        if self.forget_pose:
            self.pose.reset()
            self.forget_pose = False
        masks["points"] = self.points(frame, masks["background"])
        self.near_hands(frame, masks)
        return masks

    def near_hands(self, frame, masks):
        """Near the camera (shoulders wider than 0.85 of the picture) the parser misses big hands. It sees them in a shrunk
        picture: a second run, only when a hand is in view, and only the hands are taken from it."""
        pts = masks["points"]
        if pts is None or min(pts.s("l_shoulder"), pts.s("r_shoulder")) < 0.2:
            return
        h, w = frame.shape[:2]
        # (how wide the shoulders are, in picture widths; the joint detector cuts them off at the border: the face counts too)
        share = float(np.linalg.norm(pts["l_shoulder"] - pts["r_shoulder"])) / w
        if float(np.mean(pts.score[23:91])) > 0.55:
            q = pts.xy[23:91]
            share = max(share, 2.57 * float(np.linalg.norm(q[36:48].mean(0) - q[8])) / w)
        if not 0.85 < share < 4.0:
            return
        hand = False
        for first in (91, 112):
            q, sc = pts.xy[first:first + 21], pts.score[first:first + 21]
            hand |= float(np.mean(sc)) > 0.3 and int(((q[:, 0] > 0) & (q[:, 0] < w) & (q[:, 1] > 0) & (q[:, 1] < h)).sum()) >= 6
        if not hand:
            return
        z = float(np.clip(0.62 / share, 0.25, 0.8))
        m = np.float32([[z, 0, (1 - z) / 2 * w], [0, z, (1 - z) * h]])  # bottom middle: cut by the lower border as in the picture
        small = cv2.warpAffine(frame, m, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        found = self.parser.hands(small)  # (half size)
        back = cv2.invertAffineTransform(m)
        back[:, 2] /= 2
        big = cv2.warpAffine(found, back, (w // 2, h // 2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        masks["hands"] = cv2.max(masks["hands"], big)
        masks["on_top"] = cv2.max(masks["on_top"], cv2.resize(big, (w, h), interpolation=cv2.INTER_LINEAR))

    def points(self, frame, background):
        h, w = frame.shape[:2]
        q = cv2.resize(background, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        person = cv2.compare(q, 110, cv2.CMP_LT)
        n, lab, st, _ = cv2.connectedComponentsWithStats(person, connectivity=8)
        own = None
        if n > 1:
            k = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
            if st[k, cv2.CC_STAT_AREA] > 60:
                x, y, bw, bh = [8 * int(v) for v in st[k, :4]]
                own = (x, y, x + bw, y + bh)
        box = self.pose.box
        if own is not None:
            if box is None:
                box = own
            else:  # the followed box must hold a good part of the biggest person, else it lost them
                ix = max(min(box[2], own[2]) - max(box[0], own[0]), 0) * max(min(box[3], own[3]) - max(box[1], own[1]), 0)
                if ix < 0.45 * (own[2] - own[0]) * (own[3] - own[1]):
                    box = own
        if own is None:  # the parser sees nobody: nobody is there (the joint detector also finds "people" in empty rooms)
            self.pose.reset()
            return None
        pts = self.pose(frame, box)
        if pts is None and box != own:
            pts = self.pose(frame, own)
        if pts is not None:  # the joints must lie on what the parser calls a person
            near = cv2.dilate(person, np.ones((5, 5), np.uint8))
            at = (pts.xy[:17][pts.score[:17] > 0.35] / 8).astype(int)
            at = at[(at[:, 0] >= 0) & (at[:, 1] >= 0) & (at[:, 0] < person.shape[1]) & (at[:, 1] < person.shape[0])]
            if len(at) < 2 or np.mean(near[at[:, 1], at[:, 0]] > 0) < 0.5:
                self.pose.reset()
                return None
        return pts

    def enough(self, pts, masks, shape):
        """Is enough of the person in the picture for a robe? The middle of the shoulders must be inside, and the head must
        be seen (or cut off by the picture's upper border); a person away from the left and right borders keeps the robe
        also without (from behind, under a hood)."""
        h, w = shape
        mid = (pts["l_shoulder"] + pts["r_shoulder"]) / 2
        edge, low = (0.02, 1.03) if self.there else (0.08, 0.97)
        inside = edge * w < mid[0] < (1 - edge) * w and mid[1] < low * h
        size = (w // 8, h // 8)
        person = cv2.resize(masks["background"], size, interpolation=cv2.INTER_AREA) < 110
        head = int((cv2.resize(masks["head"], size, interpolation=cv2.INTER_AREA) > 110).sum())
        y0 = int(np.clip(mid[1] / 8, 0, size[1] - 2))
        beside = person[y0:y0 + 24, 0].sum() > 3 or person[y0:y0 + 24, -1].sum() > 3
        top = person[0].sum() >= 2
        ok = bool(inside and (head >= (6 if self.there else 12) or top or (self.there and not beside)))
        # (walking in: the first guesses at the picture's border come and go, the robe waits for three)
        self.came = min(self.came + 1, 4) if ok else max(self.came - 1, 0)
        self.there = ok and (self.there or self.came > 2 or 0.2 * w < mid[0] < 0.8 * w)
        return self.there

    # ---- finishing thread
    def steady(self, masks):
        """The frame's joints; the last good ones, for at most three frames in a row, while the joint detector loses the
        person (or both shoulders) and the parser still sees them as before: the robe does not blink."""
        if masks is None:
            return None
        pts, bg = masks.get("points"), masks["background"]
        area = int((cv2.resize(bg, (bg.shape[1] // 4, bg.shape[0] // 4), interpolation=cv2.INTER_AREA) < 110).sum())
        if pts is not None and max(pts.s("l_shoulder"), pts.s("r_shoulder")) > 0.22:
            self.kept = (pts, area, 0)
            return pts
        if self.kept is None or not self.there or self.kept[2] >= 3 or not 0.75 * self.kept[1] < area < 1.33 * self.kept[1]:
            return pts
        self.kept = (self.kept[0], self.kept[1], self.kept[2] + 1)
        return self.kept[0]

    def draw(self, frame, hints, masks, t):
        """What compose() needs, or None (nobody in view: the camera picture as it is)."""
        if hints["reset"]:
            self.fitter.reset()
            self.last_place, self.desk, self.desk_n, self.kept = None, None, 0, None
            self.table_n, self.table_y, self.at_table, self.came = 0, None, False, 0
        if masks is not None:
            masks["epoch"] = hints["epoch"]  # (travels with the frame: the previous person's last frames are still inside)
        pts = self.steady(masks)
        if pts is None:
            self.there, self.came = False, max(self.came - 1, 0)  # (the last place stays: somebody else may come within a second)
            return None
        masks["points"] = pts
        b = hints["body"]
        if b is not None and not same_person(b["xy"], pts):
            b = None
        turn = checked_turn(b["turn"], pts) if b else points_turn(pts)
        if turn is None:
            turn = self.fitter.last_turn if self.fitter.last_turn is not None else 0.0
        # a person who is suddenly somewhere else, or much larger or smaller: somebody else (the size is learnt afresh)
        neck = (pts["l_shoulder"] + pts["r_shoulder"]) / 2
        size = max(float(np.linalg.norm(neck - (pts["l_hip"] + pts["r_hip"]) / 2)), float(np.linalg.norm(pts["l_shoulder"] - pts["r_shoulder"])), 20.0)
        if self.last_place is not None:
            far = float(np.linalg.norm(neck - self.last_place[0])) / min(size, self.last_place[1])
            if far > 0.8 or (far > 0.3 and not 0.6 < size / self.last_place[1] < 1.67):
                self.fitter.reset()
                self.there, self.desk, self.desk_n = False, None, 0
                self.table_n, self.table_y, self.at_table, self.came = 0, None, False, 0
        self.last_place = (neck, size)
        # the head and hands in front: the parser's, corrected with the joint detector's points
        tl = self.fitter.last_tl or max(1.2 * float(np.linalg.norm(pts["l_shoulder"] - pts["r_shoulder"])), 40.0)
        top, neck_skin = masks["on_top"].copy(), masks["neck_skin"].copy()
        cut_neck(frame, pts, top, masks["face"], neck_skin, masks["hands"])
        top = add_face(pts, add_hands(frame, pts, top, tl, masks["face"], cv2.max(masks["arms"], masks["torso"]), masks["hands"]))
        top = drop_crumbs(fill_holes(top, frame, tl), tl)
        half = cv2.resize(top, masks["hands"].shape[::-1], interpolation=cv2.INTER_AREA)
        hands = cv2.max(masks["hands"], cv2.subtract(half, cv2.max(masks["head"], masks["face"])))
        masks = dict(masks, on_top=top, neck_skin=neck_skin, hands=hands)
        if self.drawn_t is not None and not 0 <= t - self.drawn_t < 1.0:  # (nobody was there for a second)
            self.fitter.reset()
            self.there = False
            self.desk, self.desk_n = None, 0
            self.table_n, self.table_y, self.at_table = 0, None, False
        if not self.enough(pts, masks, frame.shape[:2]):
            return None
        fit = self.fitter.fit(pts, turn, masks, frame.shape[:2], t, b["xy"] if b else None, b["depth"] if b else None)
        if fit is None:
            return None
        self.drawn_t = t
        if self.painter is None:
            self.painter = Painter(self.garment, *self.size)
        robe = self.cut_at_desk(self.paint(frame, masks, fit, pts, top, t), masks, fit)
        self.tidy_neck(robe, top, fit)
        return robe, masks, fit

    def paint(self, frame, masks, fit, pts, top, t):
        """The robe's picture (BGRA) for a fit; live_ai.LiveAI does it with its network."""
        light = fit["light"] = self.placer.light(frame, masks, t)
        shadow, gain = live_light.with_shade(self.placer.shadow(top, fit["tl"]), light)
        return self.painter.draw(fit["parts"], bias=live_light.bias(light), gain=gain, saturation=light["saturation"],
                                 shadow=shadow, away=self.placer.away(masks["background"], pts, fit["tl"]), noise=light["noise"])

    @staticmethod
    def tidy_neck(robe, top, fit):
        """Tiny pieces of the collar that show between hair and neck, apart from the rest of the robe, go (top, the mask of
        what lies on top of the robe, is changed in place)."""
        p, tl = fit["joints"], fit["tl"]
        h, w = top.shape
        ms = (p["l_shoulder"] + p["r_shoulder"]) / 2
        x0, x1 = (int(np.clip(ms[0] + d * tl, 0, w)) for d in (-0.45, 0.45))
        y0, y1 = int(np.clip(ms[1] - 0.6 * tl, 0, h)), int(np.clip(ms[1] + 0.15 * tl, 0, h))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return
        part = top[y0:y1, x0:x1]
        shown = cv2.bitwise_and(cv2.compare(robe[y0:y1, x0:x1, 3], 60, cv2.CMP_GT), cv2.compare(part, 160, cv2.CMP_LT))
        n, label, stats, _ = cv2.connectedComponentsWithStats(shown, connectivity=8)
        low = stats[:, 1] + stats[:, 3] >= shown.shape[0] - 1  # (what reaches the chest is the robe itself)
        small = [k for k in range(1, n) if not low[k] and stats[k, 4] < (0.10 * tl) ** 2]
        for k in small:
            x, y, bw, bh, _ = stats[k]
            a, b, c, d = max(y - 3, 0), y + bh + 3, max(x - 3, 0), x + bw + 3
            piece = cv2.dilate((label[a:b, c:d] == k).astype(np.uint8) * 255, _K5)
            cv2.max(part[a:b, c:d], piece, dst=part[a:b, c:d])

    def cut_at_desk(self, robe, masks, fit):
        """A person sitting behind a desk (no legs seen, and the person ends above the picture's lower border): the robe ends
        where the person ends, it does not hang in front of the desk."""
        h, w = robe.shape[:2]
        sc, tl, p = masks["points"].score, fit["tl"], fit["joints"]
        bg = masks["background"]
        mx, sy = (p["l_hip"][0] + p["r_hip"][0]) / 2, (p["l_shoulder"][1] + p["r_shoulder"][1]) / 2
        x0, x1 = int(np.clip((mx - 0.42 * tl) / 2, 0, w // 2 - 2)), int(np.clip((mx + 0.42 * tl) / 2, 2, w // 2))
        line = None
        legs = masks["points"].xy[13:17] / 2
        guessed, on_wall = 0, 0  # leg joints with a good score, and those of them on what the parser surely calls background
        for k in range(4):
            lx, ly = int(legs[k, 0]), int(legs[k, 1])
            if sc[13 + k] < 0.42 or not (4 <= lx < bg.shape[1] - 4 and 4 <= ly < bg.shape[0] - 4):
                continue
            guessed += 1
            on_wall += int(np.median(bg[ly - 4:ly + 5, lx - 4:lx + 5]) > 200)
        behind = guessed >= 2 and on_wall == guessed  # standing behind a table: the legs are guessed on the table
        if self.side_fixes and abs(float(fit["turn"])) > 40:
            # (turned to the side, the joint detector guesses the legs on the wall beside them too: that cut the robe off
            # at the hips and made it blink, 2026-12-07)
            behind = False
        self.table_n = min(self.table_n + 1, 14) if behind else max(self.table_n - 2, 0)
        if behind:
            a0, a1 = int(np.clip((mx - 0.22 * tl) / 2, 0, w // 2 - 2)), int(np.clip((mx + 0.22 * tl) / 2, 2, w // 2))
            own = bg[:, a0:a1] < 110
            got = own.any(0)
            if got.mean() > 0.6:  # (the lowest place where the person was seen: down at once, up slowly)
                y = 2.0 * float(np.percentile((own.shape[0] - own[::-1].argmax(0))[got], 90))
                knees = 2 * float(legs[:2, 1].min())
                if sy + 0.3 * tl < y < min(knees, 0.86 * h):
                    old = self.table_y
                    self.table_y = y if old is None or self.table_n < 2 else max(y, old - 0.004 * h)
        elif self.table_n == 0:
            self.table_y = None
        if max(sc[13:17]) < 0.42 and x1 - x0 > 8:
            own = cv2.morphologyEx((bg[:, x0:x1] < 110).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
            ok = own.any(0)
            if ok.mean() > 0.6:
                last = np.where(ok, own.shape[0] - own[::-1].argmax(0), 0).astype(float)
                last = np.interp(np.arange(x1 - x0), np.nonzero(ok)[0], last[ok]) * 2
                last = scipy_median(last, max(int(0.06 * tl) | 1, 3))
                # column by column (a laptop on the desk covers more of the person than the desk beside it): the parser must
                # be sure: person just above, background everywhere below; else it only lost the legs
                a, b = (last / 2).astype(int), int(0.03 * h)
                cols = np.arange(x0, x1)
                above = np.mean(bg[np.clip(a[None] - 4 - np.arange(1, b - 3)[:, None], 0, bg.shape[0] - 1), cols] < 90, 0) > 0.7
                below = np.mean(bg[np.clip(a[None] + 8 + np.arange(b)[:, None], 0, bg.shape[0] - 1), cols] > 190, 0) > 0.9
                sure = above & below & (last < min(0.86 * h, fit["centre"][-1, 1] - 0.1 * tl)) & (last > sy + 0.12 * tl)
                # (a desk's edge, or a desk's and a laptop's: at most two flat heights. A ragged end is the parser's: it loses
                # parts of the trousers near the picture's lower border, and they were seen)
                middle = float(np.percentile(last, [10, 90]).mean())
                upper = last < middle
                level = np.where(upper, np.median(last[upper]) if upper.any() else middle, np.median(last[~upper]) if (~upper).any() else middle)
                flat = np.mean(np.abs(last - level) < 0.012 * h) > 0.85
                if sure.mean() > 0.85 and flat and float(np.percentile(last, 95)) < 0.88 * h:
                    line = np.interp(np.arange(w), cols * 2 + 1, last)
        if line is not None:
            self.no_desk = 0
            self.desk_n += 1
            if self.desk is not None:
                self.desk = self.desk + 0.3 * (line - self.desk)
            elif self.desk_n >= (6 if self.fitter.young > 8 else 1):  # (seen in six frames: no flicker; at once at the start)
                self.desk = line
        else:
            self.desk_n = 0
        if line is None and self.desk is not None:
            self.no_desk += 1
            if self.no_desk > 8:
                self.desk = None
        if self.table_y is not None and self.table_n >= (6 if self.fitter.young > 8 else 1):
            self.desk, self.at_table = np.full(w, self.table_y), True
        elif self.at_table:
            self.desk, self.at_table = self.desk if line is not None else None, False
        if self.desk is None:
            return robe
        robe = robe.copy()
        y = np.arange(h, dtype=np.float32)[:, None]
        keep = np.clip((self.desk[None].astype(np.float32) + 3 - y) / 5, 0, 1)
        robe[:, :, 3] = (robe[:, :, 3] * keep).astype(np.uint8)
        return robe

    # ---- composing thread
    def compose(self, frame, drawn, masks=None):
        if drawn is not None:
            masks = drawn[1]
        epoch = masks.get("epoch", self.composed_epoch) if masks is not None else self.composed_epoch
        if epoch != self.composed_epoch:  # another person or camera: forget the learnt background
            self.placer.reset()
            self.composed_epoch = epoch
        if drawn is None:
            if masks is not None:
                self.placer.watch(frame, masks["background"])
            return frame
        robe, masks, fit = drawn
        return self.placer(frame, robe, masks, fit)
