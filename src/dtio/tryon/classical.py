"""Engine A: classical try-on, no neural network in the try-on itself. Runs on the CPU.

1. Garment landmarks from the garment's outline and parts: neck sides, neckline bottom, armpits,
   hem corners, side-seam middles; for each sleeve its seam ends and its axis (cuff centre, widths).
2. Body landmarks predicted from the pose keypoints (shoulders, neck, elbows, wrists, hips), with
   the garment's own proportions kept (one scale factor from the armpit width).
3. Body piece: a 4-point perspective fit (armpits + hem corners), refined by a thin-plate spline
   (TPS) through all landmarks -- the geometric idea of CP-VTON's first stage, done with geometry
   instead of a learned network. Each sleeve: its own TPS that bends it along the arm.
4. Compositing inside the try-on mask: background filled by classical inpainting (Telea),
   simple skin-coloured arms where the arms are hidden, then the garment pieces with a feathered edge.
"""
import time

import cv2
import numpy as np
from PIL import Image

from .. import pose as P

BODY_LABELS = [5, 24, 25]          # garment parsing: body, neckband, inside of the back
SLEEVE_LABELS = {"r": 22, "l": 21}  # image-left sleeve is worn on the right arm, and vice versa


# ---------------- thin-plate spline (own implementation) ----------------

def _U(r2):
    with np.errstate(divide="ignore", invalid="ignore"):
        u = r2 * np.log(r2)
    return np.nan_to_num(u)


def tps_fit(src, dst, reg=1e-4):
    """Fit f with f(src_i) ~= dst_i: f(x) = a0 + A x + sum_i w_i U(|x - src_i|), U(r) = r^2 log r^2.
    Coordinates should be normalised (about 0..1). Returns the parameters."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    n = len(src)
    K = _U(((src[:, None, :] - src[None, :, :]) ** 2).sum(-1)) + reg * np.eye(n)
    Pm = np.hstack([np.ones((n, 1)), src])
    L = np.zeros((n + 3, n + 3))
    L[:n, :n], L[:n, n:], L[n:, :n] = K, Pm, Pm.T
    Y = np.zeros((n + 3, 2))
    Y[:n] = dst
    return src, np.linalg.lstsq(L, Y, rcond=None)[0]


def tps_apply(params, pts):
    src, p = params
    pts = np.asarray(pts, np.float64)
    U = _U(((pts[:, None, :] - src[None, :, :]) ** 2).sum(-1))
    return U @ p[:-3] + np.hstack([np.ones((len(pts), 1)), pts]) @ p[-3:]


# ---------------- garment landmarks ----------------

def _extreme(ys, xs, dx, dy):
    k = np.argmax(xs * dx + ys * dy)
    return np.array([xs[k], ys[k]], np.float64)


def _row_edges(m, y):
    xs = np.nonzero(m[int(round(y))])[0]
    return (xs.min(), xs.max()) if len(xs) else (None, None)


def garment_landmarks(gmask, parts=None):
    """Landmarks of the garment in its product photo (x, y pixels)."""
    gm = gmask > 127
    if parts is not None:
        body = np.isin(parts, BODY_LABELS) & gm
        sleeves = {s: (parts == lab) & gm for s, lab in SLEEVE_LABELS.items()}
        if body.sum() < 0.3 * gm.sum():        # odd parsing: treat as one piece
            body, sleeves = gm, {"r": np.zeros_like(gm), "l": np.zeros_like(gm)}
    else:
        body, sleeves = gm, {"r": np.zeros_like(gm), "l": np.zeros_like(gm)}
    ys, xs = np.nonzero(body)
    y0, y1 = ys.min(), ys.max()
    h = y1 - y0 + 1
    cx = 0.5 * (xs.min() + xs.max())
    L = {"body": body, "sleeves": {}}
    L["hem_r"], L["hem_l"] = _extreme(ys, xs, -1, 1), _extreme(ys, xs, 1, 1)   # image-left = right side
    # neck sides: topmost body pixel on each half near the centre
    for side, sel in (("r", (xs < cx) & (xs > cx - 0.35 * (xs.max() - xs.min()))),
                      ("l", (xs >= cx) & (xs < cx + 0.35 * (xs.max() - xs.min())))):
        k = np.argmin(np.where(sel, ys, 1e9))
        L[f"neck_{side}"] = np.array([xs[k], ys[k]], np.float64)
    front = (parts == 5) & gm if parts is not None else body
    col = np.nonzero(front[:, int(cx)])[0]
    L["neck_bottom"] = np.array([cx, col.min() if len(col) else y0 + 0.1 * h], np.float64)
    # armpits (and shoulder seam ends): where each sleeve meets the body
    kernel = np.ones((5, 5), np.uint8)
    for side in "rl":
        sl = sleeves[side]
        contact = body & (cv2.dilate(sl.astype(np.uint8), kernel) > 0) if sl.sum() > 200 else None
        if contact is not None and contact.sum() > 10:
            cy, cxs = np.nonzero(contact)
            L[f"sh_{side}"] = np.array([cxs[np.argmin(cy)], cy.min()], np.float64)
            L[f"pit_{side}"] = np.array([cxs[np.argmax(cy)], cy.max()], np.float64)
            L["sleeves"][side] = sl
        else:   # no sleeve: the armpit is where the body first gets close to its full width
            widths = np.array([(lambda e: (e[1] - e[0]) if e[0] is not None else 0)(_row_edges(body, y))
                               for y in range(y0, y1 + 1)])
            full = np.median(widths[h // 2:])
            yy = y0 + int(np.argmax(widths >= 0.8 * full))
            xl, xr = _row_edges(body, yy)
            L[f"pit_{side}"] = np.array([xl if side == "r" else xr, yy], np.float64)
    # long sleeves hang along the body, so their contact reaches far down: the armpit is then put
    # at a typical place, 0.42 shoulder-widths under the shoulder seam, on the body's side edge
    if "sh_r" in L and "sh_l" in L:
        shw = np.linalg.norm(L["sh_l"] - L["sh_r"])
        for side in "rl":
            lim = L[f"sh_{side}"][1] + 0.42 * shw
            if L[f"pit_{side}"][1] > lim:
                xl, xr = _row_edges(body, lim)
                if xl is not None:
                    L[f"pit_{side}"] = np.array([xl if side == "r" else xr, lim], np.float64)
    # side-seam middles
    for side in "rl":
        ym = 0.5 * (L[f"pit_{side}"][1] + L[f"hem_{side}"][1])
        xl, xr = _row_edges(body, ym)
        if xl is not None:
            L[f"side_{side}"] = np.array([xl if side == "r" else xr, ym], np.float64)
    # sleeve axes
    for side, sl in L["sleeves"].items():
        sy, sx = np.nonzero(sl)
        a = 0.5 * (L[f"pit_{side}"] + L[f"sh_{side}"])
        d = np.hypot(sx - a[0], sy - a[1])
        far = d >= 0.85 * d.max()
        c = np.array([sx[far].mean(), sy[far].mean()])
        u = (c - a) / (np.linalg.norm(c - a) + 1e-6)
        n = np.array([-u[1], u[0]])
        proj = (sx - a[0]) * n[0] + (sy - a[1]) * n[1]
        along = (sx - a[0]) * u[0] + (sy - a[1]) * u[1]
        length = np.linalg.norm(c - a)
        mid = np.abs(along - 0.5 * length) < 0.08 * length
        L["sleeve_" + side] = dict(attach=a, cuff=c, u=u, n=n, length=length,
                                   half_cuff=0.5 * np.ptp(proj[far]) if far.sum() > 5 else 0.1 * length,
                                   half_mid=0.5 * np.ptp(proj[mid]) if mid.sum() > 5 else 0.15 * length)
    return L


# ---------------- body landmarks from the pose ----------------

def _polyline_point(pts, dist):
    """Point and direction at arc length `dist` along a polyline (extrapolates past the end)."""
    for a, b in zip(pts[:-1], pts[1:]):
        seg = np.linalg.norm(b - a)
        if dist <= seg or b is pts[-1]:
            d = (b - a) / (seg + 1e-6)
            return a + d * dist, d
        dist -= seg
    return pts[-1], np.array([0.0, 1.0])


def body_targets(kp, G, img_w):
    sw = P.shoulder_width(kp) or 0.3 * img_w
    ls, rs = P.xy(kp, "l_shoulder").astype(np.float64), P.xy(kp, "r_shoulder").astype(np.float64)
    across = (ls - rs) / (np.linalg.norm(ls - rs) + 1e-6)       # towards the person's left (image right)
    down = np.array([-across[1], across[0]])
    if down[1] < 0:
        down = -down
    neck = 0.5 * (ls + rs) - down * 0.05 * sw
    T = {"sh_r": rs - down * 0.08 * sw - across * 0.06 * sw,      # top of the shoulders
         "sh_l": ls - down * 0.08 * sw + across * 0.06 * sw}
    sleeved = "sh_r" in G and "sh_l" in G
    if sleeved:   # anchor: the shoulder seams; one scale from the shoulder width
        g0, t0 = 0.5 * (G["sh_r"] + G["sh_l"]), 0.5 * (T["sh_r"] + T["sh_l"])
        s = np.linalg.norm(T["sh_l"] - T["sh_r"]) / (np.linalg.norm(G["sh_l"] - G["sh_r"]) + 1e-6)
    else:         # anchor: the armpits, at the chest's sides
        g0 = 0.5 * (G["pit_r"] + G["pit_l"])
        t0 = 0.5 * (ls + rs) + down * 0.45 * sw
        s = 1.0 * sw / (np.linalg.norm(G["pit_l"] - G["pit_r"]) + 1e-6)

    def place(g):            # garment point -> body point, the garment keeps its own proportions
        return t0 + across * s * (g[0] - g0[0]) + down * s * (g[1] - g0[1])

    for k in ["pit_r", "pit_l", "hem_r", "hem_l", "side_r", "side_l", "neck_bottom", "neck_r", "neck_l"]:
        if k in G:
            T[k] = place(G[k])
    if not sleeved:   # straps / neck sides of sleeveless tops rest on the shoulder line
        for side in "rl":
            T[f"neck_{side}"] = T[f"neck_{side}"] - down * (np.dot(T[f"neck_{side}"] - neck, down) + 0.02 * sw)
    # a sane torso: hem at least 0.6 shoulder-widths under the armpits, and at least as wide as the hips
    for side in "rl":
        drop = np.dot(T[f"hem_{side}"] - T[f"pit_{side}"], down)
        if drop < 0.6 * sw:
            T[f"hem_{side}"] = T[f"hem_{side}"] + down * (0.6 * sw - drop)
    if P.ok(kp, "l_hip") and P.ok(kp, "r_hip"):
        lh, rh = P.xy(kp, "l_hip"), P.xy(kp, "r_hip")
        need = 0.5 * np.linalg.norm(lh - rh) + 0.12 * sw
        hc = 0.5 * (T["hem_l"] + T["hem_r"])
        for side, sign in (("l", 1), ("r", -1)):
            off = np.dot(T[f"hem_{side}"] - hc, across) * sign
            if off < need:
                T[f"hem_{side}"] = T[f"hem_{side}"] + across * sign * (need - off)
    for side in "rl":
        if f"side_{side}" in T:
            T[f"side_{side}"] = 0.5 * (T[f"pit_{side}"] + T[f"hem_{side}"])
    T["scale"], T["sw"], T["across"], T["down"], T["neck"] = s, sw, across, down, neck
    # sleeves along the arms
    for side in "rl":
        if "sleeve_" + side not in G:
            continue
        g = G["sleeve_" + side]
        start = 0.5 * (T[f"sh_{side}"] + T[f"pit_{side}"])
        chain = [start]
        for n in (f"{side}_elbow", f"{side}_wrist"):
            if P.ok(kp, n):
                chain.append(P.xy(kp, n).astype(np.float64))
        if len(chain) == 1:
            chain.append(start + down * sw)
        if len(chain) == 3:   # continue a little past the wrist (long sleeves)
            chain.append(chain[2] + 0.3 * (chain[2] - chain[1]))
        L = s * g["length"]
        cuff, dc = _polyline_point(chain, L)
        midp, dm = _polyline_point(chain, 0.5 * L)
        T["sleeve_" + side] = dict(cuff=cuff, dc=dc, mid=midp, dm=dm)
    return T


# ---------------- the engine ----------------

def _feather(a, sigma):
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigma) if sigma > 0 else a.astype(np.float32)


class ClassicalEngine:
    name = "classical"

    def __init__(self, feather=1.2, tps_reg=1e-3):
        self.feather, self.reg = feather, tps_reg
        self.last = {}

    def _warp_piece(self, garment, piece, dst_pts, src_pts, H, W, persp=None, box=None):
        """Backward-warp one garment piece onto the person canvas. dst = person points, src = garment points."""
        gh, gw = piece.shape
        norm = np.array([W, H], np.float64)
        x0, y0, x1, y1 = box
        gy, gx = np.mgrid[y0:y1, x0:x1]
        grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
        if persp is not None:
            # perspective (garment -> person) first; the TPS refines in the perspective-aligned frame
            Hm = persp
            src_h = cv2.perspectiveTransform(src_pts[None].astype(np.float64), Hm)[0]
            prm = tps_fit(dst_pts / norm, src_h / norm, self.reg)
            mid = tps_apply(prm, grid / norm) * norm
            back = cv2.perspectiveTransform(mid[None], np.linalg.inv(Hm))[0]
        else:
            prm = tps_fit(dst_pts / norm, src_pts / np.array([gw, gh], np.float64) * 1.0, self.reg)
            back = tps_apply(prm, grid / norm) * np.array([gw, gh], np.float64)
        mx = np.full((H, W), -1, np.float32)
        my = np.full((H, W), -1, np.float32)
        mx[y0:y1, x0:x1] = back[:, 0].reshape(y1 - y0, x1 - x0)
        my[y0:y1, x0:x1] = back[:, 1].reshape(y1 - y0, x1 - x0)
        rgb = cv2.remap(garment, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        a = cv2.remap(piece.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return rgb.astype(np.float32), a

    def try_on(self, person, mask, garment, garment_mask, kp=None, garment_parts=None,
               skin_rgb=None, keep=None, background=None, **_):
        """kp: keypoint dict (required); garment_parts: garment parsing map (optional, splits off the sleeves);
        skin_rgb: colour for arms hidden by the mask; keep: boolean mask of person pixels to put back on top
        (the real arms in the demo app); background: boolean mask of known background pixels (so the
        fill around the body uses only background colours). Returns a PIL image."""
        t0 = time.perf_counter()
        img = np.asarray(person.convert("RGB")).copy()
        H, W = img.shape[:2]
        m = np.asarray(mask.convert("L").resize((W, H), Image.NEAREST)) > 127
        g = np.asarray(garment.convert("RGB").resize((W, H), Image.LANCZOS))
        gm = np.asarray(garment_mask.convert("L").resize((W, H), Image.NEAREST))
        parts = None
        if garment_parts is not None:
            parts = cv2.resize(np.asarray(garment_parts).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        G = garment_landmarks(gm, parts)
        T = body_targets(kp, G, W)
        sw = T["sw"]

        # 1. background: classical inpainting of the mask area (at half size, it is smooth anyway)
        unknown = m.copy()
        if background is not None:   # near the mask, only background pixels may lend their colour
            near = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            unknown |= near & ~np.asarray(background, bool)
        small = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(unknown.astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
        sm = cv2.dilate(sm, np.ones((3, 3), np.uint8))   # half-size pixels on the mask border mix in grey: redo them
        fill = cv2.resize(cv2.inpaint(small, sm, 5, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_LINEAR)
        canvas = np.where(m[..., None], fill, img).astype(np.float32)
        ys, xs = np.nonzero(m)
        pad = int(0.1 * sw)
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + pad), min(H, ys.max() + pad))

        # 2. body piece: perspective from the 4 torso corners, then TPS through all landmarks
        names = [k for k in ["neck_r", "neck_l", "neck_bottom", "pit_r", "pit_l", "side_r", "side_l",
                             "hem_r", "hem_l", "sh_r", "sh_l"] if k in G and k in T
                 and not (k.startswith("sh_") and "sleeve_" + k[-1] not in G)]
        src = np.array([G[k] for k in names])
        dst = np.array([T[k] for k in names])
        quad_g = np.array([G["pit_r"], G["pit_l"], G["hem_l"], G["hem_r"]], np.float32)
        quad_p = np.array([T["pit_r"], T["pit_l"], T["hem_l"], T["hem_r"]], np.float32)
        Hm = cv2.getPerspectiveTransform(quad_g, quad_p).astype(np.float64)
        rgb_b, a_b = self._warp_piece(g, G["body"], dst, src, H, W, persp=Hm, box=box)

        # 3. a simple skin-coloured body where the mask hides it: torso and neck under the garment,
        #    arms over the garment body (arms usually hang in front of the torso's sides)
        skin = np.array(skin_rgb if skin_rgb is not None else (205, 165, 140), np.float32)
        across, down = T["across"], T["down"]
        ls, rs = P.xy(kp, "l_shoulder"), P.xy(kp, "r_shoulder")
        if P.ok(kp, "l_hip") and P.ok(kp, "r_hip"):
            lh, rh = P.xy(kp, "l_hip"), P.xy(kp, "r_hip")
        else:
            lh, rh = ls + down * 1.6 * sw, rs + down * 1.6 * sw
        torso = np.zeros((H, W), np.uint8)
        poly = np.array([rs - across * 0.05 * sw, ls + across * 0.05 * sw,
                         ls + down * 0.5 * sw - across * 0.02 * sw, lh + across * 0.12 * sw,
                         rh - across * 0.12 * sw, rs + down * 0.5 * sw + across * 0.02 * sw], np.float32)
        cv2.fillPoly(torso, [poly.astype(np.int32)], 255)
        top = T["neck"] - down * 0.45 * sw
        if P.ok(kp, "nose"):
            top = T["neck"] + (P.xy(kp, "nose") - T["neck"]) * 0.6
        cv2.line(torso, tuple(int(v) for v in T["neck"]), tuple(int(v) for v in top), 255, max(2, int(0.36 * sw)), cv2.LINE_AA)
        arm = np.zeros((H, W), np.uint8)
        for side in "rl":
            chain = [n for n in (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist") if P.ok(kp, n)]
            for a_, b_, t in zip(chain[:-1], chain[1:], (0.24, 0.19)):
                pa, pb = P.xy(kp, a_), P.xy(kp, b_)
                cv2.line(arm, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), 255, max(2, int(t * sw)), cv2.LINE_AA)

        def skin_layer(shape_mask):
            dist = cv2.distanceTransform((shape_mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
            shade = 0.80 + 0.20 * np.clip(dist / (0.10 * sw + 1e-6), 0, 1)      # darker towards the edges
            return skin[None, None, :] * shade[..., None], _feather(shape_mask / 255.0, 1.5) * m

        torso_layer, arm_layer = skin_layer(torso), skin_layer(arm)

        # 4. sleeves: one TPS each, bent along the arm
        sleeve_layers = []
        for side in "rl":
            if "sleeve_" + side not in G or "sleeve_" + side not in T:
                continue
            gs, ts = G["sleeve_" + side], T["sleeve_" + side]
            s = T["scale"]
            ng = gs["n"]
            ncu = np.array([-ts["dc"][1], ts["dc"][0]])
            nmi = np.array([-ts["dm"][1], ts["dm"][0]])
            gm_ = gs["attach"] + 0.5 * (gs["cuff"] - gs["attach"])
            src_s = np.array([G[f"sh_{side}"], G[f"pit_{side}"],
                              gm_ + ng * gs["half_mid"], gm_ - ng * gs["half_mid"],
                              gs["cuff"] + ng * gs["half_cuff"], gs["cuff"] - ng * gs["half_cuff"]])
            dst_s = np.array([T[f"sh_{side}"], T[f"pit_{side}"],
                              ts["mid"] + nmi * s * gs["half_mid"], ts["mid"] - nmi * s * gs["half_mid"],
                              ts["cuff"] + ncu * s * gs["half_cuff"], ts["cuff"] - ncu * s * gs["half_cuff"]])
            rgb_s, a_s = self._warp_piece(g, G["sleeves"][side], dst_s, src_s, H, W, persp=None, box=box)
            sleeve_layers.append((rgb_s, a_s))

        # 5. compose inside the mask: background -> body -> arms -> sleeves (-> real arms on top, demo only)
        def over(c, rgb, a):
            a = _feather(a, self.feather)[..., None] * m[..., None]
            return c * (1 - a) + rgb * a

        canvas = canvas * (1 - torso_layer[1][..., None]) + torso_layer[0] * torso_layer[1][..., None]
        canvas = over(canvas, rgb_b, a_b)
        canvas = canvas * (1 - arm_layer[1][..., None]) + arm_layer[0] * arm_layer[1][..., None]
        for rgb_s, a_s in sleeve_layers:
            canvas = over(canvas, rgb_s, a_s)
        if keep is not None:
            covered = np.zeros((H, W), np.float32)
            for _, a_s in sleeve_layers:
                covered = np.maximum(covered, a_s)
            k = _feather(np.asarray(keep, np.float32) * (1 - (covered > 0.5)), 1.0)[..., None]
            canvas = canvas * (1 - k) + img.astype(np.float32) * k
        out = np.where(m[..., None], canvas, img.astype(np.float32))
        # the warped garment alone (body, then sleeves, no skin), kept for Engine C (refine.py)
        wa = _feather(a_b, self.feather) * m
        wrgb = rgb_b * wa[..., None]
        sleeves = np.zeros((H, W), np.float32)
        for rgb_s, a_s in sleeve_layers:
            sleeves = np.maximum(sleeves, a_s)
            a_ = _feather(a_s, self.feather) * m
            wrgb = wrgb * (1 - a_[..., None]) + rgb_s * a_[..., None]
            wa = wa * (1 - a_) + a_
        warp_rgb = np.where(wa[..., None] > 1e-3, wrgb / np.maximum(wa, 1e-3)[..., None], 255)
        self.last = {"seconds": time.perf_counter() - t0, "landmarks_garment": G, "landmarks_body": T,
                     "warp_rgb": warp_rgb.clip(0, 255).round().astype(np.uint8),
                     "warp_alpha": (wa * 255).clip(0, 255).round().astype(np.uint8), "sleeve_alpha": sleeves}
        return Image.fromarray(out.clip(0, 255).round().astype(np.uint8))
