"""The headdress's pictures from every few degrees around, from a 3D model of it (TRELLIS) and its photo.

    ~/miniconda3/envs/trellis/bin/python hat_views.py <trellis seed npz> <photo rgba png> <photo_calib.json> <out folder>
        [--step 5] [--px 80] [--views 0]

1. The model is turned so that, seen from the front, it looks like the photo (outline compared at every 5 degrees, for
   both ways TRELLIS may stand), and sized and placed as in the photo: its place relative to the man's eyes (head units:
   eye distances; x to the person's left, y down, z backwards, 0 at the eyes' middle). Then its outline seen from the
   front is brought to the photo's, column by column (TRELLIS's face opening is higher than the photo's, its sides hang
   lower). The photo's nod, as live_hat measures it, is kept: live, the headdress turns from there.
2. Its colour: where the photo sees it (facing the front), the photo's own pixels (sharp: projected onto the model);
   elsewhere the model's colours, brought to the photo's colours.
3. A head (an ellipsoid) hides what lies behind it or inside it (the turban's inside, seen through its opening).
Writes hat3d.npz (what the live server draws: live_hat.Drawer), hat.json, and (unless --views 0) views.npz (turns,
pictures: BGRA premultiplied, anchors: where the eyes' middle is in each, px: pixels per eye distance) and sheet.jpg
(all views) for a look.
"""
import argparse
import json
import math
import os
import sys

import cv2
import moderngl
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_hat  # (the live head tracker's average face: the photo measured the same way as a live person)

VS = """
#version 330
uniform mat3 R;
uniform vec4 view;   // pixels per unit, centre x, centre y (pixels), canvas size (pixels; square)
uniform float flag;
in vec3 in_pos;
in vec3 in_col;
in vec3 in_nrm;
out vec3 v_col;
out vec3 v_pos;
out vec3 v_nrm;
void main() {
    vec3 p = R * in_pos;
    float x = (p.x * view.x + view.y) / view.w * 2.0 - 1.0;
    float y = 1.0 - (p.y * view.x + view.z) / view.w * 2.0;
    gl_Position = vec4(x, y, clamp(p.z / 20.0, -1.0, 1.0), 1.0);
    v_col = in_col;
    v_pos = in_pos;
    v_nrm = in_nrm;
}
"""
FS = """
#version 330
uniform float flag;
in vec3 v_col;
in vec3 v_pos;
in vec3 v_nrm;
layout(location = 0) out vec4 o_col;
layout(location = 1) out vec4 o_pos;
layout(location = 2) out vec4 o_nrm;
void main() {
    o_col = vec4(v_col, flag);
    o_pos = vec4(v_pos, flag);
    o_nrm = vec4(normalize(v_nrm), flag);
}
"""

# the head that hides the turban's inside and what is behind it: an ellipsoid (head units)
SKULL_C, SKULL_R = np.array([0.0, -0.45, 1.4]), np.array([1.18, 1.35, 1.5])


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_x(deg):  # (nodding: down +)
    b = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])


def ellipsoid(c, r, n=48):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n // 2))
    p = np.stack([np.cos(u) * np.sin(v), -np.cos(v), np.sin(u) * np.sin(v)], -1).reshape(-1, 3)
    f = []
    for i in range(n // 2 - 1):
        for j in range(n - 1):
            a, b = i * n + j, i * n + j + 1
            f += [[a, b, a + n], [b, b + n, a + n]]
    return (p * r + c).astype(np.float32), np.array(f, np.int32), p.astype(np.float32)


_CTX = []


class Renderer:
    def __init__(self, size):
        self.size = size
        if not _CTX:  # (one OpenGL context for all: with several, the one in use is not always the right one)
            _CTX.append(moderngl.create_standalone_context(backend="egl"))
        self.ctx = _CTX[0]
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.tex = [self.ctx.texture((size, size), 4, dtype="f4") for _ in range(3)]
        self.depth = self.ctx.depth_renderbuffer((size, size))
        self.fbo = self.ctx.framebuffer(color_attachments=self.tex, depth_attachment=self.depth)
        self.meshes = []

    def add(self, pos, col, nrm, faces, flag):
        data = np.hstack([pos, col, nrm]).astype("f4")
        vbo, ibo = self.ctx.buffer(data.tobytes()), self.ctx.buffer(faces.astype("i4").tobytes())
        vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 3f", "in_pos", "in_col", "in_nrm")], ibo)
        self.meshes.append((vao, flag))

    def clear_meshes(self):
        self.meshes = []

    def render(self, R, px, cx, cy):
        self.fbo.use()
        self.fbo.clear(0, 0, 0, 0, depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog["R"].write(np.asarray(R, "f4").T.tobytes())  # (column-major)
        self.prog["view"].value = (px, cx, cy, float(self.size))
        for vao, flag in self.meshes:
            self.prog["flag"].value = flag
            vao.render(moderngl.TRIANGLES)
        out = [np.frombuffer(t.read(), "f4").reshape(self.size, self.size, 4)[::-1].copy() for t in self.tex]
        return out  # colour, unturned place, unturned normal; the 4th channel: 1 turban, 0 head or nothing


def photo_head(cal):
    """The photo's head measured as live_hat measures a live person's (its average face fitted to the face points):
    (size: pixels per head unit, nod in degrees), or None."""
    class Pts:
        pass
    p = Pts()
    p.xy, p.score = np.zeros((133, 2)), np.zeros(133)
    p.xy[:17], p.score[:17] = cal["body"], cal["body_score"]
    p.xy[live_hat.FACE:live_hat.FACE + 68], p.score[live_hat.FACE:live_hat.FACE + 68] = cal["face"], cal["face_score"]
    got = live_hat.HeadPose().face(p)
    return None if got is None else (float(got[1]), float(got[4]))


def match_outline(v, f, alpha, ox, oy, unit, G=100, sigma=0.08, bottom_only=False):
    """The model's outline seen from the front brought to the photo's (TRELLIS's guess differs: its face opening is
    higher, its sides hang lower): in each column (x), the model's top and bottom moved to the photo's, the points
    between in proportion (y only; smooth across columns; no change where either has nothing). alpha: the photo's
    turban (0/1); ox, oy: the eyes' middle in it (pixels); unit: its pixels per head unit. Returns the new y."""
    X0, Y0, NX, NY = -2.6, -3.0, int(5.2 * G) + 1, int(5.0 * G) + 1
    grid = np.zeros((NY, NX), np.uint8)
    tri = np.round(np.stack([(v[f][:, :, 0] - X0) * G, (v[f][:, :, 1] - Y0) * G], -1)).astype(np.int32)
    cv2.fillPoly(grid, list(tri), 1)
    # (the photo in the same grid: grid pixel -> photo pixel)
    A = np.float32([[unit / G, 0, X0 * unit + ox], [0, unit / G, Y0 * unit + oy]])
    ph = cv2.warpAffine(alpha.astype(np.uint8), A, (NX, NY), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ph)
    if n > 1:
        ph = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)

    def ends(m):
        has = m.any(0)
        top = np.where(has, m.argmax(0), 0).astype(float)
        bot = np.where(has, NY - 1 - m[::-1].argmax(0), 0).astype(float)
        return has, Y0 + top / G, Y0 + bot / G

    hm, tm, bm = ends(grid)
    hp, tp, bp = ends(ph)
    if bottom_only:  # (the model's top kept: the photo's top has a dip where its feather was cut out)
        tp = tm
    ok = hm & hp & (bm - tm > 0.2) & (bp - tp > 0.2)
    a = np.where(ok, (bp - tp) / np.maximum(bm - tm, 1e-6), 1.0)
    b = np.where(ok, tp - a * tm, 0.0)
    w = ok.astype(float)
    s = sigma * G
    ws = gaussian_filter1d(w, s, mode="nearest")
    a_s = gaussian_filter1d(a * w, s, mode="nearest") / np.maximum(ws, 1e-6)
    b_s = gaussian_filter1d(b * w, s, mode="nearest") / np.maximum(ws, 1e-6)
    keep = np.clip(ws / 0.5, 0, 1)  # (towards no change where the columns end)
    a_s, b_s = 1 + keep * (a_s - 1), keep * b_s
    a_s = np.clip(a_s, 0.5, 1.6)
    xs = X0 + np.arange(NX) / G
    return np.interp(v[:, 0], xs, a_s) * v[:, 1] + np.interp(v[:, 0], xs, b_s)


def vertex_normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("photo")
    ap.add_argument("calib")
    ap.add_argument("out")
    ap.add_argument("--step", type=float, default=5.0)
    ap.add_argument("--px", type=float, default=80.0)
    ap.add_argument("--nods", default="-20,-10,0,10,20", help="degrees, down +")
    ap.add_argument("--even", type=int, default=1, help="1: the model's two sides made alike in colour and light (2: its lightness scaled, not shifted)")
    ap.add_argument("--temple", type=float, default=0.6, help="the side walls' lower front pushed back by up to this (eye distances)")
    ap.add_argument("--depth", type=float, default=0.0, help="the turban's front-to-back size in eye distances (0: TRELLIS's)")
    ap.add_argument("--front", type=float, default=-0.5, help="its front-most point, ahead of the eyes (z, eye distances)")
    ap.add_argument("--feather", default="", help="the feather alone (BGRA, from the turban picture), drawn facing the camera")
    ap.add_argument("--feather-json", default="", help="its box and foot in the turban picture")
    ap.add_argument("--unit", default="iod", choices=("iod", "fit"),
                    help="head unit in the photo: fit = as live_hat measures a live person (its average face), iod = the eye distance")
    ap.add_argument("--match", type=int, default=1, help="1: the model's front outline brought to the photo's; 2: only its front half's lower edge")
    ap.add_argument("--scale", type=float, default=1.0, help="the placed turban scaled round the head's middle")
    ap.add_argument("--clear-skull", type=float, default=0.0, help="push the model out of the head to this many head radii (0: off; 1.03)")
    ap.add_argument("--bake-photo", type=int, default=0, help="1: the photo's colours put into the model's corners it sees")
    ap.add_argument("--match-floor", type=float, default=0.0, help="the matched lightness at least this share of the model's own (0: off)")
    ap.add_argument("--colour-match", type=int, default=1,
                    help="1: the model's colours brought to the photo's (TRELLIS's guess); 0: kept (turban_hull.py's colours come from the video)")
    ap.add_argument("--known-front", type=float, default=None,
                    help="the model's front is known (z up, not mirrored, turned this many degrees): no search by the outline "
                         "(turban_hull.py's model: its front is the video frame facing the camera)")
    ap.add_argument("--views", type=int, default=1, help="0: hat3d.npz and hat.json only (no views.npz, sheet.jpg)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    d = np.load(args.mesh)
    v0, f = d["vertices"].astype(np.float64), d["faces"].astype(np.int64)
    if "vertex_attrs" in d and d["vertex_attrs"].shape[1] >= 3:
        col = np.clip(d["vertex_attrs"][:, :3], 0, 1)
        source = "mesh colours"
    else:  # the Gaussians' colours near each corner
        tree = cKDTree(d["g_xyz"])
        dist, idx = tree.query(v0, k=8)
        w = d["g_opacity"][idx] / np.maximum(dist, 1e-4)
        col = (d["g_rgb"][idx] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
        source = "gaussian colours"
    photo = cv2.imread(args.photo, cv2.IMREAD_UNCHANGED)  # BGRA, the turban's box of the 4K photo
    cal = json.load(open(args.calib))
    bx, by, bw, bh = cal["box"]
    iod, M = cal["iod"], np.array(cal["mid_eye"])
    eye_iod = iod
    head = photo_head(cal)
    photo_nod = 0.0
    if head is not None:
        photo_nod = head[1]
        print("photo's head as live_hat measures it: %.1f px per head unit (eye distance %.1f px), nod %.1f deg" % (head[0], iod, head[1]))
        if args.unit == "fit":  # (live_hat sizes the turban by this measure: the same here)
            iod = head[0]
    sk = eye_iod / iod  # (the head below, in eye distances, made alike: the turban and the head keep their relation)
    args.depth, args.front, args.temple = args.depth * sk, args.front * sk, args.temple * sk  # (eye distances: in head units)
    skull_c, skull_r = SKULL_C * sk, SKULL_R * sk
    bx0, by0 = bx, by  # (the turban picture's place in the photo: the feather's file counts from here)
    ax, ay, aw, ah = cv2.boundingRect((photo[:, :, 3] > 128).astype(np.uint8))  # (without its feather it is lower)
    photo = photo[ay:ay + ah, ax:ax + aw]
    bx, by, bw, bh = bx + ax, by + ay, aw, ah
    alpha = (photo[:, :, 3] > 128).astype(np.uint8)
    print(f"model: {len(v0)} corners, {len(f)} faces, {source}; photo turban {bw}x{bh} px, eye distance {iod:.1f} px")

    # 1. which way round: TRELLIS stands with z up (or y up); the front is found by comparing outlines
    S = 256
    rnd = Renderer(S)
    P_z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # z up -> y down, y -> z
    P_y = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    target = cv2.resize(alpha, (96, 96), interpolation=cv2.INTER_AREA).astype(float)
    nrm0 = vertex_normals(v0, f)
    best = (-1, None)
    for name, P in ((("z up", P_z),) if args.known_front is not None else ()) or (("z up", P_z), ("y up", P_y)):
        for mirror in (1, -1):
            Pm = np.diag([mirror, 1, 1]) @ P
            for deg in (np.arange(0, 360, 5) if args.known_front is None else [args.known_front]):
                if args.known_front is not None and mirror < 0:
                    continue
                R = rot_y(deg) @ Pm
                rnd.clear_meshes()
                rnd.add(v0.astype("f4"), col.astype("f4"), nrm0.astype("f4"), f if mirror > 0 else f[:, ::-1], 1.0)
                c = rnd.render(R, S * 0.9, S / 2, S / 2)[0]
                sil = (c[:, :, 3] > 0.5).astype(np.uint8)
                x, y, w, h = cv2.boundingRect(sil)
                if w < 4 or h < 4:
                    continue
                s_ = cv2.resize(sil[y:y + h, x:x + w].astype(float), (96, 96), interpolation=cv2.INTER_AREA)
                iou = float(np.minimum(s_, target).sum() / max(np.maximum(s_, target).sum(), 1e-6))
                ar = (w / h) / (bw / bh)
                score = iou * min(ar, 1 / ar)
                if score > best[0]:
                    best = (score, (name, mirror, deg, Pm))
    score, (name, mirror, deg, Pm) = best
    # finer
    for dd in (np.arange(-4, 5, 1.0) if args.known_front is None else []):
        R = rot_y(deg + dd) @ Pm
        rnd.clear_meshes()
        rnd.add(v0.astype("f4"), col.astype("f4"), nrm0.astype("f4"), f if mirror > 0 else f[:, ::-1], 1.0)
        c = rnd.render(R, S * 0.9, S / 2, S / 2)[0]
        sil = (c[:, :, 3] > 0.5).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(sil)
        s_ = cv2.resize(sil[y:y + h, x:x + w].astype(float), (96, 96), interpolation=cv2.INTER_AREA)
        iou = float(np.minimum(s_, target).sum() / max(np.maximum(s_, target).sum(), 1e-6))
        ar = (w / h) / (bw / bh)
        if iou * min(ar, 1 / ar) > score:
            score, best_dd = iou * min(ar, 1 / ar), dd
    deg = deg + (best_dd if "best_dd" in dir() else 0)
    if mirror < 0:
        f = f[:, ::-1]
    A = rot_y(deg) @ Pm
    print(f"front: {name}, mirrored {mirror < 0}, turned {deg:.0f} deg; outline match {score:.3f}")
    v = v0 @ A.T
    # 2. size and place: the photo's box, in head units
    x0, x1 = v[:, 0].min(), v[:, 0].max()
    y0, y1 = v[:, 1].min(), v[:, 1].max()
    k = (bw / iod) / (x1 - x0)
    v = v * k
    v[:, 0] += (bx - M[0]) / iod - v[:, 0].min()
    v[:, 1] += (by - M[1]) / iod - v[:, 1].min()
    if args.match == 2:  # only the front half's lower edge brought to the photo's (the back keeps its own: a turban
        # covers the back of the head lower than its front edge); the top kept
        y_old = v[:, 1].copy()
        front_f = f[v[f][:, :, 2].mean(1) < v[:, 2].min() + 1.5]
        y_new = match_outline(v, front_f, alpha, M[0] - bx, M[1] - by, iod, bottom_only=True)
        zz = np.clip((v[:, 2].min() + 2.0 - v[:, 2]) / 1.0, 0, 1)
        v[:, 1] = y_old + zz * zz * (3 - 2 * zz) * (y_new - y_old)
        print("front's lower edge matched to the photo's: points moved by %.2f (median), %.2f (most), down + (head units)" % (
            np.median(np.abs(v[:, 1] - y_old)), np.abs(v[:, 1] - y_old).max()))
    elif args.match:
        y_old = v[:, 1].copy()
        v[:, 1] = match_outline(v, f, alpha, M[0] - bx, M[1] - by, iod)
        print("front outline matched to the photo's: points moved by %.2f (median), %.2f (most), down + (head units)" % (
            np.median(np.abs(v[:, 1] - y_old)), np.abs(v[:, 1] - y_old).max()))
    zd = v[:, 2].max() - v[:, 2].min()
    if args.depth > 0:
        zc = (v[:, 2].max() + v[:, 2].min()) / 2
        v[:, 2] = zc + (v[:, 2] - zc) * args.depth / zd
        zd = args.depth
    v[:, 2] += args.front - v[:, 2].min()
    if args.temple > 0:  # the side walls below the forehead start at the temples, not just behind the eyes (seen from
        # the front nothing changes: only depth moves)
        sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        t = sm((v[:, 1] + 0.6) / 1.0) * sm((np.abs(v[:, 0]) - 0.7) / 0.5)
        lo, hi = v[:, 2].min(), v[:, 2].max()
        v[:, 2] += args.temple * t * (1 - (v[:, 2] - lo) / (hi - lo))
    print("in eye distances: x %.2f..%.2f, y %.2f..%.2f, z %.2f..%.2f (front to back %.2f; height to width %.2f)" % (
        v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max(), v[:, 2].min(), v[:, 2].max(), zd,
        (v[:, 1].max() - v[:, 1].min()) / (v[:, 0].max() - v[:, 0].min())))
    if args.scale != 1.0:  # the whole turban a little smaller or bigger, round the head's middle (the feather's foot follows)
        v = skull_c + (v - skull_c) * args.scale
        print("scaled by %.2f round the head's middle" % args.scale)
    if args.clear_skull:  # the turban goes round the head: what lies inside the average head (live_hat hides it there:
        # holes) is pushed out to just beyond it, along the line from the head's middle
        q = (v - skull_c) / skull_r
        r = np.linalg.norm(q, axis=1)
        inside = r < args.clear_skull
        v[inside] = skull_c + q[inside] / r[inside, None] * args.clear_skull * skull_r
        print("pushed out of the head: %d of %d corners" % (int(inside.sum()), len(v)))
    nrm = vertex_normals(v, f)
    np.savez_compressed(os.path.join(args.out, "mesh.npz"), v=v.astype(np.float32), f=f.astype(np.int32), col=col.astype(np.float32))

    # 3. colours: the model's, brought to the photo's; the photo's own where it sees the turban
    F = 2  # (drawn at twice the size, then made smaller: smooth edges)
    px, size_w, size_h = args.px, int(round(6.8 * args.px)), int(round(4.4 * args.px))
    cx, cy = size_w / 2, 2.9 * args.px  # where the eyes' middle is drawn
    big = max(size_w, size_h) * F
    rnd = Renderer(big)
    sk_p, sk_f, sk_n = ellipsoid(skull_c, skull_r)
    # the photo seen from the front: which point of the model each photo pixel shows (for the photo's colours)
    rnd.add(v.astype("f4"), col.astype("f4"), nrm.astype("f4"), f, 1.0)
    pz = iod * F  # one photo pixel = one drawn pixel at this size
    ph, pw = photo.shape[:2]
    rf = Renderer(int(max(ph, pw) * 1.0) + 8)
    rf.add(v.astype("f4"), col.astype("f4"), nrm.astype("f4"), f, 1.0)
    front = rf.render(np.eye(3), iod, M[0] - bx, M[1] - by)  # photo crop coordinates
    fz = front[1][:ph, :pw, 2]
    fa = front[1][:ph, :pw, 3] > 0.5
    # colour match: model colours against the photo where both are sure
    fc = front[0][:ph, :pw, :3]  # model colour (RGB) seen from the front
    fn = front[2][:ph, :pw, :]
    sure = fa & (photo[:, :, 3] > 250) & (-fn[:, :, 2] > 0.6)
    pc = photo[:, :, 2::-1].astype(np.float32) / 255  # RGB
    if args.colour_match and sure.sum() > 500:  # (the same share of dark and light, in each Lab channel, as the photo where both see the turban)
        to_lab = lambda x: cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32)[None], cv2.COLOR_RGB2Lab)[0]
        ml, pl, allm = to_lab(fc[sure]), to_lab(pc[sure]), to_lab(col)
        qs = np.linspace(0, 100, 101)
        lab = np.stack([np.interp(allm[:, i], np.percentile(ml[:, i], qs), np.percentile(pl[:, i], qs)) for i in range(3)], 1)
        if args.match_floor > 0:  # (never darker than this share of the model's own lightness: the photo's deepest
            # shadows made the carved turban's shaded underside black, which a webcam below the head sees)
            lab[:, 0] = np.maximum(lab[:, 0], args.match_floor * allm[:, 0])
        col_m = cv2.cvtColor(lab.astype(np.float32)[None], cv2.COLOR_Lab2RGB)[0].clip(0, 1)
        print("model colours matched to the photo's: median Lab %s -> %s" % (np.median(ml, 0).round(1), np.median(pl, 0).round(1)))
    else:
        col_m = col
    if args.even:  # the two sides alike (TRELLIS keeps the photo's light: one side dark, the other bright): each side's
        # colour moved to the middle of both, fading to nothing towards the middle of the front and back
        lab = cv2.cvtColor(col_m.astype(np.float32)[None], cv2.COLOR_RGB2Lab)[0]
        sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        ml, mr = np.median(lab[v[:, 0] < -0.8], 0), np.median(lab[v[:, 0] > 0.8], 0)
        mt = (ml + mr) / 2
        wl, wr = sm((-v[:, 0] - 0.2) / 0.8), sm((v[:, 0] - 0.2) / 0.8)
        if args.even == 2:  # (lightness scaled, not shifted: a shift took the darker corners of the bright side to black)
            kl, kr = mt[0] / max(ml[0], 1e-3), mt[0] / max(mr[0], 1e-3)
            lab[:, 0] = lab[:, 0] * (1 + wl * (kl - 1) + wr * (kr - 1))
            lab[:, 1:] = lab[:, 1:] + wl[:, None] * (mt - ml)[1:] + wr[:, None] * (mt - mr)[1:]
        else:
            lab = lab + wl[:, None] * (mt - ml) + wr[:, None] * (mt - mr)
        col_m = cv2.cvtColor(lab.astype(np.float32)[None], cv2.COLOR_Lab2RGB)[0].clip(0, 1)
        print("sides evened: Lab %s and %s -> %s" % (ml.round(1), mr.round(1), mt.round(1)))
    if args.bake_photo:  # the photo's colours into the model's corners wherever the photo sees them (also where they
        # face up or sideways: the live drawing shows the photo itself only where they face the front)
        vx = (v[:, 0] * iod + M[0] - bx).astype(np.float32)
        vy = (v[:, 1] * iod + M[1] - by).astype(np.float32)
        nv, cols_ = len(v), 256
        grid = lambda a: np.pad(a, (0, (-nv) % cols_)).reshape(-1, cols_)  # (remap takes at most 32767 rows)

        def at(img, inter, border, value=0):
            out = cv2.remap(img, grid(vx), grid(vy), inter, borderMode=border, borderValue=value)
            return out.reshape(-1, *img.shape[2:])[:nv]
        zf = at(fz.astype(np.float32), cv2.INTER_NEAREST, cv2.BORDER_CONSTANT, 1e9)
        pa = at(photo[:, :, 3].astype(np.float32), cv2.INTER_LINEAR, cv2.BORDER_CONSTANT) / 255
        prgb = at(photo[:, :, :3].astype(np.float32), cv2.INTER_LINEAR, cv2.BORDER_REPLICATE)[:, ::-1] / 255
        wb = ((np.abs(v[:, 2] - zf) < 0.08) & (-nrm[:, 2] > -0.2)) * pa
        col_m = col_m * (1 - wb[:, None]) + prgb * wb[:, None]
        print("photo baked into %d of %d corners" % (int((wb > 0.5).sum()), len(v)))
    rnd.clear_meshes()
    rnd.add(v.astype("f4"), col_m.astype("f4"), nrm.astype("f4"), f, 1.0)
    rnd.add(sk_p, np.zeros_like(sk_p), sk_n, sk_f, 0.0)
    photo_f = photo.astype(np.float32)
    fe = cv2.imread(args.feather, cv2.IMREAD_UNCHANGED) if args.feather else None
    if fe is not None:  # the feather: a flat picture standing on the turban's front top, always facing the camera
        fj = json.load(open(args.feather_json))
        fbx, fby = fj["box"][:2]
        foot = np.array(fj["foot"], float)
        i0, j0 = int(round(foot[1] + by0 - by)), int(round(foot[0] + bx0 - bx))
        zz, ok = fz[max(i0 - 8, 0):i0 + 9, max(j0 - 8, 0):j0 + 9], fa[max(i0 - 8, 0):i0 + 9, max(j0 - 8, 0):j0 + 9]
        zf0 = float(np.median(zz[ok])) if ok.any() else float(v[:, 2].min())
        B = np.array([(bx0 + foot[0] - M[0]) / iod, (by0 + foot[1] - M[1]) / iod, zf0 - 0.08])
        zf = px * F / iod
        fimg = cv2.resize(fe, None, fx=zf, fy=zf, interpolation=cv2.INTER_AREA).astype(np.float32)
        foot_in = ((foot[0] - fbx) * zf, (foot[1] - fby) * zf)
        print("feather foot at", B.round(2), "(eye distances)")
    # for the live drawing (live_hat.Drawer draws the model in 3D each frame, as below): the model (BGR colours), the
    # photo, the model's depth as the photo sees it, the head, the feather and the cloth seen through holes on top
    sure_px = photo[:, :, 3] > 250  # (the cloth: the photo's usual colour of the turban's own hue)
    hsv = cv2.cvtColor(photo[:, :, :3], cv2.COLOR_BGR2HSV)[sure_px]
    pcs = photo[:, :, :3][sure_px].astype(np.float64) / 255
    main_hue = np.bincount(hsv[:, 0] // 10, minlength=18).argmax() * 10
    same = np.abs(hsv[:, 0].astype(int) - main_hue - 5) <= 15
    cloth = np.median(pcs[same] if same.sum() > 100 else pcs, 0)  # BGR
    hat3d = dict(v=v.astype(np.float32), f=f.astype(np.int32), n=nrm.astype(np.float32),
                 col=np.ascontiguousarray(col_m[:, ::-1]).astype(np.float32), photo=photo,
                 front=np.where(fa, fz, 1e6).astype(np.float32), pmap=np.float32([M[0] - bx, M[1] - by, iod]),
                 skull=np.float32([*skull_c, *skull_r]), cloth=np.float32(cloth),
                 cloth_y=np.float32(live_hat.CLOTH_Y * sk), photo_nod=np.float32(photo_nod))
    if fe is not None:
        hat3d.update(feather=fe, feather_foot=B.astype(np.float32),
                     feather_box=np.float32([fe.shape[1] / iod, fe.shape[0] / iod, (foot[0] - fbx) / iod, (foot[1] - fby) / iod]))
    np.savez_compressed(os.path.join(args.out, "hat3d.npz"), **hat3d)
    print("wrote hat3d.npz: %d corners, feather %s, cloth BGR %s" % (len(v), None if fe is None else fe.shape, np.round(cloth, 2)))
    json.dump(dict(source=os.path.basename(args.mesh), front=dict(axes=name, mirrored=bool(mirror < 0), turned=float(deg)),
                   outline_match=score, box_iod=[float(v[:, i].min()) for i in range(3)] + [float(v[:, i].max()) for i in range(3)],
                   skull=dict(centre=skull_c.tolist(), radii=skull_r.tolist()), unit=args.unit,
                   unit_px=float(iod), eye_distance_px=float(eye_iod), photo_nod=photo_nod, outline_matched=bool(args.match)),
              open(os.path.join(args.out, "hat.json"), "w"), indent=1)
    if not args.views:
        return
    turns = np.arange(-180.0, 180.0, args.step)
    nods = np.array([float(x) for x in args.nods.split(",")])
    pics, anchors = [], []
    for ndeg, tdeg in [(a_, b_) for a_ in nods for b_ in turns]:
        Rv = rot_x(ndeg) @ rot_y(tdeg)
        c, p, n = rnd.render(Rv, px * F, cx * F, cy * F)
        c, p, n = c[:size_h * F, :size_w * F], p[:size_h * F, :size_w * F], n[:size_h * F, :size_w * F]
        a = c[:, :, 3]
        # the photo's pixel for every drawn point (where the photo sees that point, and it faces the front)
        mx = (p[:, :, 0] * iod + M[0] - bx).astype(np.float32)
        my = (p[:, :, 1] * iod + M[1] - by).astype(np.float32)
        seen_z = cv2.remap(fz.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1e9)
        seen = (np.abs(p[:, :, 2] - seen_z) < 0.06) & (a > 0.5)
        facing = np.clip((-n[:, :, 2] - 0.1) / 0.45, 0, 1)
        pa = cv2.remap(photo_f[:, :, 3], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) / 255
        wph = seen * facing * pa
        prgb = cv2.remap(photo_f[:, :, :3], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # BGR
        mrgb = c[:, :, 2::-1] * 255  # BGR
        rgb = prgb * wph[..., None] + mrgb * (1 - wph[..., None])
        if fe is not None:
            Bp = Rv @ B
            ox, oy = cx * F + px * F * Bp[0] - foot_in[0], cy * F + px * F * Bp[1] - foot_in[1]
            lay = cv2.warpAffine(fimg, np.float32([[1, 0, ox], [0, 1, oy]]), (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR)
            drawn = np.abs(n).sum(2) > 0.5
            zrot = Rv[2, 0] * p[:, :, 0] + Rv[2, 1] * p[:, :, 1] + Rv[2, 2] * p[:, :, 2]
            vis = (~drawn | (zrot > Bp[2])).astype(np.float32)
            fa_ = lay[:, :, 3] / 255 * vis
            rgb = lay[:, :, :3] * fa_[..., None] + rgb * (1 - fa_[..., None])
            a = fa_ + a * (1 - fa_)
        # light: a little shading from above-front, as in the photo (the model's colours carry no shading of their own)
        out = np.dstack([rgb, a * 255])
        out = cv2.resize(out, (size_w, size_h), interpolation=cv2.INTER_AREA)
        al = out[:, :, 3:4] / 255
        pre = np.dstack([out[:, :, :3] * al, out[:, :, 3:4]])  # premultiplied
        pics.append(np.clip(np.round(pre), 0, 255).astype(np.uint8))
        anchors.append((cx, cy))
    pics = np.stack(pics).reshape(len(nods), len(turns), *pics[0].shape)
    anchors = np.array(anchors).reshape(len(nods), len(turns), 2)
    np.savez_compressed(os.path.join(args.out, "views.npz"), turns=turns, nods=nods, pictures=pics, anchors=anchors,
                        px=np.float32(px), premultiplied=np.uint8(1))
    # a sheet of every 30 degrees, on grey
    tiles = []
    k0 = int(np.argmin(np.abs(nods)))
    for i in range(0, len(turns), max(int(30 / args.step), 1)):
        pm = pics[k0, i].astype(np.float32)
        t = np.clip(pm[:, :, :3] + 128 * (1 - pm[:, :, 3:4] / 255), 0, 255).astype(np.uint8)
        cv2.putText(t, "%d" % turns[i], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.drawMarker(t, (int(cx), int(cy)), (0, 255, 255), cv2.MARKER_CROSS, 10, 1)
        tiles.append(t)
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    rows = [r if r.shape[1] == rows[0].shape[1] else np.hstack([r, np.full((r.shape[0], rows[0].shape[1] - r.shape[1], 3), 128, np.uint8)]) for r in rows]
    cv2.imwrite(os.path.join(args.out, "sheet.jpg"), np.vstack(rows), [1, 90])
    print("wrote", len(turns), "views", pics.shape)


if __name__ == "__main__":
    main()
