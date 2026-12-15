"""The turning test: live keys (the robe's pictures, its network, the 3D light and the turban, built the way
live_server.py builds them) on clips of people who turn (data/test_people/turns.json: tests only, never training),
measured per angle of the person's turn.

    python turn_test.py <out dir> --key "<label>=<live key or folder>" [--key ...] [--only a,b] [--max 400]
                        [--clips <list.json>] [--code <folder>]
<live key or folder>: a key of live_server.py (robe13, robe14, ...: its pictures, network, 3D light and headdress), or
"<puppet folder>[@<network>][+hat:<hat folder>]" for a version not in the live server (AI robe with the 3D light);
<network>: a folder with net.pt (and net_fp16.engine) or a checkpoint file.
--code: a folder with versions of the live code files (live_puppet.py, ...) used instead of RTV's: changes not live yet.

Every frame goes into a bin by the body's turn (0 = facing the camera, 180 = the back to it; the body model's, as the
live robe uses it): facing (below 30 degrees), half-turned (30-60), side (60-120), back (120 and more).
Measures per frame (means per bin over all clips' frames, and per clip). Lower is better for all but the *_body,
*_cam and *_head ones (those say how much the person, the camera or the real head move, for comparison):
  holes    the body left uncovered: wall painted where the robe does not reach (% of the person)    (as net_compare.py)
  own      own clothes still seen where the robe should cover (% of that zone)                      (as net_compare.py)
  edge     how much the robe's outline shakes: |a(t) - (a(t-1) + a(t+1)) / 2| over the frame, divided by the outline's
           length, as % of the torso's length (an outline moving smoothly gives 0); edge_body: the same for the
           person's own outline
  jump     how much the robe's pattern jumps between frames: the robe against the previous frame moved along with the
           person (optical flow of the camera frames, checked both ways), mean colour difference (0-255) after a light
           blur and allowing 1 pixel of shift at half size (so the camera grain and tiny shifts do not count);
           jump_cam: the same for the camera frames
  double   how different the robe pictures are where the drawing mixes two of them (a doubled pattern): colour
           difference (0-255) times the mixing share, mean over the robe's trunk; mixed: the trunk's share drawn
           from two pictures (%)
  stretch  sleeves drawn with their picture stretched: the share of the robe (%) where the lilac sleeve on top is drawn
           from its picture stretched more than 1.8 times its natural size in some direction (a bent elbow's fan: a
           bright blob); not the row where its picture is mirrored, not the over-sleeve (its plain velvet near the
           armpit is widened over the person's own sleeve: no stripes)
  The head: the parser's head and hair above the shoulders' line (long hair down the back does not count).
  t_shake  the turban's shake: |c(t) - (c(t-1) + c(t+1)) / 2| of its middle, % of the head's width; t_shake_head: the
           same for the real head
  t_size   the turban's width change from the previous frame (%)
  t_size_err   the turban's size wrong: |ln((turban width / head width) / the same when facing)| x 100 (facing: the
           median of the clip's facing frames, or of all clips' when the clip has fewer than 15)
  t_height_err the turban's height wrong: how far down it reaches below the head's top, in % of the head's width,
           against the same when facing
  t_off    the turban's middle away from the head's middle, sideways (% of the head's width)
  t_miss   frames with a head but no turban (%)
  robe_missing frames with a person but no robe (%; only in the "all" rows and per clip: such frames have no turn)
Writes <out>/results.json, <out>/<clip>.mp4 (camera | each key, 25 frames a second, H.264) and <out>/index.html (the
tables, the videos and each clip's worst moments). A repeat run gives the same numbers to the page's 2 decimals (the
GPU rounds a few pixels differently from run to run: up to about 0.01 in single frames)."""
import argparse, html, json, math, os, subprocess, sys
os.environ.setdefault("PYOPENGL_PLATFORM", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "3")
import cv2, numpy as np

P = "/home/user/projects/VTON-advanced"
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--key", action="append", required=True)
ap.add_argument("--clips", default=P + "/data/test_people/turns.json"); ap.add_argument("--only", default="")
ap.add_argument("--max", type=int, default=400); ap.add_argument("--code", default="")
args = ap.parse_args(); out = os.path.abspath(args.out); os.makedirs(out, exist_ok=True)
clips_file = os.path.abspath(args.clips)
raw = []
for k in args.key:  # (paths made whole before the working folder changes)
    label, rest = k.split("=", 1)
    rest, _, hat = rest.partition("+hat:")
    folder, _, net = rest.partition("@")
    raw.append((label, rest, os.path.abspath(folder), os.path.abspath(net) if net else "", os.path.abspath(hat) if hat else ""))
sys.path.insert(0, P + "/RTV"); sys.path.insert(1, P + "/gen/tools")
if args.code:
    sys.path.insert(0, os.path.abspath(args.code))
os.chdir(P + "/RTV")
import torch; torch.set_num_threads(3); cv2.setNumThreads(3)
import live_puppet as lp, live_ai as la, live_hat, live_parser
import live_server as ls  # (its garment tables only)
print("live code:", os.path.dirname(os.path.abspath(lp.__file__)), flush=True)
import puppet_people as pp
from SMPL.smpl_regressor import SMPL_Regressor
from concurrent.futures import Future

BINS = (("facing", 0, 30), ("half-turned", 30, 60), ("side", 60, 120), ("back", 120, 181))
BIN_NAMES = [b[0] for b in BINS]
Q = ("holes", "own", "edge", "edge_body", "jump", "jump_cam", "double", "mixed", "stretch", "t_shake", "t_shake_head", "t_size",
     "t_size_err", "t_height_err", "t_off", "t_miss")
W, H = 576, 1024
HW, HH = W // 2, H // 2  # (the parser's masks, the flow, the jumps)
FPS = 25


def bin_of(turn):
    a = abs((float(turn) + 180) % 360 - 180)
    return next(b[0] for b in BINS if b[1] <= a < b[2])


class SyncPool:
    def submit(self, fn, *a):
        f = Future()
        try:
            f.set_result(fn(*a))
        except Exception as e:
            f.set_exception(e)
        return f


specs = []
names = {g[0]: g for g in ls.CATALOG}
for label, rest, folder, net, hat in raw:
    if rest in names and not hat:  # a live key: as live_server.py builds it
        specs.append(dict(label=label, folder=os.path.join(ls.PUPPET_DIR, names[rest][2]), ai=rest in ls.AI_GARMENTS,
                          depth=rest in ls.DEPTH_GARMENTS,
                          net=os.path.join(ls.ROOT, "assets", ls.AI_NETS[rest]) if rest in ls.AI_NETS else "",
                          hat=os.path.join(ls.ROOT, "assets", "hats", ls.HATS[rest]) if rest in ls.HATS else ""))
    else:
        specs.append(dict(label=label, folder=folder, ai=True, depth=True, net=net, hat=hat))


def keep_hat(live):
    """The headdress's blend, keeping what it put on the frame (its picture and place) for the measures."""
    def blend(frame, got, masks, fit=None):
        live.hat_got = got
        return live_hat.Hat.blend(frame, got, masks, fit)
    return blend


body, parser = SMPL_Regressor(use_bev=True, fix_body=True), live_parser.Parser()
keys = {}
for s in specs:
    kind, extra = lp.LivePuppet, {}
    if s["ai"]:
        kind = la.make(lp.LivePuppet, depth=s["depth"])
        if s["net"]:
            extra = dict(weights=s["net"], engine=None) if os.path.isfile(s["net"]) else \
                dict(weights=os.path.join(s["net"], "net.pt"), engine=os.path.join(s["net"], "net_fp16.engine"))
    if s["hat"]:
        kind = live_hat.make(kind, s["hat"])
    live = kind(s["folder"], body, parser, W, H, **extra)
    live.warm_up(np.zeros((H, W, 3), np.uint8)); live.pool = SyncPool()
    live.hat_got = None
    if s["hat"]:
        live.hat.blend = keep_hat(live)
    keys[s["label"]] = live
    print(s["label"], "| pictures", s["folder"], "| network", s["net"] or "key 8's", "| turban", s["hat"] or "none", flush=True)


def spread(mask, scale):
    """(middle x, middle y, width, area, top, bottom) of a mask's pixels in frame pixels (across: the 10-90
    percentiles; top and bottom: the 5 and 95 percentiles), or None."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return None
    x10, x90 = np.percentile(xs, [10, 90])
    y5, y95 = np.percentile(ys, [5, 95])
    return (float((x10 + x90) / 2 * scale), float(np.median(ys) * scale), float(max(x90 - x10, 1) * scale),
            float(len(xs) * scale * scale), float(y5 * scale), float(y95 * scale))


def doubled(live, fit, alpha):
    """(double, mixed %) of the robe's trunk: where its drawing mixes pictures, how different they are there."""
    trunk = next((p for p in fit.get("parts", ()) if p["kind"] == "trunk"), None)
    if trunk is None:
        return None
    tex = trunk["tex"]
    if len(tex) < 2:
        return 0.0, 0.0
    g = live.garment
    x, y = np.round(trunk["xy"][:, 0]).astype(int), np.round(trunk["xy"][:, 1]).astype(int)
    seen = (x >= 0) & (y >= 0) & (x < alpha.shape[1]) & (y < alpha.shape[0])
    seen[seen] = alpha[y[seen], x[seen]] > 128
    if seen.sum() < 20:
        return None
    cols, ws = [], []
    for layer, uv, wt in tex:
        pic = g.parts["trunk"] if layer < 0 else g.view_pictures[int(layer)]
        ph, pw = pic.shape[:2]
        px = np.clip((uv[seen, 0] * pw).astype(int), 0, pw - 1)
        py = np.clip((uv[seen, 1] * ph).astype(int), 0, ph - 1)
        c = pic[py, px].astype(np.float32)
        cols.append(c[:, :3] * (c[:, 3:4] / 255))  # (as the drawing mixes them: colour times alpha)
        ws.append(np.broadcast_to(np.asarray(wt, np.float32), (len(x),))[seen])
    diff, mix = np.zeros(int(seen.sum()), np.float32), np.zeros(int(seen.sum()), np.float32)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            share = 2 * ws[i] * ws[j]
            diff += share * np.abs(cols[i] - cols[j]).mean(1)
            mix += share
    return float(diff.mean()), float((mix > 0.1).mean() * 100)


STRETCH = 1.8


def stretched(live, fit, alpha):
    """% of the robe where the lilac sleeve on top is drawn from its picture stretched more than STRETCH times its
    natural size (the sleeves' scale, as the placer sets it) in some direction."""
    g = live.garment
    s0 = math.sqrt(max(fit["kx"], 0.8 * fit["ky"]) * fit["ky"])
    top = np.zeros((alpha.shape[0] // 2, alpha.shape[1] // 2), np.uint8)  # 1 trunk, 2 sleeve, 3 sleeve stretched
    for part in fit.get("parts", ()):
        xy = np.asarray(part["xy"], np.float64).reshape(-1, 2)
        faces = np.asarray(part["faces"])
        if not len(faces):
            continue
        tri = list(np.round(xy[faces] * 0.5 * 16).astype(np.int32))  # (half size, 4 bits below the pixel)
        if not part["kind"].startswith("low_") or part["kind"] not in g.parts:  # (the lilac sleeves only: the
            # over-sleeve's plain velvet near the armpit is widened over the person's own sleeve, which shows no stripes)
            cv2.fillPoly(top, tri, 1, cv2.LINE_8, 4)
            continue
        pic = g.parts[part["kind"]]
        ph, pw = pic.shape[:2]
        tex = np.asarray(part["uv"], np.float64).reshape(-1, 2) * [pw, ph] - 0.5
        A, T = xy[faces], tex[faces]
        dA = np.stack([A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]], 2)
        dT = np.stack([T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]], 2)
        det = np.linalg.det(dT)
        edge = np.maximum.reduce([np.hypot(*(T[:, a] - T[:, b]).T) for a, b in ((0, 1), (1, 2), (2, 0))])
        ok = np.abs(det) > 0.1 * edge ** 2  # (not a picture fold: the row where a sleeve's picture is mirrored)
        J = np.zeros_like(dA)
        J[ok] = dA[ok] @ np.linalg.inv(dT[ok])
        s1 = np.linalg.svd(J, compute_uv=False)[:, 0] / s0
        c = T.mean(1)
        solid = ok & (pic[np.clip(c[:, 1].astype(int), 0, ph - 1), np.clip(c[:, 0].astype(int), 0, pw - 1), 3] > 128)
        for value, sel in ((2, solid & (s1 <= STRETCH)), (3, solid & (s1 > STRETCH))):
            if sel.any():
                cv2.fillPoly(top, [tri[i] for i in np.nonzero(sel)[0]], value, cv2.LINE_8, 4)
    robe = cv2.resize(alpha, (top.shape[1], top.shape[0]), interpolation=cv2.INTER_AREA) > 128
    return float((robe & (top == 3)).sum() / max(int(robe.sum()), 1) * 100)


def jumped(cur, before, region):
    """Mean over region of the colour difference between cur and before (both half size, BGR uint8), after a light
    blur and taking the smallest difference within 1 pixel of shift."""
    a = cv2.GaussianBlur(cur, (0, 0), 1.0).astype(np.int16)
    b = cv2.GaussianBlur(before, (0, 0), 1.0).astype(np.int16)
    least = None
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            d = np.abs(a - np.roll(b, (dy, dx), (0, 1))).mean(-1)
            least = d if least is None else np.minimum(least, d)
    return float(least[region].mean())


def step(live, f, t, n):
    hints = live.hints(f, 2 if n == 0 else 0)
    masks = live.see(f)
    live.hat_got = None
    drawn = live.draw(f, hints, masks, t)
    res = live.compose(f, drawn, masks)
    person_h = masks["background"] < 110  # (half size)
    head = masks["head"] > 128
    pts = masks.get("points")  # (the joints, put there by draw)
    if pts is not None:  # (only above the shoulders' line: not long hair down the back)
        head = head.copy()
        head[max(int((pts["l_shoulder"][1] + pts["r_shoulder"][1]) / 4), 0):] = False
    r = dict(robe=drawn is not None, person=float(person_h.sum()), head=spread(head, 2.0))
    hat_full = np.zeros((H, W), np.uint8)
    got = live.hat_got
    if got is not None:
        pic, x0, y0 = got
        a = pic[:, :, 3]
        x1, y1 = min(x0 + a.shape[1], W), min(y0 + a.shape[0], H)
        if x1 > max(x0, 0) and y1 > max(y0, 0):
            hat_full[max(y0, 0):y1, max(x0, 0):x1] = a[max(-y0, 0):y1 - y0, max(-x0, 0):x1 - x0]
        r["hat"] = spread(hat_full > 60, 1.0)
        last = live.hat.pose.last
        r["face_seen"] = bool(last[4]) if last is not None else None  # (placed by the face, or by the ears and shoulders)
    r["hat_half"] = cv2.resize(hat_full, (HW, HH), interpolation=cv2.INTER_AREA)
    r["p4"] = cv2.resize(person_h.astype(np.uint8) * 255, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    if drawn is None:
        return res, r
    robe, m, fit = drawn
    a = robe[..., 3] > 128
    top = m["on_top"] > 128
    hatm = hat_full > 30
    person = cv2.resize(person_h.astype(np.uint8), (W, H)) > 0
    painted = np.abs(res.astype(np.int16) - f).max(-1) > 25
    holes = painted & ~a & ~top & (robe[..., 3] < 60) & ~hatm
    hide = (m["hide"] > 100) & ~top & ~hatm
    hem = fit["centre"][-1, 1]; hide[int(max(hem - 0.1 * fit["tl"], 0)):] = False
    own = hide & ~a & ~painted
    r.update(turn=float(fit["turn"]), tl=float(fit["tl"]), holes=holes.sum() / max(person.sum(), 1) * 100,
             own=own.sum() / max(hide.sum(), 1) * 100,
             a4=cv2.resize(robe[..., 3], (W // 4, H // 4), interpolation=cv2.INTER_AREA),
             a_half=cv2.resize(robe[..., 3], (HW, HH), interpolation=cv2.INTER_AREA),
             top_half=cv2.resize(m["on_top"], (HW, HH), interpolation=cv2.INTER_AREA))
    d = doubled(live, fit, robe[..., 3])
    if d is not None:
        r["double"], r["mixed"] = d
    r["stretch"] = stretched(live, fit, robe[..., 3])
    return res, r


def label_of(im, text, sub=""):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 50 if sub else 30), (0, 0, 0), -1)
    cv2.putText(im, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if sub:
        cv2.putText(im, sub, (6, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return im


def write_video(path, n, frame_at):
    first = frame_at(0)
    h, w = first.shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write((first if i == 0 else frame_at(i)).tobytes())
    p.stdin.close()
    p.wait()


def later(recs, has_hat):
    """The measures that need the next frame too: edge, edge_body, t_shake, t_shake_head, t_size, t_off, t_miss."""
    for i in range(len(recs)):
        r = recs[i]
        a, c = (recs[i - 1] if i > 0 else None), (recs[i + 1] if i + 1 < len(recs) else None)
        if a is not None and c is not None:
            if a["robe"] and r["robe"] and c["robe"]:
                A = [x["a4"].astype(np.float32) / 255 for x in (a, r, c)]
                gy, gx = np.gradient(A[1])
                per = float(np.hypot(gx, gy).sum())
                if per > 5:
                    r["edge"] = float(np.abs(A[1] - (A[0] + A[2]) / 2).sum() / per * 4 / r["tl"] * 100)
                B = [x["p4"].astype(np.float32) / 255 for x in (a, r, c)]
                gy, gx = np.gradient(B[1])
                per = float(np.hypot(gx, gy).sum())
                if per > 5:
                    r["edge_body"] = float(np.abs(B[1] - (B[0] + B[2]) / 2).sum() / per * 4 / r["tl"] * 100)
            if r.get("head"):
                hw = r["head"][2]
                if a.get("hat") and r.get("hat") and c.get("hat"):
                    m = [np.array(x["hat"][:2]) for x in (a, r, c)]
                    r["t_shake"] = float(np.linalg.norm(m[1] - (m[0] + m[2]) / 2) / hw * 100)
                if a.get("head") and c.get("head"):
                    m = [np.array(x["head"][:2]) for x in (a, r, c)]
                    r["t_shake_head"] = float(np.linalg.norm(m[1] - (m[0] + m[2]) / 2) / hw * 100)
        if a is not None and a.get("hat") and r.get("hat"):
            r["t_size"] = float(abs(math.log(r["hat"][2] / a["hat"][2])) * 100)
        if r.get("hat") and r.get("head"):
            r["t_off"] = float(abs(r["hat"][0] - r["head"][0]) / r["head"][2] * 100)
            r["t_ratio"] = r["hat"][2] / r["head"][2]  # (turban width / head width)
            r["t_drop"] = (r["hat"][5] - r["head"][4]) / r["head"][2]  # (how far down it reaches below the head's top)
        if has_hat and r.get("head") and r["head"][3] > 600:
            r["t_miss"] = 0.0 if r.get("hat") else 100.0


def means(rows, q):
    v = [r[q] for r in rows if r.get(q) is not None and np.isfinite(r[q])]
    return (float(np.mean(v)) if v else None), len(v)


def worst(recs, q, n=2, gap=FPS):
    """The n frames with the largest q, at least gap frames apart."""
    order = sorted((i for i, r in enumerate(recs) if r.get(q) is not None), key=lambda i: -recs[i][q])
    got = []
    for i in order:
        if all(abs(i - j) >= gap for j in got):
            got.append(i)
        if len(got) == n:
            break
    return got


clips = [c for c in json.load(open(clips_file)) if not args.only or c["name"] in args.only.split(",")]
recs = {}  # clip -> key -> frames
for c in clips:
    fs = list(pp.frames_of(c))[:args.max]
    # the camera frames' optical flow, both ways (the same for every key)
    gray = [cv2.cvtColor(cv2.resize(f, (HW, HH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for _, f in fs]
    cam_half = [cv2.resize(f, (HW, HH), interpolation=cv2.INTER_AREA) for _, f in fs]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gy, gx = np.mgrid[0:HH, 0:HW].astype(np.float32)
    back = [None]
    for i in range(1, len(fs)):
        fb = dis.calc(gray[i], gray[i - 1], None)  # where each pixel of frame i was in frame i-1
        ff = dis.calc(gray[i - 1], gray[i], None)
        mx, my = gx + fb[..., 0], gy + fb[..., 1]
        ffw = cv2.remap(ff, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err = np.hypot(fb[..., 0] + ffw[..., 0], fb[..., 1] + ffw[..., 1])
        good = (err < 0.5 + 0.05 * (np.hypot(fb[..., 0], fb[..., 1]) + np.hypot(ffw[..., 0], ffw[..., 1])))
        good &= (mx >= 1) & (mx <= HW - 2) & (my >= 1) & (my <= HH - 2)
        back.append((mx, my, good))
    recs[c["name"]], jpgs = {}, {}
    for name, live in keys.items():
        live.robe.rng = np.random.default_rng(0)
        rs, js, prev = [], [], None
        for i, (t, f) in enumerate(fs):
            res, r = step(live, f, t, i)
            oh = cv2.resize(res, (HW, HH), interpolation=cv2.INTER_AREA)
            if r["robe"] and prev is not None:
                mx, my, good = back[i]
                wo = cv2.remap(prev["out"], mx, my, cv2.INTER_LINEAR)
                wa = cv2.remap(prev["a"], mx, my, cv2.INTER_LINEAR)
                wh = cv2.remap(prev["hat"], mx, my, cv2.INTER_LINEAR)
                wc = cv2.remap(cam_half[i - 1], mx, my, cv2.INTER_LINEAR)
                hat_near = cv2.dilate(r["hat_half"], np.ones((9, 9), np.uint8)) > 20
                region = good & (r["a_half"] > 200) & (wa > 200) & (r["top_half"] < 60) & ~hat_near & (wh < 20)
                region = cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # (1 px away from its edges)
                if region.sum() > 300:
                    r["jump"] = jumped(oh, wo, region)
                    r["jump_cam"] = jumped(cam_half[i], wc, region)
            prev = dict(out=oh, a=r["a_half"], hat=r["hat_half"]) if r["robe"] else None
            sub = f"{t:4.1f}s  turn {abs(r['turn']):3.0f}  {bin_of(r['turn'])}" if r["robe"] else f"{t:4.1f}s  no robe"
            js.append(cv2.imencode(".jpg", label_of(cv2.resize(res, (432, 768), interpolation=cv2.INTER_AREA), name, sub), [1, 90])[1])
            for k in ("a_half", "top_half", "hat_half"):  # (a4 and p4 stay for later())
                r.pop(k, None)
            r["t"], r["bin"] = round(t, 2), (bin_of(r["turn"]) if r["robe"] else None)
            rs.append(r)
        later(rs, getattr(live, "hat", None) is not None)
        for r in rs:
            r.pop("a4", None); r.pop("p4", None)
        recs[c["name"]][name], jpgs[name] = rs, js
        print(f"{c['name']:>18} {name:>8}: done, {len(rs)} frames", flush=True)
    cam = [label_of(cv2.resize(f, (432, 768), interpolation=cv2.INTER_AREA), "camera", f"{t:4.1f}s") for t, f in fs]
    write_video(f"{out}/{c['name']}.mp4", len(fs), lambda i: np.hstack([cam[i]] + [cv2.imdecode(jpgs[k][i], cv2.IMREAD_COLOR) for k in keys]))

# the turban's size and height against the same when facing: per clip (15 facing frames or more), else all clips'
facing_all = [r for cl in recs.values() for rs in cl.values() for r in rs if r["bin"] == "facing" and r.get("t_ratio") is not None]
for cname, cl in recs.items():
    for name, rs in cl.items():
        own_facing = [r for r in rs if r["bin"] == "facing" and r.get("t_ratio") is not None]
        ref = own_facing if len(own_facing) >= 15 else facing_all
        if not ref:
            continue
        ratio0, drop0 = float(np.median([r["t_ratio"] for r in ref])), float(np.median([r["t_drop"] for r in ref]))
        for r in rs:
            if r.get("t_ratio") is not None:
                r["t_size_err"] = float(abs(math.log(r["t_ratio"] / ratio0)) * 100)
                r["t_height_err"] = float(abs(r["t_drop"] - drop0) * 100)

# per clip: means, worst moments
WORST = ("holes", "jump", "edge", "stretch", "t_shake", "t_size_err", "t_off")
data = {}
for cname, cl in recs.items():
    summ = {}
    for name, rs in cl.items():
        s = {q: means(rs, q)[0] for q in Q}
        with_person = [r for r in rs if r["person"] > 2000]
        s["robe_missing"] = float(np.mean([0.0 if r["robe"] else 100.0 for r in with_person])) if with_person else None
        s["frames"] = len(rs)
        s["bins"] = {b: sum(1 for r in rs if r["bin"] == b) for b in BIN_NAMES}
        s["worst"] = {q: [dict(frame=i, t=rs[i]["t"], video_t=round(i / FPS, 2), value=round(rs[i][q], 2), bin=rs[i]["bin"])
                          for i in worst(rs, q)] for q in WORST}
        summ[name] = s
        print(f"{cname:>18} {name:>8}: " + "  ".join(f"{q} {s[q]:.2f}" for q in Q + ("robe_missing",) if s[q] is not None) +
              f"  frames {len(rs)}  bins {s['bins']}", flush=True)
    data[cname] = dict(summary=summ, frames={k: [{q: (round(v, 3) if isinstance(v, float) else v) for q, v in r.items()}
                                                  for r in rs] for k, rs in cl.items()})

# all clips together, per bin
table = {}
for name in keys:
    rs = [r for cl in recs.values() for r in cl[name]]
    table[name] = {}
    for b in BIN_NAMES + ["all"]:
        rows = rs if b == "all" else [r for r in rs if r["bin"] == b]
        table[name][b] = dict(frames=len([r for r in rows if r["robe"]]), **{q: means(rows, q)[0] for q in Q})
    with_person = [r for r in rs if r["person"] > 2000]
    table[name]["all"]["robe_missing"] = float(np.mean([0.0 if r["robe"] else 100.0 for r in with_person])) if with_person else None
json.dump(dict(keys={s["label"]: {k: v for k, v in s.items() if k != "label"} for s in specs}, clips_file=clips_file,
               table=table, clips=data), open(f"{out}/results.json", "w"), indent=1)
for name in table:
    for b, v in table[name].items():
        print(f"TABLE {name:>8} {b:>12}: frames {v['frames']:4d}  " + "  ".join(f"{q} {v[q]:.2f}" for q in Q + ("robe_missing",)
                                                                           if v.get(q) is not None), flush=True)

# the page
COLS = [("holes", "body not covered", "%"), ("own", "own clothes seen", "%"), ("edge", "robe edge shakes", "%"),
        ("jump", "pattern jumps", ""), ("double", "pattern doubled", ""), ("stretch", "sleeve stretched", "%"),
        ("robe_missing", "robe missing", "%"),
        ("t_shake", "turban shakes", "%"), ("t_size", "turban size jumps", "%"), ("t_size_err", "turban size wrong", "%"),
        ("t_height_err", "turban height wrong", "%"), ("t_off", "turban off the head", "%"), ("t_miss", "turban missing", "%")]
fmt = lambda v, d=2: "" if v is None else f"{v:.{d}f}"
best = {}
for b in BIN_NAMES + ["all"]:
    for q, _, _ in COLS:
        v = [table[n][b].get(q) for n in table if table[n][b].get(q) is not None]
        best[b, q] = min(v) if v else None
e = html.escape
rows = []
for b in BIN_NAMES + ["all"]:
    for k, name in enumerate(table):
        v = table[name][b]
        cells = "".join(f"<td{' class=best' if v.get(q) is not None and len(table) > 1 and abs(v[q] - best[b, q]) < 1e-9 else ''}>"
                        f"{fmt(v.get(q))}</td>" for q, _, _ in COLS)
        rows.append(f"<tr{' class=first' if k == 0 else ''}><th>{e(b) if k == 0 else ''}</th><td class=key>{e(name)}</td><td>{v['frames']}</td>{cells}</tr>")
head = "".join(f"<th>{e(t)}{(' (' + u + ')') if u else ''}</th>" for _, t, u in COLS)
NAMES = dict(holes="biggest hole", jump="biggest pattern jump", edge="robe edge shakes most", stretch="sleeve stretched most",
             t_shake="turban shakes most",
             t_size_err="turban size most wrong", t_off="turban farthest off the head")
parts = []
for cname, d in data.items():
    links = []
    for name, s in d["summary"].items():
        items = []
        for q, ws in s["worst"].items():
            for w_ in ws:
                items.append(f"<a href=# data-v='{e(cname)}' data-t='{w_['video_t']}'>{NAMES[q]} {w_['value']:.1f} at {w_['t']:.1f} s"
                             f"{(' (' + w_['bin'] + ')') if w_['bin'] else ''}</a>")
        links.append(f"<p><b>{e(name)}</b>: " + " · ".join(items) + "</p>")
    small = "".join(f"<tr><td class=key>{e(n)}</td><td>{s['frames']}</td>" + "".join(f"<td>{fmt(s.get(q))}</td>" for q, _, _ in COLS)
                    + "</tr>" for n, s in d["summary"].items())
    bins = ", ".join(f"{b} {n}" for b, n in next(iter(d["summary"].values()))["bins"].items())
    parts.append(f"<section><h2>{e(cname)}</h2><p class=note>frames per turn: {e(bins)}</p>"
                 f"<video id='{e(cname)}' src='{e(cname)}.mp4' controls preload=metadata muted playsinline></video>"
                 f"<div class=wide><table><tr><th>key</th><th>frames</th>{head}</tr>{small}</table></div>{''.join(links)}</section>")
page = f"""<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Turning test</title><style>
body{{font:15px/1.45 system-ui,sans-serif;margin:16px;background:#111;color:#eee}} h1{{font-size:22px}} h2{{font-size:18px;margin-top:28px}}
table{{border-collapse:collapse;margin:8px 0}} td,th{{border:1px solid #444;padding:3px 7px;text-align:right}} th{{background:#222}}
td.key{{text-align:left}} td.best{{background:#1f4d2a}} tr.first td,tr.first th{{border-top:2px solid #999}} .wide{{overflow-x:auto}}
video{{width:100%;max-width:1296px;display:block;background:#000}} a{{color:#7cc4ff}} .note{{color:#aaa}} ul{{margin:4px 0}}
</style></head><body>
<h1>Turning test: how the robe and the turban hold when a person turns</h1>
<p>{len(data)} clips of people who turn (tests only, never used for training). Every frame is sorted by how far the person's
body is turned from the camera: facing (under 30°), half-turned (30–60°), side (60–120°), back (120° and more).
<b>Lower is better in every column.</b> Green: the best key in that row group.</p>
<div class=wide><table><tr><th>turn</th><th>key</th><th>frames</th>{head}</tr>{''.join(rows)}</table></div>
<details><summary>What the columns mean</summary><ul>
<li><b>body not covered</b>: the part of the person the robe leaves uncovered (filled with the wall), % of the person.</li>
<li><b>own clothes seen</b>: the person's own clothes still visible where the robe should cover them, %.</li>
<li><b>robe edge shakes</b>: how much the robe's outline jumps back and forth between frames, % of the body's length (0 = it moves smoothly).</li>
<li><b>pattern jumps</b>: how much the robe's pattern changes between frames beyond the person's own movement (colour difference, 0–255; camera grain and 1-pixel shifts do not count).</li>
<li><b>pattern doubled</b>: where the robe is drawn from two of its pictures at once, how different they are (colour difference, 0–255).</li>
<li><b>sleeve stretched</b>: the part of the robe where the lilac sleeve is drawn from its picture stretched more than 1.8 times in some direction (a bent elbow's fan: a bright blob), % of the robe.</li>
<li><b>robe missing</b>: frames with a person in view but no robe, % (only in the "all" rows: such frames have no turn angle).</li>
<li><b>turban shakes</b>: how much the turban jumps back and forth between frames, % of the head's width.</li>
<li><b>turban size jumps</b>: how much its width changes from one frame to the next, %.</li>
<li><b>turban size wrong</b>: its width compared with the head's width, against the same when the person faces the camera, %.</li>
<li><b>turban height wrong</b>: how far down it reaches, compared with the same when the person faces the camera, % of the head's width.</li>
<li><b>turban off the head</b>: how far the turban's middle is from the head's middle, sideways, % of the head's width.</li>
<li><b>turban missing</b>: frames where a head is seen but no turban is drawn, %.</li></ul>
<p>The head is the head and hair above the shoulders. The angle groups use the body's turn: a person may look sideways
while the body still faces the camera.</p></details>
<p>Each video: camera | {' | '.join(e(k) for k in keys)}. Click a moment to jump there (the video stops on it).</p>
{''.join(parts)}
<script>
document.addEventListener('click', ev => {{ const a = ev.target.closest('a[data-v]'); if (!a) return; ev.preventDefault();
  const v = document.getElementById(a.dataset.v); v.pause(); v.currentTime = +a.dataset.t + 0.02; v.scrollIntoView({{block: 'center'}}); }});
</script></body></html>"""
open(f"{out}/index.html", "w").write(page)
print("PAGE", f"{out}/index.html", flush=True)
