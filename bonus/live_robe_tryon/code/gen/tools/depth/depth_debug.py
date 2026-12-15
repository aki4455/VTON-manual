"""Key 8 (or key 10 with DEPTH=1) in-process on a test clip, one step after the other as the live server does, with its
insides saved for some frames (camera with joints | layer behind | layer in front | network's robe | hidden zone | result):
    python depth_debug.py <clip> <out dir> <frames a,b,c>
Env: BOX=x,y,w,h (a closer crop); LP=, LA= other live_puppet.py / live_ai.py; DEPTH=1 key 10; NOLIGHT=1 key 10 without
the light (and rec_<frame>.npz for light_tune.py); GRAPH=1 the CUDA graph path (as live) instead of step by step;
DESK=1 prints the table/desk state for frames 170-200."""
import os, sys, json, time, importlib.util
os.environ.setdefault("PYOPENGL_PLATFORM", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "4")
import cv2, numpy as np
P = "/home/user/projects/VTON-advanced"; RTV = P + "/RTV"
CWD = os.getcwd(); sys.path.insert(0, RTV); os.chdir(RTV)
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
if os.environ.get("LA"): sys.path.insert(0, os.path.dirname(os.environ["LA"]))  # (live_shade.py beside it)
lp = load("live_puppet", os.environ.get("LP", RTV + "/live_puppet.py"))
la = load("live_ai", os.environ.get("LA", RTV + "/live_ai.py"))
import live_parser, live_pose
import torch.nn.functional as F
from SMPL.smpl_regressor import SMPL_Regressor
W, H = 576, 1024
clip, out = sys.argv[1], os.path.join(CWD, sys.argv[2]); want = {int(v) for v in sys.argv[3].split(",")}
os.makedirs(out, exist_ok=True)
c = {x["name"]: x for x in json.load(open(P + "/data/test_people/clips.json"))}[clip]
box = c.get("box")
if os.environ.get("BOX"): box = [int(v) for v in os.environ["BOX"].split(",")]
cap = cv2.VideoCapture(P + "/data/test_people/" + c["file"]); fps = cap.get(5) or 25
cap.set(cv2.CAP_PROP_POS_MSEC, c["start"] * 1000)
Base = la.make(lp.LivePuppet, depth=True) if os.environ.get("DEPTH") else la.make(lp.LivePuppet)
if os.environ.get("DEPTH"):
    import live_shade
    if os.environ.get("NOLIGHT"): live_shade.STRENGTH = 0.0
    _orig = la.Robe._depth
    def _rec(self, r, ab, alpha, j, tl, p):
        self.rec = dict(cov=F.interpolate(ab[:, [3, 7]].float(), size=(alpha.shape[-2] // 4, alpha.shape[-1] // 4), mode="area")[0].cpu().numpy(), tl=float(tl))
        return _orig(self, r, ab, alpha, j, tl, p)
    la.Robe._depth = _rec
class Dbg(Base):
    def paint(self, frame, masks, fit, pts, top, t):
        if self.fitter.young <= 1: self.robe.reset()
        away = self.placer.away(masks["background"], pts, fit["tl"])
        k = fit["behind"] + 1
        a = self.painter.draw(fit["parts"][:k], away=away)
        b = self.painter.draw(fit["parts"][k:], away=away)
        light = fit["light"] = self.placer.light(frame, masks, t)
        if os.environ.get("GRAPH"):  # (the live server's way: one CUDA graph)
            robe, bg = self.robe(frame, a, b, masks["p"], pts, fit, t, noise=light["noise"])
        else:
            robe, bg, r = self.robe(frame, a, b, masks["p"], pts, fit, t, parts=True, noise=light["noise"])
        fit["ai"] = True
        self.dbg = dict(a=a, b=b, robe=robe)
        return robe
live = Dbg(RTV + "/assets/puppets/red_robe", SMPL_Regressor(use_bev=True, fix_body=True), live_parser.Parser(), W, H)
live.warm_up(np.zeros((H, W, 3), np.uint8))
from concurrent.futures import Future
class SyncPool:  # (the body model in step with the frames: runs can be compared exactly)
    def submit(self, fn, *a):
        f = Future()
        try: f.set_result(fn(*a))
        except Exception as e: f.set_exception(e)
        return f
live.pool = SyncPool()
live.robe.rng = np.random.default_rng(0)
k = -1; t0 = c["start"]
while True:
    ok, f = cap.read(); k += 1
    if not ok or k / fps > c["end"] - c["start"] or k > max(want): break
    if box:
        bx, by, bw, bh = box; f = f[by:by + bh, bx:bx + bw]
    else:
        h, w = f.shape[:2]
        if w > h * 9 / 16: x = int((w - h * 9 / 16) / 2); f = f[:, x:w - x]
    f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
    t = k / fps
    live.dbg = None
    hints = live.hints(f, 2 if k == 0 else 0)
    masks = live.see(f)
    drawn = live.draw(f, hints, masks, t)
    res = live.compose(f, drawn, masks)
    if os.environ.get("DESK") and 170 <= k <= 200:
        print(k, "desk", None if live.desk is None else int(np.median(live.desk)), "desk_n", live.desk_n, "table_n", live.table_n, "at_table", live.at_table,
              "legs", None if masks is None or masks.get("points") is None else np.round(masks["points"].score[13:17], 2).tolist(), flush=True)
    if k in want:
        tiles = [f.copy()]
        if masks is not None and masks.get("points") is not None:
            tiles[0] = live_pose.draw(f.copy(), masks["points"])
        if drawn is not None and live.dbg is not None:
            robe, m2, fit = drawn
            d = live.dbg
            def over(rgba):
                al = rgba[..., 3:4].astype(np.float32) / 255
                return (rgba[..., :3] * al + f * 0.35 * (1 - al)).astype(np.uint8)
            tiles += [over(d["a"]), over(d["b"]), over(d["robe"])]
            hide = cv2.cvtColor(m2["hide"], cv2.COLOR_GRAY2BGR)
            tiles.append(hide)
            print(k, "turn %.0f" % fit["turn"], "tl %.0f" % fit["tl"], "behind", fit["behind"], "parts", [p.get("kind") for p in fit["parts"]], flush=True)
        else:
            print(k, "no robe", flush=True)
        tiles.append(res)
        cv2.imwrite(f"{out}/{k:04d}.jpg", np.hstack([cv2.resize(x, (288, 512)) for x in tiles]), [1, 90])
        cv2.imwrite(f"{out}/full_{k:04d}.jpg", res, [1, 92])
        if drawn is not None and getattr(live.robe, "rec", None) is not None:
            np.savez_compressed(f"{out}/rec_{k:04d}.npz", cov=live.robe.rec["cov"], tl=live.robe.rec["tl"], alpha=drawn[0][..., 3], top=drawn[1]["on_top"], res=res, cam=f)
