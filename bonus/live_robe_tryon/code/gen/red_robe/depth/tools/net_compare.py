"""Several versions of the live AI robe with 3D light (key 10 and after) side by side on the test clips: other pictures
(puppet folders) and other networks. In-process with the live server's steps (the body model in step with the frames,
fixed random numbers), RTV's own code.

    python net_compare.py <out dir> --key "<label>=<puppet folder>[@<network>]" [--key ...] [--only a,b] [--max 100]
                          [--video a,b,c]
network: a folder with net.pt (and net_fp16.engine) or a checkpoint file (key8_train.py's last.pt / final.pt);
without it key 8's (RTV/assets/ai_robe).
Per clip and key (means over its frames):
  holes     the blurred wall painted where the robe does not cover (% of the person)
  own       own clothes or skin still seen in the zone the robe should hide (% of the zone)
  steady    the robe's size change within 5 frames (%)
  folds     the red cloth's fold contrast in the result (%; tools/flatness.py's measure), bright: its bright/dark ratio
  L, C      the red cloth's middle brightness (L*) and colourfulness
  own_paint the share of the robe that the network paints itself instead of bending the cut-out pictures (%)
  gain      the light factor the network puts on the cut-out pictures (1 = as they are)
Writes <out>/results.json, <clip>_worst.jpg (each key's frame with the most holes), and for --video clips <clip>.mp4
(camera | each key). Prints one line per clip and key and a MEAN line per key."""
import argparse, json, os, sys
os.environ.setdefault("PYOPENGL_PLATFORM", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "3")
import cv2, numpy as np

P = "/home/user/projects/VTON-advanced"
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--key", action="append", required=True)
ap.add_argument("--only", default=""); ap.add_argument("--max", type=int, default=100); ap.add_argument("--video", default="")
args = ap.parse_args(); out = os.path.abspath(args.out); os.makedirs(out, exist_ok=True)
specs = []
for k in args.key:
    label, rest = k.split("=", 1)
    folder, _, net = rest.partition("@")
    specs.append((label, os.path.abspath(folder), os.path.abspath(net) if net else ""))
sys.path.insert(0, P + "/RTV"); sys.path.insert(1, P + "/gen/tools")
if os.environ.get("LIVE_CODE"):  # (live code not live yet: its files are used instead of RTV's)
    sys.path.insert(0, os.path.abspath(os.environ["LIVE_CODE"]))
os.chdir(P + "/RTV")
import torch; torch.set_num_threads(3); cv2.setNumThreads(3)
import live_puppet as lp, live_ai as la, live_parser
import puppet_people as pp
from SMPL.smpl_regressor import SMPL_Regressor
from concurrent.futures import Future

# A test of the network's light (not in the live code): GAIN=flat puts one light factor per colour on the whole robe
# (the mean of the network's, over the robe); GAIN=blur:<px> keeps only its broad changes (Gaussian, <px> at 1024 x 576).
GAIN = os.environ.get("GAIN", "")
if GAIN:
    import torch.nn.functional as F
    _assemble = la.N.assemble

    def _blur(x, s):
        k = int(s * 3) * 2 + 1
        g = torch.exp(-0.5 * (torch.arange(k, device=x.device, dtype=x.dtype) - k // 2) ** 2 / s ** 2); g = g / g.sum()
        c = x.shape[1]
        x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1).expand(c, 1, k, 1).contiguous(), groups=c)
        return F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k).expand(c, 1, 1, k).contiguous(), groups=c)

    def _assemble_test(flow, tone, coarse, out, ab):
        r = _assemble(flow, tone, coarse, out, ab)
        lg, w = torch.log(r["gain"].clamp(min=1e-4)), r["cov"]
        if GAIN == "flat":
            lg = ((lg * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp(min=1.0)).expand_as(lg)
        else:  # (at a quarter of the size: the same blur, 16 times less work)
            s = float(GAIN.split(":")[1]) / 4
            h, wd = lg.shape[-2:]
            q = lambda x: F.interpolate(x, size=(h // 4, wd // 4), mode="area")
            lw, ww = q(lg * w), q(w)
            lg = F.interpolate(_blur(lw, s) / _blur(ww, s).clamp(min=1e-3), size=(h, wd), mode="bilinear", align_corners=False)
        gain = torch.exp(lg)
        return dict(r, gain=gain, robe=r["m"] * (r["bent"] * gain) + (1 - r["m"]) * r["g"])

    la.N.assemble = _assemble_test
    print("TEST: the network's light changed:", GAIN, flush=True)


class SyncPool:
    def submit(self, fn, *a):
        f = Future()
        try:
            f.set_result(fn(*a))
        except Exception as e:
            f.set_exception(e)
        return f


class Watch:
    """The network's own numbers of a frame (live_ai.Robe with parts=True: the steps one by one, the same result)."""

    def __init__(self, robe):
        self.__dict__["robe"], self.__dict__["last"] = robe, None

    def __getattr__(self, k):
        return getattr(self.robe, k)

    def __setattr__(self, k, v):
        setattr(self.robe, k, v)

    def __call__(self, *a, **k):
        rgba, bg, r = self.robe(*a, parts=True, **k)
        al = r["alpha"].float()
        n = float(al.sum().clamp(min=1))
        self.__dict__["last"] = dict(own_paint=float((al * (1 - r["m"])).sum()) / n * 100,
                                     gain=float((al * r["gain"].mean(1, keepdim=True)).sum()) / n)
        return rgba, bg


def red(lab):
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(B, A)); C = np.hypot(A, B)
    return (np.clip((A - 12) / 10, 0, 1) * np.clip((48 - hue) / 10, 0, 1) * np.clip((hue + 15) / 10, 0, 1) * np.clip((C - 15) / 10, 0, 1)).astype(np.float32)


def cloth(bgr, robe_alpha):
    """fold contrast %, bright/dark ratio, L*, C of the red cloth inside the robe (flatness.py's measure)."""
    im = bgr.astype(np.float32) / 255
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB); m = red(lab) * (robe_alpha > 128)
    blur = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
    sel = (m > 0.8) & (blur(m, 9.0) > 0.7)
    if sel.sum() < 1500:
        return None
    Y = np.maximum(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 0.004); lg = np.log(Y)
    low = lambda s: blur(lg * m, s) / np.maximum(blur(m, s), 1e-3)
    band = (low(1.5) - low(9.0))[sel]; v = Y[sel]
    return dict(folds=float(np.sqrt((band ** 2).mean())) * 100, bright=float(np.percentile(v, 95) / max(np.percentile(v, 5), 1e-3)),
                L=float(np.median(lab[..., 0][sel])), C=float(np.median(np.hypot(lab[..., 1], lab[..., 2])[sel])))


body, parser = SMPL_Regressor(use_bev=True, fix_body=True), live_parser.Parser()
keys = {}
for label, folder, net in specs:
    extra = {}
    if net:
        extra = dict(weights=net, engine=None) if os.path.isfile(net) else dict(weights=os.path.join(net, "net.pt"), engine=os.path.join(net, "net_fp16.engine"))
    live = la.make(lp.LivePuppet, depth=True)(folder, body, parser, 576, 1024, **extra)
    live.warm_up(np.zeros((1024, 576, 3), np.uint8)); live.pool = SyncPool()
    live.robe = Watch(live.robe); live.robe.rng = np.random.default_rng(0)
    keys[label] = live
    print(label, "| pictures", folder, "| network", net or "key 8's", "|", live.robe.kind, flush=True)


def step(live, f, t, n, measure):
    hints = live.hints(f, 2 if n == 0 else 0)
    masks = live.see(f)
    live.robe.__dict__["last"] = None
    drawn = live.draw(f, hints, masks, t)
    res = live.compose(f, drawn, masks)
    if drawn is None:
        return res, None
    robe, m, fit = drawn
    a = robe[..., 3] > 128
    top = m["on_top"] > 128
    person = cv2.resize((m["background"] < 110).astype(np.uint8), (576, 1024)) > 0
    painted = np.abs(res.astype(np.int16) - f).max(-1) > 25
    holes = painted & ~a & ~top & (robe[..., 3] < 60)
    hide = (m["hide"] > 100) & ~top
    hem = fit["centre"][-1, 1]; hide[int(max(hem - 0.1 * fit["tl"], 0)):] = False
    own = hide & ~a & ~painted
    info = dict(holes=holes.sum() / max(person.sum(), 1) * 100, own=own.sum() / max(hide.sum(), 1) * 100, area=float(a.sum()), turn=float(fit["turn"]))
    if live.robe.last:
        info.update(live.robe.last)
    if measure:
        c = cloth(res, robe[..., 3] * (~top))
        if c:
            info.update(c)
    return res, info


def label_of(im, text):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(im, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return im


Q = ("holes", "holes_worst10", "side_holes", "own", "steady", "folds", "bright", "L", "C", "own_paint", "gain")
rows_all, videos = {}, set(filter(None, args.video.split(",")))
for c in json.load(open(pp.CLIPS)):
    if args.only and c["name"] not in args.only.split(","):
        continue
    fs = list(pp.frames_of(c))[:args.max]
    rec, worst, outs = {k: [] for k in keys}, {k: (-1, None) for k in keys}, {k: [] for k in keys}
    for name, live in keys.items():
        live.robe.rng = np.random.default_rng(0)
        for i, (t, f) in enumerate(fs):
            res, info = step(live, f, t, i, i % 5 == 4)
            rec[name].append(info)
            if c["name"] in videos:
                outs[name].append(cv2.resize(res, (432, 768)))
            if info is not None and info["holes"] > worst[name][0]:
                worst[name] = (info["holes"], res)
    summ = {}
    for name in keys:
        v = [r for r in rec[name] if r is not None]
        mean = lambda q: float(np.mean([r[q] for r in v if q in r])) if any(q in r for r in v) else float("nan")
        area = np.log(np.array([r["area"] + 1 for r in v])) if v else np.array([0.0])
        side = [r["holes"] for r in v if 40 < abs(r["turn"]) < 140]
        summ[name] = dict(frames=len(v), holes=mean("holes"), holes_worst10=float(np.percentile([r["holes"] for r in v], 90)) if v else float("nan"),
                          side_holes=float(np.mean(side)) if side else float("nan"), own=mean("own"),
                          steady=float(np.mean(np.abs(area[5:] - area[:-5])) * 100) if len(area) > 6 else float("nan"),
                          folds=mean("folds"), bright=mean("bright"), L=mean("L"), C=mean("C"), own_paint=mean("own_paint"), gain=mean("gain"))
        print(f"{c['name']:>22} {name:>14}: " + "  ".join(f"{q} {summ[name][q]:.2f}" for q in Q) + f"  frames {len(v)}", flush=True)
    rows_all[c["name"]] = summ
    tiles = [label_of(cv2.resize(worst[k][1], (288, 512)), k[:18]) for k in keys if worst[k][1] is not None]
    if tiles:
        cv2.imwrite(f"{out}/{c['name']}_worst.jpg", np.hstack(tiles), [1, 85])
    if c["name"] in videos:
        vid = cv2.VideoWriter(f"{out}/{c['name']}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 15, (432 * (1 + len(keys)), 768))
        for i, (t, f) in enumerate(fs):
            vid.write(np.hstack([label_of(cv2.resize(f, (432, 768)), "camera")] + [label_of(outs[k][i], k) for k in keys]))
        vid.release()
m = {n: {q: round(float(np.nanmean([r[n][q] for r in rows_all.values()])), 3) for q in Q} for n in keys}
json.dump(dict(clips=rows_all, mean=m), open(f"{out}/results.json", "w"), indent=1)
print("MEAN", json.dumps(m))
