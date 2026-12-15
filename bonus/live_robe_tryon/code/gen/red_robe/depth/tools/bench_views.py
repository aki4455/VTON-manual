"""Key 10 with the robe's current pictures against key 10 with new ones (puppet folders), on the 26 test clips (in-process,
the live server's steps; the body model in step with the frames). Made from gen/tools/depth/k10_clips.py.
python bench_views.py <out dir> <new puppet folder> [<folder 2>] [--only a,b] [--max 100]
Per frame and key: holes = painted with guessed background where the robe does not cover (share of the person);
own = own clothes or skin still seen in the hidden zone (share of the zone); area of the robe (for steadiness)."""
import argparse, json, os, sys
os.environ.setdefault("PYOPENGL_PLATFORM", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "3")
import cv2, numpy as np
C = os.environ.get("CODE", "/home/user/projects/VTON-advanced/RTV")  # (a folder with live_ai.py/live_puppet.py that have key 10's options)
P = "/home/user/projects/VTON-advanced"
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("new", nargs="+"); ap.add_argument("--only", default=""); ap.add_argument("--max", type=int, default=100)
args = ap.parse_args(); out = os.path.abspath(args.out); os.makedirs(out, exist_ok=True)
sys.path.insert(0, C); sys.path.insert(1, P + "/RTV"); sys.path.insert(2, P + "/gen/tools")
os.chdir(P + "/RTV")
import torch; torch.set_num_threads(3); cv2.setNumThreads(3)
import live_puppet as lp, live_ai as la, live_parser
assert lp.__file__.startswith(C) and la.__file__.startswith(C), (lp.__file__, la.__file__)
import puppet_people as pp
from SMPL.smpl_regressor import SMPL_Regressor
from concurrent.futures import Future
class SyncPool:
    def submit(self, fn, *a):
        f = Future()
        try: f.set_result(fn(*a))
        except Exception as e: f.set_exception(e)
        return f
folder = P + "/RTV/assets/puppets/red_robe"
body, parser = SMPL_Regressor(use_bev=True, fix_body=True), live_parser.Parser()
keys = {"key 10": la.make(lp.LivePuppet, depth=True)(folder, body, parser, 576, 1024)}
for k_, nf in enumerate(args.new):
    keys["new %d" % (k_ + 1)] = la.make(lp.LivePuppet, depth=True)(os.path.abspath(nf), body, parser, 576, 1024)
for v in keys.values():
    v.warm_up(np.zeros((1024, 576, 3), np.uint8)); v.pool = SyncPool(); v.robe.rng = np.random.default_rng(0)
def step(live, f, t, n):
    hints = live.hints(f, 2 if n == 0 else 0)
    masks = live.see(f)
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
    return res, dict(holes=holes.sum() / max(person.sum(), 1), own=own.sum() / max(hide.sum(), 1), area=float(a.sum()), turn=float(fit["turn"]))
rows_all = {}
for c in json.load(open(pp.CLIPS)):
    if args.only and c["name"] not in args.only.split(","):
        continue
    fs = list(pp.frames_of(c))[:args.max]
    rec = {k: [] for k in keys}; worst = {k: (-1, None, None) for k in keys}
    for name, live in keys.items():
        live.robe.rng = np.random.default_rng(0)
        for i, (t, f) in enumerate(fs):
            res, info = step(live, f, t, i)
            rec[name].append(info)
            if info is not None and info["holes"] > worst[name][0]:
                worst[name] = (info["holes"], i, res)
    # the frame where key 8 has the most holes: camera | key 8 | key 10
    k = worst["key 10"][1]
    if k is not None:
        live10 = None
    summ = {}
    for name in keys:
        v = [r for r in rec[name] if r is not None]
        holes = np.array([r["holes"] for r in v]) * 100 if v else np.array([np.nan])
        own = np.array([r["own"] for r in v]) * 100 if v else np.array([np.nan])
        area = np.log(np.array([r["area"] + 1 for r in v])) if v else np.array([0.0])
        steady = np.mean(np.abs(area[5:] - area[:-5])) * 100 if len(area) > 6 else np.nan
        side = [r for r in v if 40 < abs(r["turn"]) < 140]
        sh = np.mean([r["holes"] for r in side]) * 100 if side else np.nan
        summ[name] = dict(frames=len(v), holes=float(np.mean(holes)), holes_worst10=float(np.percentile(holes, 90)), side_holes=float(sh), side_frames=len(side), own=float(np.mean(own)), steady=float(steady), area=float(np.exp(np.mean(area))))
    rows_all[c["name"]] = summ
    a8 = summ["key 10"]
    for nk in [k_ for k_ in keys if k_ != "key 10"]:
        a10 = summ[nk]
        print(f"{c['name']:>22} {nk}: holes % {a8['holes']:.2f} -> {a10['holes']:.2f} (worst tenth {a8['holes_worst10']:.2f} -> {a10['holes_worst10']:.2f}; side {a8['side_holes']:.2f} -> {a10['side_holes']:.2f}, {a8['side_frames']} frames)"
              f"  own seen % {a8['own']:.2f} -> {a10['own']:.2f}  area change % {a8['steady']:.2f} -> {a10['steady']:.2f}  area new/now {a10['area'] / max(a8['area'], 1):.3f}  robe in {a8['frames']}/{a10['frames']} frames", flush=True)
    tiles = []
    for name in keys:
        if worst[name][2] is not None:
            tiles.append(cv2.resize(worst[name][2], (288, 512)))
    if tiles:
        cv2.imwrite(f"{out}/{c['name']}_worst.jpg", np.hstack(tiles), [1, 85])
json.dump(rows_all, open(f"{out}/results.json", "w"), indent=1)
m = {n: {q: np.nanmean([r[n][q] for r in rows_all.values()]) for q in ("holes", "holes_worst10", "side_holes", "own", "steady")} for n in keys}
print("MEAN", {n: {q: round(float(v), 3) for q, v in d.items()} for n, d in m.items()})
