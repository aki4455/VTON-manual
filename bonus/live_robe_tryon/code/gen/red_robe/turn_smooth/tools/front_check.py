"""Task 7's check on the 26 everyday test clips: the same pictures with and without the task 7 options (options.json),
frame by frame. Per frame: the share of the robe whose pixels changed (by more than 8 of 255), the turn, how bent the
arms are; and the time of each key's drawing (placing + painting + network), interleaved frame by frame.

    python front_check.py <out dir> --a <folder>@<net> --b <folder>@<net> [--code <folder>] [--max 100] [--hat <folder>]
Writes <out>/front_check.json (per frame), <out>/summary.json and worst_*.jpg (camera | a | b | changed pixels: the
facing frames that changed most).
"""
import argparse, json, os, sys, time
os.environ.setdefault("PYOPENGL_PLATFORM", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "3")
import cv2, numpy as np

P = "/home/user/projects/VTON-advanced"
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--code", default=""); ap.add_argument("--max", type=int, default=100); ap.add_argument("--hat", default="")
ap.add_argument("--clips", default=P + "/data/test_people/clips.json")
args = ap.parse_args()
out = os.path.abspath(args.out); os.makedirs(out, exist_ok=True)
spec = [(os.path.abspath(x.split("@")[0]), os.path.abspath(x.split("@")[1])) for x in (args.a, args.b)]
hat = os.path.abspath(args.hat) if args.hat else ""
sys.path.insert(0, P + "/RTV"); sys.path.insert(1, P + "/gen/tools")
if args.code:
    sys.path.insert(0, os.path.abspath(args.code))
clips_file = os.path.abspath(args.clips)
os.chdir(P + "/RTV")
import torch; torch.set_num_threads(3); cv2.setNumThreads(3)
import live_puppet as lp, live_ai as la, live_hat, live_parser
import puppet_people as pp
from SMPL.smpl_regressor import SMPL_Regressor
from concurrent.futures import Future
print("live code:", lp.__file__, flush=True)


class SyncPool:
    def submit(self, fn, *a):
        f = Future()
        try:
            f.set_result(fn(*a))
        except Exception as e:
            f.set_exception(e)
        return f


W, H = 576, 1024
body, parser = SMPL_Regressor(use_bev=True, fix_body=True), live_parser.Parser()
keys = []
for folder, net in spec:
    kind = la.make(lp.LivePuppet, depth=True)
    if hat:
        kind = live_hat.make(kind, hat)
    live = kind(folder, body, parser, W, H, weights=net + "/net.pt", engine=net + "/net_fp16.engine")
    live.warm_up(np.zeros((H, W, 3), np.uint8)); live.pool = SyncPool()
    keys.append(live)
    print("key", len(keys), folder, "options", live.garment.options, flush=True)

clips = json.load(open(clips_file))
rows, worst = [], []
for c in clips:
    fs = list(pp.frames_of(c))[:args.max]
    for live in keys:
        live.robe.rng = np.random.default_rng(0)
    for i, (t, f) in enumerate(fs):
        got = []
        for live in keys:
            t0 = time.perf_counter()
            hints = live.hints(f, 2 if i == 0 else 0)
            masks = live.see(f)
            drawn = live.draw(f, hints, masks, t)
            res = live.compose(f, drawn, masks)
            torch.cuda.synchronize()
            got.append((res, drawn, time.perf_counter() - t0))
        (ra, da, ta), (rb, db, tb) = got
        r = dict(clip=c["name"], i=i, ta=ta * 1000, tb=tb * 1000, robe=da is not None and db is not None)
        if r["robe"]:
            fa, fb = da[2], db[2]
            robe = (da[0][..., 3] > 30) | (db[0][..., 3] > 30)
            diff = np.abs(ra.astype(np.int16) - rb.astype(np.int16)).max(-1)
            changed = (diff > 8) & robe
            r.update(turn=float(fa["turn"]), changed=float(changed.sum() / max(int(robe.sum()), 1) * 100),
                     bend=float(max(fa["sleeves"][s]["bend"] for s in "lr")), mean_diff=float(diff[robe].mean()))
            if abs(r["turn"]) < 30 and r["changed"] > 0.5:
                worst.append((r["changed"], c["name"], i, np.hstack([f, ra, rb, cv2.cvtColor((changed * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)])))
                worst = sorted(worst, key=lambda x: -x[0])[:6]
        rows.append(r)
    print(f"{c['name']:>24}: {len(fs)} frames", flush=True)

json.dump(rows, open(out + "/front_check.json", "w"))
for k, (v, name, i, im) in enumerate(worst):
    cv2.imwrite(f"{out}/worst_{k}_{name}_{i}.jpg", cv2.resize(im, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
ok = [r for r in rows if r["robe"]]
facing = [r for r in ok if abs(r["turn"]) < 30]
groups = []
for name, sel in (("facing the camera, arms straight or a little bent (under 0.5 radians)", [r for r in facing if r["bend"] < 0.5]),
                  ("facing the camera, an arm bent 0.5 radians or more", [r for r in facing if r["bend"] >= 0.5]),
                  ("turned 30 degrees or more", [r for r in ok if abs(r["turn"]) >= 30])):
    if sel:
        ch = np.array([r["changed"] for r in sel])
        groups.append(dict(name=name, frames=len(sel), mean=float(ch.mean()), any=float((ch > 0.1).mean() * 100), max=float(ch.max())))
        print(f"{name}: frames {len(sel)}, robe pixels changed: mean {ch.mean():.3f}%, frames with any change > 0.1%: "
              f"{(ch > 0.1).mean() * 100:.1f}%, max {ch.max():.2f}%", flush=True)
ta, tb = np.array([r["ta"] for r in rows[5:]]), np.array([r["tb"] for r in rows[5:]])
print(f"time per frame (ms): without options median {np.median(ta):.2f} mean {ta.mean():.2f} | with options median "
      f"{np.median(tb):.2f} mean {tb.mean():.2f} | difference of medians {np.median(tb) - np.median(ta):+.2f}", flush=True)
json.dump(dict(groups=groups, time_a=float(np.median(ta)), time_b=float(np.median(tb)), mean_a=float(ta.mean()),
               mean_b=float(tb.mean()), frames=len(rows)), open(out + "/summary.json", "w"), indent=1)
