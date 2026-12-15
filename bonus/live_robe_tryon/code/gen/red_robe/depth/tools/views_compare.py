"""Key 10 with the robe's current side/back pictures against key 10 with new ones (another puppet folder), on test clips,
in-process with the live server's steps (the body model in step with the frames, fixed random numbers).
    python views_compare.py <out dir> <new puppet folder> [<new puppet folder 2> ...] [--only a,b] [--max 150]
Writes per clip: <clip>.mp4 (camera | current | new ...), <clip>_turns.jpg (the most turned frames), and turns.json."""
import argparse, json, os, sys
os.environ.setdefault("PYOPENGL_PLATFORM", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "3")
import cv2, numpy as np
P = "/home/user/projects/VTON-advanced"
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("new", nargs="+")
ap.add_argument("--only", default="turning_dancer,lamp_man_turn,man_kitchen_dancing,zumba_longhair"); ap.add_argument("--max", type=int, default=150)
ap.add_argument("--names", default="", help="labels for the new folders, comma separated")
args = ap.parse_args(); out = os.path.abspath(args.out); os.makedirs(out, exist_ok=True)
sys.path.insert(0, P + "/RTV"); sys.path.insert(1, P + "/gen/tools")
os.chdir(P + "/RTV")
import torch; torch.set_num_threads(3); cv2.setNumThreads(3)
import live_puppet as lp, live_ai as la, live_parser
import puppet_people as pp
from SMPL.smpl_regressor import SMPL_Regressor
from concurrent.futures import Future


class SyncPool:
    def submit(self, fn, *a):
        f = Future()
        try:
            f.set_result(fn(*a))
        except Exception as e:
            f.set_exception(e)
        return f


folders = {"now (key 10)": P + "/RTV/assets/puppets/red_robe"}
labels = args.names.split(",") if args.names else [os.path.basename(f.rstrip("/")) for f in args.new]
for lab, f in zip(labels, args.new):
    folders[lab] = os.path.abspath(f)
body, parser = SMPL_Regressor(use_bev=True, fix_body=True), live_parser.Parser()
keys = {}
for name, folder in folders.items():
    keys[name] = la.make(lp.LivePuppet, depth=True)(folder, body, parser, 576, 1024)
    keys[name].warm_up(np.zeros((1024, 576, 3), np.uint8)); keys[name].pool = SyncPool(); keys[name].robe.rng = np.random.default_rng(0)


def step(live, f, t, n):
    hints = live.hints(f, 2 if n == 0 else 0)
    masks = live.see(f)
    drawn = live.draw(f, hints, masks, t)
    res = live.compose(f, drawn, masks)
    return res, (None if drawn is None else float(drawn[2]["turn"]))


def label(im, text):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(im, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return im


summary = {}
for c in json.load(open(pp.CLIPS)):
    if args.only and c["name"] not in args.only.split(","):
        continue
    fs = list(pp.frames_of(c))[:args.max]
    outs = {k: [] for k in keys}; turns = []
    for name, live in keys.items():
        live.robe.rng = np.random.default_rng(0)
        for i, (t, f) in enumerate(fs):
            res, turn = step(live, f, t, i)
            outs[name].append(res)
            if name == "now (key 10)":
                turns.append(turn)
    W, H = 432, 768
    vid = cv2.VideoWriter(f"{out}/{c['name']}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 15, (W * (1 + len(keys)), H))
    for i, (t, f) in enumerate(fs):
        row = [label(cv2.resize(f, (W, H)), "camera")] + [label(cv2.resize(outs[k][i], (W, H)), k) for k in keys]
        vid.write(np.hstack(row))
    vid.release()
    tv = np.array([abs(x) if x is not None else -1 for x in turns])
    order = [i for i in np.argsort(-tv) if tv[i] > 25]
    pick = []
    for i in order:  # the most turned frames, at least 8 frames apart
        if all(abs(i - j) >= 8 for j in pick):
            pick.append(int(i))
        if len(pick) == 4:
            break
    pick = sorted(pick) or [len(fs) // 2]
    sheet = []
    for i in pick:
        row = [label(cv2.resize(fs[i][1], (W, H)), f"camera, turn {turns[i] or 0:+.0f}")] + [label(cv2.resize(outs[k][i], (W, H)), k) for k in keys]
        sheet.append(np.hstack(row))
    cv2.imwrite(f"{out}/{c['name']}_turns.jpg", np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 88])
    summary[c["name"]] = dict(frames=len(fs), picked=pick, turns=[turns[i] for i in pick])
    print(c["name"], "frames", len(fs), "picked", pick, flush=True)
json.dump(summary, open(f"{out}/turns.json", "w"), indent=1)
print("done")
