"""The turning plan's task 3: how the AI teacher did on the new turned people (data/train_people/crops_video.jsonl).

    cd gen && ~/miniconda3/envs/rtv/bin/python red_robe/depth/tools/teacher_video_check.py [--sheets]

For both robe looks (deep red = key 14's, red = key 13's) and each turn (half-turned 30-59°, side 60-119°, back
120-180°): how many people the teacher dressed, how many have training data (ai_prep.py), and how many pass the
training's own checks (key8_train.py Data: robe overlap with the cut-out >= 0.62, joints moved <= 0.30, background
changed <= 45, red share >= 0.70, robe size >= 0.10), with the old training people's pass share per turn beside it
(their turn measured the same way). People kept for tests (key8_train.held_out: 1 in 25 clips) are counted apart.
--sheets: random results per look and turn, person | teacher, check values on each (green: passes, red: dropped),
into gen/pages/teacher_video/ (pages server). Writes gen/pages/teacher_video/counts.json.
"""
import argparse
import collections
import glob
import hashlib
import html
import json
import os
import random
import sys

import cv2
import numpy as np

ROOT = "/home/user/projects/VTON-advanced"
sys.path.insert(0, os.path.join(ROOT, "gen", "tools"))
import garment_spec  # noqa: E402

D = os.path.join(ROOT, "data", "train_people")
PAGE = os.path.join(ROOT, "gen", "pages", "teacher_video")
LOOKS = [("red_robe_video2_deep", "deep red (key 14)"), ("red_robe_video2", "red (key 13)")]
BINS = ["half-turned", "side", "back"]


def bin_of(angle):
    return "facing" if angle < 30 else "half-turned" if angle < 60 else "side" if angle < 120 else "back"


def angle_of(turn):
    return abs(((float(turn) + 180) % 360) - 180)


def held_out(i):  # (as key8_train.py: a video clip's pictures all together)
    k = i.split("_")[0] if i.startswith("mx") else i
    return int(hashlib.md5(k.encode()).hexdigest(), 16) % 25 == 0


def passes(c):  # (as key8_train.py Data.refresh for these looks: red check, one-piece)
    iou, move, bg, red, size = [float(x) for x in c[:5]]
    why = [w for w, bad in (("overlap", iou < 0.62), ("joints", move > 0.30), ("background", bg > 45),
                            ("colour", red < 0.70), ("size", size < 0.10)) if bad]
    return not why, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", action="store_true")
    args = ap.parse_args()
    rows = [json.loads(x) for x in open(os.path.join(D, "crops_video.jsonl"))]
    new = {r["id"] for r in rows}
    out = {}
    for look, label in LOOKS:
        spec = garment_spec.load(look)
        log = os.path.join(ROOT, "gen", "out", "garments", look, "prep_video.log")
        prep_over = os.path.isfile(log) and any(x.startswith("prepared") for x in open(log, errors="replace"))
        c = {b: collections.Counter() for b in BINS}
        why = {b: collections.Counter() for b in BINS}
        info = {}
        for r in rows:
            b = bin_of(r["angle"])
            k = c[b]
            k["people"] += 1
            f = os.path.join(spec.dressed_dir, r["id"] + ".jpg")
            if not os.path.isfile(f):
                continue
            if os.path.getsize(f) < 1000:
                k["teacher could not"] += 1
                continue
            k["dressed"] += 1
            z = os.path.join(spec.prep_dir, r["id"] + ".npz")
            if not os.path.isfile(z):
                if prep_over:
                    k["lost in prep"] += 1
                continue
            k["prepared"] += 1
            ok, w = passes(np.load(z)["check"])
            info[r["id"]] = (ok, [float(x) for x in np.load(z)["check"][:5]])
            if ok:
                k["good, for tests" if held_out(r["id"]) else "good, for training"] += 1
            else:
                k["dropped by the checks"] += 1
                why[b].update(w)
        # the old training people of this look, per turn (their turn: the prepared data's own)
        old = collections.defaultdict(lambda: [0, 0])
        for z in glob.glob(os.path.join(spec.prep_dir, "*.npz")):
            i = os.path.basename(z)[:-4]
            if i in new or ".part" in i:
                continue
            d = np.load(z)
            o = old[bin_of(angle_of(d["turn"]))]
            o[0] += 1
            o[1] += passes(d["check"])[0]
        out[look] = dict(label=label, prep_over=prep_over, counts={b: dict(c[b]) for b in BINS},
                         dropped_for={b: dict(why[b]) for b in BINS},
                         old_people={b: dict(prepared=old[b][0], good=old[b][1], share=round(old[b][1] / max(old[b][0], 1), 3))
                                     for b in ["facing"] + BINS})
        print(label, "| prep pass over" if prep_over else "| prep still running")
        for b in BINS:
            k, o = c[b], old[b]
            good = k["good, for training"] + k["good, for tests"]
            print(f"  {b:12s} people {k['people']:4d} dressed {k['dressed']:4d} prepared {k['prepared']:4d} good {good:4d}"
                  f" ({good / max(k['prepared'], 1):.0%} of prepared; tests {k['good, for tests']})"
                  f" | old people good {o[1]}/{o[0]} ({o[1] / max(o[0], 1):.0%}) | dropped for {dict(why[b])}")
        if args.sheets:
            sheets(look, label, rows, spec, info)
    os.makedirs(PAGE, exist_ok=True)
    json.dump(out, open(os.path.join(PAGE, "counts.json"), "w"), indent=1)
    if args.sheets:
        page(out)


def sheets(look, label, rows, spec, info, per=24, cols=6):
    os.makedirs(PAGE, exist_ok=True)
    for b in BINS:
        pick = [r for r in rows if bin_of(r["angle"]) == b and os.path.isfile(os.path.join(spec.dressed_dir, r["id"] + ".jpg"))
                and os.path.getsize(os.path.join(spec.dressed_dir, r["id"] + ".jpg")) > 1000]
        random.Random(look + b).shuffle(pick)
        tiles = []
        for r in pick[:per]:
            a = cv2.resize(cv2.imread(os.path.join(D, "crops", r["id"] + ".jpg")), (144, 256), interpolation=cv2.INTER_AREA)
            t = cv2.imread(os.path.join(spec.dressed_dir, r["id"] + ".jpg"))
            t = cv2.resize(t, (int(t.shape[1] * 256 / t.shape[0]), 256), interpolation=cv2.INTER_AREA)
            tile = np.hstack([a, t, np.zeros((256, 4, 3), np.uint8)])
            ok, ch = info.get(r["id"], (None, None))
            colour = (0, 160, 0) if ok else (0, 0, 200) if ok is False else (90, 90, 90)
            cv2.rectangle(tile, (0, 0), (tile.shape[1] - 5, 15), colour, -1)
            txt = f"{r['id'][2:]} {r['angle']:.0f}deg" + (f" o{ch[0]:.2f} r{ch[3]:.2f} s{ch[4]:.2f}" if ch else "")
            cv2.putText(tile, txt, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1)
            tiles.append(tile)
        if not tiles:
            continue
        w = max(t.shape[1] for t in tiles)
        tiles = [np.hstack([t, np.zeros((256, w - t.shape[1], 3), np.uint8)]) for t in tiles]
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(os.path.join(PAGE, f"{look}_{b}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def page(out):
    h = ["<!doctype html><meta charset=utf-8><title>Teacher on the turned people</title>",
         "<style>body{font:15px sans-serif;margin:16px;background:#111;color:#eee}img{max-width:100%}"
         "td,th{padding:3px 8px;border-bottom:1px solid #333;text-align:right}th:first-child,td:first-child{text-align:left}</style>",
         "<h1>The AI teacher on the new turned people (turning plan, task 3)</h1>",
         "<p>Each pair: the person, then the teacher's picture. Green: passes the training's checks; red: dropped "
         "(o = overlap with the cut-out robe, r = red share, s = robe size). Training data only: never published.</p>"]
    for look, o in out.items():
        h.append(f"<h2>{html.escape(o['label'])}</h2><table><tr><th>turn</th><th>people</th><th>dressed</th><th>prepared</th>"
                 "<th>good (training + tests)</th><th>old people good</th></tr>")
        for b in BINS:
            k, p = o["counts"][b], o["old_people"][b]
            good = k.get("good, for training", 0) + k.get("good, for tests", 0)
            h.append(f"<tr><td>{b}</td><td>{k.get('people', 0)}</td><td>{k.get('dressed', 0)}</td><td>{k.get('prepared', 0)}</td>"
                     f"<td>{good} ({k.get('good, for tests', 0)} for tests)</td><td>{p['good']} of {p['prepared']}</td></tr>")
        h.append("</table>")
        for b in BINS:
            h.append(f"<h3>{b}</h3><img src='{look}_{b}.jpg' loading=lazy>")
    open(os.path.join(PAGE, "index.html"), "w").write("\n".join(h))


if __name__ == "__main__":
    main()
