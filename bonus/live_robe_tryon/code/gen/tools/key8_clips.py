"""Key 7 and key 8 on the test clips (people and clothes that were not in any training):
    cd RTV && ~/miniconda3/envs/rtv/bin/python ../gen/tools/key8_clips.py <checkpoint or -> <folder> [--only a,b] [--max 100] [--lp <folder with test copies>]
        [--garment red_robe]
    (-: the live engine). Per clip: a picture (camera | key 7 | key 8 at three moments), and how steady the robe is: change of its
    area and of its width at chest, waist and hips within 0.2 s (percent); the robe's width against key 7's.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "3")
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "gen", "tools"))
sys.path.insert(0, os.path.join(ROOT, "RTV"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--only", default="")
    ap.add_argument("--max", type=int, default=100)
    ap.add_argument("--lp", default="")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--garment", default="red_robe", help="tools/garment_spec.py: its cut-out pictures")
    args = ap.parse_args()
    if args.lp:
        sys.path.insert(0, args.lp)
    os.chdir(os.path.join(ROOT, "RTV"))
    import live_parser  # noqa: F401
    import live_puppet as lp
    import torch

    torch.set_num_threads(3)
    cv2.setNumThreads(3)
    import live_ai
    import puppet_people as pp
    import puppet_video as pv

    import garment_spec

    spec = garment_spec.load(args.garment)
    folder = spec.path("puppet") or os.path.join(ROOT, "RTV", "assets", "puppets", spec.name)
    run7 = pv.Run(folder)
    run8 = pv.Run.__new__(pv.Run)
    run8.times, run8.n, run8.info = [], 0, None
    extra = {} if args.checkpoint == "-" else dict(weights=args.checkpoint, engine=None)
    run8.live = live_ai.make(lp.LivePuppet)(folder, run7.live.body, run7.live.parser, 576, 1024, **extra)
    os.makedirs(args.out, exist_ok=True)
    total = []
    for c in json.load(open(pp.CLIPS)):
        if args.only and c["name"] not in args.only.split(","):
            continue
        run7.n = run8.n = 0
        run7.times, run8.times = [], []
        fs, tiles, rows, video = list(pp.frames_of(c))[:args.max], [], [], None
        for i, (t, f) in enumerate(fs):
            o7, o8, row = run7(f, t), None, []
            o8 = run8(f, t)
            for r in (run7, run8):
                if r.info is None:
                    row += [np.nan] * 4
                    continue
                m = r.info["robe"][:, :, 3] > 128
                q, w = r.info["fit"]["joints"], []
                ms, mh = (q["l_shoulder"] + q["r_shoulder"]) / 2, (q["l_hip"] + q["r_hip"]) / 2
                for k in (0.3, 0.7, 1.05):
                    p = ms + k * (mh - ms)
                    y, x = int(p[1]), int(np.clip(p[0], 0, 575))
                    if not 0 <= y < 1020 or not m[y, x]:
                        w.append(np.nan)
                        continue
                    a = x - np.argmin(m[y, :x + 1][::-1]) if not m[y, :x + 1].all() else 0
                    b = x + np.argmin(m[y, x:]) if not m[y, x:].all() else 575
                    w.append(b - a if a > 0 and b < 575 else np.nan)
                row += [float(m.sum())] + w
            rows.append(row)
            if i in (len(fs) // 4, len(fs) // 2, len(fs) - 1):
                tiles += [f, o7, o8]
            if args.video:
                if video is None:
                    video = cv2.VideoWriter(os.path.join(args.out, c["name"] + ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (576 * 3, 1024))
                video.write(np.hstack([f, o7, o8]))
        if video is not None:
            video.release()
        cv2.imwrite(os.path.join(args.out, c["name"] + ".jpg"), np.hstack([cv2.resize(x, (324, 576), interpolation=cv2.INTER_AREA) for x in tiles]), [1, 88])
        a = np.log(np.array(rows) + 1e-6)[8:]
        with np.errstate(all="ignore"):
            d = np.nanmean(np.abs(a[5:] - a[:-5]), 0) * 100
            size = np.exp(np.nanmedian(a[:, 5:8] - a[:, 1:4], 0))
        total.append(np.r_[d, size])
        print(f"{c['name']:>24} area, chest, waist, hips change %: key 7 {d[:4].round(1)} key 8 {d[4:].round(1)}  width key 8 / key 7 {size.round(2)}", flush=True)
    m = np.nanmean(np.array(total), 0)
    print("mean: key 7", m[:4].round(2), "key 8", m[4:8].round(2), "width key 8 / key 7", m[8:].round(2))


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    main()
