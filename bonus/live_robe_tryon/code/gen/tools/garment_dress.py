"""The AI teacher dresses the mannequin pictures (tools/garment_mannequin.py) in a garment, for its cut-out pictures
(tools/garment_build.py): the front picture for views up to 90 degrees round, the back picture beyond.
    cd gen && ~/miniconda3/envs/fashn/bin/python -u tools/garment_dress.py <garment> <mannequin dir> <out dir>
writes for every body_<a>.png: dressed_<a>.png (576 x 864, the mannequin picture's own framing) and seg_<a>.png (FASHN's
human parser: label ids; labels.json: the ids and which labels are this garment's). The joints are found later with the live
server's own detector (tools/garment_build.py).
The views after the first must show the same garment: how much of each upper arm and forearm it covers and where its hem
is (on the mannequin's parts_<a>.png) are compared with the front's; if they differ (2026-12-05: the AI drew a blazer's
back with short sleeves), the view is drawn again with other seeds, and with the spec's other back pictures
("back_candidates", tools/garment_back.py --candidates: a too plain back was read as another garment), and the first that
matches kept, else the closest (dress.json: the numbers and the back picture chosen, "back").
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai_teacher as A  # noqa: E402
import garment_spec  # noqa: E402
from fashn_vton import pipeline as fp  # noqa: E402


PART = dict(trunk=2, up_l=3, up_r=4, low_l=5, low_r=6)


def coverage(seg, parts, garment_ids):
    """How much of each arm part the garment covers, and its hem: the lowest garment row over the trunk's middle half, as a
    share of the trunk's height (from its top)."""
    g = np.isin(seg, garment_ids)
    out = {}
    for n in ("up_l", "up_r", "low_l", "low_r"):
        p = parts == PART[n]
        out[n] = round(float(g[p].mean()), 3) if p.sum() > 150 else None
    t = parts == PART["trunk"]
    ys, xs = np.nonzero(t)
    if len(ys):
        x0, x1 = np.percentile(xs, [25, 75]).astype(int)
        rows = np.nonzero(g[:, x0:x1 + 1].mean(1) > 0.5)[0]
        out["hem"] = round(float((rows.max() - ys.min()) / max(1, ys.max() - ys.min())), 3) if len(rows) else None
    else:
        out["hem"] = None
    return out


def mismatch(a, b):
    """0: the same garment; the mean difference of the arm parts' coverage plus the hem's (a share of the trunk)."""
    arms = [abs(a[n] - b[n]) for n in ("up_l", "up_r", "low_l", "low_r") if a.get(n) is not None and b.get(n) is not None]
    hem = abs(a["hem"] - b["hem"]) if a.get("hem") is not None and b.get("hem") is not None else 0.0
    return (float(np.mean(arms)) if arms else 0.0) + hem


def main():
    name, mq, out = sys.argv[1:4]
    spec = garment_spec.load(name)
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(6)
    T = A.Teacher(spec.category)
    T.garment("front", A.picture(spec.path("front")), spec.front_type)
    back = spec.path("back")
    backs = [os.path.join(spec.folder, c) for c in spec.get("back_candidates") or []] or [back]
    if not back:  # (no back picture: the front's for every view)
        T.garment("back", A.picture(spec.path("front")), spec.front_type)
    info = json.load(open(os.path.join(mq, "mannequin.json")))
    json.dump(dict(ids=fp.FASHN_LABELS_TO_IDS, garment=fp.BODY_COVERAGE_TO_FASHN_LABELS.get(fp.CATEGORY_TO_BODY_COVERAGE.get(spec.category))),
              open(os.path.join(out, "labels.json"), "w"))
    ids = fp.FASHN_LABELS_TO_IDS
    garment_ids = [ids[k] for k in fp.BODY_COVERAGE_TO_FASHN_LABELS.get(fp.CATEGORY_TO_BODY_COVERAGE.get(spec.category))]
    first, record, chosen = None, {}, None
    for key, view in sorted(info["views"].items(), key=lambda kv: (abs(kv[1]["angle"]), kv[1]["angle"])):
        ang = view["angle"]
        bgr = cv2.imread(os.path.join(mq, f"body_{key}.png"))
        parts = cv2.resize(cv2.imread(os.path.join(mq, f"parts_{key}.png"), cv2.IMREAD_GRAYSCALE), (576, 864), interpolation=cv2.INTER_NEAREST)
        ca, pose = T.person(bgr)
        assert ca.shape[:2] == (864, 576), ca.shape  # (2:3 like the model's input: no padding)
        best, side = None, "front" if abs(ang) <= 90 else "back"
        pictures = [None] if side == "front" or not back else ([chosen] if chosen else backs)
        seeds = (42, 7, 1234, 99, 2026, 5) if len(pictures) == 1 else (42, 7, 1234, 99)
        for pic in pictures:
            if pic is not None:
                T.garment("back", A.picture(pic), spec.back_type)
            for seed in seeds:
                x = T.sample(ca, pose, side, seed=seed)
                rgb = ((x + 1) * 127.5).round().clamp(0, 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                seg = np.asarray(T.pipe.hp_model.predict(rgb), np.uint8)
                cov = coverage(seg, parts, garment_ids)
                off = 0.0 if first is None else mismatch(first, cov)
                print(f"  {key} {os.path.basename(pic) if pic else side} seed {seed}: {cov} off {off:.3f}", flush=True)
                if best is None or off < best[0]:
                    best = (off, seed, rgb, seg, cov, pic)
                if off <= 0.12:
                    break
            if best[0] <= 0.12:
                break
        off, seed, rgb, seg, cov, pic = best
        if pic is not None and chosen is None:
            chosen = pic
            if pic != backs[0] or len(pictures) > 1:
                T.garment("back", A.picture(pic), spec.back_type)
        first = first or cov
        record[key] = dict(angle=ang, seed=seed, cover=cov, off=round(off, 3), picture=os.path.basename(pic) if pic else side)
        cv2.imwrite(os.path.join(out, f"dressed_{key}.png"), rgb[..., ::-1])
        cv2.imwrite(os.path.join(out, f"seg_{key}.png"), seg)
        print("dressed", key, "seed", seed, "off %.3f" % off + ("  (STILL DIFFERENT from the front: look at it)" if off > 0.12 else ""), flush=True)
    json.dump(dict(views=record, back=os.path.basename(chosen) if chosen else None), open(os.path.join(out, "dress.json"), "w"), indent=1)
    print("dressing finished", flush=True)


if __name__ == "__main__":
    main()
