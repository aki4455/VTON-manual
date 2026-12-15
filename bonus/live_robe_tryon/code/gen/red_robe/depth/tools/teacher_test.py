"""A short test of the AI teacher (gen/tools/ai_teacher.py: FASHN VTON 1.5) with other garment pictures, before the long
run: the same people and the same seed as the real run; each "look" is a front and a back picture.

    cd gen/tools && ~/miniconda3/envs/fashn/bin/python -u ../red_robe/depth/tools/teacher_test.py <out folder> \
        --look folds=<front.png>,<back.png> --look deep=<front.png>,<back.png> [--front 10 --side 3 --back 3]
writes <out>/<look>/<id>.jpg (as the teacher writes them), <out>/sheet_<n>.jpg (rows: camera, key 8's teacher picture,
each look) and <out>/numbers.json (the red cloth's middle brightness L*, colourfulness, fold contrast in %).
"""
import argparse, glob, hashlib, json, os, sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(ROOT, "gen", "tools"))
D = os.path.join(ROOT, "data", "train_people")


def red(lab):
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    hue = np.degrees(np.arctan2(B, A)); C = np.hypot(A, B)
    return (np.clip((A - 12) / 10, 0, 1) * np.clip((48 - hue) / 10, 0, 1) * np.clip((hue + 15) / 10, 0, 1) * np.clip((C - 15) / 10, 0, 1)).astype(np.float32)


def numbers(bgr):
    """The red cloth of a picture: middle brightness (L*), colourfulness, fold contrast (%), as tools/flatness.py."""
    im = bgr.astype(np.float32) / 255
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB); m = red(lab)
    blur = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
    sel = (m > 0.8) & (blur(m, 9.0) > 0.7)
    if sel.sum() < 1500:
        return None
    lg = np.log(np.maximum(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 0.004))
    low = lambda s: blur(lg * m, s) / np.maximum(blur(m, s), 1e-3)
    band = (low(1.5) - low(9.0))[sel]
    return [round(float(np.median(lab[..., 0][sel])), 1), round(float(np.median(np.hypot(lab[..., 1], lab[..., 2])[sel])), 1),
            round(float(np.sqrt((band ** 2).mean())) * 100, 2)]


def people(want):
    rows = [json.loads(x) for f in sorted(glob.glob(os.path.join(D, "crops_*.jsonl"))) for x in open(f)]
    rows.sort(key=lambda o: hashlib.md5(o["id"].encode()).hexdigest())
    out, left = [], dict(want)
    for o in rows:
        if o["sitting"] or left.get(o["view"], 0) <= 0:
            continue
        old, prep = os.path.join(D, "dressed", o["id"] + ".jpg"), os.path.join(D, "prep", o["id"] + ".npz")
        if not (os.path.isfile(os.path.join(D, "crops", o["id"] + ".jpg")) and os.path.isfile(old) and os.path.getsize(old) > 1000 and os.path.isfile(prep)):
            continue
        iou, move, bg, redness, size = np.load(prep)["check"][:5]
        if iou < 0.62 or move > 0.30 or bg > 45 or redness < 0.70 or size < 0.10:  # (key 8's training took only these)
            continue
        left[o["view"]] -= 1
        out.append(o)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--look", action="append", required=True, help="name=<front picture>,<back picture>")
    ap.add_argument("--front", type=int, default=10); ap.add_argument("--side", type=int, default=3); ap.add_argument("--back", type=int, default=3)
    a = ap.parse_args()
    import torch
    import ai_teacher

    torch.set_num_threads(4)
    looks = [(x.split("=")[0], *x.split("=")[1].split(",")) for x in a.look]
    T = ai_teacher.Teacher("one-pieces")
    for name, front, back in looks:
        T.garment(name + "/front", ai_teacher.picture(front), "model")
        T.garment(name + "/back", ai_teacher.picture(back), "model")
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
    rows = people({"front": a.front, "side": a.side, "back": a.back})
    print("people:", len(rows), flush=True)
    nums, cells = {}, []
    for o in rows:
        cam = cv2.imread(os.path.join(D, "crops", o["id"] + ".jpg"))
        old = cv2.imread(os.path.join(D, "dressed", o["id"] + ".jpg"))
        ca, pose = T.person(cam)
        col, nums[o["id"]] = [cv2.resize(cam, (486, 864), interpolation=cv2.INTER_AREA), old], {"view": o["view"], "key 8": numbers(old)}
        for name, _, _ in looks:
            p = os.path.join(a.out, name, o["id"] + ".jpg")
            if not os.path.isfile(p):
                x = T.sample(ca, pose, name + ("/back" if o["view"] == "back" else "/front"))
                im = ((x + 1) * 127.5).round().clamp(0, 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                cv2.imwrite(p, cv2.cvtColor(im, cv2.COLOR_RGB2BGR)[:, 45:-45], [1, 96])
            im = cv2.imread(p)
            col.append(im); nums[o["id"]][name] = numbers(im)
        print(o["id"], o["view"], nums[o["id"]], flush=True)
        cells.append(np.vstack([cv2.resize(c, (324, 576), interpolation=cv2.INTER_AREA) for c in col]))
    for k in range(0, len(cells), 6):
        cv2.imwrite(os.path.join(a.out, f"sheet_{k // 6}.jpg"), np.hstack(cells[k:k + 6]), [1, 88])
    names = ["key 8"] + [n for n, _, _ in looks]
    mean = {}
    for view in ("front", "side", "back", "all"):
        sel = [v for v in nums.values() if (view == "all" or v["view"] == view) and all(v[n] for n in names)]
        if sel:
            mean[view] = {n: [round(float(np.mean([v[n][j] for v in sel])), 2) for j in range(3)] for n in names}
    print("MEAN (brightness L*, colourfulness, fold contrast %):", json.dumps(mean), flush=True)
    json.dump({"people": nums, "mean": mean}, open(os.path.join(a.out, "numbers.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
