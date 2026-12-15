"""Portrait pictures (576 x 1024, as the page sends them) of one upright adult who is half-turned, turned sideways or seen
from behind, cut from the training clips (the turning plan, task 2). The rules are ai_people_crops.py's where they apply;
the turn is the live system's own (the body model checked with the joints, settled as ai_prep.py settles it).

    ~/miniconda3/envs/rtv/bin/python -u ai_people_video_crops.py [--per 8] [--only <id>,<id>]   (restartable)
reads  data/train_people/video/raw/mixkit_<id>.mp4, boxes/<id>.json (ai_people_video_detect.py)
writes data/train_people/video/crops/mx<id>_<frame>.jpg and video/done/<id>.json (the kept pictures' rows, as
       ai_people_crops.py's plus clip, frame, t, turn, angle, sharp; why the other frames were not kept). Nothing goes
       into the training people yet: ai_people_video_pick.py checks them all and moves the good ones there.

Per frame (4 a second): one clear large person (no other person an eighth as large beside them), shoulders and hips
inside the picture, the middle of the head too, a knee seen, upright, not sitting, no knee raised near the hips' height;
a portrait framing (full body, to the knees, to the waist, near) picked at random as ai_people_crops.py does; one head in
the picture; the live system must see the person.
Per clip: frames turned less than 30 degrees are left out (2,291 facing people are there already), and frames much less
sharp than the clip's sharp ones (motion blur). Of the rest at most --per are kept: people from the side and from behind
first, then the sharpest; at least 0.6 s apart from a kept one, and turned at least 15 degrees differently from it or in
another pose (the joints, measured in torso lengths, 0.15 apart on average), and not nearly the same picture."""
import argparse, glob, json, os, random, sys, time

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "train_people", "video")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "RTV"))
from ai_people_video_fetch import is_test, test_ids  # noqa: E402

W, H = 576, 1024
BINS = (("half-turned", 30, 60), ("side", 60, 120), ("back", 120, 181))


def angle_of(turn):
    """0 facing the camera, 180 the back to it."""
    return abs((turn + 180) % 360 - 180)


def bin_of(a):
    return next((n for n, lo, hi in BINS if lo <= a < hi), "facing")


def view_of(a):
    """ai_people_crops.py's groups (by the shoulders' spread: front, side within 0.45 of nothing, back), as turn angles;
    the teacher dresses "back" people in the garment's back picture."""
    return "front" if a < 63 else ("side" if a < 117 else "back")


def area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def main_person(boxes, w, h):
    """The one clear person, or (None, why)."""
    bs = sorted([b for b in boxes if b[4] >= 0.5], key=lambda b: -area(b))
    if not bs or bs[0][4] < 0.6:
        return None, "no clear person"
    m = bs[0]
    for o in boxes:
        if o is m or o[4] < 0.4:
            continue
        ix = area([max(o[0], m[0]), max(o[1], m[1]), min(o[2], m[2]), min(o[3], m[3])])
        if ix > 0.8 * area(o):
            continue  # (inside the person's box: a part of them; somebody behind them is found by the two heads below)
        if area(o) >= area(m) / 8:
            return None, "several people"
    if m[3] - m[1] < 0.35 * h:
        return None, "person small"
    return m, None


def framing(p, s, w, h, rnd):
    """ai_people_crops.py's checks and portrait framing on the frame's joints: ((xl, yt, W, H, kind), u) or (None, why)."""
    if min(s[5], s[6]) < 0.45:
        return None, "no shoulders"
    if min(p[k][0] for k in (5, 6, 11, 12)) < 0.01 * w or max(p[k][0] for k in (5, 6, 11, 12)) > 0.99 * w:
        return None, "cut by the side"  # (the body itself; a hand at the border is cut by the narrower portrait anyway)
    ms, mh = (p[5] + p[6]) / 2, (p[11] + p[12]) / 2
    if min(s[11], s[12]) < 0.35 or not (0 < mh[0] < w and mh[1] < 0.97 * h):
        return None, "no hips"
    knees = [k for k in (13, 14) if s[k] >= 0.5 and p[k][1] < 0.98 * h]
    if not knees:
        return None, "no knee seen"
    sw = float(np.linalg.norm(p[5] - p[6]))
    u = float(np.linalg.norm(ms - mh))
    if u < 110:
        return None, "too small"
    if abs(ms[0] - mh[0]) > 0.62 * max(mh[1] - ms[1], 1) or mh[1] - ms[1] < 0.6 * u:
        return None, "not upright"
    hs = [k for k in range(5) if s[k] > 0.2]
    hy = min(p[k][1] for k in hs) if hs else p[0][1]
    if hy > ms[1] - 0.12 * u:
        return None, "head low"
    if hy < 0.03 * h:
        return None, "head cut"
    if sw > 0.25 * u and abs(p[5][1] - p[6][1]) > 0.75 * abs(p[5][0] - p[6][0]):
        return None, "shoulders tilted"
    if any(s[k] > 0.5 and p[k][1] < mh[1] + 0.45 * u for k in (13, 14)):
        return None, "a leg raised"  # (dancers: a knee near the hips' height; nobody tries on clothes like that)
    if min(s[13], s[14]) > 0.5:
        ky = (p[13][1] + p[14][1]) / 2
        if ky < mh[1] - 0.1 * u:
            return None, "legs up"
        if ky < mh[1] + 0.35 * u:
            return None, "sitting"
    top = min(hy, ms[1] - 0.45 * u) - 0.40 * u
    for _ in range(6):
        kind = rnd.choices(["full", "knee", "waist", "near"], [0.22, 0.30, 0.36, 0.12])[0]
        Hc = {"full": rnd.uniform(4.0, 4.8), "knee": rnd.uniform(2.9, 3.7), "waist": rnd.uniform(2.1, 2.8), "near": rnd.uniform(1.6, 2.0)}[kind] * u
        Hmax = min(h, w * 16 / 9)
        if Hc > Hmax * 1.02:
            if Hc > Hmax * 1.45:
                continue
            Hc = Hmax
        Wc = Hc * 9 / 16
        if Wc < 250:
            continue
        yt = top - rnd.uniform(0.02, 0.18) * Hc
        if Hc < 3.8 * u:
            yt = min(yt, ms[1] - 0.12 * Hc)
        yt = float(np.clip(yt, 0, h - Hc))
        xl = float(np.clip(ms[0] - Wc / 2 + rnd.uniform(-0.10, 0.10) * Wc, 0, w - Wc))
        if ms[1] - yt < 0.10 * Hc or ms[1] - yt > 0.62 * Hc:
            continue
        if not (0.12 * Wc < ms[0] - xl < 0.88 * Wc):
            continue
        return (xl, yt, Wc, Hc, kind), u
    return None, "no portrait picture fits"


class Cutter:
    def __init__(self):
        import garment_spec
        import live_parser
        import live_pose
        from ai_prep import Prep

        self.prep = Prep(garment_spec.load("red_robe_video2_deep"))  # (the live keys 13 and 14 grew from it)
        self.pose = live_pose.Pose()
        self.parser = self.prep.live.parser
        self.HEAD = live_parser.HEAD

    def one(self, im, box, rnd):
        """A frame -> (crop, row) or (None, why)."""
        h, w = im.shape[:2]
        self.pose.reset()
        pts = self.pose(im, tuple(box[:4]))
        if pts is None:
            return None, "no joints"
        p, s = pts.xy, pts.score
        got, u = framing(p, s, w, h, rnd)
        if got is None:
            return None, u
        xl, yt, Wc, Hc, kind = got
        m = np.float32([[W / Wc, 0, -xl * W / Wc], [0, H / Hc, -yt * H / Hc]])
        part = im[int(yt):int(yt + Hc) + 1, int(xl):int(xl + Wc) + 1]
        crop = cv2.resize(part, (W, H), interpolation=cv2.INTER_AREA if Wc > W else cv2.INTER_CUBIC)
        if crop.mean() < 22:
            return None, "dark"
        q = p * np.array([W / Wc, H / Hc]) + m[:, 2]
        pr = self.parser(crop)[0]
        pr = pr * pr
        pr = pr / pr.sum(0, keepdim=True)
        head = (pr[self.HEAD].sum(0) > 0.5).cpu().numpy().astype(np.uint8)
        k, lab, st, _ = cv2.connectedComponentsWithStats(head)
        if k < 2:
            return None, "no head in the picture"
        areas = sorted([int(st[j, 4]) for j in range(1, k)], reverse=True)
        if len(areas) > 1 and areas[1] > 0.22 * areas[0]:
            return None, "two heads"
        fgm = (pr[0] < 0.5).cpu().numpy()
        if fgm.mean() < 0.10:
            return None, "person small"
        self.pose.reset()
        again = self.pose(crop)
        sc = W / Wc
        if again is None:
            return None, "lost"
        if np.linalg.norm(again.xy[5] - q[5]) > 0.12 * u * sc or np.linalg.norm(again.xy[6] - q[6]) > 0.12 * u * sc:
            return None, "other person"
        # sharpness: the person's fine detail at 288 x 512 (nearly the same for clips of 720 to 2160 lines)
        g = cv2.cvtColor(cv2.resize(crop, (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
        body = cv2.resize(fgm.astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST) > 0
        body = cv2.erode(body.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if body.sum() < 400:
            return None, "person small"
        sharp = float(lap[body].var())
        got = self.prep.layers(crop)
        if got is None:
            return None, "the live system sees nobody"
        fit = got[3]
        turn = float(fit["turn"])
        a = angle_of(turn)
        row = dict(crop=[round(float(v), 1) for v in (xl, yt, Wc, Hc)], kind=kind, view=view_of(a),
                   c=round(float(np.cos(np.radians(a))), 2), hips=True, sitting=False, tl=round(float(fit["tl"]), 1),
                   sw=round(float(np.linalg.norm(p[5] - p[6])) * sc, 1), turn=round(turn, 1), angle=round(a, 1),
                   sharp=round(sharp, 1))
        ms = (p[5] + p[6]) / 2
        row["_pose"] = ((p[5:17] - ms) / u).astype(np.float32)
        return crop, row


def thumb(crop):
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (36, 64), interpolation=cv2.INTER_AREA).astype(np.float32)


def choose(cands, per):
    """Per clip: the frames to keep (see the top)."""
    if not cands:
        return [], {}
    why = {}
    ref = float(np.percentile([c["row"]["sharp"] for c in cands], 80))
    rest = []
    for c in cands:
        if c["row"]["angle"] < 30:
            why["facing"] = why.get("facing", 0) + 1
        elif c["row"]["sharp"] < 0.5 * ref:
            why["blurred (for this clip)"] = why.get("blurred (for this clip)", 0) + 1
        else:
            rest.append(c)
    rest.sort(key=lambda c: (bin_of(c["row"]["angle"]) == "half-turned", -c["row"]["sharp"]))
    kept = []
    for c in rest:
        if len(kept) >= per:
            why["enough from this clip"] = why.get("enough from this clip", 0) + 1
            continue
        near = False
        for k in kept:
            dt = abs(c["row"]["t"] - k["row"]["t"])
            moved = float(np.linalg.norm(c["row"]["_pose"] - k["row"]["_pose"], axis=1).mean())
            if dt < 0.6 or (abs(c["row"]["angle"] - k["row"]["angle"]) < 15 and moved < 0.15) or np.abs(c["thumb"] - k["thumb"]).mean() < 5:
                near = True
                break
        if near:
            why["nearly the same as a kept one"] = why.get("nearly the same as a kept one", 0) + 1
            continue
        kept.append(c)
    return sorted(kept, key=lambda c: c["row"]["t"]), why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=8)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.chdir(os.path.join(ROOT, "RTV"))
    cv2.setNumThreads(3)
    torch.set_num_threads(3)
    for sub in ("crops", "done"):
        os.makedirs(os.path.join(D, sub), exist_ok=True)
    meta = {c["id"]: c for c in json.load(open(os.path.join(D, "clips.json")))} if os.path.isfile(os.path.join(D, "clips.json")) else {}
    only = set(x for x in a.only.split(",") if x)
    tests = test_ids()
    cutter = Cutter()
    t0, n_clips, n_kept = time.time(), 0, 0
    for bf in sorted(glob.glob(os.path.join(D, "boxes", "*.json"))):
        i = os.path.basename(bf)[:-5]
        out = os.path.join(D, "done", i + ".json")
        if (only and i not in only) or os.path.isfile(out) or is_test(i, tests):
            continue
        B = json.load(open(bf))
        want = {k: b for k, b in B["frames"]}
        cap = cv2.VideoCapture(os.path.join(D, "raw", f"mixkit_{i}.mp4"))
        cands, why, k = [], {}, 0
        last = max(want) if want else -1
        while k <= last:
            if k not in want:
                if not cap.grab():
                    break
                k += 1
                continue
            ok, im = cap.read()
            if not ok:
                break
            m, no = main_person(want[k], im.shape[1], im.shape[0])
            if m is None:
                why[no] = why.get(no, 0) + 1
            else:
                crop, row = cutter.one(im, m, random.Random(f"{i}_{k}"))
                if crop is None:
                    why[row] = why.get(row, 0) + 1
                else:
                    row.update(id=f"mx{i}_{k:05d}", clip=i, frame=k, t=round(k / B["fps"], 2))
                    cands.append(dict(row=row, crop=crop, thumb=thumb(crop)))
            k += 1
        cap.release()
        kept, why2 = choose(cands, a.per)
        for c in kept:
            cv2.imwrite(os.path.join(D, "crops", c["row"]["id"] + ".jpg"), c["crop"], [cv2.IMWRITE_JPEG_QUALITY, 94])
        for key, v in why2.items():
            why[key] = why.get(key, 0) + v
        for c in cands:
            c["row"].pop("_pose", None)
        rows = [c["row"] for c in kept]
        for r in rows:
            r["title"] = meta.get(i, {}).get("title", "")
        cand_list = [[c["row"]["frame"], c["row"]["angle"], c["row"]["sharp"]] for c in cands]
        json.dump(dict(rows=rows, why=why, frames=len(want), candidates=cand_list), open(out + ".part", "w"))
        os.replace(out + ".part", out)
        n_clips += 1
        n_kept += len(rows)
        bins = {}
        for r in rows:
            bins[bin_of(r["angle"])] = bins.get(bin_of(r["angle"]), 0) + 1
        print(i, len(want), "frames,", len(cands), "possible,", len(rows), "kept", bins, "|", n_kept, "in", n_clips, "clips,",
              round(time.time() - t0), "s", flush=True)
    print("crops finished:", n_kept, "pictures from", n_clips, "clips in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
