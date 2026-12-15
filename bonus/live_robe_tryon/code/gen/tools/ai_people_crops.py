"""portrait pictures (576 x 1024, as the page sends them) of one upright adult, cut from the downloaded photos
python crops.py <from> <to>   writes data/train_people/crops/<id>.jpg and crops_<from>.jsonl"""
import json, os, sys, random, time, cv2, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4")
P = "/home/user/projects/VTON-advanced/"
sys.path.insert(0, P + "RTV"); os.chdir(P + "RTV")
import torch, live_pose, live_parser
cv2.setNumThreads(4); torch.set_num_threads(4)
D = P + "data/train_people/"; os.makedirs(D + "crops", exist_ok=True)
a, b = int(sys.argv[1]), int(sys.argv[2])
L = json.load(open(D + "meta/picked.json"))[a:b]
pose, parser = live_pose.Pose(), live_parser.Parser()
HEAD, FG = live_parser.HEAD, None
out = open(D + f"crops_{a:05d}.jsonl", "w"); why = {}; n = 0; t0 = time.time()
def no(x): why[x] = why.get(x, 0) + 1
for o in L:
    rnd = random.Random(o["id"])
    im = cv2.imread(f"{D}raw/{o['id']}.jpg")
    if im is None: no("not downloaded"); continue
    h, w = im.shape[:2]
    if np.mean(cv2.cvtColor(cv2.resize(im, (64, 64)), cv2.COLOR_BGR2HSV)[..., 1]) < 18: no("grey"); continue
    x0, x1, y0, y1 = o["box"]
    pts = pose(im, (x0 * w, y0 * h, x1 * w, y1 * h))
    if pts is None: no("no person"); continue
    p, s = pts.xy, pts.score
    if min(s[5], s[6]) < 0.45 or max(s[:5]) < 0.4: no("no shoulders or head"); continue
    ms = (p[5] + p[6]) / 2; mh = (p[11] + p[12]) / 2
    hips = min(s[11], s[12]) > 0.35 and 0 < mh[0] < w and mh[1] < 0.99 * h
    sw = float(np.linalg.norm(p[5] - p[6]))
    u = float(np.linalg.norm(ms - mh)) if hips else 1.40 * sw
    if not hips and sw < 0.2 * w: no("no hips, narrow"); continue
    if u < 110: no("too small"); continue
    if hips and abs(ms[0] - mh[0]) > 0.62 * max(mh[1] - ms[1], 1): no("not upright"); continue
    if hips and mh[1] - ms[1] < 0.6 * u: no("not upright"); continue
    if p[0][1] > ms[1] - 0.12 * u: no("head low"); continue
    if sw > 0.25 * u and abs(p[5][1] - p[6][1]) > 0.75 * abs(p[5][0] - p[6][0]): no("shoulders tilted"); continue
    if hips and min(s[13], s[14]) > 0.5 and (p[13][1] + p[14][1]) / 2 < mh[1] - 0.1 * u: no("legs up"); continue
    knees_up = hips and min(s[13], s[14]) > 0.5 and (p[13][1] + p[14][1]) / 2 < mh[1] + 0.35 * u
    top = min(p[:5][s[:5] > 0.3][:, 1].min(), p[0][1]) - 0.40 * u
    ok = None
    for _ in range(6):
        kind = rnd.choices(["full", "knee", "waist", "near"], [0.22, 0.30, 0.36, 0.12])[0]
        H = {"full": rnd.uniform(4.0, 4.8), "knee": rnd.uniform(2.9, 3.7), "waist": rnd.uniform(2.1, 2.8), "near": rnd.uniform(1.6, 2.0)}[kind] * u
        Hmax = min(h, w * 16 / 9)
        if H > Hmax * 1.02:
            if H > Hmax * 1.45: continue
            H = Hmax
        W = H * 9 / 16
        if W < 250: continue
        yt = top - rnd.uniform(0.02, 0.18) * H
        if H < 3.8 * u: yt = min(yt, ms[1] - 0.12 * H)
        yt = float(np.clip(yt, 0, h - H))
        xl = float(np.clip(ms[0] - W / 2 + rnd.uniform(-0.10, 0.10) * W, 0, w - W))
        if ms[1] - yt < 0.10 * H or ms[1] - yt > 0.62 * H: continue
        if not (0.12 * W < ms[0] - xl < 0.88 * W): continue
        ok = (xl, yt, W, H, kind); break
    if ok is None: no("no portrait picture fits"); continue
    xl, yt, W, H, kind = ok
    m = np.float32([[576 / W, 0, -xl * 576 / W], [0, 1024 / H, -yt * 1024 / H]])
    part = im[int(yt):int(yt + H) + 1, int(xl):int(xl + W) + 1]
    crop = cv2.resize(part, (576, 1024), interpolation=cv2.INTER_AREA if W > 576 else cv2.INTER_CUBIC)
    if crop.mean() < 22: no("dark"); continue
    q = p * np.array([576 / W, 1024 / H]) + m[:, 2]
    pr = parser(crop)[0]; pr = pr * pr; pr = pr / pr.sum(0, keepdim=True)
    head = (pr[HEAD].sum(0) > 0.5).cpu().numpy().astype(np.uint8)
    k, lab, st, _ = cv2.connectedComponentsWithStats(head)
    if k < 2: no("no head in the picture"); continue
    areas = sorted([int(st[j, 4]) for j in range(1, k)], reverse=True)
    if len(areas) > 1 and areas[1] > 0.22 * areas[0]: no("two heads"); continue
    fg = float((pr[0] < 0.5).float().mean())
    if fg < 0.10: no("person small"); continue
    pose.reset(); again = pose(crop)
    if again is None: no("lost"); continue
    if np.linalg.norm(again.xy[5] - q[5]) > 0.12 * u * 576 / W or np.linalg.norm(again.xy[6] - q[6]) > 0.12 * u * 576 / W: no("other person"); continue
    front = p[5][0] > p[6][0]
    c = float((p[5][0] - p[6][0]) / max(0.72 * u, 1))
    view = "side" if abs(c) < 0.45 else ("front" if c > 0 else "back")
    cv2.imwrite(f"{D}crops/{o['id']}.jpg", crop, [1, 94]); n += 1
    out.write(json.dumps(dict(id=o["id"], crop=[round(float(v), 1) for v in (xl, yt, W, H)], kind=kind, view=view, c=round(c, 2), hips=bool(hips), sitting=bool(knees_up), tl=round(u * 576 / W, 1), sw=round(sw * 576 / W, 1))) + "\n"); out.flush()
print(n, "pictures from", len(L), "photos in", round(time.time() - t0), "s;", dict(sorted(why.items(), key=lambda v: -v[1])))
