"""photos with one large adult person in them (Open Images, validation and test)"""
import csv, collections, json, random
D = "/home/user/projects/VTON-advanced/data/train_people/"
PERSON, KID = {"/m/01g317", "/m/04yx4", "/m/03bt1vf"}, {"/m/01bl7v", "/m/05r655"}
out = []
for part in ("validation", "test"):
    per = collections.defaultdict(list)
    for r in csv.DictReader(open(D + f"meta/{part}-bbox.csv")):
        if r["LabelName"] in PERSON or r["LabelName"] in KID:
            per[r["ImageID"]].append((float(r["XMin"]), float(r["XMax"]), float(r["YMin"]), float(r["YMax"]), r["LabelName"] in KID, r["IsDepiction"] == "1", r["IsGroupOf"] == "1", r["IsInside"] == "1"))
    for i, bs in per.items():
        if any(b[4] for b in bs): continue  # no children
        if any(b[5] or b[6] for b in bs): continue
        bs = sorted(bs, key=lambda b: -(b[1] - b[0]) * (b[3] - b[2]))
        keep = []
        for b in bs:  # the same person is often boxed twice (Person and Man)
            dup = False
            for k in keep:
                ix = max(min(b[1], k[1]) - max(b[0], k[0]), 0) * max(min(b[3], k[3]) - max(b[2], k[2]), 0)
                a, c = (b[1] - b[0]) * (b[3] - b[2]), (k[1] - k[0]) * (k[3] - k[2])
                if ix / max(min(a, c), 1e-6) > 0.75: dup = True
            if not dup: keep.append(b)
        b = keep[0]; w, h = b[1] - b[0], b[3] - b[2]; a = w * h
        if h < 0.55 or a < 0.10 or w < 0.12: continue
        if len(keep) > 1 and (keep[1][1] - keep[1][0]) * (keep[1][3] - keep[1][2]) > 0.30 * a: continue
        if len(keep) > 4: continue
        out.append(dict(id=i, part=part, box=b[:4]))
random.seed(5); random.shuffle(out)
json.dump(out, open(D + "meta/picked.json", "w")); print(len(out), "photos picked")
hs = [o["box"][3] - o["box"][2] for o in out]; print("tall boxes > 0.8:", sum(h > 0.8 for h in hs), " wide-ish:", sum((o["box"][1] - o["box"][0]) > 0.5 for o in out))
