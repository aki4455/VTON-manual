"""Leaves out photos that may show children: by Open Images' own picture labels (checked by people, and found by a machine).
Writes data/train_people/meta/not_adult.json; removes those pictures (raw, crops, dressed) from the training data."""
import csv
import glob
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "train_people")
YOUNG = {"/m/0ytgt": "Child", "/m/01bgsw": "Toddler", "/m/01bl7v": "Boy", "/m/05r655": "Girl", "/m/0bgmt1": "Child model", "/m/0jnvp": "Baby",
         "/m/01ft5b": "Kindergarten", "/m/0f571": "Diaper", "/m/0ldpy": "Adolescent", "/m/021dfr": "Youth", "/m/01h_1n": "Playground"}
LIMIT = {"Girl": 0.9, "Youth": 0.8, "Adolescent": 0.8, "Playground": 0.8}  # (a machine calls young women "girl", too)

ids = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(D, "raw", "*.jpg"))}
ids |= {json.loads(l)["id"] for f in glob.glob(os.path.join(D, "crops_*.jsonl")) for l in open(f)}
out, why = {}, Counter()
for part in ("validation", "test"):
    for kind in ("human", "machine"):
        for r in csv.DictReader(open(os.path.join(D, "meta", f"{part}-annotations-{kind}-imagelabels.csv"))):
            name = YOUNG.get(r["LabelName"])
            if name is None or r["ImageID"] not in ids:
                continue
            c = float(r["Confidence"])
            if c >= (0.5 if kind == "human" else LIMIT.get(name, 0.6)):
                out.setdefault(r["ImageID"], []).append(f"{name} {kind} {c:.1f}")
                why[name + " " + kind] += 1
json.dump(out, open(os.path.join(D, "meta", "not_adult.json"), "w"), indent=0)
gone = 0
for i in out:
    for sub in ("raw", "crops", "dressed"):
        p = os.path.join(D, sub, i + ".jpg")
        if os.path.exists(p):
            os.remove(p)
            gone += sub == "crops"
print(len(ids), "photos,", len(out), "left out,", gone, "of them had a training picture;", dict(why))
