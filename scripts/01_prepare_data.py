"""Step 1: pick the seeded 300-item subset of the VITON-HD test split and prepare it.

Writes data/subset/:
  person/, cloth/, cloth_mask/, cloth_parse/, parse/, dense/  (PNG, 384x512, copied from the dataset)
  pose/<id>.json                                              (OpenPose BODY_25)
  mask/<id>.png                                               (OUR try-on mask, see dtio/masks.py)
  ids.txt, pairs_paired.txt, pairs_unpaired.txt, splits.json
and results/figures/mask_examples.jpg (a visual check of the masks).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, masks, paths, pose  # noqa: E402

S = paths.SUBSET
for d in ["person", "cloth", "cloth_mask", "cloth_parse", "parse", "dense", "pose", "mask"]:
    (S / d).mkdir(parents=True, exist_ok=True)

# 1. the subset: 300 of 2,032 ids, fixed seed
all_rows = list(data.iter_rows(["image", "openpose_json"]))
all_ids = sorted(data.item_id(r) for r in all_rows)
print("test split:", len(all_ids), "items")
rng = np.random.default_rng(data.SEED)
subset = sorted(rng.choice(all_ids, data.N_SUBSET, replace=False).tolist())
(S / "ids.txt").write_text("\n".join(subset) + "\n")

# 2. copy the subset's files
want = set(subset)
cols = ["image", "cloth", "cloth_mask", "cloth_parse", "parse", "dense", "openpose_json"]
for row in data.iter_rows(cols):
    i = data.item_id(row)
    if i not in want:
        continue
    data.to_image(row["image"]).save(S / "person" / f"{i}.png")
    data.to_image(row["cloth"]).save(S / "cloth" / f"{i}.png")
    cm = np.array(data.to_image(row["cloth_mask"], "L"))
    Image.fromarray(((cm > 127) * 255).astype(np.uint8)).save(S / "cloth_mask" / f"{i}.png")
    for k in ["cloth_parse", "parse", "dense"]:        # label maps are stored as grey values
        Image.fromarray(np.array(data.to_image(row[k]))[..., 0]).save(S / k / f"{i}.png")
    (S / "pose" / f"{i}.json").write_text(row["openpose_json"])

# 3. our try-on masks
for i in subset:
    reg = masks.regions(data.person_parse(i), masks.DATASET)
    hands = np.isin(data.person_dense(i), masks.DENSE_HANDS)
    m = masks.tryon_mask(reg, data.keypoints(i), hands=hands)
    Image.fromarray(m).save(S / "mask" / f"{i}.png")

# 4. pairs: paired = own garment; unpaired = someone else's garment (a seeded derangement)
(S / "pairs_paired.txt").write_text("".join(f"{i} {i}\n" for i in subset))
while True:
    perm = rng.permutation(len(subset))
    if not np.any(perm == np.arange(len(subset))):
        break
(S / "pairs_unpaired.txt").write_text("".join(f"{subset[a]} {subset[b]}\n" for a, b in enumerate(perm)))

# 5. search queries: 50 target garments, split by garment (17 tuning, 33 test; x3 languages = 51 / 99 queries)
targets = rng.choice(subset, 50, replace=False).tolist()
# 6. the demo's cache: 6 persons x 30 garments (the garments are query targets, so a test query finds them)
good = []
for i in subset:
    kp = data.keypoints(i)
    names = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip"]
    if all(pose.ok(kp, n, 0.5) for n in names):
        good.append(i)
cache_persons = sorted(rng.choice(good, 6, replace=False).tolist())
splits = {"seed": data.SEED, "query_targets": targets, "tune": targets[:17], "test": targets[17:],
          "cache_persons": cache_persons, "cache_garments": targets[:30]}
(S / "splits.json").write_text(json.dumps(splits, indent=1))

# 7. a visual check of 24 masks
fig = paths.RESULTS / "figures"
fig.mkdir(parents=True, exist_ok=True)
show = rng.choice(subset, 24, replace=False)
W, H = 160, 213
sheet = Image.new("RGB", (W * 8, H * 3), "white")
for k, i in enumerate(show):
    img = np.array(data.person(i)).astype(np.float32)
    m = np.array(data.tryon_mask(i))[..., None] > 127
    out = np.where(m, img * 0.35 + np.array([40, 200, 255]) * 0.65, img)
    tile = Image.fromarray(out.astype(np.uint8)).resize((W, H))
    ImageDraw.Draw(tile).text((4, 4), i, fill=(255, 255, 0))
    sheet.paste(tile, (W * (k % 8), H * (k // 8)))
sheet.save(fig / "mask_examples.jpg", quality=90)
print("subset:", len(subset), "| good poses:", len(good), "| cache persons:", cache_persons)
print("mask area (share of the image): mean %.3f" % np.mean(
    [(np.array(data.tryon_mask(i)) > 127).mean() for i in subset]))
