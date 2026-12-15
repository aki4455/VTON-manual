"""Step 12 (Engine C): the training set for our U-Net, from the VITON-HD test-split people NOT in the benchmark.

The benchmark uses 300 of the 2,032 people (01_prepare_data.py). The other 1,732 people and their garments are
never used in any test, so the network can learn from them. For each one (paired: the person's own garment):
    our try-on mask (dtio.masks, as in step 1), the classical engine's result and its warped garment layer
    (dtio.tryon.classical, the same hints as step 5), and the body points as a stick figure.
The target is the real photo. 100 of them (seed 2026) are kept apart for validation during training.

Writes data/refine/items/<id>_{person,classical,warp}.jpg, <id>_{walpha,mask,skel}.png and data/refine/split.json.
CPU only (about 3 minutes with 4 processes).
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, masks, paths, pose  # noqa: E402
from dtio.tryon.classical import ClassicalEngine  # noqa: E402
from dtio.tryon.refine import skeleton  # noqa: E402

OUT = paths.DATA / "refine"
ITEMS = OUT / "items"
COLS = ["image", "cloth", "cloth_mask", "cloth_parse", "parse", "dense", "openpose_json"]
N_VAL = 100
ENG = None


def work(row):
    global ENG
    cv2.setNumThreads(1)
    if ENG is None:
        ENG = ClassicalEngine()
    i = data.item_id(row)
    try:
        person = data.to_image(row["image"])
        cloth = data.to_image(row["cloth"])
        cm = np.array(data.to_image(row["cloth_mask"], "L"))
        cmask = Image.fromarray(((cm > 127) * 255).astype(np.uint8))
        cparts = np.array(data.to_image(row["cloth_parse"]))[..., 0]
        parse = np.array(data.to_image(row["parse"]))[..., 0]
        dense = np.array(data.to_image(row["dense"]))[..., 0]
        kp = pose.from_openpose(row["openpose_json"])
        if not kp:
            return i, False, "no person in the pose file"
        reg = masks.regions(parse, masks.DATASET)
        m = masks.tryon_mask(reg, kp, hands=np.isin(dense, masks.DENSE_HANDS))
        mimg = Image.fromarray(m)
        mb = m > 127
        if mb.mean() < 0.02:
            return i, False, "empty try-on mask"
        face = np.isin(parse, masks.DATASET["face"]) & ~mb
        skin = np.median(np.array(person)[face], 0) if face.sum() > 50 else None
        out = ENG.try_on(Image.fromarray(masks.grey_out(person, mimg)), mimg, cloth, cmask, kp=kp,
                         garment_parts=cparts, skin_rgb=skin, background=(parse == 0) & ~mb)
        L = ENG.last
        person.save(ITEMS / f"{i}_person.jpg", quality=95)
        out.save(ITEMS / f"{i}_classical.jpg", quality=95)
        Image.fromarray(L["warp_rgb"]).save(ITEMS / f"{i}_warp.jpg", quality=95)
        Image.fromarray(L["warp_alpha"]).save(ITEMS / f"{i}_walpha.png")
        mimg.save(ITEMS / f"{i}_mask.png")
        Image.fromarray(skeleton(kp, *person.size)).save(ITEMS / f"{i}_skel.png")
        return i, True, ""
    except Exception as e:                                   # a few annotations break the classical engine
        return i, False, f"{type(e).__name__}: {e}"


def rows_outside_benchmark():
    bench = set(data.ids())
    for row in data.iter_rows(COLS):
        if data.item_id(row) not in bench:
            yield row


if __name__ == "__main__":
    ITEMS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done, failed = [], {}
    with Pool(4) as pool:
        for n, (i, ok, why) in enumerate(pool.imap_unordered(work, rows_outside_benchmark(), chunksize=8), 1):
            (done.append(i) if ok else failed.__setitem__(i, why))
            if n % 200 == 0:
                print(f"{n} done, {len(failed)} failed, {time.time() - t0:.0f} s", flush=True)
    done.sort()
    rng = np.random.default_rng(data.SEED)
    val = sorted(rng.choice(done, N_VAL, replace=False).tolist())
    train = [i for i in done if i not in set(val)]
    assert not set(done) & set(data.ids())                  # never a benchmark person
    (OUT / "split.json").write_text(json.dumps({"seed": data.SEED, "train": train, "val": val,
                                                "failed": failed}, indent=1))
    print(f"train {len(train)}, val {len(val)}, failed {len(failed)}, {time.time() - t0:.0f} s", flush=True)
    for i, why in list(failed.items())[:10]:
        print("  failed:", i, why)
