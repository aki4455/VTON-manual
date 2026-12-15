"""Step 5: run the classical engine on the 300 paired and 300 unpaired benchmark pairs (CPU).

Same inputs as CatVTON: the person with the mask area greyed out, the mask, the garment photo and its mask.
Extra hints, all taken from what is visible or from the dataset's annotations:
  keypoints (OpenPose), the garment's parts (body / sleeves), the skin colour of the visible face,
  and which visible pixels are background. Writes runs/classical/<kind>/ like 04_run_catvton.py.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, masks, paths  # noqa: E402
from dtio.tryon import load_engine  # noqa: E402

eng = load_engine("classical")
for kind in ["paired", "unpaired"]:
    out_dir = paths.RUNS / "classical" / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out_dir / "timing.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["person", "garment", "seconds", "peak_vram_gb"])
        for p, g in data.pairs(kind):
            m = data.tryon_mask(p)
            mb = np.array(m) > 127
            person = data.person(p)
            parse = data.person_parse(p)
            face = np.isin(parse, masks.DATASET["face"]) & ~mb
            skin = np.median(np.array(person)[face], 0) if face.sum() > 50 else None
            img = eng.try_on(Image.fromarray(masks.grey_out(person, m)), m, data.garment(g), data.garment_mask(g),
                             kp=data.keypoints(p), garment_parts=data.garment_parts(g), skin_rgb=skin,
                             background=(parse == 0) & ~mb)
            img.save(out_dir / f"{p}__{g}.png")
            w.writerow([p, g, f"{eng.last['seconds']:.4f}", "0"])
    print(kind, f"{time.time() - t0:.0f} s", flush=True)
