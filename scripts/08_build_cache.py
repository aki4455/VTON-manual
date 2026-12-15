"""Step 8: the demo's cache (plan B): 6 demo persons x 30 garments, made with CatVTON in advance.

The 30 garments are query targets, so typing a test query in the demo finds a garment that has a cached
result. Uses the VITON-HD weights at 384x512 with 50 steps (the demo persons are 384x512 test photos).
Writes runs/cache/<person>__<garment>.png. Pauses while somebody streams on the live try-on.
"""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, gpu_share, masks, paths  # noqa: E402
from dtio.tryon import load_engine  # noqa: E402

sp = data.splits()
out = paths.RUNS / "cache"
out.mkdir(parents=True, exist_ok=True)
eng = load_engine("catvton", version="vitonhd", size=(384, 512), steps=50)
n = 0
for p in sp["cache_persons"]:
    m = data.tryon_mask(p)
    person = Image.fromarray(masks.grey_out(data.person(p), m))
    for g in sp["cache_garments"]:
        f = out / f"{p}__{g}.png"
        if f.exists():
            continue
        gpu_share.wait_until_free()
        eng.try_on(person, m, data.garment(g), data.garment_mask(g), seed=0).save(f)
        n += 1
print("cache: made", n, "images; total", len(list(out.glob("*.png"))), flush=True)
