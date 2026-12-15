"""Step 4: run CatVTON on the 300 paired and 300 unpaired benchmark pairs.

Each setting writes runs/<setting>/<kind>/<person>__<garment>.png and runs/<setting>/<kind>/timing.csv
(seconds per image and peak GPU memory). Finished images are skipped, so the job can be restarted.
The engine only sees the person with the mask area greyed out (nothing of the old top leaks in).
Pauses while somebody streams on the live try-on server (shared GPU).

usage: 04_run_catvton.py --version vitonhd --size 384x512 --steps 10 20 30 50
"""
import argparse
import csv
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, gpu_share, masks, paths  # noqa: E402
from dtio.tryon import load_engine  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--version", default="vitonhd", choices=["vitonhd", "mix"])
ap.add_argument("--size", default="384x512")
ap.add_argument("--steps", type=int, nargs="+", default=[20])
ap.add_argument("--kinds", nargs="+", default=["paired", "unpaired"])
ap.add_argument("--limit", type=int, default=0, help="only the first N pairs (tests)")
args = ap.parse_args()
W, H = map(int, args.size.split("x"))

eng = load_engine("catvton", version=args.version, size=(W, H))
for steps in args.steps:
    setting = f"catvton_{args.version}_{W}x{H}_s{steps}"
    for kind in args.kinds:
        out_dir = paths.RUNS / setting / kind
        out_dir.mkdir(parents=True, exist_ok=True)
        tfile = out_dir / "timing.csv"
        new = not tfile.exists()
        with open(tfile, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["person", "garment", "seconds", "peak_vram_gb"])
            todo = data.pairs(kind)[: args.limit or None]
            t0, done = time.time(), 0
            for p, g in todo:
                out = out_dir / f"{p}__{g}.png"
                if out.exists():
                    continue
                gpu_share.wait_until_free()
                m = data.tryon_mask(p)
                person = Image.fromarray(masks.grey_out(data.person(p), m))
                img = eng.try_on(person, m, data.garment(g), data.garment_mask(g), steps=steps, seed=0)
                img.save(out)
                w.writerow([p, g, f"{eng.last['seconds']:.4f}", f"{eng.last['peak_vram_gb']:.3f}"])
                f.flush()
                done += 1
            print(f"{setting} {kind}: {done} new images in {time.time() - t0:.0f} s", flush=True)
print("finished", flush=True)
