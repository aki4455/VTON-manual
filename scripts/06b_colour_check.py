"""Step 6b (extra): a rough colour check. Does the try-on keep the garment's colour?

For each unpaired pair: the garment's median colour (inside the garment mask) against the result's median colour
inside the try-on mask, as a CIELAB distance (delta E; above about 25 the colours are clearly different).
It is rough: the try-on mask also contains some skin (arms, neck), so even a perfect result is not 0, and the
classical engine is penalised for its skin-coloured arms. Use it to compare the CatVTON settings with each other.
Writes results/colour_check.json and results/colour_check.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2lab

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, paths  # noqa: E402

RUNS = ["catvton_vitonhd_384x512_s20", "catvton_vitonhd_384x512_s30", "catvton_mix_384x512_s30",
        "catvton_mix_768x1024_s30", "classical"]
DARK_L = 30          # a garment is "dark" if its median lightness L* is below this
BIG = 25             # a delta E above this is a clearly different colour

prs = data.pairs("unpaired")
dark, err = [], {r: [] for r in RUNS}
for p, g in prs:
    gar = rgb2lab(np.asarray(data.garment(g).convert("RGB")) / 255.0)
    gm = np.asarray(data.garment_mask(g).convert("L").resize(data.garment(g).size)) > 127
    gcol = np.median(gar[gm], 0)
    dark.append(bool(gcol[0] < DARK_L))
    m = np.asarray(data.tryon_mask(p).convert("L")) > 127
    for r in RUNS:
        f = paths.RUNS / r / "unpaired" / f"{p}__{g}.png"
        out = rgb2lab(np.asarray(Image.open(f).convert("RGB")) / 255.0)
        err[r].append(float(np.linalg.norm(np.median(out[m], 0) - gcol)))

dark = np.array(dark)
res = {"n_pairs": len(prs), "n_dark": int(dark.sum()), "dark_L_below": DARK_L, "big_delta_e": BIG, "runs": {}}
L = ["| Run | mean ΔE, all | ΔE > 25, all | mean ΔE, dark garments | ΔE > 25, dark garments |", "|---|---|---|---|---|"]
for r in RUNS:
    e = np.array(err[r])
    d = {"mean_all": float(e.mean()), "big_all": float(np.mean(e > BIG)),
         "mean_dark": float(e[dark].mean()), "big_dark": float(np.mean(e[dark] > BIG))}
    res["runs"][r] = d
    L.append(f"| {r} | {d['mean_all']:.1f} | {d['big_all']:.0%} | {d['mean_dark']:.1f} | {d['big_dark']:.0%} |")
(paths.RESULTS / "colour_check.json").write_text(json.dumps(res, indent=1))
(paths.RESULTS / "colour_check.md").write_text(
    f"Rough colour check on the {len(prs)} unpaired pairs ({int(dark.sum())} dark garments). "
    "ΔE: CIELAB distance between the garment's median colour and the result's median colour inside the try-on "
    "mask. The mask also contains skin, so 0 is not reachable; compare the CatVTON rows with each other.\n\n"
    + "\n".join(L) + "\n")
print("\n".join(L))
