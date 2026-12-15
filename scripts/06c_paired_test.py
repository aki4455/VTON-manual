"""Step 6c: paired tests on the 300 paired cases (run after step 6).

SSIM and LPIPS give one value per image, and all engines are scored on the same 300 people, so two engines can be
compared image by image. For each comparison this writes the mean difference with a 95% bootstrap interval
(10,000 resamples of the 300 people), the share of images where the first engine is better, and the p-value of the
Wilcoxon signed-rank test. Output: results/tryon_paired_tests.json (read by the report).

Main question: engine C (ours, refine_B) and CatVTON with 20 steps have almost the same mean LPIPS. Is either one
really better?
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, metrics, paths  # noqa: E402

COMPARE = [("refine_B", "catvton_vitonhd_384x512_s20"), ("refine_B", "classical"), ("refine_B", "refine_A"),
           ("catvton_vitonhd_384x512_s20", "classical")]
N_BOOT, SEED = 10_000, 0

T = json.loads((paths.RESULTS / "tryon_results.json").read_text())["runs"]
pairs = data.pairs("paired")
real = [data.person(p) for p, _ in pairs]
per = {}
for run in sorted({r for c in COMPARE for r in c}):
    gen = [Image.open(paths.RUNS / run / "paired" / f"{p}__{g}.png").convert("RGB") for p, g in pairs]
    s, lp = metrics.ssim_lpips(gen, real)
    per[run] = {"ssim": np.asarray(s, dtype=np.float64), "lpips": np.asarray(lp, dtype=np.float64)}
    # the same numbers as Table 3 (step 6), image by image
    assert abs(per[run]["lpips"].mean() - T[f"{run}/paired"]["lpips"]) < 1e-3, run
    assert abs(per[run]["ssim"].mean() - T[f"{run}/paired"]["ssim"]) < 1e-3, run
    print(f"{run}: SSIM {per[run]['ssim'].mean():.4f}, LPIPS {per[run]['lpips'].mean():.4f}", flush=True)

rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(pairs), (N_BOOT, len(pairs)))       # the same resamples for every comparison
out = {"n": len(pairs), "resamples": N_BOOT, "seed": SEED, "tests": {}}
for a, b in COMPARE:
    res = {}
    for m, higher_better in (("ssim", True), ("lpips", False)):
        d = per[a][m] - per[b][m]                                 # a minus b, image by image
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        res[m] = {"mean_a": float(per[a][m].mean()), "mean_b": float(per[b][m].mean()), "diff": float(d.mean()),
                  "ci95": [float(lo), float(hi)], "share_a_better": float(((d > 0) if higher_better else (d < 0)).mean()),
                  "wilcoxon_p": float(wilcoxon(per[a][m], per[b][m]).pvalue)}
        r = res[m]
        print(f"{a} vs {b}, {m}: {r['mean_a']:.4f} vs {r['mean_b']:.4f}, difference {r['diff']:+.4f} "
              f"(95% interval {lo:+.4f} to {hi:+.4f}), {a} better on {r['share_a_better']:.0%}, "
              f"Wilcoxon p = {r['wilcoxon_p']:.2g}", flush=True)
    out["tests"][f"{a} vs {b}"] = res
(paths.RESULTS / "tryon_paired_tests.json").write_text(json.dumps(out, indent=1))
print("wrote results/tryon_paired_tests.json")
