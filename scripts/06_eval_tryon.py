"""Step 6: score every try-on run in runs/ with SSIM, LPIPS (paired), FID and KID (paired and unpaired).

FID/KID reference set: all 2,032 real person photos of the VITON-HD test split.
"Real photos" row: the 300 real photos of our subset against the same reference -- the best score a
300-image set can get (FID is biased upwards for small sets; KID is not).
Writes results/tryon_results.json, results/tryon_table.md, results/figures/speed_quality.png.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, gpu_share, metrics, paths  # noqa: E402

cache = paths.RESULTS / "cache"
cache.mkdir(parents=True, exist_ok=True)
gpu_share.wait_until_free()

ref_file = cache / "ref_inception_2048.npy"
if ref_file.exists():
    ref = np.load(ref_file)
else:
    imgs = [data.to_image(r["image"]) for r in data.iter_rows(["image"])]
    ref = metrics.inception_features(imgs)
    np.save(ref_file, ref)
print("reference features", ref.shape, flush=True)

ids = data.ids()
gt = {i: data.person(i) for i in ids}
res = json.loads((paths.RESULTS / "tryon_results.json").read_text()) if (paths.RESULTS / "tryon_results.json").exists() else {}
real = metrics.inception_features([gt[i] for i in ids])
res["real_photos"] = {"paired": {"fid": metrics.fid(real, ref), "kid": metrics.kid(real, ref)}}
res["real_photos"]["unpaired"] = res["real_photos"]["paired"]

for run in sorted(p for p in paths.RUNS.iterdir() if p.is_dir()):
    for kind in ["paired", "unpaired"]:
        d = run / kind
        prs = data.pairs(kind)
        files = [d / f"{p}__{g}.png" for p, g in prs]
        if not all(f.exists() for f in files):
            print("skip (not finished):", run.name, kind, flush=True)
            continue
        key = f"{run.name}/{kind}"
        stamp = max(f.stat().st_mtime for f in files)
        if key in res.get("runs", {}) and res["runs"][key].get("stamp") == stamp:
            continue
        gen = [Image.open(f).convert("RGB") for f in files]
        r = {"stamp": stamp, "n": len(gen)}
        f_gen = metrics.inception_features(gen)
        r["fid"] = metrics.fid(f_gen, ref)
        r["kid"] = metrics.kid(f_gen, ref)
        if kind == "paired":
            s, l = metrics.ssim_lpips(gen, [gt[p] for p, _ in prs])
            r["ssim"], r["ssim_std"], r["lpips"], r["lpips_std"] = float(s.mean()), float(s.std()), float(l.mean()), float(l.std())
        with open(d / "timing.csv") as fh:
            rows = list(csv.DictReader(fh))
        sec = np.array([float(x["seconds"]) for x in rows])
        r["sec_median"], r["sec_p95"] = float(np.median(sec)), float(np.percentile(sec, 95))
        r["vram_gb"] = float(max(float(x["peak_vram_gb"]) for x in rows))
        res.setdefault("runs", {})[key] = r
        print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "stamp"}, flush=True)
        (paths.RESULTS / "tryon_results.json").write_text(json.dumps(res, indent=1))

(paths.RESULTS / "tryon_results.json").write_text(json.dumps(res, indent=1))

# ---- table ----
NAMES = {"classical": "Classical (perspective + TPS), CPU",
         "refine_A": "Ours: classical + our U-Net (stage 1: L1 + SSIM)",
         "refine_B": "Ours: classical + our U-Net (stage 2: + discriminator)"}


def nice(run):
    if run in NAMES:
        return NAMES[run]
    _, ver, size, st = run.split("_")
    return f"CatVTON {ver} {size.replace('x', '×')}, {st[1:]} steps"


runs = sorted({k.split("/")[0] for k in res.get("runs", {})},
              key=lambda r: (r != "classical", r.split("_")[1:3] if r != "classical" else "", int(r.split("_s")[-1]) if "_s" in r else 0))
L = ["| Engine | SSIM ↑ | LPIPS ↓ | FID paired ↓ | KID×1000 paired ↓ | FID unpaired ↓ | KID×1000 unpaired ↓ | s / image | GPU memory |",
     "|---|---|---|---|---|---|---|---|---|"]
rp = res["real_photos"]["paired"]
L.append(f"| Real photos (best possible for 300 images) | 1 | 0 | {rp['fid']:.2f} | {rp['kid'][0]*1000:.2f} | {rp['fid']:.2f} | {rp['kid'][0]*1000:.2f} | – | – |")
for run in runs:
    p, u = res["runs"].get(f"{run}/paired"), res["runs"].get(f"{run}/unpaired")
    def g(d, k, f="{:.3f}", scale=1.0):
        if d is None or k not in d:
            return "–"
        v = d[k][0] if isinstance(d[k], (list, tuple)) else d[k]
        return f.format(v * scale)
    mem = "CPU only" if run == "classical" else g(p or u, "vram_gb", "{:.1f} GB")
    L.append(f"| {nice(run)} | {g(p, 'ssim')} | {g(p, 'lpips')} | {g(p, 'fid', '{:.2f}')} | {g(p, 'kid', '{:.2f}', 1000)} | "
             f"{g(u, 'fid', '{:.2f}')} | {g(u, 'kid', '{:.2f}', 1000)} | {g(p or u, 'sec_median', '{:.2f}')} | {mem} |")
(paths.RESULTS / "tryon_table.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

# ---- speed-quality curve: CatVTON at 384x512 by number of denoising steps, plus the "mix" weights ----
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
done = lambda r: f"{r}/paired" in res["runs"] and f"{r}/unpaired" in res["runs"]  # noqa: E731
cur = sorted([r for r in runs if r.startswith("catvton_vitonhd_384x512_s") and done(r)], key=lambda r: int(r.split("_s")[-1]))
extra = [(r, lab) for r, lab in [("catvton_mix_384x512_s30", "mix, 30 steps"),
                                 ("catvton_mix_768x1024_s30", "mix 768×1024, 30 steps")] if done(r)]
ours = [(r, lab) for r, lab in [("refine_A", "ours, stage 1"), ("refine_B", "ours, stage 2")] if done(r)]
if cur:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), dpi=160)
    for ax, (k, kind, lab, fmt) in zip(axes, [("lpips", "paired", "LPIPS, paired (lower is better)", "{:.3f}"),
                                              ("fid", "unpaired", "FID, unpaired (lower is better)", "{:.1f}")]):
        xs = [res["runs"][f"{r}/{kind}"]["sec_median"] for r in cur]
        ys = [res["runs"][f"{r}/{kind}"][k] for r in cur]
        ax.plot(xs, ys, "o-", color="#1f4e79", ms=4)
        for x, y, r in zip(xs, ys, cur):
            ax.annotate(r.split("_s")[-1] + " steps", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
        for r, lab2 in extra:
            x, y = res["runs"][f"{r}/{kind}"]["sec_median"], res["runs"][f"{r}/{kind}"][k]
            ax.plot([x], [y], "s", color="#c9184a", ms=4.5)
            ax.annotate(lab2, (x, y), textcoords="offset points", xytext=(-4, -11), fontsize=7, color="#c9184a",
                        ha="right")
        for r, lab2 in ours:                                     # Engine C (classical part on the CPU)
            x, y = res["runs"][f"{r}/{kind}"]["sec_median"], res["runs"][f"{r}/{kind}"][k]
            ax.plot([x], [y], "D", color="#0f766e", ms=4.5)
            ax.annotate(lab2, (x, y), textcoords="offset points", xytext=(5, -3), fontsize=7, color="#0f766e")
        if kind == "unpaired":
            fl = res["real_photos"]["unpaired"]["fid"]
            ax.axhline(fl, color="#888888", ls="--", lw=0.9)
            ax.text(0.98, fl, "real photos", transform=ax.get_yaxis_transform(), color="#666666", fontsize=7,
                    va="bottom", ha="right")
        title = lab
        if f"classical/{kind}" in res["runs"]:
            title += "\nclassical engine: " + fmt.format(res["runs"][f"classical/{kind}"][k]) + ", far above this chart"
        ally = ys + [res["runs"][f"{r}/{kind}"][k] for r, _ in extra + ours]
        lo, hi = min(ally), max(ally)
        if kind == "unpaired":
            lo = min(lo, res["real_photos"]["unpaired"]["fid"])
        span = max(hi - lo, {"lpips": 0.02, "fid": 6.0}[k])      # a minimum range, so tiny differences look tiny
        mid = (hi + lo) / 2
        ax.set_ylim(mid - span * 0.62, mid + span * 0.62)
        ax.set_xscale("log")
        allx = xs + [res["runs"][f"{r}/{kind}"]["sec_median"] for r, _ in extra + ours]
        ax.set_xlim(min(allx) / 1.4, max(allx) * 1.4)
        ticks = [t for t in [0.25, 0.5, 1, 2, 4, 8, 16] if min(allx) / 1.4 <= t <= max(allx) * 1.4]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_xlabel("seconds per image (log scale)")
        ax.set_title(title, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(paths.RESULTS / "figures" / "speed_quality.png")
