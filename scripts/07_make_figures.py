"""Step 7: picture figures for the report and slides (results/figures/).

qualitative_unpaired.jpg -- 5 people in someone else's garment: classical, ours (Engine C) and CatVTON settings
qualitative_paired.jpg   -- 3 people in their own garment, next to the real photo
steps_strip.jpg          -- one try-on with 5 / 10 / 20 / 30 / 50 denoising steps
failures.jpg             -- the 3 worst paired results (LPIPS) of each engine (classical, ours, CatVTON)
refine_training.png      -- engine C's training: the scores of the 100 held-out people after every 5 passes
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, masks, metrics, paths  # noqa: E402

FIG = paths.RESULTS / "figures"
TW, TH = 192, 256
try:
    FONT = ImageFont.load_default(size=15)
except TypeError:
    FONT = ImageFont.load_default()


def run_img(run, kind, p, g):
    f = paths.RUNS / run / kind / f"{p}__{g}.png"
    return Image.open(f).convert("RGB") if f.exists() else None


def grid(rows, header, out, label_h=24):
    cols = len(header)
    sheet = Image.new("RGB", (cols * TW, label_h + len(rows) * TH), "white")
    d = ImageDraw.Draw(sheet)
    for c, h in enumerate(header):
        d.text((c * TW + 6, 4), h, fill=(20, 20, 20), font=FONT)
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            if im is None:
                continue
            sheet.paste(im.resize((TW, TH), Image.LANCZOS), (c * TW, label_h + r * TH))
    sheet.save(FIG / out, quality=92)
    print("wrote", out)


SETTINGS = [("classical", "Classical (CPU)"), ("refine_B", "Ours (C)"), ("catvton_vitonhd_384x512_s10", "CatVTON 10 steps"),
            ("catvton_vitonhd_384x512_s20", "CatVTON 20 steps"), ("catvton_vitonhd_384x512_s50", "CatVTON 50 steps"),
            ("catvton_mix_768x1024_s30", "CatVTON mix 1024")]
SETTINGS = [s for s in SETTINGS if (paths.RUNS / s[0]).exists()]
rng = np.random.default_rng(7)

# 1. unpaired examples: 5 pairs, garment types mixed (seeded)
unp = data.pairs("unpaired")
pick = [unp[i] for i in rng.choice(len(unp), 5, replace=False)]
rows = [[data.person(p), data.garment(g)] + [run_img(r, "unpaired", p, g) for r, _ in SETTINGS] for p, g in pick]
grid(rows, ["Person", "Garment"] + [n for _, n in SETTINGS], "qualitative_unpaired.jpg")

# 2. paired examples, with what the engines see
par = data.pairs("paired")
pick = [par[i] for i in rng.choice(len(par), 3, replace=False)]
rows = [[data.person(p), data.garment(g), Image.fromarray(masks.grey_out(data.person(p), data.tryon_mask(p)))]
        + [run_img(r, "paired", p, g) for r, _ in SETTINGS] for p, g in pick]
grid(rows, ["Real photo", "Garment", "Engine input"] + [n for _, n in SETTINGS], "qualitative_paired.jpg")

# 3. denoising steps
p, g = unp[3]
steps = [s for s in [5, 10, 20, 30, 50] if (paths.RUNS / f"catvton_vitonhd_384x512_s{s}").exists()]
row = [data.person(p), data.garment(g)] + [run_img(f"catvton_vitonhd_384x512_s{s}", "unpaired", p, g) for s in steps]
grid([row], ["Person", "Garment"] + [f"{s} steps" for s in steps], "steps_strip.jpg")

# 4. failures: the 3 worst paired results (LPIPS) of each engine, side by side
blocks, head, worst = [], [], {}
for run, name in [("classical", "Classical"), ("refine_B", "Ours (C)"), ("catvton_vitonhd_384x512_s50", "CatVTON 50 steps")]:
    if not (paths.RUNS / run / "paired").exists():
        continue
    gen = [run_img(run, "paired", p, g) for p, g in par]
    if any(x is None for x in gen):
        continue
    _, lp = metrics.ssim_lpips(gen, [data.person(p) for p, _ in par])
    block = []
    for i in np.argsort(-lp)[:3]:
        p, g = par[i]
        block.append([data.person(p), data.garment(g), gen[i]])
        worst.setdefault(run, []).append(p)
        print(name, p, "LPIPS %.3f" % lp[i])
    blocks.append(block)
    head += ["Real photo", "Garment", f"{name}, LPIPS"]
if len(blocks) >= 2:
    grid([sum(rows_, []) for rows_ in zip(*blocks)], head, "failures.jpg")
    import json  # noqa: E402
    (FIG / "failures.json").write_text(json.dumps(worst, indent=1))      # the report's text checks these people


# 5. engine C's training curves (validation people only; the benchmark is not used here)
import csv  # noqa: E402
import json  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logs = {st: paths.ROOT / "logs" / f"refine_train_{st}.csv" for st in "AB"}
if all(f.exists() for f in logs.values()):
    rows = {st: list(csv.DictReader(open(f))) for st, f in logs.items()}
    n1 = float(rows["A"][-1]["epoch"])
    info_f = paths.RESULTS / "refine_info.json"
    info = json.loads(info_f.read_text()) if info_f.exists() else {}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), dpi=160)
    for ax, (k, lab) in zip(axes, [("val_ssim", "SSIM, whole picture (higher is better)"),
                                   ("val_l1_mask", "L1 error inside the mask (lower is better)")]):
        for st, off, c in [("A", 0.0, "#0f766e"), ("B", n1, "#c9184a")]:
            rr = rows[st][1:]                    # row 0 is the start: the untrained network, or stage 1's end
            xs = [off + float(r["epoch"]) for r in rr]
            ys = [float(r[k]) for r in rr]
            if st == "B":                       # stage 2 starts where stage 1 ended
                xs, ys = [n1] + xs, [float(rows["A"][-1][k])] + ys
            ax.plot(xs, ys, "o-", color=c, ms=3, lw=1.5, label="stage 1: L1 + SSIM" if st == "A" else "stage 2: + discriminator")
        kb = info.get("stages", {}).get("B", {})
        kr = [r for r in rows["B"][1:] if kb.get("kept") == "best" and round(float(r["epoch"])) == kb.get("kept_epoch")]
        if kr:                                   # the stage-2 checkpoint that became engine C (lowest validation LPIPS)
            ax.plot(n1 + float(kr[0]["epoch"]), float(kr[0][k]), "*", color="#c9184a", ms=12, mec="white", mew=0.8,
                    zorder=5, label="kept checkpoint (engine C)")
        ref = info.get("val_classical", {}).get({"val_ssim": "ssim", "val_l1_mask": "l1_mask"}[k])
        if ref is not None:
            ax.axhline(ref, color="#888888", ls="--", lw=0.9)
            ax.text(0.98, ref, "classical engine", transform=ax.get_yaxis_transform(), color="#666666", fontsize=7,
                    va="bottom", ha="right")
        if k == "val_ssim":                      # the untrained start is far below; keep the useful range visible
            lo = min(float(r[k]) for st in "AB" for r in rows[st][1:])
            ax.set_ylim(min(lo, ref if ref is not None else lo) - 0.01, None)
        else:
            hi = max(float(r[k]) for st in "AB" for r in rows[st][1:])
            ax.set_ylim(None, max(hi, ref if ref is not None else hi) * 1.08)
        ax.set_xlabel("passes over the training data")
        ax.set_title(lab, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7, frameon=False, loc="center right")      # clear of the curves and the dashed line
    fig.tight_layout()
    fig.savefig(FIG / "refine_training.png")
    print("wrote refine_training.png")
