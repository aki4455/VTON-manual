"""Step 7b: pictures made for the slides (results/figures/slide_*.jpg).

slide_title.jpg      -- person, garment, classical result, CatVTON result (2 x 2, dark background)
slide_classical.jpg  -- engine A: garment points -> body points -> result
slide_catvton.jpg    -- engine B: masked person + garment -> result
slide_examples.jpg   -- 3 unpaired examples: person, garment, classical, ours (Engine C), CatVTON
slide_refine.jpg     -- engine C: input, classical result, our network's result, real photo (the paired pair with
                        the median LPIPS gain, so a typical case, not the best one)
slide_demo.jpg       -- the demo's three steps, made with the demo's own functions (uses the GPU once;
                        skip with --no-demo)

The pairs are fixed indexes into data/subset/pairs_unpaired.txt, chosen by eye from a contact sheet
for variety (print, colour block, long sleeves). Re-run after new try-on runs.
"""
import json
import sys
import textwrap
import types
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dtio import data, gpu_share, masks, paths  # noqa: E402
from dtio.tryon import load_engine  # noqa: E402

FIG = paths.RESULTS / "figures"
TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
DARK, LIGHT, INK, MUTED = (31, 32, 65), (228, 229, 241), (43, 45, 66), (92, 95, 122)
RASP, TEAL = (201, 24, 74), (15, 118, 110)
BEST = "catvton_vitonhd_384x512_s20"       # the setting the demo uses by default
OURS = "refine_B"                          # Engine C, the training stage the demo uses
UNP = data.pairs("unpaired")
TITLE_PAIR, ENGINE_PAIR, EXAMPLE_PAIRS = 72, 60, [48, 84, 252]
DEMO_QUERY = "to'q ko'k, xantal rang va oq yo'l-yo'l uzun yengli kofta"


def font(size, bold=False):
    return ImageFont.truetype(str(TTF / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def result(run, p, g, kind="unpaired"):
    return Image.open(paths.RUNS / run / kind / f"{p}__{g}.png").convert("RGB")


def have(run):
    return all((paths.RUNS / run / k / "timing.csv").exists() for k in ("paired", "unpaired"))


def rounded(im, r=14):
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, im.width - 1, im.height - 1], r, fill=255)
    out = Image.new("RGBA", im.size)
    out.paste(im.convert("RGB"), (0, 0), m)
    return out


def classical_run(p, g, eng):
    person, mask, parse = data.person(p), data.tryon_mask(p), data.person_parse(p)
    mb = np.asarray(mask) > 127
    face = np.isin(parse, masks.DATASET["face"]) & ~mb
    skin = np.median(np.asarray(person)[face], 0) if face.sum() > 50 else None
    out = eng.try_on(Image.fromarray(masks.grey_out(person, mask)), mask, data.garment(g), data.garment_mask(g),
                     kp=data.keypoints(p), garment_parts=data.garment_parts(g), skin_rgb=skin,
                     background=(parse == 0) & ~mb)
    return out, eng.last


def strip(panels, labels, out, tile=(384, 512), gap=16, label_h=66, bg="white", fg=INK, top=True):
    W = len(panels) * tile[0] + (len(panels) - 1) * gap
    sheet = Image.new("RGB", (W, tile[1] + label_h), bg)
    d = ImageDraw.Draw(sheet)
    f = font(42, bold=True)
    for i, (im, lab) in enumerate(zip(panels, labels)):
        x = i * (tile[0] + gap)
        y = label_h if top else 0
        t = rounded(im.resize(tile, Image.LANCZOS))
        sheet.paste(t, (x, y), t)
        d.text((x + 4, 8 if top else tile[1] + 8), lab, fill=fg, font=f)
    sheet.save(FIG / out, quality=92)
    print("wrote", out, sheet.size)


def dots(im, pts, colours, r=7):
    im = im.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    for (x, y), c in zip(pts, colours):
        d.ellipse([x - r, y - r, x + r, y + r], fill=c, outline="white", width=2)
    return im


COLOURS = {"sh": (201, 24, 74), "pit": (245, 130, 32), "hem": (37, 99, 235), "side": (124, 58, 237),
           "neck": (15, 118, 110), "cuff": (219, 39, 119)}


def landmark_points(L):
    """The named control points (shoulder seams, armpits, hem corners, sides, neck, cuffs), one colour per kind."""
    pts, cols = [], []
    for k, v in L.items():
        if isinstance(v, np.ndarray) and v.shape == (2,) and k.split("_")[0] in COLOURS:
            pts.append(v)
            cols.append(COLOURS[k.split("_")[0]])
    for side in ("r", "l"):
        s = L.get(f"sleeve_{side}")
        if isinstance(s, dict) and "cuff" in s:
            pts.append(np.asarray(s["cuff"], float))
            cols.append(COLOURS["cuff"])
    return pts, cols


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    eng = load_engine("classical")

    # 1. title: 2 x 2 on the slide's dark colour
    p, g = UNP[TITLE_PAIR]
    cl, _ = classical_run(p, g, eng)
    tiles = [data.person(p), data.garment(g), cl, result(BEST, p, g)]
    labs = ["Person", "Garment", "A  Classical", "B  CatVTON"]
    tw, th, gap, lh = 384, 512, 24, 60
    sheet = Image.new("RGB", (2 * tw + gap, 2 * (th + lh) + gap), DARK)
    d = ImageDraw.Draw(sheet)
    for i, (im, lab) in enumerate(zip(tiles, labs)):
        x, y = (i % 2) * (tw + gap), (i // 2) * (th + lh + gap)
        t = rounded(im.resize((tw, th), Image.LANCZOS), 18)
        sheet.paste(t, (x, y), t)
        d.text((x + 2, y + th + 8), lab, fill=LIGHT, font=font(38, bold=True))
    sheet.save(FIG / "slide_title.jpg", quality=92)
    print("wrote slide_title.jpg", sheet.size)

    # 2. engine A: garment points -> body points -> result (same pair as engine B)
    p, g = UNP[ENGINE_PAIR]
    cl, last = classical_run(p, g, eng)
    gp, gc = landmark_points(last["landmarks_garment"])
    bp, bc = landmark_points(last["landmarks_body"])
    strip([dots(data.garment(g), gp, gc), dots(data.person(p), bp, bc), cl],
          ["1  Garment", "2  Body", "3  Result"], "slide_classical.jpg")

    # 3. engine B: masked person + garment -> result
    strip([Image.fromarray(masks.grey_out(data.person(p), data.tryon_mask(p))), data.garment(g), result(BEST, p, g)],
          ["1  Masked", "2  Garment", "3  Result"], "slide_catvton.jpg")

    # 4. examples: rows of person, garment, classical, (ours,) CatVTON
    labs = ["Person", "Garment", "A Classical"] + (["C Ours"] if have(OURS) else []) + ["B CatVTON"]
    cols = {"C Ours": TEAL, "B CatVTON": RASP}
    n = len(labs)
    tw, th, gap, lh = 288, 384, 10, 62
    sheet = Image.new("RGB", (n * tw + (n - 1) * gap, lh + 3 * th + 2 * gap), "white")
    d = ImageDraw.Draw(sheet)
    for c, lab in enumerate(labs):
        d.text((c * (tw + gap) + 2, 6), lab, fill=cols.get(lab, INK), font=font(38, bold=True))
    for r, idx in enumerate(EXAMPLE_PAIRS):
        p, g = UNP[idx]
        cl, _ = classical_run(p, g, eng)
        ims = [data.person(p), data.garment(g), cl] + ([result(OURS, p, g)] if have(OURS) else []) + [result(BEST, p, g)]
        for c, im in enumerate(ims):
            t = rounded(im.resize((tw, th), Image.LANCZOS), 12)
            sheet.paste(t, (c * (tw + gap), lh + r * (th + gap)), t)
    sheet.save(FIG / "slide_examples.jpg", quality=92)
    print("wrote slide_examples.jpg", sheet.size)

    # 4b. engine C: what the network changes, on a typical paired case (median LPIPS gain over classical)
    if have(OURS):
        from dtio import metrics
        par = data.pairs("paired")
        real = [data.person(p) for p, _ in par]
        _, lp_cl = metrics.ssim_lpips([result("classical", p, g, "paired") for p, g in par], real)
        _, lp_c = metrics.ssim_lpips([result(OURS, p, g, "paired") for p, g in par], real)
        gain = np.asarray(lp_cl) - np.asarray(lp_c)
        i = int(np.argsort(gain)[len(gain) // 2])
        p, g = par[i]
        print(f"engine C example: {p}, LPIPS {lp_cl[i]:.3f} -> {lp_c[i]:.3f}; "
              f"better on {(gain > 0).mean():.0%} of the 300 paired pairs")
        (FIG / "slide_refine.json").write_text(json.dumps({
            "person": p, "garment": g, "lpips_classical": float(lp_cl[i]), "lpips_ours": float(lp_c[i]),
            "share_better_than_classical": float((gain > 0).mean()), "n_pairs": len(gain)}, indent=1))
        strip([Image.fromarray(masks.grey_out(data.person(p), data.tryon_mask(p))), result("classical", p, g, "paired"),
               result(OURS, p, g, "paired"), data.person(p)],
              ["Input", "A Classical", "C Ours", "Real photo"], "slide_refine.jpg")

    # 5. the demo's three steps, made with the demo's own handler functions
    if "--no-demo" in sys.argv:
        return
    if gpu_share.someone_streaming():
        print("someone is using the live try-on: skipping the demo picture (uses the GPU)")
        return
    import importlib.util
    sys.argv = ["app"]
    spec = importlib.util.spec_from_file_location("app", ROOT / "scripts" / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    st, ov, msg1 = app.use_demo(types.SimpleNamespace(index=2))
    gal, hits, msg2 = app.search(DEMO_QUERY, "Hybrid (recommended)")
    gid, _ = app.choose(hits, types.SimpleNamespace(index=0))
    app.try_on(st, gid, "CatVTON (diffusion model, GPU, 384×512, 20 steps)")            # first call loads the model
    res, msg3 = app.try_on(st, gid, "CatVTON (diffusion model, GPU, 384×512, 20 steps)")
    print(msg1, "|", msg2, "|", msg3)
    (FIG / "slide_demo.json").write_text(json.dumps({"person": st["id"], "query": DEMO_QUERY, "hits": hits,
                                                     "search_msg": msg2, "tryon_msg": msg3}, ensure_ascii=False))

    th, lh = 512, 62
    mid_w, arrow = 600, 70
    W = 384 + arrow + mid_w + arrow + 384
    sheet = Image.new("RGB", (W, lh + th), "white")
    d = ImageDraw.Draw(sheet)
    fb = font(36, bold=True)
    # panel 1: the person and the area that will be redrawn
    t = rounded(ov.resize((384, th), Image.LANCZOS), 14)
    sheet.paste(t, (0, lh), t)
    d.text((2, 6), "1  Your photo", fill=INK, font=fb)
    d.rounded_rectangle([12, lh + 12, 226, lh + 62], 12, fill=(15, 118, 110))
    d.text((26, lh + 18), "✓ Pose OK", fill="white", font=font(30, bold=True))
    # panel 2: the query and the top 5
    x2 = 384 + arrow
    d.text((x2 + 2, 6), "2  Describe it", fill=INK, font=fb)
    d.rounded_rectangle([x2, lh + 10, x2 + mid_w, lh + 130], 12, fill=(241, 242, 246), outline=(200, 202, 214), width=2)
    for i, line in enumerate(textwrap.wrap(DEMO_QUERY, 30)):
        d.text((x2 + 18, lh + 22 + i * 42), line, fill=INK, font=font(32))
    tw2, gap2 = 112, 10
    for i, h in enumerate(hits):
        x = x2 + i * (tw2 + gap2)
        im = Image.open(paths.SUBSET / "cloth" / f"{h}.png").convert("RGB").resize((tw2, int(tw2 * 4 / 3)), Image.LANCZOS)
        t = rounded(im, 10)
        y = lh + 160
        sheet.paste(t, (x, y), t)
        if i == 0:
            d.rounded_rectangle([x - 4, y - 4, x + tw2 + 4, y + int(tw2 * 4 / 3) + 4], 12, outline=RASP, width=5)
        d.text((x + 4, y + int(tw2 * 4 / 3) + 10), f"#{i + 1}", fill=RASP if i == 0 else MUTED, font=font(30, bold=True))
    d.text((x2, lh + 410), "Top 5 of 300 garments", fill=MUTED, font=font(30))
    # panel 3: the result with its stamp
    x3 = x2 + mid_w + arrow
    t = rounded(res.resize((384, th), Image.LANCZOS), 14)
    sheet.paste(t, (x3, lh), t)
    d.text((x3 + 2, 6), "3  Try it on", fill=INK, font=fb)
    for xa in (384 + 12, x2 + mid_w + 12):
        y = lh + th // 2
        d.polygon([(xa, y - 14), (xa + 30, y - 14), (xa + 30, y - 28), (xa + arrow - 24, y), (xa + 30, y + 28),
                   (xa + 30, y + 14), (xa, y + 14)], fill=(160, 164, 184))
    sheet.save(FIG / "slide_demo.jpg", quality=92)
    print("wrote slide_demo.jpg", sheet.size)


if __name__ == "__main__":
    main()
