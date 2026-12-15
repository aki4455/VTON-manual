"""Brings new side and back pictures of the robe (task 6: turn_views.py, then gen/tools/puppet_views_bake.py) to the
look of a key's own side and back pictures (key 11: gen/red_robe/depth/puppet_v2/views.npz, key 12: puppet_v2_deep/),
keeping the new video's own folds, pattern and outline.

  - red velvet, its brightness in three layers (natural log of L*):
      height:  the median by the height on the robe            -> the key's median at that height;
      broad:   light and shade wider than about 35 pixels      -> the key's distribution (quantile mapping);
      folds:   from about 3 to 35 pixels                       -> the key's distribution (quantile mapping);
      grain:   finer than about 3 pixels                       -> times (key's strength / new strength);
    its colour (a*, b*) is the key's colour for that brightness, plus a half of the pixel's own difference;
  - gold embroidery: its brightness by quantiles (the new darkest gold becomes the key's darkest gold, and so on), its
    colour as the red's;
  - all else (belt, lining, trims, collar) stays.
In the new video the velvet gets more orange as it gets brighter and its gold is more orange than the key's, so velvet
and gold are told apart by a line in (brightness, hue): see classes().

usage: ~/miniconda3/envs/rtv/bin/python match_look.py <new puppet dir> <key's puppet dir> <out dir>
writes <out>/views.npz and <out>/look.json, and prints each layer's strength before and after (in percent of
brightness) next to the key's.
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

BAND = 32                                    # rows per height band (baked picture pixels)
FINE, BROAD = 3.0, 35.0                      # the layers' borders (Gaussian sigmas, baked picture pixels)
QS = np.concatenate([[0.1, 0.3], np.linspace(0.5, 99.5, 100), [99.7, 99.9]])


def lab_of(pic):
    return cv2.cvtColor(pic[..., :3].astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def ramp(x):
    return np.clip(x, 0, 1)


def classes(lab, alpha, kind):
    """Red velvet and gold embroidery weights, 0..1 each, red + gold <= 1. kind 'key': the keys' pictures (front_folds.py's
    red; gold yellow, hue over 50 degrees); kind 'new': the new video's (velvet below hue 34 + 0.3 L*, its dark
    shadows count even when nearly grey; gold above that line)."""
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    hue, C = np.degrees(np.arctan2(B, A)), np.hypot(A, B)
    if kind == "key":
        red = ramp((A - 12) / 10) * ramp((48 - hue) / 10) * ramp((hue + 15) / 10) * ramp((C - 15) / 10)
        gold = ramp((hue - 50) / 4) * ramp((98 - hue) / 8) * ramp((C - 14) / 6) * ramp((L - 12) / 6)
    else:
        sep = 34 + 0.3 * L
        dark = ramp((L - 5) / 10)                            # 0 in deep shadow, 1 from L* 15 up
        red = ramp((sep - hue) / 4 + 0.5) * ramp((hue + 15) / 10) * ramp((A - 3 - 9 * dark) / 4) * ramp((C - 5 - 10 * dark) / 5)
        gold = ramp((hue - sep) / 4 + 0.5) * ramp((98 - hue) / 8) * ramp((C - 12) / 6) * ramp((L - 14) / 6)
    s = np.maximum(red + gold, 1.0)
    inside = alpha > 250
    return (red / s * inside).astype(np.float32), (gold / s * inside).astype(np.float32)


def layers(lab, red):
    """log L* and its blurs over the velvet only: returns lg, at FINE, at BROAD."""
    lg = np.log(np.maximum(lab[..., 0], 0.5))
    w = (red > 0.5).astype(np.float32)
    mb = lambda x, s: cv2.GaussianBlur(x * w, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)
    return lg, mb(lg, FINE), mb(lg, BROAD)


def stats(pics, kind, every=1):
    """What a set of pictures looks like: the velvet's median log brightness by height; its layers' distributions; the
    velvet's and the gold's colour by brightness; the gold's brightness quantiles."""
    h = pics.shape[1]
    nb = (h + BAND - 1) // BAND
    per_band = [[] for _ in range(nb)]
    red_px, gold_px, fine, mid, kept = [], [], [], [], []
    for p in pics[::every]:
        lab = lab_of(p)
        red, gold = classes(lab, p[..., 3], kind)
        lg, b3, b35 = layers(lab, red)
        sure = cv2.erode((red > 0.9).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for k in range(nb):
            per_band[k].append(lg[k * BAND:(k + 1) * BAND][sure[k * BAND:(k + 1) * BAND]])
        red_px.append(lab[red > 0.8][::7])
        gold_px.append(lab[gold > 0.8][::5])
        fine.append((lg - b3)[sure][::3])
        mid.append((b3 - b35)[sure][::3])
        kept.append((b35[sure][::3], np.nonzero(sure)[0][::3]))   # (the height median is known only at the end)
    med = np.array([np.median(np.concatenate(b)) if sum(len(x) for x in b) > 400 else np.nan for b in per_band])
    ok = np.isfinite(med)
    med = gaussian_filter1d(np.interp(np.arange(nb), np.nonzero(ok)[0], med[ok]), 1.0)
    base = np.interp(np.arange(h), (np.arange(nb) + 0.5) * BAND, med)
    broad = np.concatenate([v - base[rows] for v, rows in kept])
    fine, mid = np.concatenate(fine), np.concatenate(mid)
    red_px, gold_px = np.concatenate(red_px), np.concatenate(gold_px)

    def ab_by_L(px):
        edges = np.arange(0, 101, 2.5)
        mids, a, b = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            q = (px[:, 0] >= lo) & (px[:, 0] < hi)
            if q.sum() > 150:
                mids.append((lo + hi) / 2)
                a.append(np.median(px[q, 1]))
                b.append(np.median(px[q, 2]))
        return np.array(mids), gaussian_filter1d(np.array(a), 1.0), gaussian_filter1d(np.array(b), 1.0)

    rms = lambda x: 100 * float(np.sqrt(np.mean(x ** 2)))
    return dict(base=base[:, None], red_ab=ab_by_L(red_px), gold_ab=ab_by_L(gold_px), gold_q=np.percentile(gold_px[:, 0], QS),
                red_L=np.percentile(red_px[:, 0], [10, 50, 90]), gold_L=np.percentile(gold_px[:, 0], [10, 50, 90]),
                fine_rms=rms(fine), mid_q=np.percentile(mid, QS), broad_q=np.percentile(broad, QS),
                strength=dict(broad=rms(broad), folds=rms(mid), grain=rms(fine)))


def qmap(x, qa, qb):
    """Quantile mapping from the distribution qa to qb; beyond the ends, straight on with the ends' slopes."""
    y = np.interp(x, qa, qb)
    lo = (qb[1] - qb[0]) / max(qa[1] - qa[0], 1e-6)
    hi = (qb[-1] - qb[-2]) / max(qa[-1] - qa[-2], 1e-6)
    y = np.where(x < qa[0], qb[0] + (x - qa[0]) * lo, y)
    return np.where(x > qa[-1], qb[-1] + (x - qa[-1]) * hi, y)


def apply(p, new, key, gains=(1.0, 1.0, 1.0)):
    """gains: factors on the mapped broad, folds and grain layers (main() sets them so that the result, measured like
    the key, has the key's strengths)."""
    lab = lab_of(p)
    red, gold = classes(lab, p[..., 3], "new")
    lg, b3, b35 = layers(lab, red)
    red = cv2.GaussianBlur(red, (0, 0), 0.8)
    gold = cv2.GaussianBlur(gold, (0, 0), 0.8)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    k_fine = key["fine_rms"] / max(new["fine_rms"], 1e-6)
    g_broad, g_folds, g_grain = gains
    lr = (key["base"] + g_broad * qmap(b35 - new["base"], new["broad_q"], key["broad_q"])
          + g_folds * qmap(b3 - b35, new["mid_q"], key["mid_q"]) + g_grain * k_fine * (lg - b3))
    Lr = np.clip(np.exp(lr), 0.5, 95)

    def ab(stat_new, stat_key, L_old, L_now):
        m0, a0, b0 = stat_new
        m1, a1, b1 = stat_key
        return (np.interp(L_now, m1, a1) + 0.5 * (A - np.interp(L_old, m0, a0)),
                np.interp(L_now, m1, b1) + 0.5 * (B - np.interp(L_old, m0, b0)))

    ar, br = ab(new["red_ab"], key["red_ab"], L, Lr)
    Lg = np.interp(L, new["gold_q"], key["gold_q"])
    ag, bg = ab(new["gold_ab"], key["gold_ab"], L, Lg)
    out = np.stack([L + red * (Lr - L) + gold * (Lg - L), A + red * (ar - A) + gold * (ag - A), B + red * (br - B) + gold * (bg - B)], -1)
    res = p.copy()
    res[..., :3] = np.clip(cv2.cvtColor(out.astype(np.float32), cv2.COLOR_LAB2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)
    return res


def describe(name, s):
    st = s["strength"]
    return (f"{name:12s} velvet L* 10/50/90 %: {np.round(s['red_L'], 1)}  gold L*: {np.round(s['gold_L'], 1)}  "
            f"broad {st['broad']:5.2f}%  folds {st['folds']:5.2f}%  grain {st['grain']:5.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("key")
    ap.add_argument("out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dn, dk = dict(np.load(os.path.join(a.new, "views.npz"))), dict(np.load(os.path.join(a.key, "views.npz")))
    sn, sk = stats(dn["pictures"], "new"), stats(dk["pictures"], "key")
    print(describe("new, before", sn))
    print(describe("key", sk))
    src, gains = dn["pictures"], np.ones(3)
    names = ("broad", "folds", "grain")
    for round_ in range(3):
        out = np.stack([apply(p, sn, sk, gains) for p in src])
        sa = stats(out, "key", every=2)
        print(describe(f"after {round_ + 1}", sa), " gains", np.round(gains, 3))
        if round_ < 2:
            gains = gains * np.array([sk["strength"][n] / max(sa["strength"][n], 1e-6) for n in names])
    dn["pictures"] = out
    np.savez_compressed(os.path.join(a.out, "views.npz"), **dn)
    numbers = lambda s: dict(velvet_L_10_50_90=[round(float(x), 1) for x in s["red_L"]],
                             gold_L_10_50_90=[round(float(x), 1) for x in s["gold_L"]],
                             **{k: round(v, 2) for k, v in s["strength"].items()})
    json.dump(dict(new=os.path.realpath(a.new), key=os.path.realpath(a.key), before=numbers(sn), after=numbers(sa),
                   key_look=numbers(sk), gains=[round(float(g), 3) for g in gains]),
              open(os.path.join(a.out, "look.json"), "w"), indent=1)
    print("wrote", os.path.join(a.out, "views.npz"), "and look.json")


if __name__ == "__main__":
    main()
