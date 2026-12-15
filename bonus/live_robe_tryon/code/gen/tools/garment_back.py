"""A plain back picture for a garment that only has a front product photo (on white). Two kinds (--mode auto picks):
  plain   one-colour garments (most): the same outline, all of it the cloth's own colour with the front's light (its
          large shapes only: shading and big folds) and a fine grain. No print, buttons, pockets, pleats, plackets, lapels
          or logos: most of these are on the front only (2026-12-05: the details mode below left a blazer's pockets and
          buttons, a blouse's placket and a polo's logo on their backs, and the AI teacher then gave the blazer's back
          short sleeves).
  mirror  patterned garments (no colour covers most of it, or the details are all over it): the front, mirrored; a
          pattern goes round a garment.
  details the older way: only the front's print and details painted over.
    ~/miniconda3/envs/rtv/bin/python gen/tools/garment_back.py <front.jpg> <back.png> [--mode auto] [--candidates] [--sheet sheet.jpg]
--candidates (plain garments): also <back>_details.png and <back>_mirror.png, the next choices. The AI teacher may not
read the plain one as the same garment (2026-12-05, a blouse with puffy sleeves: too smooth, the teacher drew a cropped
t-shirt with every seed; with the fabric's own folds it drew the blouse): tools/garment_dress.py tries them in order.
Used when no real back photo exists (the AI teacher would paint the front's print on people seen from behind). A guess:
a real back photo is always better.
"""
import argparse
import os

import cv2
import numpy as np


def garment_mask(img):
    """The garment on a white (or plain light) background: everything clearly darker or more coloured than the corners."""
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    corners = np.concatenate([lab[:8, :8].reshape(-1, 3), lab[:8, -8:].reshape(-1, 3), lab[-8:, :8].reshape(-1, 3), lab[-8:, -8:].reshape(-1, 3)])
    bg = np.median(corners, 0)
    d = np.linalg.norm(lab - bg, axis=2)
    m = (d > 10).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab_ids, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab_ids == k).astype(np.uint8)
    # holes inside (light parts of the garment) belong to it
    inv = 1 - m
    n, ids, stats, _ = cv2.connectedComponentsWithStats(inv)
    for k in range(1, n):
        x, y, ww, hh, a = stats[k]
        if x > 0 and y > 0 and x + ww < w and y + hh < h:
            m[ids == k] = 1
    return m


def plain_back(img, m):
    """(back picture BGR, the details' mask). Details: far from the cloth's own colour, or with sharp edges inside (a
    print; folds are smooth). A big print is removed whole (its convex outline: also its parts that are near the cloth's
    colour). The holes get the cloth's colour, the light of the cloth around them (inpainted at a quarter of the size)
    and a fine grain."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    px = lab[inside]
    # the cloth's colour: the biggest of a few colour groups inside the garment
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centres = cv2.kmeans(px[::7].astype(np.float32), 4, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    big = int(np.argmax(np.bincount(labels.ravel(), minlength=4)))
    cloth = centres[big]
    # far from the cloth's colour (lightness counts half: folds and shadows), or sharp edges (a print's lines and letters)
    d = np.sqrt((0.5 * (lab[:, :, 0] - cloth[0])) ** 2 + ((lab[:, :, 1:] - cloth[1:]) ** 2).sum(2))
    L = lab[:, :, 0]
    edges = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 2.0)), (0, 0), 3.0)
    deep = cv2.erode(m, np.ones((31, 31), np.uint8)) > 0  # (the garment's own outline is an edge too)
    detail = (((d > 24) | ((edges > 12) & deep)) & inside).astype(np.uint8)
    detail = cv2.morphologyEx(detail, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    detail = cv2.morphologyEx(detail, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    area = float(m.sum())
    n, ids, stats, _ = cv2.connectedComponentsWithStats(detail)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 0.004 * area:
            continue
        hull = cv2.convexHull(np.stack(np.nonzero(ids == k)[::-1], 1).astype(np.int32))
        filled = np.zeros_like(detail)
        cv2.fillConvexPoly(filled, hull, 1)
        # (a solid print, like a photo: whole; a line drawing: only its lines. Never most of the garment)
        if stats[k, cv2.CC_STAT_AREA] > 0.45 * filled.sum() and filled.sum() < 0.45 * area:
            detail |= filled & m
    detail = cv2.dilate(detail, np.ones((7, 7), np.uint8)) & m
    # the light around the holes, carried into them
    q = 4
    Lc = np.where(m > 0, L, np.median(L[(m > 0) & (detail == 0)]))  # (the wall's white must not flow in)
    small = cv2.resize(np.clip(Lc, 0, 255).astype(np.uint8), (L.shape[1] // q, L.shape[0] // q), interpolation=cv2.INTER_AREA)
    hole = cv2.resize(detail * 255, (L.shape[1] // q, L.shape[0] // q), interpolation=cv2.INTER_NEAREST)
    hole = cv2.dilate(hole, np.ones((3, 3), np.uint8))
    filled_L = cv2.inpaint(small, hole, 9, cv2.INPAINT_TELEA)
    filled_L = cv2.GaussianBlur(cv2.resize(filled_L, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32), (0, 0), 4.0)
    grain = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 2.2, L.shape).astype(np.float32), (0, 0), 0.7)
    fill = np.dstack([filled_L + grain, np.full_like(L, cloth[1]), np.full_like(L, cloth[2])])
    soft = np.maximum(cv2.GaussianBlur(detail.astype(np.float32), (0, 0), 1.5), detail)[:, :, None]
    out = fill * soft + lab * (1 - soft)
    bgr = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    bgr[m == 0] = img[m == 0]
    return bgr, detail


def cloth_colour(lab, m):
    """The cloth's own colour (Lab, float) and how much of the garment has it (lightness counts a quarter: its folds and
    shadows are the same cloth), and how spread its other colours are (share of 8 x 8 cells of the garment with more
    than 10% of other colours: a print is in a few cells, a pattern in all)."""
    inside = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    px = lab[inside]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centres = cv2.kmeans(px[::7].astype(np.float32), 4, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    big = int(np.argmax(np.bincount(labels.ravel(), minlength=4)))
    cloth = centres[big].copy()
    near = np.sqrt((0.25 * (lab[:, :, 0] - cloth[0])) ** 2 + ((lab[:, :, 1:] - cloth[1:]) ** 2).sum(2)) < 12
    # the cloth's colour again from all its pixels (k-means splits one cloth into its light and dark parts)
    cloth[1:] = np.median(lab[near & inside][:, 1:], 0)
    near = np.sqrt((0.25 * (lab[:, :, 0] - cloth[0])) ** 2 + ((lab[:, :, 1:] - cloth[1:]) ** 2).sum(2)) < 12
    share = float((near & inside).sum()) / max(1, int(inside.sum()))
    ys, xs = np.nonzero(inside)
    other = inside & ~near
    cells = busy = 0
    for y0, y1 in zip(np.linspace(ys.min(), ys.max(), 9)[:-1].astype(int), np.linspace(ys.min(), ys.max(), 9)[1:].astype(int)):
        for x0, x1 in zip(np.linspace(xs.min(), xs.max(), 9)[:-1].astype(int), np.linspace(xs.min(), xs.max(), 9)[1:].astype(int)):
            n = int(inside[y0:y1, x0:x1].sum())
            if n > 0.3 * (y1 - y0) * (x1 - x0):
                cells += 1
                busy += int(other[y0:y1, x0:x1].sum() > 0.10 * n)
    return cloth, share, busy / max(1, cells)


def uniform_back(img, m, cloth, near_tol=12.0, sigma_frac=0.025):
    """The plain kind: the whole garment in the cloth's colour, with the light of its own cloth pixels (others filled from
    around them) smoothed to large shapes (sigma: 2.5% of the garment's width) and a fine grain."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    near = np.sqrt((0.25 * (L - cloth[0])) ** 2 + ((lab[:, :, 1:] - cloth[1:]) ** 2).sum(2)) < near_tol
    own = (m > 0) & near
    own = cv2.erode(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # (not the thin dark lines' soft edges)
    q = 4
    Lc = np.where(own, L, np.median(L[own]))
    small = cv2.resize(np.clip(Lc, 0, 255).astype(np.uint8), (L.shape[1] // q, L.shape[0] // q), interpolation=cv2.INTER_AREA)
    hole = cv2.resize(((m > 0) & ~own).astype(np.uint8) * 255, (L.shape[1] // q, L.shape[0] // q), interpolation=cv2.INTER_NEAREST)
    hole = cv2.dilate(hole, np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(small, hole, 9, cv2.INPAINT_TELEA)
    xs = np.nonzero(m.any(0))[0]
    sigma = max(2.0, sigma_frac * float(xs.max() - xs.min()))
    # (the blur must not pull the white wall in at the outline: the same blur of the mask divides it out)
    wsum = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
    light = cv2.GaussianBlur(cv2.resize(filled, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32) * m, (0, 0), sigma) / np.maximum(wsum, 1e-3)
    grain = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 2.2, L.shape).astype(np.float32), (0, 0), 0.7)
    out = np.dstack([light + grain, np.full_like(L, cloth[1]), np.full_like(L, cloth[2])])
    bgr = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    bgr[m == 0] = img[m == 0]
    return bgr, ((m > 0) & ~own).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("front")
    ap.add_argument("back")
    ap.add_argument("--mode", default="auto", choices=["auto", "plain", "mirror", "details"])
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--sheet")
    a = ap.parse_args()
    img = cv2.imread(a.front)
    m = garment_mask(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    cloth, share, spread = cloth_colour(lab, m)
    mode = a.mode
    if mode == "auto":
        mode = "plain" if share >= 0.55 and spread < 0.6 else "mirror"
    if mode == "plain":
        back, detail = uniform_back(img, m, cloth)
    elif mode == "details":
        back, detail = plain_back(img, m)
    else:
        back, detail = img.copy(), np.zeros_like(m)
    back = cv2.flip(back, 1)  # seen from behind: the garment's left side is on the picture's left
    cv2.imwrite(a.back, back)
    if a.candidates and mode == "plain":
        stem = os.path.splitext(a.back)[0]
        cv2.imwrite(stem + "_details.png", cv2.flip(plain_back(img, m)[0], 1))
        cv2.imwrite(stem + "_mirror.png", cv2.flip(img, 1))
    if a.sheet:
        vis = img.copy()
        vis[detail > 0] = (0.5 * vis[detail > 0] + [0, 0, 127]).astype(np.uint8)
        cv2.imwrite(a.sheet, np.hstack([img, vis, back]))
    print("written", a.back, "mode", mode, "(cloth colour covers %.2f, other colours in %.2f of the garment's cells)" % (share, spread),
          "changed", round(float(detail.sum()) / max(float(m.sum()), 1), 3), "of the garment")


if __name__ == "__main__":
    main()
