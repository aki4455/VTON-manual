"""The turban cut out of the turning video's frames (gen/red_robe/turn_video, task 5) at several turn angles, for
TRELLIS's several-views mode: no wall, no face, no hair, no plume (the plume stays a flat picture, as now).

    ~/miniconda3/envs/rtv/bin/python turban_cut.py <out folder> [--angles 0,45,90,135,180,225,270,315] [--pass apart]

By colour: the wall is light grey; the turban is green, with the gold band and the red stone next to the green; the
skin and the plume are pale, the hair dark. Writes view_<angle>.png
(RGBA, cropped round the turban with a margin), sheet.jpg (each frame with its cut) and views.json (frame, measured
turn, box)."""
import argparse
import json
import os

import cv2
import numpy as np

ROOT = "/home/user/projects/VTON-advanced"


def cut(img):
    """The turban's mask (uint8 0/255) in a frame, or None. Colours measured on the video's frames (OpenCV HSV): green
    cloth H 35-50; the gold band H 20-24, saturation 140-220; the plume and the skin pale (saturation 64-76, bright);
    the hair dark."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = (hsv[..., k].astype(np.int16) for k in range(3))
    green = (H >= 33) & (H <= 95) & (S > 45) & (V > 25)
    gold = (H >= 14) & (H <= 33) & (S > 110) & (V > 70)
    red = ((H <= 8) | (H >= 170)) & (S > 120) & (V > 60)
    head = np.zeros(H.shape, bool)
    head[:int(0.40 * H.shape[0])] = True  # (the turban lies in the frame's top part; the robe below is red and gold)
    # the green and gold together (the band splits the green into pieces), the largest piece; then the red stone
    m = cv2.morphologyEx(((green | gold) & head).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return None
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) * 255
    m[red & (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0)] = 255
    ff = m.copy()
    cv2.floodFill(ff, None, (0, 0), 255)
    m = m | (255 - ff)  # (holes inside: dark folds)
    # (the plume and the skin: never the turban, also not inside it; the band's lit parts are a little more saturated
    # (85-110) and yellower (H 22-26) than both)
    pale = ((S < 85) & (V > 150) & (H < 33)) | ((H < 19) & (S < 140) & (V > 110))
    dark = (V < 45) & (H < 33)  # (hair)
    m[pale | dark] = 0
    # thin bits left of the plume (its saturated edges) and of the hair: opened away, the largest piece kept
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return None
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) * 255
    ff = m.copy()
    cv2.floodFill(ff, None, (0, 0), 255)
    m = m | (255 - ff)
    return cv2.GaussianBlur(m, (3, 3), 0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--angles", default="0,45,90,135,180,225,270,315")
    ap.add_argument("--pass", dest="pas", default="apart")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = f"{ROOT}/gen/red_robe/turn_video/passes/{a.pas}"
    turn = np.array(json.load(open(P + "/turn_measured.json"))["turn"], float)
    info, tiles = [], []
    for ang in (float(x) for x in a.angles.split(",")):
        i = int(np.argmin(np.abs((turn - ang + 180) % 360 - 180)))
        img = cv2.imread(f"{P}/frames/{i:04d}.png")
        m = cut(img)
        if m is None:
            print("no turban found at", ang)
            continue
        ys, xs = np.nonzero(m > 127)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pad = int(0.12 * max(y1 - y0, x1 - x0))
        y0, x0 = max(y0 - pad, 0), max(x0 - pad, 0)
        y1, x1 = min(y1 + pad, img.shape[0]), min(x1 + pad, img.shape[1])
        rgba = np.dstack([img, m])[y0:y1, x0:x1]
        cv2.imwrite(f"{a.out}/view_{int(ang):03d}.png", rgba)
        info.append(dict(angle=ang, frame=i, turn=float(turn[i]), box=[int(x0), int(y0), int(x1), int(y1)]))
        show = img[y0:y1, x0:x1].copy()
        al = (m[y0:y1, x0:x1] / 255.0)[..., None]
        cutout = (show * al + 255 * (1 - al)).astype(np.uint8)
        t = np.hstack([show, cutout])
        t = cv2.resize(t, (360, int(360 * t.shape[0] / t.shape[1])))
        cv2.putText(t, f"{int(ang)} (frame {i})", (4, 16), 0, 0.5, (0, 0, 255), 1)
        tiles.append(t)
        print(f"{ang:5.0f}: frame {i}, turn {turn[i]:.1f}, box {x1 - x0}x{y1 - y0}", flush=True)
    json.dump(info, open(f"{a.out}/views.json", "w"), indent=1)
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in tiles]
    rows = [np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]
    w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40)) for r in rows]
    cv2.imwrite(f"{a.out}/sheet.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
