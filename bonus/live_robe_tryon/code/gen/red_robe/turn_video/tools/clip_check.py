"""Checks one piece (or the whole) of the turn video, frame by frame (task 5: "the pattern does not swim, the turban
does not change, her face and height do not change"). The background is a plain grey studio wall, so she is found by
her difference from it.

Measures, per frame:
  top, bottom, height   the turban's top (without the feather) and the robe's hem; height = bottom - top
  centre                her middle (columns), at the belt's height
  light                 the wall's brightness against the start picture (1.00 = the same)
  robe                  the red cloth's mean brightness against the start picture
  turban                the green of the turban: its colour change (Lab distance to what the pinned frames around it
                        show, i.e. the ends of the stops, blended by how far the turn has got between them; 0-100), its
                        colour against the start picture's turban (from the side and the back it looks different: shown,
                        not a measure of change) and its width
  still                 while she stands still (a stop in turn.json): the mean change from the frame before, on her
                        (pixel levels 0-255; the camera noise alone gives about 1). Pattern that swims shows up here.
  warp                  while she turns: the frame before, moved along the measured motion (optical flow), against this
                        frame, on her. Pattern that swims or flickers gives a higher value than a smooth turn.
  face                  when she stands still facing the camera: how much her face matches the start picture
                        (correlation, 1 = same)
and per stop (frames where the pose does not change): height, its range, the sideways range, the change from frame
to frame, the face.

usage: ~/miniconda3/envs/rtv/bin/python clip_check.py <frames dir> <turn.json> <out dir> [--start start.png]
           [--pose start_pose.json] [--offset N]  (N: the turn.json frame of this piece's first frame)
writes <out>/check.json (per frame + summary) and <out>/check_sheet.jpg
"""
import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

cv2.setNumThreads(4)
HERE = os.path.dirname(os.path.abspath(__file__))
TV = os.path.dirname(HERE)
BORDER = 140       # columns at both sides and rows at the top where she never is: the wall


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)


def terms(h, w):
    y, x = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def wall_zone(h, w):
    z = np.zeros((h, w), bool)
    z[:, :BORDER] = z[:, -BORDER:] = True
    z[:BORDER, :] = True
    return z


def fit_wall(img, zone, small=4):
    """A smooth surface per colour through the wall pixels: what the wall looks like behind her."""
    h, w = img.shape[:2]
    lo = cv2.resize(img, (w // small, h // small), interpolation=cv2.INTER_AREA)
    zl = cv2.resize(zone.astype(np.uint8), (w // small, h // small), interpolation=cv2.INTER_NEAREST) > 0
    t = terms(*zl.shape)
    A = t[:, zl].T
    full_t = terms(h, w)
    out = np.empty_like(img)
    for ch in range(3):
        c = np.linalg.lstsq(A, lo[..., ch][zl], rcond=None)[0]
        out[..., ch] = np.tensordot(c, full_t, axes=(0, 0))
    return out


def person_mask(img, wall):
    d = img - wall
    bright = d.mean(2)
    chroma = np.abs(d - bright[..., None]).max(2)
    m = (chroma > 16) | (np.abs(bright) > 40)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    lab, n = ndimage.label(m)
    if n == 0:
        return m > 0
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    return ndimage.binary_fill_holes(m)


def hue_masks(img):
    hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int) * 2, hsv[..., 1], hsv[..., 2]
    red = ((h < 15) | (h > 340)) & (s > 110) & (v > 40)
    green = (h > 60) & (h < 170) & (s > 60) & (v > 40)
    return red, green


def lab(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def extent(mask, red, green):
    """The turban's first green row (the feather is left out: from the side it looks different) and the robe's last
    red row (the hem; the floor shadow and the slippers below it are left out)."""
    ys = np.nonzero((green & mask).sum(1) >= 5)[0]
    yr = np.nonzero((red & mask).sum(1) >= 5)[0]
    if not len(ys) or not len(yr):
        return 0, 0
    return int(ys[0]), int(yr[-1])


def stops_of(turn, arms):
    """Frames that are inside a stop (same turn and arms as the frame before)."""
    still = np.zeros(len(turn), bool)
    for i in range(1, len(turn)):
        still[i] = abs(turn[i] - turn[i - 1]) < 1e-6 and abs(arms[i] - arms[i - 1]) < 1e-6
    return still


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("turn_json")
    ap.add_argument("out")
    ap.add_argument("--start", default=os.path.join(TV, "start", "start.png"))
    ap.add_argument("--pose", default=os.path.join(TV, "start", "start_pose.json"))
    ap.add_argument("--offset", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = sorted(f for f in os.listdir(args.frames) if f[:4].isdigit() and f.endswith(".png"))
    tj = json.load(open(args.turn_json))
    turn = np.array(tj["turn"][args.offset:args.offset + len(files)])
    arms = np.array(tj["arms_down"][args.offset:args.offset + len(files)])
    assert len(turn) == len(files), f"{len(files)} frames but turn.json has {len(turn)} from frame {args.offset}"
    still = stops_of(turn, arms)

    start = load(args.start)
    h, w = start.shape[:2]
    zone = wall_zone(h, w)
    s_wall = fit_wall(start, zone)
    s_mask = person_mask(start, s_wall)
    s_red, s_green = hue_masks(start)
    s_lab = lab(start)
    s_top, s_bottom = extent(s_mask, s_red, s_green)
    turban_rows = slice(s_top, s_top + int(0.17 * (s_bottom - s_top)))
    s_turban = np.zeros_like(s_mask)
    s_turban[turban_rows] = s_green[turban_rows] & s_mask[turban_rows]
    s_turban_lab = s_lab[s_turban].mean(0)
    s_turban_w = np.ptp(np.nonzero(s_turban.any(0))[0])
    s_robe = s_lab[s_red & s_mask][:, 0].mean()
    s_wall_level = start[zone].mean()
    pose = json.load(open(args.pose))
    fp = np.array([p for p in pose["face"] if p is not None])
    fx0, fy0 = (fp.min(0) - 6).astype(int)
    fx1, fy1 = (fp.max(0) + 6).astype(int)
    s_face = cv2.cvtColor(start.astype(np.uint8), cv2.COLOR_RGB2GRAY)[fy0:fy1, fx0:fx1].astype(np.float32)
    belt_y = int((pose["body"][8][1] + pose["body"][11][1]) / 2) - 70

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    rows, prev, prev_gray, prev_mask = [], None, None, None
    for i, f in enumerate(files):
        img = load(os.path.join(args.frames, f))
        wall = fit_wall(img, zone)
        m = person_mask(img, wall)
        red, green = hue_masks(img)
        top, bottom = extent(m, red, green)
        xs = np.nonzero(m[belt_y])[0]
        centre = float(xs.mean()) if len(xs) else float("nan")
        L = lab(img)
        r = dict(frame=i, turn=round(float(turn[i]), 2), top=top, bottom=bottom, height=bottom - top,
                 centre=round(centre, 1), light=round(float(img[zone].mean() / s_wall_level), 4),
                 robe=round(float(L[red & m][:, 0].mean() / s_robe), 4) if (red & m).any() else None)
        rows_t = slice(top, top + int(0.17 * (bottom - top)))
        tb = np.zeros_like(m)
        tb[rows_t] = green[rows_t] & m[rows_t]
        if tb.sum() > 200:
            r["turban_lab"] = [round(float(v), 2) for v in L[tb].mean(0)]
            r["turban_vs_start"] = round(float(np.linalg.norm(L[tb].mean(0) - s_turban_lab) * 100 / 255), 2)
            r["turban_width"] = round(float(np.ptp(np.nonzero(tb.any(0))[0]) / s_turban_w), 3)
        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        if prev is not None:
            both = m & prev_mask
            if still[i]:
                r["still"] = round(float(np.abs(img - prev)[both].mean()), 2)
            else:
                flow = dis.calc(gray, prev_gray, None)   # where each pixel of this frame was in the frame before
                gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
                warped = cv2.remap(prev, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                r["warp"] = round(float(np.abs(img - warped)[both].mean()), 2)
        a = (turn[i] + 180) % 360 - 180
        if abs(a) < 1 and (still[i] or i == 0):
            best = -1.0
            for dy in range(-8, 9, 2):
                for dx in range(-8, 9, 2):
                    c = gray[fy0 + dy:fy1 + dy, fx0 + dx:fx1 + dx].astype(np.float32)
                    if c.shape != s_face.shape:
                        continue
                    cc = np.corrcoef(c.ravel(), s_face.ravel())[0, 1]
                    best = max(best, cc)
            r["face"] = round(float(best), 3)
        rows.append(r)
        prev, prev_gray, prev_mask = img, gray, m

    # the turban's change: against the frames at the ends of the stops around it (the pinned ones), blended by how far
    # the turn has got between them (the turban looks different from each side, so the start picture is no measure)
    n = len(rows)
    ends = [i for i in range(n) if "turban_lab" in rows[i] and
            (i in (0, n - 1) or still[i] != still[i - 1] or still[i] != still[i + 1])]
    for i, r in enumerate(rows):
        if "turban_lab" not in r or not ends:
            continue
        a = max([e for e in ends if e <= i], default=ends[0])
        b = min([e for e in ends if e >= i], default=ends[-1])
        ta, tb_ = rows[a]["turn"], rows[b]["turn"]
        t = 0.0 if a == b else (r["turn"] - ta) / (tb_ - ta) if abs(tb_ - ta) > 0.5 else (i - a) / (b - a)
        want = (1 - t) * np.array(rows[a]["turban_lab"]) + t * np.array(rows[b]["turban_lab"])
        r["turban_colour_diff"] = round(float(np.linalg.norm(np.array(r["turban_lab"]) - want) * 100 / 255), 2)

    def stat(key, fn=np.mean):
        v = [r[key] for r in rows if r.get(key) is not None]
        return round(float(fn(v)), 3) if v else None

    hgt = np.array([r["height"] for r in rows], float)
    s_height = s_bottom - s_top
    summary = dict(
        frames=len(rows), turn_from=float(turn[0]), turn_to=float(turn[-1]),
        height_vs_start=dict(min=round(float(hgt.min() / s_height), 3), max=round(float(hgt.max() / s_height), 3)),
        centre_range_px=round(float(np.nanmax([r["centre"] for r in rows]) - np.nanmin([r["centre"] for r in rows])), 1),
        light=dict(first=rows[0]["light"], last=rows[-1]["light"], min=stat("light", np.min), max=stat("light", np.max)),
        robe_brightness=dict(first=rows[0]["robe"], last=rows[-1]["robe"]),
        turban_colour_diff=dict(mean=stat("turban_colour_diff"), max=stat("turban_colour_diff", np.max)),
        turban_vs_start=dict(mean=stat("turban_vs_start"), max=stat("turban_vs_start", np.max)),
        turban_width=dict(min=stat("turban_width", np.min), max=stat("turban_width", np.max)),
        still_change=dict(mean=stat("still"), max=stat("still", np.max)),
        warp_error=dict(mean=stat("warp"), max=stat("warp", np.max)),
        face=dict(min=stat("face", np.min), mean=stat("face")),
    )
    # each stop on its own (a run of frames in which the pose does not change)
    stops, run = [], []
    for i in range(len(rows)):
        if still[i] or (i + 1 < len(rows) and still[i + 1]):
            run.append(i)
        elif run:
            stops.append(run)
            run = []
    if run:
        stops.append(run)
    summary["stops"] = []
    for run in stops:
        rr = [rows[i] for i in run]
        hs = np.array([r["height"] for r in rr], float)
        cs = np.array([r["centre"] for r in rr], float)
        st = [r["still"] for r in rr if r.get("still") is not None]
        fc = [r["face"] for r in rr if r.get("face") is not None]
        summary["stops"].append(dict(
            frames=[run[0], run[-1]], turn=rows[run[0]]["turn"],
            height_vs_start=round(float(hs.mean() / s_height), 3), height_range_pct=round(float(np.ptp(hs) / hs.mean() * 100), 2),
            centre_range_px=round(float(np.nanmax(cs) - np.nanmin(cs)), 1),
            still_mean=round(float(np.mean(st)), 2) if st else None, still_max=round(float(np.max(st)), 2) if st else None,
            face_min=round(float(np.min(fc)), 3) if fc else None))
    json.dump(dict(summary=summary, frames=rows), open(os.path.join(args.out, "check.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))

    # sheet: frames every ~15 degrees of turn and the first and last frame
    pick, last_t = [0], turn[0]
    for i in range(1, len(files)):
        if abs(turn[i] - last_t) >= 15 or (still[i] and not still[i - 1]):
            pick.append(i)
            last_t = turn[i]
    if pick[-1] != len(files) - 1:
        pick.append(len(files) - 1)
    pick = pick[:16]
    tw, th = 208, 256
    sheet = Image.new("RGB", (tw * min(8, len(pick)), (th + 16) * ((len(pick) + 7) // 8)), "white")
    d = ImageDraw.Draw(sheet)
    for k, i in enumerate(pick):
        im = Image.open(os.path.join(args.frames, files[i])).convert("RGB").resize((tw, th), Image.BILINEAR)
        x, y = (k % 8) * tw, (k // 8) * (th + 16)
        sheet.paste(im, (x, y + 16))
        d.text((x + 3, y + 2), f"#{i} turn {turn[i]:.0f}", fill="black")
    sheet.save(os.path.join(args.out, "check_sheet.jpg"), quality=88)


if __name__ == "__main__":
    main()
