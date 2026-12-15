"""Placing our own full-body garment models' output on the camera picture, without black dots.

Our models (trained with gen/tools/train_fullbody.py) output a garment picture and a mask channel x: 0 off the
garment, 1 on it. RTV's try-on gets (x + 1) / 2 as 0-255 and its naive_overlay_alpha shows every pixel with
x > 0.004 as solid garment. Off the garment the training targets are black, so the small noise in x around the
garment (1-1.5% of the frame, 90% of it black) showed as black dots, black edges and a dotted line at the crop's
edge. clean_overlay instead:
- fades the garment in between x = 0.3 and x = 0.7 (a soft edge instead of a hard one);
- drops specks smaller than 2% of the largest garment part;
- never blends in a near-black pixel at the edge (inside the garment, x close to 1, dark colours stay).
It works only in the box around the garment, and the fade is a lookup table on the 0-255 mask value: about
2-5 ms per 576x1024 frame (RTV's way: 17-19 ms; the first version of this one: 10 ms, same pictures to 1/255).

Used by live_server.py for the garments in its OWN_GARMENTS, and by gen/tools/tryon_video.py.
"""
import functools

import cv2
import numpy as np

_K7 = np.ones((7, 7), np.uint8)
_LUTS = {}


def _fade_lut(lo, hi):
    """The fade for every possible 0-255 mask value, as float32 (1 x 256)."""
    if (lo, hi) not in _LUTS:
        x = np.arange(256, dtype=np.float32) * (1 / 127.5) - 1.0
        a = np.clip((x - lo) * (1 / (hi - lo)), 0.0, 1.0)
        _LUTS[lo, hi] = (a * a * (3 - 2 * a)).astype(np.float32).reshape(1, 256)  # smooth step
    return _LUTS[lo, hi]


def clean_overlay(raw_img, raw_target, raw_alpha, lo=0.3, hi=0.7, min_part=0.02):
    """Same arguments as composition.naive_overlay.naive_overlay_alpha (BGR uint8 frames, alpha 0-255)."""
    out = raw_img.copy()
    bx, by, bw, bh = cv2.boundingRect(cv2.compare(raw_alpha, 166, cv2.CMP_GT))  # x > 0.3
    if bw == 0:
        return out
    h, w = raw_alpha.shape
    y0, y1, x0, x1 = max(by - 4, 0), min(by + bh + 4, h), max(bx - 4, 0), min(bx + bw + 4, w)
    al, tg, im = raw_alpha[y0:y1, x0:x1], raw_target[y0:y1, x0:x1], raw_img[y0:y1, x0:x1]
    a = cv2.LUT(al, _fade_lut(lo, hi))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.compare(al, 191, cv2.CMP_GT), connectivity=8)  # x > 0.5
    if n <= 1:
        return out
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, np.uint8)
    keep[1:] = areas >= max(64, min_part * areas.max())
    a *= cv2.dilate(keep[labels], _K7)  # the kept parts and their soft edge
    dark = cv2.inRange(tg, (0, 0, 0), (34, 34, 34))  # every channel under 35
    a[cv2.bitwise_and(dark, cv2.compare(a, 0.98, cv2.CMP_LT)).astype(bool)] = 0
    out[y0:y1, x0:x1] = cv2.blendLinear(tg, im, a, 1 - a)
    return out


# --------------------------------------------------------------------------- with the human parser (live_parser.py)
def _ramp_lut(lo, hi):
    """0-255 -> 0..1, a smooth step from lo to hi (as fractions of 255), as float32 (1 x 256)."""
    x = np.arange(256, dtype=np.float32) / 255
    a = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return (a * a * (3 - 2 * a)).astype(np.float32).reshape(1, 256)


_HIDE_LUT = _ramp_lut(0.1, 0.4)  # the parser's soft edge counts as the person: no faint outline of their clothes
_ON_TOP_LUT = _ramp_lut(0.3, 0.7)
_K5 = np.ones((5, 5), np.uint8)
_K9 = np.ones((9, 9), np.uint8)


@functools.lru_cache(maxsize=32)
def _near(h, w):
    """How much each cell of an h x w grid counts for each other one: (h w) x (h w), falling quickly with distance."""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    d2 = (y.reshape(-1, 1) - y.reshape(1, -1)) ** 2 + (x.reshape(-1, 1) - x.reshape(1, -1)) ** 2
    return (1 / (d2 + 0.03) ** 2).astype(np.float32)


def push_pull(colour, weight, levels=7):
    """Fills the pixels whose weight is 0 from the known ones around them: each coarser level of a pyramid averages
    the known pixels, and each finer level keeps its own where it knows them and takes the coarser one elsewhere.
    colour: H x W x 3 float32, weight: H x W float32 in 0..1. Returns H x W x 3 float32."""
    cs, ws = [colour * weight[:, :, None]], [weight]
    for _ in range(levels):
        if min(ws[-1].shape) < 8:
            break
        cs.append(cv2.pyrDown(cs[-1]))
        ws.append(cv2.pyrDown(ws[-1]))
    # the coarsest level: cells that know nothing take the nearest known ones' colour (they came out black)
    near = _near(*ws[-1].shape)
    out = (near @ cs[-1].reshape(-1, cs[-1].shape[2]) / np.maximum(near @ ws[-1].ravel(), 1e-6)[:, None]).reshape(cs[-1].shape)
    for c, w in zip(reversed(cs[:-1]), reversed(ws[:-1])):
        up = cv2.pyrUp(out, dstsize=(c.shape[1], c.shape[0]))
        a = np.minimum(w * 4.0, 1.0)[:, :, None]  # trusted where a quarter of the neighbourhood is known
        out = c / np.maximum(w, 1e-6)[:, :, None] * a + up * (1 - a)
    return out


class Compositor:
    """Our full-body garment on the camera picture of a person who wears other clothes (live_parser's masks):
    - the person's own clothes, arms and legs are hidden where the garment does not cover them: the background behind
      the person is shown there, learnt from the frames themselves (wherever the parser sees background; parts never
      seen are filled from around them, so a still person gets a smooth fill, a moving one the real background);
    - the real face, hair and hands are put in front of the garment;
    - small holes inside the garment where the camera shows the person's clothes (the network leaves out where it
      believes the hands are: its training frames had them cut out) are filled with the garment's colours around;
    - the garment's edge takes its colours from just inside it: the AI video's light wall gave it a light rim.
    The garment's mask is faded and cleaned of specks as in clean_overlay. One per stream: it keeps the background;
    reset() (or request_reset() from another thread) when the camera or the person changes."""
    BG_RATE = 0.25  # how fast the background follows what the camera shows where the parser sees background
    FILL_EVERY = 8  # frames between refills of the background parts never seen
    HOLE_SHARE = 0.02  # holes in the garment up to this share of its area may be filled

    def __init__(self):
        self.reset()

    def reset(self):
        self.bg = self.seen = self.filled = self.small = None
        self.frames = 0
        self.recent = []
        self.reset_requested = False

    def request_reset(self):
        self.reset_requested = True

    def update_background(self, frame, background):
        h2, w2 = background.shape
        small = cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA)
        self.small = small
        # sure it is background: the parser is sure, 8 px (in the frame) from anything it is less sure of (its output is
        # coarse, a 1/7 of the frame's size: closer than that the person's clothes can still show)
        sure_now = cv2.erode(cv2.compare(background, 242, cv2.CMP_GT), _K9)
        if self.bg is None or self.bg.shape[:2] != (h2, w2):
            self.bg, self.seen = small.astype(np.float32), np.zeros((h2, w2), np.uint8)
            self.filled, self.frames, self.recent = None, 0, []
        # and sure in the last 3 frames: the blurred edge of a moving person is not learnt as background
        sure = sure_now
        for earlier in self.recent:
            sure = cv2.bitwise_and(sure, earlier)
        self.recent = (self.recent + [sure_now])[-2:]
        first = cv2.bitwise_and(sure, cv2.bitwise_not(self.seen))
        cv2.accumulateWeighted(small, self.bg, self.BG_RATE, mask=sure)
        if cv2.countNonZero(first):
            np.copyto(self.bg, small.astype(np.float32), where=first[:, :, None] > 0)
            cv2.bitwise_or(self.seen, sure, dst=self.seen)
        if self.filled is None or self.frames % self.FILL_EVERY == 0:
            # parts never seen: filled at a quarter of the frame's size (a smooth fill); seen parts as they are
            q = (w2 // 2, h2 // 2)
            fill = push_pull(cv2.resize(self.bg, q, interpolation=cv2.INTER_AREA),
                             cv2.resize(self.seen, q, interpolation=cv2.INTER_AREA).astype(np.float32) * (1 / 255))
            filled = cv2.resize(np.clip(fill, 0, 255).astype(np.uint8), (w2, h2), interpolation=cv2.INTER_LINEAR)
            self.filled = cv2.copyTo(np.clip(self.bg, 0, 255).astype(np.uint8), self.seen, filled)
        self.frames += 1

    @staticmethod
    def wearer_only(hide, alpha):
        """The hide mask of the person wearing the garment only: someone else in view keeps their clothes (else only
        their head and hands would show). Found at a quarter of the size: the parts touching the garment."""
        h, w = hide.shape
        q = (w // 4, h // 4)
        person = cv2.compare(cv2.resize(hide, q, interpolation=cv2.INTER_AREA), 64, cv2.CMP_GT)
        n, labels = cv2.connectedComponents(person, connectivity=8)
        if n <= 2:  # nobody, or one person
            return hide
        garment = cv2.dilate(cv2.compare(cv2.resize(alpha, q, interpolation=cv2.INTER_AREA), 128, cv2.CMP_GT), _K5)
        wearer = np.unique(labels[(garment > 0) & (person > 0)])
        keep = np.isin(labels, wearer[wearer > 0]).astype(np.uint8) * 255
        keep = cv2.resize(cv2.dilate(keep, _K5), (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.min(hide, keep)

    def neck_colour(self, bg, hide, masks, y0, y1, x0, x1):
        """The background (half size, of the region y0:y1, x0:x1) with the neck's colour below the head, where the
        person's own collar is hidden: spread from the bright visible skin around it. Only in the columns under visible
        neck skin (elsewhere the wearer's collar would turn into a skin-coloured cloud). Returns bg itself where there
        is nothing to do."""
        if "neck" not in masks:
            return bg
        neck = masks["neck"][y0 // 2:y1 // 2, x0 // 2:x1 // 2]
        hidden = cv2.resize(hide, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_AREA)
        bx, by, bw, bh = cv2.boundingRect(cv2.bitwise_and(cv2.compare(neck, 127, cv2.CMP_GT), cv2.compare(hidden, 0.3, cv2.CMP_GT)))
        if bw == 0:
            return bg
        ry, rx = y0 // 2, x0 // 2
        # the area the colours come from: around that, up to the face (half-size frame coordinates)
        e0, e1 = max(ry + by - 64, 0), min(ry + by + bh + 8, masks["neck"].shape[0])
        f0, f1 = max(rx + bx - 40, 0), min(rx + bx + bw + 40, masks["neck"].shape[1])
        small = self.small[e0:e1, f0:f1]
        light = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        on_face = light[masks["face"][e0:e1, f0:f1] > 127]
        head = (masks["head"][e0:e1, f0:f1] > 127).any(0)
        wide = int(np.count_nonzero(head))  # the head's width: a face turned away or far shows too little of it
        if on_face.size < max(60, 0.25 * wide * wide):
            return bg  # seen from the side or behind: the only skin is the nape's, dark next to the hair
        hid = cv2.LUT(cv2.resize(masks["hide"][2 * e0:2 * e1, 2 * f0:2 * f1], (f1 - f0, e1 - e0), interpolation=cv2.INTER_AREA), _HIDE_LUT)
        free = cv2.compare(hid, 0.25, cv2.CMP_LT)
        bright = cv2.compare(light, 0.65 * float(np.median(on_face)), cv2.CMP_GT)
        known = cv2.bitwise_and(cv2.bitwise_and(cv2.compare(masks["neck_skin"][e0:e1, f0:f1], 150, cv2.CMP_GT), free), bright)
        if cv2.countNonZero(known) < 30:
            return bg  # nothing to take the colour from (the neck is not seen)
        visible = cv2.bitwise_and(cv2.compare(masks["torso"][e0:e1, f0:f1], 110, cv2.CMP_GT), cv2.bitwise_and(free, bright))
        below = cv2.dilate(visible, np.ones((27, 5), np.uint8), anchor=(2, 26))  # up to 26 rows under visible neck skin
        zone = cv2.bitwise_and(below, cv2.compare(masks["neck"][e0:e1, f0:f1], 127, cv2.CMP_GT))
        zone = cv2.bitwise_and(zone, cv2.compare(hid, 0.3, cv2.CMP_GT))
        if cv2.countNonZero(zone) == 0:
            return bg
        a = cv2.GaussianBlur(zone.astype(np.float32) * (1 / 255), (0, 0), 1.2)
        fill = push_pull(small.astype(np.float32), known.astype(np.float32) * (1 / 255), levels=5)
        oy0, oy1, ox0, ox1 = max(e0, ry), min(e1, ry + bg.shape[0]), max(f0, rx), min(f1, rx + bg.shape[1])
        if oy1 <= oy0 or ox1 <= ox0:
            return bg
        a = a[oy0 - e0:oy1 - e0, ox0 - f0:ox1 - f0, None]
        fill = fill[oy0 - e0:oy1 - e0, ox0 - f0:ox1 - f0]
        out = bg.copy()
        part = out[oy0 - ry:oy1 - ry, ox0 - rx:ox1 - rx]
        out[oy0 - ry:oy1 - ry, ox0 - rx:ox1 - rx] = np.clip(part * (1 - a) + fill * a, 0, 255).astype(np.uint8)
        return out

    def __call__(self, raw_img, raw_target, raw_alpha, masks, lo=0.3, hi=0.7, min_part=0.02):
        """raw_img, raw_target: BGR uint8 frames; raw_alpha: the network's mask channel as 0-255 (as clean_overlay);
        masks: live_parser.Parser.masks of raw_img."""
        if self.reset_requested:
            self.reset()
        self.update_background(raw_img, masks["background"])
        out = raw_img.copy()
        h, w = raw_alpha.shape
        gx, gy, gw, gh = cv2.boundingRect(cv2.compare(raw_alpha, 166, cv2.CMP_GT))  # x > 0.3
        if gw == 0:
            return out  # no garment: the camera picture as it is
        hide_full = self.wearer_only(masks["hide"], raw_alpha)
        hx, hy, hw, hh = cv2.boundingRect(cv2.compare(hide_full, 25, cv2.CMP_GT))
        if hw == 0:
            hx, hy, hw, hh = gx, gy, gw, gh
        x0, y0 = max(min(gx, hx) - 6, 0) & ~1, max(min(gy, hy) - 6, 0) & ~1  # even: the background is at half size
        x1, y1 = min(max(gx + gw, hx + hw) + 6, w) & ~1, min(max(gy + gh, hy + hh) + 6, h) & ~1
        rw, rh = x1 - x0, y1 - y0
        if rw < 16 or rh < 16:
            return clean_overlay(raw_img, raw_target, raw_alpha, lo, hi, min_part)
        im, tg, al = raw_img[y0:y1, x0:x1], raw_target[y0:y1, x0:x1].copy(), raw_alpha[y0:y1, x0:x1]
        hide = cv2.LUT(hide_full[y0:y1, x0:x1], _HIDE_LUT)
        on_top = cv2.LUT(masks["on_top"][y0:y1, x0:x1], _ON_TOP_LUT)

        # the garment's mask: faded edge, specks dropped (as clean_overlay)
        a = cv2.LUT(al, _fade_lut(lo, hi))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.compare(al, 191, cv2.CMP_GT), connectivity=8)
        if n <= 1:
            return out
        areas = stats[1:, cv2.CC_STAT_AREA]
        drop = np.nonzero(areas < max(64, min_part * areas.max()))[0] + 1
        kept = cv2.compare(al, 191, cv2.CMP_GT) // 255  # 0/1
        for i in drop:  # specks: usually none or a few small ones
            x, y, bw, bh = stats[i, :4]
            kept[y:y + bh, x:x + bw][labels[y:y + bh, x:x + bw] == i] = 0
        a *= cv2.dilate(kept, _K7)
        # small holes inside it where the camera shows the person's own clothes: garment (found at half size)
        kept_s = cv2.resize(kept, (rw // 2, rh // 2), interpolation=cv2.INTER_NEAREST)
        nh, hl, hs, _ = cv2.connectedComponentsWithStats(1 - kept_s, connectivity=4)
        small = np.zeros(nh, np.uint8)
        small[1:] = hs[1:, cv2.CC_STAT_AREA] <= self.HOLE_SHARE * int(kept_s.sum())
        small[np.unique(np.concatenate([hl[0], hl[-1], hl[:, 0], hl[:, -1]]))] = 0  # open to the outside: not a hole
        fill = None
        if small.any():
            fill = cv2.resize(small[hl] * 255, (rw, rh), interpolation=cv2.INTER_NEAREST)
            fill = cv2.bitwise_and(fill, cv2.compare(hide, 0.5, cv2.CMP_GT))
            if cv2.countNonZero(fill):
                cv2.max(a, fill.astype(np.float32) * (1 / 255), dst=a)
            else:
                fill = None
        # colours: the edge (and the filled holes) from inside the garment, at half size
        core = cv2.erode(cv2.compare(a, 0.98, cv2.CMP_GT), _K5)
        weight = cv2.resize(core, (rw // 2, rh // 2), interpolation=cv2.INTER_AREA).astype(np.float32) * (1 / 255)
        colour = cv2.resize(tg, (rw // 2, rh // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
        if fill is None:  # only the edge: a small neighbourhood is enough
            num = cv2.boxFilter(colour * weight[:, :, None], -1, (5, 5), normalize=False)
            den = cv2.boxFilter(weight, -1, (5, 5), normalize=False)
            inner = num / np.maximum(den, 1e-3)[:, :, None]
        else:
            inner = push_pull(colour, weight, levels=5)
        inner = cv2.resize(np.clip(inner, 0, 255).astype(np.uint8), (rw, rh), interpolation=cv2.INTER_LINEAR)
        tg = cv2.copyTo(inner, cv2.bitwise_not(core), tg)

        # the person's own clothes -> background; the garment over that; the real face and hands in front
        bg = self.filled[y0 // 2:y1 // 2, x0 // 2:x1 // 2]
        bg = self.neck_colour(bg, hide, masks, y0, y1, x0, x1)
        bg = cv2.resize(bg, (rw, rh), interpolation=cv2.INTER_LINEAR)
        base = cv2.blendLinear(bg, im, hide, 1 - hide)
        res = cv2.blendLinear(tg, base, a, 1 - a)
        out[y0:y1, x0:x1] = cv2.blendLinear(im, res, on_top, 1 - on_top)
        return out
