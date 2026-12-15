"""The light of the person's room, measured in the camera picture, so that a drawn garment looks as if it stood there.

Why: one brightness factor (face and picture, 0.62 - 1.04) is right in normal rooms. In dim or coloured light the robe
stayed too bright, too colourful and had the colours of the garment's photo: it looked pasted in.

RoomLight()(frame_half, masks, points, t) -> dict, one call per frame, one object per camera stream:
- gain (b, g, r): factors for the garment's colours. Their mean brightness is the old factor in normal rooms; in a dim
  room it is lower. The three differ when the light is coloured.
- saturation: 0.94 in normal light, down to 0.82 in dim light (towards 0 only if the camera's picture is black and white).
- shade: None, or 1 x width/4 float32 (around 1, 0.88 - 1.12): the light comes from the left or the right (measured on the
  face). Multiply the garment's columns by it.
- noise: strength of the camera's noise (standard deviation, 0-255 scale) that is missing on the garment; 0 in good light.
- blur: how much softer than the garment the camera is (sigma in pixels, at most 0.5); 0 in good light.
with_shade(shadow, light) and bias(light) turn it into what live_puppet.Painter.draw takes.

How the light is measured (on a 72 x 128 picture and on the face; not every part on every frame):
- level: half face, half picture, as before (so normal rooms stay as they are);
- dim? The brightest things that are not lamps or windows (95th percentile), or the face or the person's own clothes if
  those are brighter: skin as bright as usual, something near white, or a big blown-out area (a wall) means normal light.
  A dark face alone does not mean dim light (dark skin), a dark wall alone neither. A face that is bright on one side only
  (a lamp beside the person) counts about half. The own clothes are the best sign: they hang where the garment is drawn (a
  white shirt is enough, also when it is blown out);
- colour: the skin's colour against the usual skin (which changes little between people), and the brightest grey areas;
  both are uncertain, so only a part of the shift is used, small shifts count as none, and in good light it counts half;
- all of it is followed slowly (1 s, the face 4 s), quickly when the background gets brighter or darker as a whole (a lamp
  is switched, the camera changes its exposure). While the face is not seen its last value is kept.
"""
import math

import cv2
import numpy as np

_GREY = np.array([0.114, 0.587, 0.299], np.float32)  # b, g, r -> brightness
_K5 = np.ones((5, 5), np.uint8)
_K3 = np.ones((3, 3), np.uint8)


def _step(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _middle(x):
    """The median (a little quicker than numpy's)."""
    return float(np.partition(x, len(x) // 2)[len(x) // 2])


class RoomLight:
    FACE_REF, POWER, TOP = 118.0, 0.55, 1.04  # the old rule: (level / 118) ** 0.55, at most 1.04
    LOW = 0.12
    STRENGTH = 1.0  # of the dimming: 1 as tuned, 0 the old rule
    WHITE, SKIN = 185.0, 126.0  # the brightest things / the face as bright as this: normal light
    SKIN_LIT = 155.0  # the same for the face's lit part (85th percentile): in a lamp's light from one side the half counts
    DIM_FROM, DIM_POWER = 0.97, 1.15  # dimmer than DIM_FROM: the old factor x (e / DIM_FROM) ** DIM_POWER
    DIM_KNEE = 0.70  # below this the robe gets darker in proportion to the light (the old factor has the power 0.55)
    ROBE_98 = 164.0  # brightness of the garment's brightest parts (98th percentile) at gain 1
    SATURATION = (0.94, 0.82)  # in normal light, in dim light
    SKIN_B, SKIN_R = math.log(0.80), math.log(1.40)  # usual skin: log(blue / green), log(red / green) of the 0-255 values
    SHADE_MAX = 0.12
    BLUR_MAX = 0.5  # (as drawn by live_puppet: 0.55 pixels on a small robe, less or nothing on a big one)
    FPS = 22.0  # assumed when no time is given
    TAU = dict(face=4.0, lit=4.0, slope=2.5, noise=3.0, sharp=4.0)  # seconds; all others: 1 s
    TAU_OUT = 0.35  # the result is smoothed once more (the parts are not measured on every frame)
    TAU_PLACE = 0.25  # where the left/right slope lies (the person's middle and width)
    QUICK, TAU_QUICK = 0.7, 0.15  # seconds: after a change of the light everything follows this fast, for so long

    def __init__(self, robe_bgr=(34.0, 47.0, 130.0)):
        """robe_bgr: the garment's mean colour (a colour shift must not change its mean brightness)."""
        w = np.array(robe_bgr, float) * _GREY
        self.robe_w = w / w.sum()
        self.reset_requested = False
        self.reset()

    def reset(self):
        """Another person or camera."""
        self.n = -1
        self.v = {}  # the followed measurements
        self.seen, self.when = {}, {}  # how often each was measured, and in which call the last time
        self.ref = self.ref_ok = self.prev = self.out = self.place = None
        self.change, self.quick, self.jump = 0, 0.0, 0
        self.last_t, self.dt = None, 1.0 / self.FPS
        self.face_share = 0.0
        self.info = {}

    def request_reset(self):
        """From another thread."""
        self.reset_requested = True

    # ---- following
    def _follow(self, key, x, weight=1.0):
        """Moves the followed value towards x: the first ones quickly, then with about TAU (a light change: TAU_QUICK)."""
        if weight <= 0:
            return
        k = self.seen.get(key, 0)
        if k == 0:
            self.v[key] = x
        else:
            dt = max(self.n - self.when[key], 1) * self.dt
            tau = 0.02 if self.jump > 0 else self.TAU_QUICK if self.quick > 0 else self.TAU.get(key, 1.0)
            a = max(1 - math.exp(-dt / tau), 1.0 / (k + 1) if k < 6 else 0.0) * min(weight, 1.0)
            self.v[key] += a * (x - self.v[key])
        self.seen[key] = k + 1
        self.when[key] = self.n

    # ---- measuring
    def _scene(self, s, background):
        """The whole picture: brightness levels, and whether the light just changed."""
        lum = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
        b, g, r = cv2.split(s)
        mx, mn = cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r)
        blown = cv2.bitwise_or(cv2.compare(mn, 231, cv2.CMP_GT), cv2.compare(mx, 250, cv2.CMP_GT))  # lamps, windows
        share = cv2.countNonZero(blown) / lum.size
        ok = None
        if share > 0:
            ok = cv2.bitwise_not(cv2.dilate(blown, _K5))
            if cv2.countNonZero(ok) < 0.04 * lum.size:
                ok = None
        hist = lambda m: np.cumsum(cv2.calcHist([lum], [0], m, [256], [0, 256])[:, 0])
        c = hist(ok)
        p95, p98, p60 = [int(np.searchsorted(c, q * c[-1])) for q in (0.95, 0.98, 0.60)]
        p70 = int(np.searchsorted(hist(None) if ok is not None else c, 0.70 * lum.size))
        self._light_change(lum, background)
        self._follow("p95", math.log(max(p95, 4)))
        self._follow("p98", math.log(max(p98, 4)))
        self._follow("p70", math.log(max(p70, 2)))
        self._follow("blown", share)
        self.small = dict(s=s, lum=lum, mx=mx, mn=mn, ok=ok, p60=p60)

    def _light_change(self, lum, background):
        """Did the light change? The background against itself a second ago."""
        bg = background > 235
        now = lum.astype(np.float32) + 6.0
        if self.ref is None or self.ref.shape != lum.shape:
            self.ref, self.ref_ok = now, bg
            return
        at = np.flatnonzero(bg & self.ref_ok)
        if len(at) > 250:
            at = at[:: max(len(at) // 900, 1)]
            d = _middle(now.ravel()[at] / self.ref.ravel()[at])
            self.change = self.change + 1 if d > 1.06 or d < 0.94 else 0
            if d > 1.5 or d < 0.67:  # (the light went on or off: at once)
                self.quick, self.jump = self.QUICK, 4
            if self.change >= 2:
                self.quick = self.QUICK
            if self.quick > 0 and "face" in self.v and self.n - self.when["face"] > 4:
                for key in ("face", "lit"):  # the face is not seen: it changes as the walls do
                    self.v[key] += math.log(1 + 0.5 * (min(d, 3.0) - 1))
        self.ref += (0.5 if self.quick > 0 else 0.10) * (now - self.ref)
        self.ref_ok = bg if self.quick > 0 else (self.ref_ok | bg)

    def _face(self, small, masks, points):
        """The skin of the face: brightness, colour, and left against right."""
        face = masks["face"]
        x, y, w, h = cv2.boundingRect(cv2.compare(face, 160, cv2.CMP_GT))
        eyes = None
        if points is not None and len(points.score) >= 3 and min(points.score[1], points.score[2]) > 0.4:
            l_eye, r_eye = points.xy[1] / 2, points.xy[2] / 2
            e = float(np.hypot(*(l_eye - r_eye)))
            mid = (l_eye + r_eye) / 2
            if e > 2:  # only this person's face
                x0, x1 = max(x, int(mid[0] - 2.4 * max(e, 8))), min(x + w, int(mid[0] + 2.4 * max(e, 8)) + 1)
                y0, y1 = max(y, int(mid[1] - 2.4 * max(e, 8))), min(y + h, int(mid[1] + 3.0 * max(e, 8)) + 1)
                if x1 - x0 > 4 and y1 - y0 > 4:
                    x, y, w, h = x0, y0, x1 - x0, y1 - y0
                eyes = (l_eye, r_eye, e, mid)
        if w < 4 or h < 4:
            return
        k = max(int(math.sqrt(w * h / 1500.0)), 1)
        on = face[y:y + h:k, x:x + w:k] > 180
        n = int(np.count_nonzero(on))
        if n < 30:
            return  # turned away, or hidden: the last values stay
        # the face's share of the head: small while turning away (only its lit edge is seen) or under hair
        hx0, hy0 = max(x - w // 2, 0), max(y - h // 2, 0)
        head = int(np.count_nonzero(masks["head"][hy0:y + h + h // 3:k, hx0:x + w + w // 2:k] > 180))
        share = min(n / max(head, 1), 1.0)
        self.face_share = max(self.face_share * 0.9992, share)
        weight = _step((share / self.face_share - 0.40) / 0.45)
        facing = False
        if eyes is not None and points.score[0] > 0.5:
            u = (l_eye - r_eye) / e  # towards the picture's right
            nose = points.xy[0] / 2 - mid
            facing = u[0] > 0.6 and abs(float(nose @ u)) < 0.45 * e
        if not facing:
            weight *= 0.3
        if weight < 0.05:
            return
        if self.quick > 0:
            weight = max(weight, 0.7)
        px = small[y:y + h:k, x:x + w:k][on].astype(np.float32)
        l = px @ _GREY
        q = np.sort(l)
        p12, p45, p50, p85, p92, p98 = [float(q[int(f * (n - 1))]) for f in (0.12, 0.45, 0.50, 0.85, 0.92, 0.98)]
        self._follow("face", math.log(max(p50, 3.0)), weight)
        self._follow("lit", math.log(max(p85, 3.0)), weight)
        band = px[(l >= p45) & (l <= p92)].mean(0)
        light = float(band @ _GREY)
        sure = _step((light - 24) / 40.0) * (1 - _step((light - 205) / 30.0))  # too dark or too bright: no colour
        if sure > 0:
            b, r = math.log(max(band[0], 1) / max(band[1], 1)), math.log(max(band[2], 1) / max(band[1], 1))
            # (darker skin, and skin in less light, is redder)
            d = min(max(light, 40.0), 200.0) - 85.0
            self._follow("skin_b", min(max(b - self.SKIN_B - 0.02 - 0.0006 * d, -0.7), 0.7), weight)
            self._follow("skin_r", min(max(r - self.SKIN_R - 0.08 + 0.0016 * d, -0.7), 0.7), weight)
        self._follow("skin_sure", sure, weight)
        # ---- left against right: the two halves of a face that looks at the camera
        if not facing or e < 6 or abs(float(nose @ u)) > 0.20 * e:
            return
        gx = (np.arange(x, x + w, k, dtype=np.float32) - mid[0]) / e
        gy = (np.arange(y, y + h, k, dtype=np.float32) - mid[1]) / e
        side = (gx[None] * u[0] + gy[:, None] * u[1])[on]
        down = (gy[:, None] * u[0] - gx[None] * u[1])[on]
        use = (np.abs(side) > 0.12) & (np.abs(side) < 1.15) & (down > -0.9) & (down < 1.5)
        use &= (l > p12) & (l < p98)  # without eyes, hair, shine
        left, right = l[use & (side < 0)], l[use & (side > 0)]
        if min(len(left), len(right)) < 20:
            return
        self._follow("slope", min(max(math.log(max(_middle(right), 5.0) / max(_middle(left), 5.0)), -1.0), 1.0))

    def _neutral(self, masks, k):
        """The brightest grey areas that are not skin: the lamp's colour, if they are white things. And whether the picture
        has any colours at all."""
        m = self.small
        mx, mn = m["mx"].astype(np.int16), m["mn"].astype(np.int16)
        c = np.sort(((mx - mn) * 100 // (mx + 8))[mx > 30])
        if len(c) > 200:
            self._follow("chroma", float(c[int(0.98 * len(c))]) / 100)
        take = m["lum"] >= max(m["p60"], 45)
        if m["ok"] is not None:
            take &= m["ok"] > 0
        for n in ("head", "hands", "arms", "neck_skin"):
            if n in masks:
                take &= masks[n][k // 2::k, k // 2::k][:take.shape[0], :take.shape[1]] < 60
        take &= (mx - mn) * 100 < 36 * mx
        n = int(np.count_nonzero(take))
        if n < 0.015 * take.size:
            self._follow("neutral_sure", 0.0)
            return
        px, l = m["s"][take].astype(np.float32), m["lum"][take]
        top = l >= np.sort(l)[int(max(1 - 0.06 * take.size / n, 0.5) * (n - 1))]  # the brightest 6% of the picture
        q = np.maximum(px[top], 1)
        b, r = [math.log(_middle(q[:, c] / q[:, 1])) for c in (0, 2)]
        sure = min(n / (0.06 * take.size), 1.0)
        if (b + r) / 2 < -0.12 or max(abs(b), abs(r)) > 0.5:  # a green wall, a coloured thing: not a lamp's colour
            sure = 0.0
        self._follow("neutral_b", b)
        self._follow("neutral_r", r)
        self._follow("neutral_sure", sure)

    def _clothes(self, masks, k):
        """The brightest parts of the person's own clothes (95th percentile; white ones count even when blown out)."""
        lum = self.small["lum"]
        sub = lambda n: masks[n][k // 2::k, k // 2::k][:lum.shape[0], :lum.shape[1]]
        on = sub("background") < 20
        for n in ("head", "hands", "arms", "neck_skin"):
            if n in masks:
                on &= sub(n) < 40
        l = lum[cv2.erode(on.astype(np.uint8), _K3) > 0]
        if len(l) > 0.012 * lum.size:
            at = int(0.95 * (len(l) - 1))
            self._follow("clothes", math.log(max(float(np.partition(l, at)[at]), 4.0)))

    def _grain(self, small, masks):
        """The camera's noise: the background's difference between two frames (second call of a pair)."""
        now = small[1::3, 1::3, 1].copy()
        if self.prev is None or self.prev.shape != now.shape:
            self.prev = now
            return
        d = cv2.absdiff(now, self.prev)
        self.prev = None
        ok = (masks["background"][1::3, 1::3] > 235) & (now > 12) & (now < 238)
        q = (now.shape[1] // 8, now.shape[0] // 8)
        if min(q) < 1:
            return
        share = cv2.resize(ok.astype(np.float32), q, interpolation=cv2.INTER_AREA)
        mean = cv2.resize(np.where(ok, d, 0).astype(np.float32), q, interpolation=cv2.INTER_AREA)
        good = share > 0.8
        if np.count_nonzero(good) >= 8 and self.quick <= 0:
            self._follow("noise", float(np.percentile(mean[good] / share[good], 35)) * 0.886 * 1.3)

    def _softness(self, small, masks):
        """How sharp the camera is: fine detail of the head against twice as coarse detail (1: sharp, 0: soft)."""
        x, y, w, h = cv2.boundingRect(cv2.compare(masks["head"], 160, cv2.CMP_GT))
        w, h = min(w, 120), min(h, 140)
        if w < 24 or h < 24:
            return
        g = cv2.cvtColor(small[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        fine = cv2.Laplacian(g, cv2.CV_32F)
        coarse = cv2.Laplacian(cv2.resize(g, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.CV_32F)
        a, b = float(np.mean(fine * fine)), float(np.mean(coarse * coarse))
        if b > 20:
            self._follow("sharp", min(a / b, 2.0))

    # ---- one frame
    def __call__(self, frame_small_bgr, masks, points=None, t=None):
        """frame_small_bgr: the camera picture at half size (as masks['face']); masks: live_parser's; points:
        live_pose.Points (frame pixels) or None; t: seconds (else FPS frames per second are assumed)."""
        if self.reset_requested:
            self.reset_requested = False
            self.reset()
        small = frame_small_bgr
        h2, w2 = small.shape[:2]
        k = max(w2 // 72, 1)
        self.n += 1
        n = self.n
        if t is not None and self.last_t is not None and 0 < t - self.last_t < 1.0:
            self.dt += 0.2 * (t - self.last_t - self.dt)
        self.last_t = t
        self.quick = max(self.quick - self.dt, 0.0)
        self.jump = max(self.jump - 1, 0)
        first = n < 4
        if first or n % 2 == 0:
            s = cv2.resize(small, (w2 // k, h2 // k), interpolation=cv2.INTER_AREA)
            self._scene(s, masks["background"][k // 2::k, k // 2::k][:h2 // k, :w2 // k])
            if first or n % 8 == 0:
                self._neutral(masks, k)
            if first or n % 4 == 0 or self.quick > 0:
                self._clothes(masks, k)
        if first or n % 2 == 1:
            self._face(small, masks, points)
        if n % 10 in (1, 2):
            self._grain(small, masks)
        if n % 20 == 3:
            self._softness(small, masks)
        return self._result(small, masks, points)

    # ---- what to draw with
    def _result(self, small, masks, points):
        v = self.v
        scene = math.exp(v["p70"])
        level = 0.78 * scene
        face = None
        if "face" in v:
            face = math.exp(v["face"])
            level = 0.5 * face + 0.5 * level
        g = min((max(level, 1.0) / self.FACE_REF) ** self.POWER, self.TOP)
        # ---- dim? (e: 1 = normal light)
        white = math.exp(v["p95"]) / self.WHITE
        e = white ** 16
        if face is not None:
            e += max(face / self.SKIN, 0.5 * (face / self.SKIN + math.exp(v["lit"]) / self.SKIN_LIT)) ** 16
        if "clothes" in v:
            e += (math.exp(v["clothes"]) / self.WHITE) ** 16
        e **= 0.0625  # (about the highest of them)
        e = max(e, _step((v["blown"] - 0.10) / 0.25))
        dim = (min(max(e, self.DIM_KNEE), self.DIM_FROM) / self.DIM_FROM) ** self.DIM_POWER * min(e / self.DIM_KNEE, 1.0) ** (1 - self.POWER)
        g *= dim ** self.STRENGTH
        cap = 0.97 * math.exp(v["p98"]) / self.ROBE_98  # in a dim room not brighter than the brightest things
        if g > cap:
            g += _step((1.10 - e) / 0.13) * (cap - g)
        g = max(g, self.LOW)
        dark = min(max((self.DIM_FROM - e) / (self.DIM_FROM - self.DIM_KNEE), 0.0), 1.0)
        # ---- the lamp's colour
        ws, wn = 100.0 * v.get("skin_sure", 0.0), 33.0 * v.get("neutral_sure", 0.0)
        total = ws + wn + 44.0
        b = (ws * v.get("skin_b", 0.0) + wn * v.get("neutral_b", 0.0)) / total
        r = (ws * v.get("skin_r", 0.0) + wn * v.get("neutral_r", 0.0)) / total
        green = min((b + r) / 2, 0.0) * 0.6  # lamps are seldom green (a green wall shines on the skin): less of that
        b, r = b - green, r - green
        k = _step((math.hypot(b, r) - 0.05) / 0.24) * (0.55 + 0.45 * _step((1.08 - e) / 0.20))
        tint = (math.exp(b * k), 1.0, math.exp(r * k))
        mean = float(self.robe_w @ tint)
        # ---- left or right
        sl = v.get("slope", 0.0)
        side = math.copysign(min(max(abs(sl) - 0.08, 0.0) * 0.35, self.SHADE_MAX), sl)
        noise = min(max((v.get("noise", 0.0) - 1.2) * 1.2, 0.0), 4.0) * dark
        blur = self.BLUR_MAX * (1 - _step((v.get("sharp", 1.0) - 0.15) / 0.25)) * dark
        colourless = 1 - min(max((v.get("chroma", 1.0) - 0.04) / 0.10, 0.0), 1.0)  # a black and white camera
        # ---- smoothed once more
        out = np.array([math.log(g * c / mean) for c in tint] + [dark, side, noise, blur, colourless, math.log(g)])
        if self.out is None:
            self.out = out
        else:
            a = max(1 - math.exp(-self.dt / (0.02 if self.jump > 0 else self.TAU_QUICK if self.quick > 0 else self.TAU_OUT)), 1.0 / (self.n + 1) if self.n < 6 else 0.0)
            self.out = self.out + a * (out - self.out)
        gain, (dark, side, noise, blur, colourless, g) = self.out[:3], [float(x) for x in self.out[3:]]
        shade = self._shade(side, small, masks, points) if abs(side) > 0.01 else None
        if shade is None:
            self.place = None
        self.info = dict(level=level, scene=scene, face=face, white=white, e=e, dark=dark, b=b, r=r, k=k, slope=sl,
                         sharp=v.get("sharp", 1.0), raw_noise=v.get("noise", 0.0), quick=self.quick > 0)
        low, dull = self.SATURATION
        return dict(gain=tuple(float(math.exp(x)) for x in gain), brightness=math.exp(g), dark=dark,
                    saturation=(low + (dull - low) * dark) * (1 - colourless), noise=noise, blur=blur, shade=shade)

    def _shade(self, side, small, masks, points):
        """A soft slope over the person: 1 - side at their left edge, 1 + side at the right one (picture), 1 x width/4."""
        w2 = small.shape[1]
        on = np.flatnonzero((masks["background"][::8, ::4] < 100).sum(0) > 2)
        x = half = None
        if len(on) > 1:  # the person's outline
            x, half = 2.0 * float(on[0] + on[-1]), 2.0 * float(on[-1] - on[0])
        if points is not None:
            # the shoulders; the less sure they are, the less they count (a hard switch made the slope jump)
            sure = min(max((float(min(points.score[5], points.score[6])) - 0.25) / 0.25, 0.0), 1.0)
            px = float(points.xy[5][0] + points.xy[6][0]) / 4
            if sure > 0 and math.isfinite(px) and -w2 < px < 2 * w2:
                wide = abs(float(points.xy[5][0] - points.xy[6][0])) / 4 * 1.1
                if min(points.score[11], points.score[12]) > 0.3:
                    wide = max(wide, 0.45 * float(np.hypot(*(points.xy[5] + points.xy[6] - points.xy[11] - points.xy[12]))) / 4)
                wide = min(max(wide, 0.0), 2.0 * w2)
                x, half = (px, wide) if x is None else (x + sure * (px - x), half + sure * (wide - half))
        if x is None:
            x, half = self.place if self.place is not None else (w2 / 2, w2 / 4)
        half = max(half, w2 / 10)  # (from the side the shoulders are one point: no hard edge there)
        if self.place is not None:  # followed, and never by more than a tenth of the width in one frame
            a, x0, half0 = 1 - math.exp(-self.dt / self.TAU_PLACE), *self.place
            x = x0 + min(max(a * (x - x0), -0.1 * half0), 0.1 * half0)
            half = half0 + min(max(a * (half - half0), -0.1 * half0), 0.1 * half0)
        self.place = (x, half)
        c = (np.arange(w2 // 2, dtype=np.float32) * 2 + 0.5 - x) / half
        return (1 + side * np.tanh(c * 1.2) / math.tanh(1.2)).clip(1 - abs(side), 1 + abs(side))[None].astype(np.float32)


def with_shade(shadow, light):
    """The garment's shadow picture (uint8, 255 none, as RobePlacer.shadow gives it) with the light's slope in it, and the
    gain to draw with (the shadow picture can only darken: the gain is raised by the slope's highest value)."""
    shade, gain = light["shade"], light["gain"]
    if shade is None:
        return shadow, gain
    top = float(shade.max())
    row = shade[0]
    if len(row) != shadow.shape[1]:
        row = np.interp(np.linspace(0, len(row) - 1, shadow.shape[1]), np.arange(len(row)), row)
    row = np.round(row / top * 255).astype(np.uint8)
    return cv2.multiply(shadow, np.repeat(row[None], shadow.shape[0], 0), scale=1 / 255), tuple(g * top for g in gain)


def bias(light, sharp=-0.3):
    """Painter.draw's texture bias for the light's blur (sharp: the bias without blur)."""
    b = light["blur"]
    if b <= 0:
        return sharp
    s0 = 0.5 * 2.0 ** sharp  # the drawn picture's own softness at this bias, about (sigma in pixels)
    return math.log2(2.0 * math.sqrt(s0 * s0 + b * b))
