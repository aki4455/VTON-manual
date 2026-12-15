"""Adds key 10's options to the live code (the red robe + turban with 3D light; see README.md in this folder):
    python3 depth_code_patch.py <folder>        patches <folder>/live_ai.py and <folder>/live_puppet.py in place
                                                (RTV, or a test copy of it). Already patched files are left as they are.
With the options off (key 8, key 9) the code does exactly what it did before (checked 2026-12-07: the same pixels).
live_shade.py (this folder) must be copied beside them.
"""
import os
import sys

AI = [
    ('''    def __init__(self, weights=WEIGHTS, engine=ENGINE, size=(1024, 576)):
        self.h, self.w = size
''', '''    def __init__(self, weights=WEIGHTS, engine=ENGINE, size=(1024, 576), depth=False):
        self.h, self.w = size
        # key 10 (depth=True): the sleeves stay on raised arms, and 3D light (live_shade.py)
        self.depth, self.shader = depth, None
        if depth:
            import live_shade

            self.shader = live_shade.Shader()
'''),
    ('''        self.labels = LABELS
''', '''        self.labels = LABELS
        self.bg_index = LABELS.index("background")
'''),
    ('''            r = N.assemble(flow, tone, coarse, big, ab)
            alpha = (0.5 + self.HARD * (r["alpha"] - 0.5)).clamp(0, 1)  # (a clear edge)
            robe = r["robe"][:, [2, 1, 0]]
''', '''            r = N.assemble(flow, tone, coarse, big, ab)
            alpha = (0.5 + self.HARD * (r["alpha"] - 0.5)).clamp(0, 1)  # (a clear edge)
            robe = r["robe"]
            if self.depth:
                j = torch.from_numpy(np.concatenate([pts.xy[:17] / [self.w, self.h], pts.score[:17, None]], 1).astype(np.float32)).cuda()[None]
                alpha, robe = self._depth(r, ab, alpha, j, torch.tensor([float(fit["tl"]) / self.h], device="cuda"), p)
                r = dict(r, robe=robe, alpha_out=alpha)
            robe = robe[:, [2, 1, 0]]
'''),
    ('''h_small=pin((60,), torch.float32)''', '''h_small=pin((64,), torch.float32)'''),
    ('''        small[59] = self.rng.integers(len(st["grain"]))  # (which of the grain pictures)
''', '''        small[59] = self.rng.integers(len(st["grain"]))  # (which of the grain pictures)
        small[60] = float(fit["tl"]) / self.h  # (the torso's length: key 10's light and sleeves)
'''),
    ('''        r = N.assemble(flow, tone, coarse, big, ab)
        alpha = (0.5 + self.HARD * (r["alpha"] - 0.5)).clamp(0, 1)
        robe = r["robe"].index_select(1, st["rgb"]) + st["grain"].index_select(0, sm[59:60].long()).float() * sm[58]
''', '''        r = N.assemble(flow, tone, coarse, big, ab)
        alpha = (0.5 + self.HARD * (r["alpha"] - 0.5)).clamp(0, 1)
        robe = r["robe"]
        if self.depth:
            alpha, robe = self._depth(r, ab, alpha, sm[:51].view(1, 17, 3), sm[60:61], st["p"])
        robe = robe.index_select(1, st["rgb"]) + st["grain"].index_select(0, sm[59:60].long()).float() * sm[58]
'''),
    ('''    # ---- the same steps as one CUDA graph''', '''    def _depth(self, r, ab, alpha, j, tl, p):
        """Key 10 (live_shade.py): key 7's sleeves kept on the person's arms where the network left them out, and 3D
        light. r: assemble()'s parts; ab: the bent layers; alpha: the robe's opacity; j: 1 x 17 x 3 joints (shares of the
        frame, score); tl: the torso's length (share of the frame's height); p: the parser's classes. (alpha, robe)."""
        import live_shade

        h, w = alpha.shape[-2:]
        q = (h // 4, w // 4)
        person = 1 - F.interpolate(p[None, self.bg_index:self.bg_index + 1].float(), size=q, mode="bilinear", align_corners=False)
        zone = live_shade.arm_zone(j, tl, *q) * person
        floor = F.interpolate(zone, size=(h, w), mode="bilinear", align_corners=False) * r["cov"]
        alpha = torch.maximum(alpha, floor)
        m = torch.maximum(r["m"], floor)
        robe = m * (r["bent"] * r["gain"]) + (1 - m) * r["g"]
        cov_a = F.interpolate(ab[:, 3:4], size=q, mode="area")
        cov_b = F.interpolate(ab[:, 7:8], size=q, mode="area")
        s = self.shader.shade(cov_a, cov_b, tl * (h / 4))
        s = F.interpolate(s, size=(h, w), mode="bilinear", align_corners=False)
        return alpha, robe * s.clamp(min=1e-3) ** 0.4545  # (the light works on linear brightness: sRGB ~ linear ** 0.4545)

    # ---- the same steps as one CUDA graph'''),
    ('''def make(base):
    """The class for the live server (base: live_puppet.LivePuppet; not imported here, tests load other copies of it)."""

    class LiveAI(base):
        def __init__(self, *a, weights=WEIGHTS, engine=ENGINE, **k):
            super().__init__(*a, **k)
            self.robe = Robe(weights, engine)
''', '''def make(base, depth=False):
    """The class for the live server (base: live_puppet.LivePuppet; not imported here, tests load other copies of it).
    depth=True: key 10 (sleeves kept on raised arms, 3D light, bare arms the robe does not reach stay, no 'table' rule
    in side views)."""

    class LiveAI(base):
        def __init__(self, *a, weights=WEIGHTS, engine=ENGINE, **k):
            super().__init__(*a, **k)
            self.robe = Robe(weights, engine, depth=depth)
            if depth:
                self.side_fixes = True
                self.placer.keep_bare_arms = True
'''),
]

PUPPET = [
    ('''    HINT_EVERY = 2
    came = 0  # frames in a row in which enough of the person is seen
''', '''    HINT_EVERY = 2
    came = 0  # frames in a row in which enough of the person is seen
    side_fixes = False  # key 10 (live_ai.make(..., depth=True)): no "behind a table" guess while the person is turned
'''),
    ('''        behind = guessed >= 2 and on_wall == guessed  # standing behind a table: the legs are guessed on the table
''', '''        behind = guessed >= 2 and on_wall == guessed  # standing behind a table: the legs are guessed on the table
        if self.side_fixes and abs(float(fit["turn"])) > 40:
            # (turned to the side, the joint detector guesses the legs on the wall beside them too: that cut the robe off
            # at the hips and made it blink, 2026-12-07)
            behind = False
'''),
    ('''        hide_full = self.near_robe(self.wearer_only(masks["hide"], alpha), alpha, masks, fit)
''', '''        hide_full = self.near_robe(self.wearer_only(masks["hide"], alpha), alpha, masks, fit)
        if self.keep_bare_arms:
            hide_full = self.bare_arms(hide_full, alpha, masks, fit)
'''),
    ('''    @staticmethod
    def near_robe(hide, alpha, masks, fit):''', '''    keep_bare_arms = False  # key 10: bare arms the robe does not reach stay (bare_arms)

    @staticmethod
    def bare_arms(hide, alpha, masks, fit, gap=0.06):
        """Bare arms farther than gap torso lengths from the robe are not hidden: the real arm, not a guessed background
        (arms raised, seen from the side: the robe may have no sleeve there; 2026-12-07)."""
        arms = masks["arms"]  # (half the frame's size)
        skin = cv2.compare(arms, 110, cv2.CMP_GT)
        if not cv2.countNonZero(skin):
            return hide
        hh, hw = arms.shape
        a = cv2.resize(alpha, (hw, hh), interpolation=cv2.INTER_AREA)
        far = cv2.distanceTransform(cv2.compare(a, 128, cv2.CMP_LT), cv2.DIST_L2, 3)
        keep = cv2.bitwise_and(skin, cv2.compare(far, gap * fit["tl"] / 2, cv2.CMP_GT))
        if not cv2.countNonZero(keep):
            return hide
        keep = cv2.resize(cv2.GaussianBlur(keep, (0, 0), 1.0), (hide.shape[1], hide.shape[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.subtract(hide, keep)

    @staticmethod
    def near_robe(hide, alpha, masks, fit):'''),
]


def patch(path, pairs, done_mark):
    s = open(path).read()
    if done_mark in s:
        print(f"{path}: already has key 10's options")
        return True
    for old, new in pairs:
        if s.count(old) != 1:
            print(f"{path}: this place was not found exactly once (nothing written):\n{old[:200]}")
            return False
    for old, new in pairs:
        s = s.replace(old, new)
    tmp = path + ".part"
    with open(tmp, "w") as fh:
        fh.write(s)
    os.replace(tmp, path)
    print(f"{path}: key 10's options added")
    return True


if __name__ == "__main__":
    folder = sys.argv[1]
    ok = patch(os.path.join(folder, "live_ai.py"), AI, "def make(base, depth=False):")
    ok = patch(os.path.join(folder, "live_puppet.py"), PUPPET, "def bare_arms(hide, alpha, masks, fit") and ok
    sys.exit(0 if ok else 1)
