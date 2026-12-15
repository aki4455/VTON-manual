"""A garment for the AI pipeline (key 8 and the garments after it): gen/garments/<name>/garment.json.
    name, label        folder name; the name in the live menu
    category           the AI teacher's: "tops", "bottoms" or "one-pieces"
    front, front_type  the front picture (path from the garment's folder, or absolute); "model" (worn by a person) or
                       "flat-lay" (a product photo on a plain background)
    back, back_type    the same for the back (optional; without it people seen from behind get the front)
    dressed, prep      folders in data/train_people (default dressed_<name>, prep_<name>)
    colour_check       "red": the AI's pictures are judged by their share of red, as the red robe's (red_check);
                       without it by the garment's own colours (colour_match)
    side_fixes         true: the training data's cut-out is drawn as the live keys with 3D light draw it (tools/ai_prep.py)
    prints             false / true: the training's way for a print on plain cloth off / on (tools/key8_train.py PRINTS);
                       without it the training decides from the cut-out's trunk picture
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLDER = os.path.join(ROOT, "gen", "garments")
PEOPLE = os.path.join(ROOT, "data", "train_people")


class Spec(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def path(self, k):
        v = self.get(k)
        return None if not v else os.path.normpath(v if os.path.isabs(v) else os.path.join(self["folder"], v))

    @property
    def dressed_dir(self):
        return os.path.join(PEOPLE, self.get("dressed") or "dressed_" + self["name"])

    @property
    def prep_dir(self):
        return os.path.join(PEOPLE, self.get("prep") or "prep_" + self["name"])


def load(name):
    folder = os.path.join(FOLDER, name)
    d = json.load(open(os.path.join(folder, "garment.json")))
    d.setdefault("name", name)
    d.setdefault("front_type", "model")
    d.setdefault("back_type", d["front_type"])
    d["folder"] = folder
    return Spec(d)


def red_check(spec):
    """True: the AI teacher's pictures of this garment are judged by their share of red (key 8's check: the red robe, and
    a garment whose spec says "colour_check": "red", like the red robe's other looks); else by colour_match."""
    return spec["name"] == "red_robe" or spec.get("colour_check") == "red"


def palette(puppet_folder, k=6):
    """The garment's own colours (CIE Lab, float) from its cut-out pictures (RTV/assets/puppets/<name>), and their shares."""
    import cv2
    import numpy as np

    px = []
    for n in ("trunk", "up_l", "up_r", "low_l", "low_r"):
        im = cv2.imread(os.path.join(puppet_folder, n + ".png"), cv2.IMREAD_UNCHANGED)
        if im is not None:
            px.append(im[im[:, :, 3] > 220][:, :3])
    px = np.concatenate(px)
    px = px[np.random.default_rng(0).choice(len(px), min(len(px), 60000), replace=False)]
    lab = cv2.cvtColor(px[None].astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[0]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, lbl, centres = cv2.kmeans(lab, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lbl.ravel(), minlength=k) / len(lbl)
    return centres[share > 0.02], share[share > 0.02]


def colour_match(bgr, mask, pal, tol=16.0, cast=0.0):
    """How much the AI's garment (bgr uint8 pixels under mask) has the garment's own colours, in the garment's own mix:
    every pixel goes to its nearest palette colour (if nearer than tol, Lab), and the shares are compared with the
    palette's (histogram overlap: an all-black shirt does not pass for a grey sweater with a black print). The room's
    light: the best of several brightness factors; cast > 0 also takes out a colour cast (the garment's mean a, b moved to
    the palette's by at most that; tested 2026-12-05: 12 kept 1.5% more good pictures of the sweater but let 36% of
    wrong clothes through, so off). 1: the same colours in the same mix."""
    import cv2
    import numpy as np

    px = bgr[mask > 0].astype(np.float32) / 255
    if len(px) < 50:
        return 0.0
    if len(px) > 20000:
        px = px[np.random.default_rng(1).choice(len(px), 20000, replace=False)]
    centres, share = pal
    share = share / share.sum()
    want_ab = (centres[:, 1:] * share[:, None]).sum(0)
    best = 0.0
    for s in np.geomspace(0.5, 2.0, 11):
        lab = cv2.cvtColor(np.clip(px * s, 0, 1)[None], cv2.COLOR_BGR2Lab)[0]
        lab[:, 1:] += np.clip(want_ab - np.median(lab[:, 1:], 0), -cast, cast)
        d = np.sqrt(((lab[:, None] - centres[None]) ** 2).sum(2))
        near = d.argmin(1)
        ok = d.min(1) < tol
        h = np.bincount(near[ok], minlength=len(share)) / len(px)
        best = max(best, float(np.minimum(h, share).sum()))
    return best
