"""Training data for the live AI garments (key 8 and after): for every person the AI teacher dressed, what the live system
sees and what the AI made of it, all at 288 x 512.

    cd RTV && ~/miniconda3/envs/rtv/bin/python ../gen/tools/ai_prep.py [--garment red_robe] [--max 100000] [--again]
reads  data/train_people/crops and the garment's dressed folder (tools/garment_spec.py: the red robe's "dressed", others
dressed_<name>), its cut-out pictures (RTV/assets/puppets/<name>); writes its prep folder (prep, prep_<name>), <id>.npz (uint8):
  cam 3, ai 3, a 4 (the robe's trunk layer, with sleeves behind it), b 4 (the sleeves in front): height x width x channels
  alpha: the AI's robe; top: the real head and hands in the camera picture; top_ai: in the AI's picture; hide: own clothes
  p: the parser's classes of the camera picture (18 x 144 x 80); p_ai: of the AI's picture
  joints (133 x 3: x, y in 576 x 1024, score), turn, tl, check: numbers to judge the AI's picture (overlap with the cut-out,
  how far the joints moved, background change, the garment's colours: the red robe its share of red, others
  garment_spec.colour_match, the garment's share of the picture)
LIVE_CODE=<folder>: live_puppet.py and live_parser.py from there (tests of new versions), the rest from RTV.
"""
import argparse
import glob
import json
import os
import sys
import time

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "3")
import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "train_people")
sys.path.insert(0, os.path.join(ROOT, "gen", "tools"))
sys.path.insert(0, os.path.join(ROOT, "RTV"))
if os.environ.get("LIVE_CODE"):
    sys.path.insert(0, os.environ["LIVE_CODE"])
import garment_spec  # noqa: E402

W, H, w2, h2 = 576, 1024, 288, 512
# the AI's garment in its picture, by what the garment covers (the teacher's own groups, live_parser.COVER)
CLOTH = {"full": ("top", "dress", "skirt", "pants", "belt", "scarf"), "upper": ("top", "dress", "scarf"),
         "lower": ("skirt", "pants", "belt")}


class Dummy:
    """Stands for the Painter while the fit settles."""
    blank = np.zeros((H, W, 4), np.uint8)

    def draw(self, *a, **k):
        return self.blank


class Prep:
    def __init__(self, spec):
        import live_parser
        import live_puppet
        import puppet_video as pv

        self.lp, self.lab = live_puppet, live_parser.LABELS
        folder = spec.path("puppet") or os.path.join(ROOT, "RTV", "assets", "puppets", spec.name)
        self.live = pv.Run(folder).live
        if spec.get("side_fixes"):  # (the spec's "side_fixes": the cut-out drawn as the live keys with 3D light draw it,
            # key 10 and after, live_ai.make(..., depth=True): no "behind a table" guess for people turned to the side)
            self.live.side_fixes = True
        self.dressed = spec.dressed_dir
        self.cover = getattr(self.live.garment, "cover", "full")  # (live code before 2026-12-05: the red robe only)
        self.cloth = CLOTH[self.cover]
        self.red = garment_spec.red_check(spec)  # (the red robe's pictures were judged by their share of red: kept as it was)
        self.pal = None if self.red else garment_spec.palette(folder)
        print("garment", spec.name, "from", folder, "covers", self.cover, "code", live_puppet.__file__,
              "side fixes" if getattr(self.live, "side_fixes", False) else "", flush=True)
        self.painter = self.live.painter or live_puppet.Painter(self.live.garment, W, H)
        self.live.painter = self.painter

    def fresh(self):
        v = self.live
        v.fitter = self.lp.Fitter(v.garment)
        v.drawn_t, v.there, v.came, v.last_place, v.kept = None, False, 0, None, None
        v.desk, v.no_desk, v.desk_n, v.table_n, v.table_y, v.at_table = None, 0, 0, 0, None, False

    def layers(self, frame, settle=14):
        """The robe's two layers for a single picture (the fit settles as on a video that stands still)."""
        v = self.live
        hints, masks0 = v.hints(frame, 2), v.see(frame)
        if masks0.get("points") is None:
            return None
        self.fresh()
        v.painter, d = Dummy(), None
        for s in range(settle):
            d = v.draw(frame, dict(hints, reset=0), dict(masks0), 100.0 + 0.04 * s) or d
        v.painter = self.painter
        if d is None:
            return None
        _, masks, fit = d
        away = v.placer.away(masks["background"], masks["points"], fit["tl"])
        k = fit["behind"] + 1
        a = self.painter.draw(fit["parts"][:k], away=away).copy()
        b = self.painter.draw(fit["parts"][k:], away=away).copy()
        return a, b, masks, fit

    def probs(self, im):
        p = self.live.parser(im)[0]
        p = p * p
        return p / p.sum(0, keepdim=True)

    def group(self, p, names):
        return p[[self.lab.index(n) for n in names]].sum(0)

    def snap(self, m, im):
        m = torch.nn.functional.interpolate(m[None, None], size=(H, W), mode="bilinear", align_corners=False)
        rgb = torch.from_numpy(im).cuda().permute(2, 0, 1)[None].float() / 255
        return (self.live.parser.snap(m, rgb)[0, 0].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()

    def one(self, i):
        im, ai = cv2.imread(f"{D}/crops/{i}.jpg"), cv2.imread(f"{self.dressed}/{i}.jpg")
        if im is None or ai is None:
            return None
        got = self.layers(im)
        if got is None:
            return None
        a, b, masks, fit = got
        ai = cv2.resize(ai, (W, H), interpolation=cv2.INTER_CUBIC)
        p, q = self.probs(im), self.probs(ai)
        alpha = self.snap(self.group(q, self.cloth), ai)
        top_ai = self.snap(self.group(q, ("face", "hair", "hands", "hat", "glasses")), ai)
        pts = masks["points"]
        self.live.pose.reset()
        pa = self.live.pose(ai)
        # ---- how good is the AI's picture
        tl = float(fit["tl"])
        use = [k for k in (0, 5, 6, 7, 8, 9, 10, 11, 12) if pa is not None and pts.score[k] > 0.5 and pa.score[k] > 0.5
               and -5 < pts.xy[k, 0] < W + 5 and -5 < pts.xy[k, 1] < H - 20]
        move = float(np.max(np.linalg.norm(pts.xy[use] - pa.xy[use], axis=1)) / tl) if use else 9.0
        own = cv2.bitwise_and(cv2.max(a[..., 3], b[..., 3]), 255 - masks["on_top"]) > 128
        rob = alpha > 128
        iou = float((own & rob).sum() / max((own | rob).sum(), 1))
        out = cv2.resize(masks["background"], (W, H)) > 240
        out &= ~cv2.dilate(rob.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        bg = float(np.abs(im.astype(int) - ai.astype(int))[out].mean()) if out.sum() > 500 else 0.0
        if self.red:
            hsv = cv2.cvtColor(ai, cv2.COLOR_BGR2HSV)[rob]
            red = float((((hsv[:, 0] < 22) | (hsv[:, 0] > 168)) & (hsv[:, 1] > 90)).mean()) if len(hsv) else 0.0
        else:
            red = garment_spec.colour_match(ai, rob, self.pal)
        small = lambda m: cv2.resize(m, (w2, h2), interpolation=cv2.INTER_AREA)

        def rgba(m):  # premultiplied while it is made smaller
            f = m.astype(np.float32)
            f[..., :3] *= f[..., 3:] / 255
            f = cv2.resize(f, (w2, h2), interpolation=cv2.INTER_AREA)
            f[..., :3] *= 255 / np.maximum(f[..., 3:], 1)
            return np.clip(f + 0.5, 0, 255).astype(np.uint8)

        u8 = lambda t: (t * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        return dict(cam=small(im), ai=small(ai), a=rgba(a), b=rgba(b), alpha=small(alpha), top=small(masks["on_top"]), top_ai=small(top_ai),
                    hide=small(masks["hide"]), p=u8(p), p_ai=u8(q), joints=np.concatenate([pts.xy, pts.score[:, None]], 1).astype(np.float32),
                    turn=np.float32(fit["turn"]), tl=np.float32(tl), check=np.array([iou, move, bg, red, rob.mean()], np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--garment", default="red_robe")
    ap.add_argument("--max", type=int, default=10 ** 6)
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--watch", type=float, default=0, help="look for new pictures every so many seconds, until the teacher's log says done")
    args = ap.parse_args()
    os.chdir(os.path.join(ROOT, "RTV"))
    spec = garment_spec.load(args.garment)
    out = spec.prep_dir
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(3)
    cv2.setNumThreads(3)
    P, n, lost, t0 = Prep(spec), 0, 0, time.time()
    tried = set()
    teacher_log = spec.path("teacher_log") or os.path.join(ROOT, "gen", "out", "garments", spec.name, "teacher.log")
    while True:
        done = {os.path.basename(x)[:-4] for x in glob.glob(f"{out}/*.npz")}
        ids = [os.path.basename(x)[:-4] for x in sorted(glob.glob(f"{spec.dressed_dir}/*.jpg"), key=os.path.getmtime)
               if ".part" not in x and os.path.getsize(x) > 1000]
        for i in ids[:args.max]:
            if i in tried or (i in done and not args.again):
                continue
            tried.add(i)
            try:
                r = P.one(i)
            except Exception as e:
                print(i, type(e).__name__, e, flush=True)
                r = None
            if r is None:
                lost += 1
                continue
            np.savez(f"{out}/{i}.part.npz", **r)
            os.replace(f"{out}/{i}.part.npz", f"{out}/{i}.npz")
            n += 1
            if n % 100 == 0:
                print(n, f"{(time.time() - t0) / n:.2f} s each", flush=True)
        tail = open(teacher_log, errors="replace").read()[-3000:] if os.path.isfile(teacher_log) else "\ndone"
        if not args.watch or "\ndone" in tail or "teacher finished" in tail:
            break
        time.sleep(args.watch)
    print("prepared", n, "lost", lost, flush=True)


if __name__ == "__main__":
    main()
