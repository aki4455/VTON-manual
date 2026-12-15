"""A fixed pass/fail bench: key 6 (the robe drawn by the network) against key 7 (the cut-out robe), on the same frames.

ONE COMMAND (takes the live_puppet.py of this moment, runs everything, prints the tables; about 12 minutes):

    cd /home/user/projects/VTON-advanced/RTV
    OMP_NUM_THREADS=4 ~/miniconda3/envs/rtv/bin/python ../gen/tools/tryon_bench.py <out folder> --snap <new folder>

--snap FOLDER   the version of key 7 that is measured: FOLDER/live_puppet.py and FOLDER/front (the robe's pictures).
                A new or empty folder: RTV/live_puppet.py and gen/red_robe/puppet/front are copied there first. A folder
                that has them is used as it is (an old version again). Without --snap: <out folder>/snap, copied anew.
                All other modules come from RTV.
--before FILE   results.json of an earlier run: the last table then also shows the change of key 7 since then.
--only a,b      only these clips.   --max 60   frames per clip.   --every 2   every 2nd frame.
--video         also <out folder>/video/<clip>.mp4: camera, key 6, key 7 side by side.
--table FILE    only print the tables of a finished results.json (no GPU).
Written to the out folder: results.txt (what is printed), results.json (every frame's numbers), sheets/<clip>.jpg
(camera / key 6 / key 7, 4 frames), sheets/marks_<clip>.jpg (the same 4 frames with what was measured drawn in),
sheets/worst_<n>.jpg (the frames where key 7 is worst). The bench waits while somebody uses the live server.

Clips: all of data/test_people/clips.json, and parts of the two known videos (OWN_PARTS below; the "routine" one is the
video key 6 was trained on). The first 60 of every 2nd frame, in order; everything that has a memory (network, smoothing,
learnt background) starts afresh at every clip. 576 x 1024 pixels.

============================== DEFINITIONS, version 1, frozen 2026-12-03 (do not change them: make version 2) ===========
Who measures: the bench's own run of the human parser (the class with the highest probability, probabilities squared and
normalised), its own joint detector (DWPose, one frame at a time, not smoothed) and BEV's turn angle of every frame.
Neither method's own joints or masks are used. Joints count when their score is at least 0.35.
 torso     the distance from the middle of the shoulders to the middle of the hips; if the hips are not seen: 1.35 x the
           distance between the shoulders, straight down. All lengths below are shares of it.
 person    the parser's background probability is below 0.5; the connected piece that lies on the shoulder-hip line, its
           small holes (under 0.006 torso x torso) filled.
 arms      upper arm: the line from 30% below the shoulder joint to the elbow, 0.30 torso thick. Forearm and hand: the line
           from the elbow to 45% beyond the wrist, 0.26 torso thick. "Arms with sleeves" (for the size): the same lines,
           from 10% below the shoulder joint, 0.44 and 0.36 torso thick (the robe's sleeves are loose); if the wrist is not
           seen, the forearm is taken to go straight on from the elbow, as long as the upper arm.
 facing    turned less than 35 degrees (BEV), nose seen, left shoulder right of the right one by at least 0.25 torso.
 robe      the opacity the robe is really drawn with, under the real head and hands (key 6: after its fading, speck
           removal and hole filling; key 7: after everything the composing step adds). "Covered": 0.5 or more.
 missing   frames with a person and no robe at all (for "not covered" they count as 100% not covered).
1 SIZE, only facing frames: robe width / person width at four heights on the way from the shoulders to the hips: shoulders
  6%, chest 30%, waist 70%, hips 100% (the median of 7 rows; rows outside the picture do not count). On each side: the
  person's edge is where the person ends, going outwards from the middle. A side counts only if its edge lies inside the
  picture, is not hair, face or hands, the parser is sure there (background above 0.9 8 px outside the edge, below 0.1 8 px
  inside), and no arm with its sleeve is between 0.16 torso inside the edge and 0.08 torso outside it (shoulders: instead
  the elbow must be at least 0.15 torso lower than the shoulder; the other three: the elbow of that side must be seen and in
  the picture; the hips: the edge must be at least 0.10 torso outside the hip joint of that side). The robe's edge: outwards
  from there as long as the robe covers (up to an arm with its sleeve), or inwards until it covers; if the robe runs out of
  the picture, the side counts only if it is already wider than 1.2 x the person.
  Width ratio = robe half-widths / person half-widths of the sides that count. Reported: median, and the share of frames
  within 0.95-1.20. A clip's number is given only if at least 10 of its frames could be measured. (Loose own clothes make
  the person look wide and the robe narrow: the clips in LOOSE, below, are left out of one extra line of the summary.)
2 NOT COVERED: share of the person's trunk and upper arms (and legs, down to 80% of the way from hips to ankles, where
  both robes should still be; the whole picture if no ankles or knees are seen): own clothes and bare skin, without head, neck
  (a strip around the line from the head to 0.05 torso below the middle of the shoulders, 30% of the shoulders' width but
  0.20-0.30 torso to each side), hands and forearms, and without anything more than 0.15 torso above the shoulders that is
  not an upper arm, where the robe's opacity is below 0.5. Reported: mean over the frames, and "worst 10%": the value that
  one frame in ten exceeds. Extra number, not pass/fail, "own clothes still seen": the part of this where the finished
  picture is still the camera picture (every colour within 12 of 255). The rest was painted over with background.
3 HALF SEE-THROUGH: of the robe's pixels (opacity above 0.05) more than 3 px inside its outline and not behind the real
  head or hands: the share with an opacity between 0.05 and 0.95. Mean over the frames.
4 PATTERN SHARPNESS, only facing frames: the finished pictures as grey levels; energy (mean square) of the finest band
  (Gaussian blur of sigma 0.5 minus sigma 1) and the second band (1 minus 2 px), over the pixels where both robes are solid
  (0.95 or more, 5 px from any edge of that area) and nothing is in front (9 px away). Key 7's energy / key 6's, of the
  same frame and the same pixels; the median over the frames. Above 1: key 7 has more fine detail.
5 WOBBLE: two frames following each other in which the shoulder and hip joints move less than 1.5 px on average. The
  earlier robe is moved along with the joints; then: how far the robe's outline moved, in px = the sum of the opacity's
  changes within 12 px of the outline / the outline's length (at least 0.4 torso), outside the arms (10 px wider), head and
  hands. Trunk (from 0.10 torso above the shoulders to 0.05 below the hips) and skirt (below) apart. Median over the pairs.
  "Person": the same for the outline of the person (parser), in the pairs in which a robe is measured: how exact the measure
  is (joints and outline are never quite still). A clip's number is given only with at least 8 pairs.
6 TIME: milliseconds of each step, one after the other, nothing else running in this process, frames from the 6th on: the
  time that the fastest fifth of a clip's frames stays below (other jobs on the machine disturb the rest; the median is in
  brackets), then the mean over the clips. Key 7's body model runs on every 2nd frame: its time x the share of frames it ran
  on; if it runs beside the frames in a thread, the bench waits for it, and the next frame uses its answer. In the live
  server the steps of one column run at the same time on different frames: the slowest one sets the rate.
Not part of pass/fail: forearms not covered (as 2, for the line elbow-wrist, 0.22 torso thick); robe in the air (share of the
robe above the hips that is more than 0.10 torso away from any person); hem (lowest row with 25 px of robe, 0 = hips,
1 = ankles).
Limits for PASS: size: at least 90% of the frames within 0.95-1.20 at each height. Not covered: mean at most 2%, worst 10% at
most 5%. Half see-through: at most 1%. Sharpness: finest band at least 1.5, second at least 1.2. Wobble: trunk and skirt at
most 1.0 px. Time: slowest step at most 50 ms (20 frames/s). Missing: at most 1% of the frames.
========================================================================================================================
"""
import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import concurrent.futures
import datetime
import glob
import hashlib
import json
import shutil
import sys
import time
import types

import cv2
import numpy as np

VERSION = 1
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RTV = os.path.join(ROOT, "RTV")
W, H = 576, 1024
KEY6 = "red_robe_skip_576"  # "robe6" in RTV/live_server.py's CATALOG
GARMENT = os.path.join(ROOT, "gen", "red_robe", "puppet", "front")
EXAMPLE = (sorted(glob.glob(os.path.join(ROOT, "gen", "red_robe", "inputs", "example*.mp4"))) or
           [os.path.join(ROOT, "data", "rtv_example", "example_input.mp4")])[0]
ROUTINE = os.path.join(ROOT, "gen", "red_robe", "inputs", "routine_24fps.mp4")
OWN_PARTS = [("example_front", EXAMPLE, 0.0, 5.2), ("example_back", EXAMPLE, 6.0, 11.2), ("example_hips", EXAMPLE, 11.5, 16.7),
             ("example_lean", EXAMPLE, 18.0, 23.2), ("routine_front", ROUTINE, 12.0, 17.2), ("routine_arms_out", ROUTINE, 32.0, 37.2),
             ("routine_arms_up", ROUTINE, 44.0, 49.2), ("routine_head", ROUTINE, 56.0, 61.2), ("routine_crossed", ROUTINE, 80.0, 85.2)]
BANDS = (("shoulders", 0.06), ("chest", 0.30), ("waist", 0.70), ("hips", 1.00))
SIZE_OK = (0.95, 1.20)
LIMITS = dict(size=0.90, uncovered=0.02, uncovered90=0.05, half=0.01, fine=1.5, second=1.2, wobble=1.0, slowest=50.0,
              missing=0.01)
SCORE = 0.35
MIN_FRAMES, MIN_PAIRS = 10, 8  # a clip's size / wobble is only given with at least so many frames / pairs
# own clothes much wider than the body (the person's width is the clothes' width; a robe that fits the body looks too narrow)
LOOSE = ("routine_front", "routine_arms_out", "routine_arms_up", "routine_head", "routine_crossed", "woman_dress_desert",
         "woman_hoodie_behind_head")


# --------------------------------------------------------------------------- the version of key 7 under test
def take_snapshot(folder, anew, garment=GARMENT):
    """RTV/live_puppet.py and the robe's pictures copied to the folder (unless they are there already)."""
    os.makedirs(folder, exist_ok=True)
    code, pictures = os.path.join(folder, "live_puppet.py"), os.path.join(folder, "front")
    if anew or not os.path.isfile(code):
        for _ in range(30):  # it may be half written: somebody is working on it
            text = open(os.path.join(RTV, "live_puppet.py")).read()
            try:
                compile(text, "live_puppet.py", "exec")
                break
            except SyntaxError:
                time.sleep(2)
        with open(code, "w") as fh:
            fh.write(text)
        shutil.rmtree(pictures, ignore_errors=True)
    if not os.path.isdir(pictures):
        shutil.copytree(garment, pictures)
    return code, pictures


def load_puppet(code):
    """The module live_puppet from the snapshot; it finds its files as if it lay in RTV."""
    module = types.ModuleType("live_puppet")
    module.__file__ = os.path.join(RTV, "live_puppet.py")
    sys.modules["live_puppet"] = module
    exec(compile(open(code).read(), code, "exec"), module.__dict__)
    return module


def fingerprint(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()[:10] if os.path.isfile(path) else "missing"


def wait_for_server(said=[False]):
    """While somebody uses the live server (its log says so within the last 2 minutes), the bench waits."""
    log = os.path.join(RTV, "live_server.log")
    while os.path.isfile(log) and time.time() - os.path.getmtime(log) < 120:
        lines = [x for x in open(log, errors="replace").read().splitlines() if "frames/s served" in x]
        try:
            at = datetime.datetime.strptime(lines[-1].split()[0], "%H:%M:%S")
        except (IndexError, ValueError):
            return
        now = datetime.datetime.now()
        if ((now - now.replace(hour=at.hour, minute=at.minute, second=at.second)).total_seconds()) % 86400 > 120:
            return
        if not said[0]:
            print("somebody is using the live server: waiting", flush=True)
            said[0] = True
        time.sleep(15)
    said[0] = False


# --------------------------------------------------------------------------- the two methods
class Spy:
    """cv2 for a module under test: writes down its blendLinear calls, to see the opacity the robe is drawn with."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return getattr(cv2, name)

    def blendLinear(self, a, b, wa, wb, *more):
        out = cv2.blendLinear(a, b, wa, wb, *more)
        self.calls.append((a, b, wa, out))
        return out

    def mask_behind(self, res):
        """The first weight of the call that made res, or None."""
        for _, _, weight, out in self.calls:
            if out is res:
                return weight
        return None


def paste(part, x0, y0):
    full = np.zeros((H, W), np.uint8)
    full[y0:y0 + part.shape[0], x0:x0 + part.shape[1]] = np.clip(part * 255 + 0.5, 0, 255).astype(np.uint8)
    return full


class Key6:
    """The network robe, as RTV/live_server.py loads and runs it ("robe6": with its texture, the body model at the
    person's size, TensorRT, the Compositor with the parser's masks)."""
    STEPS = ("parser", "body model, drawings", "network", "placing")

    def __init__(self, parser, name=KEY6):
        import live_compose
        import live_inputs
        import live_speedups
        import live_texture
        import live_trt
        import torch
        import VITON.viton_fullbody_seq as seq

        self.live_inputs, self.parser = live_inputs, parser
        folder = os.path.join(RTV, "rtv_ckpts", name)
        texture, fit = os.path.join(folder, "garment_texture.png"), os.path.join(folder, "garment_fit.json")
        live_speedups.graph_bev()
        live_speedups.fast_smpl_chain()
        make, dense = seq.make_pix2pix_model, seq.DensePoseExtractor
        seq.DensePoseExtractor = lambda: None  # not used: the body parts are drawn from the body model
        if os.path.isfile(texture):
            seq.make_pix2pix_model = lambda n: make(n, input_nc=9)
        try:
            p = self.proc = seq.FullBodySeqFrameProcessor(name)
        finally:
            seq.make_pix2pix_model, seq.DensePoseExtractor = make, dense
        if os.path.isfile(texture):
            p.body_texture = live_texture.BodyTexture(p.full_body, texture)
        if os.path.isfile(fit):
            p.smpl_regressor.regressor_model.size_ref = float(json.load(open(fit))["body_scale_ref"])
        live_speedups.unwrap_bev(p.smpl_regressor)
        live_speedups.bev_bfloat16(p.smpl_regressor)
        engine = os.path.join(folder, f"trt_step_{p.roi_height}x{p.roi_width}_fp16.engine")
        if os.path.isfile(engine):
            live_trt.use_tensorrt(p.viton_model, engine)
        else:
            def bf16(x, f0=p.viton_model.forward):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return f0(x).float()
            p.viton_model.forward = bf16
        self.compositor = live_compose.Compositor()
        self.spy = live_compose.cv2 = Spy()
        self.body = None  # BEV's result of the last frame
        forward = p.smpl_regressor.forward

        def keep(*a, **k):
            self.body = forward(*a, **k)
            return self.body

        p.smpl_regressor.forward = keep

    def reset(self):
        p = self.proc
        p.temporal_smoothing.past_trans = None
        p.viton_model.reset()
        p.smpl_regressor.regressor_model.size_smoothed = None
        p.smpl_regressor.regressor_model.size_frames = 0
        self.compositor.reset()

    def __call__(self, frame, t):
        c = time.perf_counter
        t0 = c()
        masks = self.parser.masks(frame)
        t1 = c()
        inputs = self.live_inputs.prepare(self.proc, frame, mesh_parts=True)
        t2 = c()
        drawn = self.live_inputs.run_network(self.proc, frame, inputs)
        t3 = c()
        self.spy.calls = []
        out = self.live_inputs.blend(frame, drawn, self.compositor, masks)
        t4 = c()
        alpha = top = None
        if drawn is not None and len(self.spy.calls) >= 2:
            im, res, on_top, _ = self.spy.calls[-1]  # the last step: the real head and hands (im) over the robe (res)
            a = self.spy.mask_behind(res)
            at = im.__array_interface__["data"][0] - frame.__array_interface__["data"][0]
            y0, x0 = at // frame.strides[0], at % frame.strides[0] // 3
            if a is not None:
                alpha, top = paste(a, x0, y0), paste(on_top, x0, y0)
        self.spy.calls = []
        return dict(out=out, alpha=alpha, top=top, ms=[1000 * v for v in (t1 - t0, t2 - t1, t3 - t2, t4 - t3)])


class Key7:
    """The cut-out robe, as live_puppet.LivePuppet's four steps."""
    STEPS = ("parser, joints", "body model", "fit and draw", "placing")

    def __init__(self, parser, module, garment):
        import live_speedups
        from SMPL.smpl_regressor import SMPL_Regressor

        body = SMPL_Regressor(use_bev=True, fix_body=True)
        live_speedups.unwrap_bev(body)
        live_speedups.bev_bfloat16(body)
        self.live = module.LivePuppet(garment, body, parser, W, H)
        self.spy = module.cv2 = Spy()
        self.place, self.first, self.guessed = None, True, 0
        placer = getattr(self.live, "placer", None)
        put = getattr(placer, "put_on_top", None)
        if put is None:  # (the composing step was changed: the drawn opacity will be taken, with a warning)
            return

        def keep(im, res, top, hide, masks, x0, y0, *more):
            self.place = (res, top, x0, y0)
            return put(im, res, top, hide, masks, x0, y0, *more)

        placer.put_on_top = keep

    def reset(self):
        self.first = True

    def __call__(self, frame, t):
        c = time.perf_counter
        t0 = c()
        hints = self.live.hints(frame, 2 if self.first else 0)
        self.first = False
        # a body model that runs beside the frames, in a thread of its own: wait for it here. So its time is counted, nothing
        # runs at the same time as another step, and its answer is always used in the next frame (the numbers repeat).
        beside = [v for v in vars(self.live).values() if isinstance(v, concurrent.futures.Future)]
        if beside:
            concurrent.futures.wait(beside)
        t1 = c()
        masks = self.live.see(frame)
        t2 = c()
        drawn = self.live.draw(frame, hints, masks, t)
        t3 = c()
        self.spy.calls, self.place = [], None
        out = self.live.compose(frame, drawn, masks)
        t4 = c()
        alpha = top = None
        if drawn is not None:
            if self.place is not None:
                res, on_top, x0, y0 = self.place
                a = self.spy.mask_behind(res)
                top = paste(on_top, x0, y0)
                if a is not None:
                    alpha = paste(a, x0, y0)
            if alpha is None:  # the composing step was changed: the drawn opacity is taken
                self.guessed += 1
                alpha = drawn[0][:, :, 3].copy()
            if not (alpha > 8).any():
                alpha = None
        self.spy.calls, self.place = [], None
        return dict(out=out, alpha=alpha, top=top, ms=[1000 * v for v in (t2 - t1, t1 - t0, t3 - t2, t4 - t3)])


# --------------------------------------------------------------------------- what is really in the frame
def line(mask, a, b, thick):
    cv2.line(mask, tuple(int(round(v * 16)) for v in a), tuple(int(round(v * 16)) for v in b), 255, max(int(round(thick)), 1),
             cv2.LINE_8, 4)


class Scene:
    """What the bench itself sees in one frame (see DEFINITIONS)."""


class Eyes:
    def __init__(self, parser):
        import live_parser
        import live_pose

        self.parser, self.pose = parser, live_pose.Pose()
        self.names = live_parser.LABELS
        self.clothes = np.array(live_parser.CLOTHES + live_parser.SKIN)
        self.in_front = np.array(live_parser.ON_TOP)

    def __call__(self, frame, body):
        import torch
        import torch.nn.functional as F

        s = Scene()
        with torch.no_grad():
            p = self.parser(frame)[0]
            p = p * p
            p = F.interpolate((p / p.sum(0, keepdim=True))[None], size=(H, W), mode="bilinear", align_corners=False)[0]
            lab = p.argmax(0).to(torch.uint8).cpu().numpy()
            bg = p[0].clamp(0, 1).cpu().numpy()
        s.lab, s.soft = lab, 1 - bg
        person = (bg < 0.5).astype(np.uint8)
        n, comp, st, _ = cv2.connectedComponentsWithStats(person, connectivity=8)
        s.ok, s.why = False, "nobody"
        if n < 2:
            return s
        k = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
        x, y, w, h, area = [int(v) for v in st[k]]
        if area < 0.02 * W * H:
            return s
        s.why = "no joints"
        self.pose.reset()
        pts = self.pose(frame, (x, y, x + w, y + h))
        if pts is None:
            return s
        J, S = pts.xy[:17].astype(float), pts.score[:17]
        if min(S[5], S[6]) < SCORE:
            return s
        ms = (J[5] + J[6]) / 2
        sw = float(np.linalg.norm(J[5] - J[6]))
        hips = min(S[11], S[12]) >= SCORE
        if hips:
            mh = (J[11] + J[12]) / 2
            tl = float(np.linalg.norm(mh - ms))
        if not hips or tl < 0.5 * sw:
            hips, tl = False, 1.35 * sw
            mh = ms + [0.0, tl]
        if tl < 50:
            return s
        s.J, s.S, s.ms, s.mh, s.sw, s.tl, s.hips = J, S, ms, mh, sw, tl, hips
        s.ok, s.why = True, ""
        axis = (mh - ms) / tl
        # the wearer: the piece of the person mask on the shoulder-hip line
        q = np.round(ms + (mh - ms) * np.linspace(0.05, 0.95, 24)[:, None]).astype(int)
        q = q[(q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)]
        c = comp[q[:, 1], q[:, 0]]
        c = c[c > 0]
        s.person = comp == (int(np.bincount(c).argmax()) if len(c) else k)
        nh, holes, hs, _ = cv2.connectedComponentsWithStats((~s.person).astype(np.uint8), connectivity=4)
        small = hs[:, cv2.CC_STAT_AREA] < 0.006 * tl * tl
        small[np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))] = small[0] = False
        s.person |= small[holes] & ~s.person
        s.anybody = person
        # arms
        up, fore, strip, hand_free, sleeve = [np.zeros((H, W), np.uint8) for _ in range(5)]
        s.elbow_low, s.elbow = {}, {}
        for side, (a, b, d) in (("l", (5, 7, 9)), ("r", (6, 8, 10))):
            s.elbow_low[side] = bool(S[b] < SCORE or J[b, 1] > J[a, 1] + 0.15 * tl)
            if S[b] < SCORE:
                continue
            line(up, J[a] + 0.30 * (J[b] - J[a]), J[b], 0.30 * tl)
            line(sleeve, J[a] + 0.10 * (J[b] - J[a]), J[b], 0.44 * tl)
            s.elbow[side] = bool(0 <= J[b, 0] < W and 0 <= J[b, 1] < H)
            if S[d] < SCORE:  # the wrist is not seen: the forearm is guessed to go on straight, as long as the upper arm
                line(sleeve, J[b], J[b] + 1.0 * (J[b] - J[a]), 0.36 * tl)
                continue
            hand = J[d] + 0.45 * (J[d] - J[b])
            line(fore, J[b], hand, 0.26 * tl)
            line(sleeve, J[b], hand, 0.36 * tl)
            line(hand_free, J[b] + 0.25 * (J[d] - J[b]), hand, 0.26 * tl)  # (not counted as trunk or upper arm)
            line(strip, J[b], J[d], 0.22 * tl)
        s.arm, s.sleeve = (up | fore) > 0, sleeve > 0
        s.sure = (bg > 0.9).astype(np.int8) - (bg < 0.1).astype(np.int8)  # 1 surely background, -1 surely person
        # turn
        s.turn = None
        if body is not None:
            i = int(body["cam_trans"][:, 2].argmin())
            R = cv2.Rodrigues(body["smpl_thetas"][i].float().cpu().numpy()[:3].astype(np.float64))[0]
            s.turn = float(np.degrees(np.arctan2(-R[2, 0], R[0, 0])))
        s.facing = s.turn is not None and abs(s.turn) < 35 and S[0] >= SCORE and J[5, 0] - J[6, 0] > 0.25 * tl
        # what the robe must cover
        ankles = [J[i, 1] for i in (15, 16) if S[i] >= SCORE and J[i, 1] < H]
        knees = [J[i, 1] for i in (13, 14) if S[i] >= SCORE and J[i, 1] < H]
        s.ankle_y = float(np.mean(ankles)) if ankles else (float(mh[1] + 2 * (np.mean(knees) - mh[1])) if knees else None)
        s.ankles = len(ankles) == 2
        s.low_y = H if s.ankle_y is None else int(np.clip(mh[1] + 0.80 * (s.ankle_y - mh[1]), 0, H))
        half = float(np.clip(0.30 * sw, 0.20 * tl, 0.30 * tl))
        face = [J[i] for i in range(5) if S[i] >= SCORE]
        low = ms + axis * 0.05 * tl
        top = np.mean(face, 0) if face else ms - axis * 0.75 * tl
        if np.linalg.norm(top - low) < 0.25 * tl:
            top = ms - axis * 0.75 * tl
        up_ = (top - low) / np.linalg.norm(top - low)
        side = np.array([-up_[1], up_[0]])
        neck = np.zeros((H, W), np.uint8)
        cv2.fillPoly(neck, [np.round(np.array([top - side * half, top + side * half, low + side * half, low - side * half]) * 16)
                            .astype(np.int32)], 255, cv2.LINE_8, 4)
        own = np.isin(lab, self.clothes) & s.person
        own[s.low_y:] = False
        s.front = np.isin(lab, self.in_front)
        Y, X = np.mgrid[0:H, 0:W]
        high = (X - ms[0]) * axis[0] + (Y - ms[1]) * axis[1] < -0.15 * tl
        s.zone = own & (neck == 0) & (hand_free == 0) & ~(high & (up == 0))
        s.fore = own & (strip > 0)
        s.in_front = cv2.dilate(s.front.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
        s.arm_wide = cv2.dilate(s.arm.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        s.air = cv2.distanceTransform(1 - person, cv2.DIST_L2, 3)
        return s


# --------------------------------------------------------------------------- measures
def size_row(s, robe, y, cx, name):
    """One row of one band: (robe half-widths, person half-widths, [(person's edge, robe's edge)...]) or None."""
    if not 0 <= y < H:
        return None
    shoulders = name == "shoulders"
    per, arm, lab, sure = s.person[y], s.sleeve[y], s.front[y], s.sure[y]
    x = int(round(cx))
    if not 0 <= x < W:
        return None
    if not per[x]:
        on = np.nonzero(per)[0]
        if len(on) == 0:
            return None
        k = int(on[np.argmin(abs(on - x))])
        if abs(k - x) > 0.08 * s.tl:
            return None
        x = k
    r = p = 0.0
    edges = []
    for d in (-1, 1):
        run = per[x::d]
        stop = np.nonzero(~run)[0]
        if len(stop) == 0:
            continue  # out of the picture
        n = int(stop[0]) - 1
        e = x + d * n
        if e <= 0 or e >= W - 1 or n < 3:
            continue
        # which arm is on this side of the picture
        person_side = "l" if (d > 0) == (s.J[5, 0] > s.J[6, 0]) else "r"
        if name == "hips" and s.hips and (e - s.J[11 if person_side == "l" else 12, 0]) * d < 0.10 * s.tl:
            continue  # nearer to the hip joint than a body can be: the parser has missed clothes
        if shoulders:
            if not s.elbow_low[person_side]:
                continue
        else:
            if not s.elbow.get(person_side, False):
                continue
            lo, hi = sorted((e - d * int(0.16 * s.tl), e + d * int(0.08 * s.tl)))
            if arm[max(lo, 0):hi + 1].any():
                continue
        if lab[e - d] or lab[e] or sure[min(max(e + 8 * d, 0), W - 1)] != 1 or sure[e - 8 * d if n > 8 else x] != -1:
            continue
        ro = robe[y]
        g = e
        if ro[e]:
            while 0 < g < W - 1 and ro[g + d] and (shoulders or not arm[g + d]) and abs(g - e) < 0.6 * s.tl:
                g += d
        else:
            while g != x and not ro[g]:
                g -= d
        if g in (0, W - 1) and abs(g - x) + 0.5 <= 1.2 * (abs(e - x) + 0.5):
            continue  # the robe's edge is outside the picture
        p += abs(e - x) + 0.5
        r += abs(g - x) + 0.5
        edges.append((e, g))
    return (r, p, edges) if p > 0.12 * s.tl else None


def size(s, alpha):
    robe = alpha >= 128
    out, marks = {}, []
    for name, f in BANDS:
        q = s.ms + f * (s.mh - s.ms)
        v, at = [], []
        for y in range(int(round(q[1])) - 3, int(round(q[1])) + 4):
            m = size_row(s, robe, y, q[0], name)
            if m:
                v.append(m[0] / m[1])
                at.append((y, m[2]))
        out[name] = float(np.median(v)) if len(v) >= 4 else None
        marks += at if len(v) >= 4 else []
    return out, marks


def half_through(alpha, top):
    r = (alpha >= 13).astype(np.uint8)
    inside = cv2.distanceTransform(r, cv2.DIST_L2, 5) > 3
    if top is not None:
        inside &= top < 128
    n = int(inside.sum())
    return float((inside & (alpha <= 242)).sum() / n) if n else None


def bands_energy(picture, zone):
    g = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = [cv2.GaussianBlur(g, (0, 0), v) for v in (0.5, 1.0, 2.0)]
    return [float(((b[k] - b[k + 1])[zone] ** 2).mean()) for k in (0, 1)]


def sharpness(s, r6, r7):
    solid = (r6["alpha"] >= 242) & (r7["alpha"] >= 242) & ~s.in_front
    for r in (r6, r7):
        if r["top"] is not None:
            solid &= cv2.dilate(r["top"], np.ones((19, 19), np.uint8)) < 13
    zone = cv2.erode(solid.astype(np.uint8), np.ones((11, 11), np.uint8), borderValue=0) > 0
    if zone.sum() < 3000:
        return None
    return bands_energy(r6["out"], zone), bands_energy(r7["out"], zone)


def moved(before, now, d, zone, least):
    """How far the outline of a soft mask (0..1 float) moved, after the movement d is taken out: px; None if less than
    'least' px of outline are seen."""
    p = cv2.warpAffine(before, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (W, H), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    gx, gy = cv2.Sobel(now, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(now, cv2.CV_32F, 0, 1, ksize=1)
    grad = cv2.magnitude(gx, gy) * 0.5
    edge = np.zeros((H, W), np.uint8)
    for m in (now, p):
        b = (m >= 0.5).astype(np.uint8)
        edge |= b ^ cv2.erode(b, np.ones((3, 3), np.uint8), borderValue=1)
    near = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    near &= zone
    length = float(grad[near].sum())
    return float(np.abs(now - p)[near].sum() / length) if length >= least else None


def wobble(s, s0, r, r0):
    """(trunk, skirt) outline movement of one robe between two frames, None where it cannot be measured."""
    if s0 is None or not (s.ok and s0.ok) or r is None or r0 is None:
        return None
    ids = [5, 6] + ([11, 12] if s.hips and s0.hips else [])
    step = s.J[ids] - s0.J[ids]
    if np.linalg.norm(step, axis=1).mean() >= 1.5:
        return None
    d = step.mean(0)
    free = ~(s.arm_wide | s0.arm_wide | s.in_front | s0.in_front)
    rows = np.arange(H)[:, None]
    trunk = free & (rows >= s.ms[1] - 0.10 * s.tl) & (rows < s.mh[1] + 0.05 * s.tl)
    skirt = free & (rows >= s.mh[1] + 0.05 * s.tl)
    return moved(r0, r, d, trunk, 0.4 * s.tl), moved(r0, r, d, skirt, 0.4 * s.tl)


def air(s, alpha):
    r = alpha >= 128
    r = r[:max(int(s.mh[1]), 1)]
    n = int(r.sum())
    return float((r & (s.air[:r.shape[0]] > 0.10 * s.tl)).sum() / n) if n > 500 else None


def hem(s, alpha):
    if not s.ankles or not s.hips:
        return None
    rows = np.nonzero((alpha >= 128).sum(1) >= 25)[0]
    if len(rows) == 0 or rows[-1] > H - 4:
        return None
    return float((rows[-1] - s.mh[1]) / max(s.ankle_y - s.mh[1], 1))


# --------------------------------------------------------------------------- pictures
def put(im, text, at, color=(255, 255, 255)):
    cv2.putText(im, text, at, 0, 0.75, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(im, text, at, 0, 0.75, color, 2, cv2.LINE_AA)


def marked(frame, s, r):
    """The result with what was measured: not covered (magenta), the zone's outline, person's edge (white) and robe's edge
    (green inside 0.95-1.20 of the band, else red), joints."""
    out = r["out"].copy()
    if not s.ok:
        return cv2.putText(out, s.why, (20, 60), 0, 1.2, (0, 0, 255), 3)
    al = r["alpha"] if r["alpha"] is not None else np.zeros((H, W), np.uint8)
    unc = s.zone & (al < 128)
    out[unc] = (0.4 * out[unc] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
    cs, _ = cv2.findContours(s.zone.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (255, 255, 0), 1)
    for i in range(17):
        if s.S[i] >= SCORE:
            cv2.circle(out, tuple(int(v) for v in s.J[i]), 4, (0, 255, 255), -1, cv2.LINE_AA)
    if s.facing and r["alpha"] is not None:
        v, marks = size(s, al)
        for y, edges in marks:
            for e, g in edges:
                cv2.circle(out, (e, y), 2, (255, 255, 255), -1)
                cv2.circle(out, (g, y), 2, (0, 255, 0), -1)
        for k, (name, f) in enumerate(BANDS):
            if v[name] is not None:
                ok = SIZE_OK[0] <= v[name] <= SIZE_OK[1]
                put(out, f"{name} {v[name]:.2f}", (8, 96 + 26 * k), (0, 255, 0) if ok else (80, 80, 255))
    turn = "?" if s.turn is None else f"{s.turn:.0f}"
    put(out, f"not covered {100 * unc.sum() / max(s.zone.sum(), 1):.1f}%", (8, 40))
    put(out, f"turn {turn}{' facing' if s.facing else ''}", (8, 68))
    return out


def strip_of(pictures, text, scale):
    out = [cv2.resize(p, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for p in pictures]
    cv2.putText(out[0], text, (6, 22), 0, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out[0], text, (6, 22), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate(out, 0)


# --------------------------------------------------------------------------- tables
def nums(recs, *keys):
    out = []
    for r in recs:
        v = r
        for k in keys:
            v = None if v is None else v.get(k) if isinstance(v, dict) else v[k]
        if v is not None and np.isfinite(v):
            out.append(v)
    return np.array(out, float)


def stats(recs):
    """All numbers of a list of frame records: {"key6": {...}, "key7": {...}, "person": ..., "n": ...}."""
    out = dict(n=len(recs), measured=sum(r["ok"] for r in recs), facing=sum(bool(r.get("facing")) for r in recs))
    for key in ("key6", "key7"):
        o = {}
        for name, _ in BANDS:
            v = nums(recs, key, "size", name)
            o["n_" + name] = len(v)
            v = v if len(v) >= MIN_FRAMES else v[:0]
            o["size_" + name] = float(np.median(v)) if len(v) else None
            o["in_" + name] = float(((v >= SIZE_OK[0]) & (v <= SIZE_OK[1])).mean()) if len(v) else None
            o["under_" + name] = float((v < SIZE_OK[0]).mean()) if len(v) else None
        u = nums(recs, key, "uncovered")
        o["uncovered"] = float(u.mean()) if len(u) else None
        o["uncovered90"] = float(np.percentile(u, 90)) if len(u) else None
        for k in ("half", "fore", "air", "seen"):
            v = nums(recs, key, k)
            o[k] = float(v.mean()) if len(v) else None
        for k in ("wobble", "wobble_skirt", "hem"):
            v = nums(recs, key, k)
            o["n_" + k] = len(v)
            o[k] = float(np.median(v)) if len(v) >= (MIN_PAIRS if k != "hem" else 1) else None
        n = sum(r["ok"] for r in recs)
        o["missing_n"] = int(sum(r["ok"] and not r[key]["robe"] for r in recs))
        o["missing"] = o["missing_n"] / n if n else None
        ms = np.array([r[key]["ms"] for r in recs if r["k"] >= 5])
        if len(ms):
            ran = ms[:, 1] > 1.0  # (the body model)
            share = float(ran.mean())
            at = lambda v, q: float(np.percentile(v, q))
            o["ms"], o["ms_median"] = [[at(ms[ran, 1], q) * share if i == 1 and ran.any() else at(ms[:, i], q) for i in range(4)]
                                       for q in (20, 50)]
            o["slowest"] = max(o["ms"])
        out[key] = o
    for k, name in enumerate(("fine", "second")):
        v = [r["sharp"][1][k] / r["sharp"][0][k] for r in recs if r.get("sharp") and r["sharp"][0][k] > 0]
        out["key7"][name] = float(np.median(v)) if v else None
        out["key6"][name] = 1.0 if v else None
    out["n_sharp"] = sum(bool(r.get("sharp")) for r in recs)
    for k in ("wobble", "wobble_skirt"):  # the person's own outline, in the pairs in which a robe is measured
        v = [r["person"][k] for r in recs if r["person"].get(k) is not None and any(r[m].get(k) is not None for m in ("key6", "key7"))]
        out["person_" + k] = float(np.median(v)) if len(v) >= MIN_PAIRS else None
    return out


def verdict(o):
    """Which limits a method keeps: {name: True / False / None (not measured)}."""
    ok = lambda v, good: None if v is None else bool(good(v))
    res = {}
    for name, _ in BANDS:
        res["size " + name] = ok(o["in_" + name], lambda v: v >= LIMITS["size"])
    for k, label in (("uncovered", "not covered, mean"), ("uncovered90", "not covered, worst 10%"), ("half", "half see-through"),
                     ("missing", "robe missing")):
        res[label] = ok(o[k], lambda v: v <= LIMITS[k])
    res["sharpness, finest"] = ok(o.get("fine"), lambda v: v >= LIMITS["fine"])
    res["sharpness, second"] = ok(o.get("second"), lambda v: v >= LIMITS["second"])
    res["wobble, trunk"] = ok(o["wobble"], lambda v: v <= LIMITS["wobble"])
    res["wobble, skirt"] = ok(o["wobble_skirt"], lambda v: v <= LIMITS["wobble"])
    res["time, slowest step"] = ok(o.get("slowest"), lambda v: v <= LIMITS["slowest"])
    return res


def fmt(v, kind="x"):
    if v is None:
        return "-"
    return {"x": f"{v:.2f}", "%": f"{100 * v:.1f}%", "ms": f"{v:.1f}", "0%": f"{100 * v:.0f}%"}[kind]


def table(st, extra=""):
    """One clip's table."""
    k6, k7 = st["key6"], st["key7"]
    v6, v7 = verdict(k6), verdict(k7)
    pf = lambda v: "" if v is None else ("pass" if v else "FAIL")
    rows = []
    add = lambda name, a, b, va=None, vb=None, note="": rows.append(f"  {name:<26}{a:>16} {pf(va):<5}{b:>16} {pf(vb):<5} {note}")
    rows.append(f"  {'':<26}{'key 6 (network)':>16} {'':<5}{'key 7 (cut-out)':>16}")
    for name, _ in BANDS:
        cell = lambda o: f"{fmt(o['size_' + name])} ({fmt(o['in_' + name], '0%')} ok)" if o["size_" + name] is not None else "-"
        add("size, " + name, cell(k6), cell(k7), v6["size " + name], v7["size " + name], f"{k7['n_' + name]} frames")
    add("not covered, mean", fmt(k6["uncovered"], "%"), fmt(k7["uncovered"], "%"), v6["not covered, mean"], v7["not covered, mean"])
    add("not covered, worst 10%", fmt(k6["uncovered90"], "%"), fmt(k7["uncovered90"], "%"), v6["not covered, worst 10%"], v7["not covered, worst 10%"])
    add("(own clothes still seen)", fmt(k6["seen"], "%"), fmt(k7["seen"], "%"))
    add("half see-through", fmt(k6["half"], "%"), fmt(k7["half"], "%"), v6["half see-through"], v7["half see-through"])
    add("sharpness, finest band", fmt(k6["fine"]), fmt(k7["fine"]), None, v7["sharpness, finest"], f"energy, key 6 = 1; {st['n_sharp']} frames")
    add("sharpness, second band", fmt(k6["second"]), fmt(k7["second"]), None, v7["sharpness, second"])
    add("wobble px, trunk", fmt(k6["wobble"]), fmt(k7["wobble"]), v6["wobble, trunk"], v7["wobble, trunk"],
        f"person's own outline {fmt(st['person_wobble'])}; {k6['n_wobble']} and {k7['n_wobble']} pairs")
    add("wobble px, skirt", fmt(k6["wobble_skirt"]), fmt(k7["wobble_skirt"]), v6["wobble, skirt"], v7["wobble, skirt"],
        f"person's own outline {fmt(st['person_wobble_skirt'])}; {k6['n_wobble_skirt']} and {k7['n_wobble_skirt']} pairs")
    add("robe missing (frames)", str(k6["missing_n"]), str(k7["missing_n"]), v6["robe missing"], v7["robe missing"], f"of {st['measured']}")
    add("slowest step, ms", fmt(k6.get("slowest"), "ms"), fmt(k7.get("slowest"), "ms"), v6["time, slowest step"], v7["time, slowest step"])
    add("(forearms not covered)", fmt(k6["fore"], "%"), fmt(k7["fore"], "%"))
    add("(robe in the air)", fmt(k6["air"], "%"), fmt(k7["air"], "%"))
    add("(hem, ankles = 1)", fmt(k6["hem"]), fmt(k7["hem"]))
    for key, cls, o in (("key 6", Key6, k6), ("key 7", Key7, k7)):
        if "ms" in o:
            rows.append(f"  ms {key}: " + ", ".join(f"{n} {v:.1f} ({u:.1f})" for n, v, u in zip(cls.STEPS, o["ms"], o["ms_median"])) +
                        f"; together {sum(o['ms']):.0f} ({sum(o['ms_median']):.0f})")
    return "\n".join(rows)


def overall(clips):
    """All frames of these clips together (time: the mean over the clips), and each clip alone."""
    st = stats([r for c in clips.values() for r in c])
    per = {n: stats(c) for n, c in clips.items()}
    for key in ("key6", "key7"):
        for k in ("ms", "ms_median"):
            st[key][k] = [float(v) for v in np.mean([p[key][k] for p in per.values()], 0)]
        st[key]["slowest"] = max(st[key]["ms"])
        st[key]["slowest_clip"] = max((p[key]["slowest"], n) for n, p in per.items())
    return st, per


def busy(data):
    """One line: were other jobs running? Then the times are too high (None: the run did not write it down)."""
    load = list(data.get("load", {}).values())
    if not load:
        return None
    text = f"  machine load during the run: {min(load):.0f} to {max(load):.0f} (a quiet machine: about 3)."
    if np.median(load) > 6:
        text += " OTHER JOBS WERE RUNNING: do not trust the times of this run. The other numbers do not depend on it."
    return text


def summary(data, before=None):
    """The summary of all clips (all frames together), and how many clips keep each limit."""
    clips = data["clips"]
    st, per = overall(clips)
    lines = [f"SUMMARY: {len(clips)} clips, {st['n']} frames, {st['measured']} with a person and joints, {st['facing']} facing the camera",
             table(st)]
    names = list(verdict(st["key7"]))
    fitting = [r for n, c in clips.items() if n not in LOOSE for r in c]
    tight = stats(fitting)
    if busy(data):
        lines.append(busy(data))
    lines.append("  size without the clips in loose own clothes (" + ", ".join(n for n in clips if n in LOOSE) + "):")
    for name, _ in BANDS:
        cell = lambda o: f"{fmt(o['size_' + name])} ({fmt(o['in_' + name], '0%')} ok, {o['n_' + name]} frames)"
        lines.append(f"    {name:<12} key 6 {cell(tight['key6'])}   key 7 {cell(tight['key7'])}")
    lines.append("  the slowest step of the slowest clip, ms: " + ", ".join(
        f"{k[:3]} {k[3:]} {st[k]['slowest_clip'][0]:.0f} ({st[k]['slowest_clip'][1]})" for k in ("key6", "key7")))
    lines.append("")
    lines.append(f"  {'limits (DEFINITIONS)':<26}{'key 6: all':>12}{'clips':>10}{'key 7: all':>14}{'clips':>10}")
    for n in names:
        cell = []
        for key in ("key6", "key7"):
            v = verdict(st[key])[n]
            each = [verdict(p[key])[n] for p in per.values()]
            each = [x for x in each if x is not None]
            cell += ["-" if v is None else "pass" if v else "FAIL", f"{sum(each)}/{len(each)}"]
        if n.startswith("sharpness"):
            cell[0], cell[1] = "(=1)", ""
        lines.append(f"  {n:<26}{cell[0]:>12}{cell[1]:>10}{cell[2]:>14}{cell[3]:>10}")
    v6, v7 = [[x for n, x in verdict(st[k]).items() if x is not None and not (k == "key6" and n.startswith("sharpness"))]
              for k in ("key6", "key7")]
    lines.append(f"  key 6 keeps {sum(v6)} of {len(v6)} limits (sharpness is not counted for it: it is measured against itself), "
                 f"key 7 keeps {sum(v7)} of {len(v7)} limits, over all frames together.")
    lines.append("")
    lines.append("  one line per clip (key 6 / key 7):")
    head = f"  {'clip':<26}{'size shoulders':>15}{'chest':>13}{'waist':>13}{'hips':>13}{'not covered':>15}{'worst 10%':>15}{'see-through':>15}{'sharp':>7}{'wobble':>12}{'missing':>9}"
    lines.append(head)
    for n, p in per.items():
        a, b = p["key6"], p["key7"]
        two = lambda k, kind="x": f"{fmt(a[k], kind)} / {fmt(b[k], kind)}"
        lines.append(f"  {n:<26}{two('size_shoulders'):>15}{two('size_chest'):>13}{two('size_waist'):>13}{two('size_hips'):>13}{two('uncovered', '%'):>15}"
                     f"{two('uncovered90', '%'):>15}{two('half', '%'):>15}{fmt(b['fine']):>7}{two('wobble'):>12}"
                     f"{str(a['missing_n']) + ' / ' + str(b['missing_n']):>9}")
    if before:
        both = [n for n in clips if n in before["clips"]]
        old = overall({n: before["clips"][n] for n in both})[0]["key7"]
        new = overall({n: clips[n] for n in both})[0]["key7"]
        lines += ["", f"  key 7, before ({before['when']}) -> now, on the {len(both)} clips both runs have:"]
        if any(busy(d) is None or "OTHER" in busy(d) for d in (before, data)):
            lines.append("  (slowest = time in ms: only comparable if both runs had a quiet machine)")
        if before.get("version") != VERSION:
            lines.append("  (NOT comparable: other definitions)")
        for k, kind in [("in_" + n, "0%") for n, _ in BANDS] + [("size_" + n, "x") for n, _ in BANDS] + \
                [("uncovered", "%"), ("uncovered90", "%"), ("half", "%"), ("fine", "x"), ("second", "x"), ("wobble", "x"),
                 ("wobble_skirt", "x"), ("missing", "%"), ("seen", "%"), ("fore", "%"), ("air", "%"), ("hem", "x"), ("slowest", "ms")]:
            lines.append(f"    {k:<18}{fmt(old.get(k), kind):>10} -> {fmt(new.get(k), kind):>10}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- the run
def all_clips(args, pp):
    clips = json.load(open(args.clips))
    if not args.no_own:
        clips += [dict(name=n, file=f, start=a, end=b) for n, f, a, b in OWN_PARTS if os.path.isfile(f)]
    if args.only:
        want = args.only.split(",")
        clips = [c for c in clips if c["name"] in want]
    return clips


def patch_renderers():
    """Each of RTV's OpenGL renderers selects its own context before it draws (as RTV/live_server.py does): key 7's
    painter has another one."""
    import OpenGL.EGL as egl
    from OffscreenRenderer.flat_renderer import FlatRenderer

    original = FlatRenderer.render

    def render(self, *a, **k):
        egl.eglMakeCurrent(self.display, self.egl_surf, self.egl_surf, self.opengl_context)
        return original(self, *a, **k)

    FlatRenderer.render = render


def measure(frame, n, k, t, s, r6, r7, last):
    rec = dict(n=n, k=k, t=round(float(t), 3), ok=s.ok, why=s.why)
    for key, r in (("key6", r6), ("key7", r7)):
        rec[key] = dict(ms=[round(v, 2) for v in r["ms"]], robe=r["alpha"] is not None)
    rec["person"] = {}
    if s.ok:
        rec.update(facing=bool(s.facing), turn=s.turn, tl=round(s.tl, 1), hips=bool(s.hips), zone=int(s.zone.sum()))
        for key, r in (("key6", r6), ("key7", r7)):
            o, al = rec[key], r["alpha"]
            if s.zone.sum() > 2000:
                unc = s.zone if al is None else s.zone & (al < 128)
                o["uncovered"] = float(unc.sum() / s.zone.sum())
                same = np.abs(r["out"].astype(np.int16) - frame.astype(np.int16)).max(2) <= 12
                o["seen"] = float((unc & same).sum() / s.zone.sum())
            if al is None:
                continue
            if s.facing:
                o["size"] = size(s, al)[0]
            o["half"] = half_through(al, r["top"])
            if s.fore.sum() > 400:
                o["fore"] = float((s.fore & (al < 128)).sum() / s.fore.sum())
            o["air"], o["hem"] = air(s, al), hem(s, al)
        if s.facing and r6["alpha"] is not None and r7["alpha"] is not None:
            rec["sharp"] = sharpness(s, r6, r7)
    soft = dict(key6=None, key7=None, person=s.soft if s.ok else None)
    for key, r in (("key6", r6), ("key7", r7)):
        if r["alpha"] is not None:
            soft[key] = r["alpha"].astype(np.float32) * (1 / 255)
    if last["s"] is not None:
        for key in soft:
            w = wobble(s, last["s"], soft[key], last["soft"][key])
            if w:
                rec[key]["wobble"], rec[key]["wobble_skirt"] = w
    last.update(s=s, soft=soft)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="")
    ap.add_argument("--snap", default="")
    ap.add_argument("--before", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--no-own", action="store_true")
    ap.add_argument("--clips", default=os.path.join(ROOT, "data", "test_people", "clips.json"))
    ap.add_argument("--key6", default=KEY6)
    ap.add_argument("--table", default="")
    args = ap.parse_args()
    before = json.load(open(args.before)) if args.before else None
    if args.table:
        data = json.load(open(args.table))
        for n, c in data["clips"].items():
            print(f"\n== {n}\n" + table(stats(c)))
        print("\n" + summary(data, before))
        return
    if not args.out:
        ap.error("the out folder is missing")
    out = os.path.abspath(args.out)
    sheets = os.path.join(out, "sheets")
    os.makedirs(sheets, exist_ok=True)
    snap = os.path.abspath(args.snap) if args.snap else os.path.join(out, "snap")
    code, garment = take_snapshot(snap, anew=not args.snap)
    args.clips = os.path.abspath(args.clips)
    os.chdir(RTV)
    sys.path[:0] = [HERE, RTV]
    cv2.setNumThreads(4)
    wait_for_server()
    import puppet_people as pp
    import torch  # noqa: F401
    import live_parser

    if args.key6 not in open(os.path.join(RTV, "live_server.py")).read():
        print(f"warning: {args.key6} is not in live_server.py any more")
    parser = live_parser.Parser()
    key6 = Key6(parser, args.key6)
    module = load_puppet(code)
    key7 = Key7(parser, module, garment)
    patch_renderers()
    eyes = Eyes(parser)
    data = dict(version=VERSION, when=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), snap=snap, clips={},
                files={n: fingerprint(p) for n, p in
                       [("live_puppet.py", code), ("key 6 network", os.path.join(RTV, "rtv_ckpts", args.key6, "latest_net_G.pth"))] +
                       [(os.path.basename(p), p) for p in sorted(glob.glob(os.path.join(garment, "*.np*")) + glob.glob(os.path.join(garment, "*.png")))] +
                       [(m, os.path.join(RTV, m)) for m in ("live_parser.py", "live_pose.py", "live_compose.py", "live_inputs.py")]})
    log = open(os.path.join(out, "results.txt"), "w")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    say(f"tryon_bench version {VERSION}, {data['when']}\nkey 7: {code} ({data['files']['live_puppet.py']}), robe pictures {garment}\n"
        f"key 6: rtv_ckpts/{args.key6}")
    worst = []
    jpg = lambda im: cv2.imencode(".jpg", im, [1, 92])[1]
    for c in all_clips(args, pp):
        wait_for_server()
        frames = []
        for n, (t, f) in enumerate(pp.frames_of(c)):
            if n % args.every == 0:
                frames.append((n, t, np.ascontiguousarray(f)))
            if len(frames) >= args.max:
                break
        if len(frames) < 8:
            say(f"\n== {c['name']}: only {len(frames)} frames, left out")
            continue
        key6.reset()
        key7.reset()
        last = dict(s=None, soft=None)
        recs, shots, marks = [], [], []
        picks = set(np.linspace(min(6, len(frames) - 1), len(frames) - 1, 4).round().astype(int).tolist())
        video = None
        if args.video:
            os.makedirs(os.path.join(out, "video"), exist_ok=True)
            path = os.path.join(out, "video", c["name"])
            video = cv2.VideoWriter(path + "_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (3 * W, H))
        mine = []
        for k, (n, t, f) in enumerate(frames):
            r6 = key6(f, t)
            r7 = key7(f, t)
            s = eyes(f, key6.body)
            rec = measure(f, n, k, t, s, r6, r7, last)
            recs.append(rec)
            if k in picks:
                shots.append(strip_of([f, r6["out"], r7["out"]], f"frame {n}", 0.62))
                marks.append(strip_of([f, marked(f, s, r6), marked(f, s, r7)], f"frame {n}", 0.62))
            if video is not None:
                both = np.concatenate([f, r6["out"], r7["out"]], 1)
                cv2.putText(both, f"{c['name']} frame {n}", (8, 24), 0, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                video.write(both)
            if s.ok and k >= 4:  # (the first frames: learning the background)
                o = rec["key7"]
                bad = [(o.get("uncovered") or 0.0) * 4, (o.get("air") or 0.0) * 4] + \
                      [abs(np.log(v)) for v in (o.get("size") or {}).values() if v] + [0.0 if o["robe"] else 2.0]
                mine.append((float(np.max(bad)), n, [jpg(f), jpg(r6["out"]), jpg(r7["out"])], int(np.argmax(bad))))
                mine = sorted(mine, key=lambda v: -v[0])[:2]
        worst += [(a, c["name"], n, ims, why) for a, n, ims, why in mine]
        if video is not None:
            video.release()
            os.system(f'ffmpeg -y -loglevel error -i "{path}_raw.mp4" -c:v libx264 -crf 20 -pix_fmt yuv420p "{path}.mp4" && rm "{path}_raw.mp4"')
        cv2.imwrite(os.path.join(sheets, c["name"] + ".jpg"), np.concatenate(shots, 1), [1, 92])
        cv2.imwrite(os.path.join(sheets, "marks_" + c["name"] + ".jpg"), np.concatenate(marks, 1), [1, 90])
        data["clips"][c["name"]] = recs
        data.setdefault("load", {})[c["name"]] = round(os.getloadavg()[0], 1)
        st = stats(recs)
        lost = {w: sum(r["why"] == w for r in recs) for w in ("nobody", "no joints")}
        say(f"\n== {c['name']}: {st['n']} frames, {st['measured']} with a person and joints ({st['facing']} facing)"
            f"{', not measurable: ' + str(lost) if sum(lost.values()) else ''}, machine load {os.getloadavg()[0]:.1f}\n" + table(st))
        with open(os.path.join(out, "results.json"), "w") as fh:
            json.dump(data, fh)
    if not data["clips"]:
        return
    say("\n" + summary(data, before))
    if key7.guessed:
        say(f"warning: in {key7.guessed} frames the finished robe's opacity could not be seen; the drawn one was taken")
    worst.sort(key=lambda v: -v[0])
    for i in range(0, min(len(worst), 24), 6):
        row = [strip_of([cv2.imdecode(b, 1) for b in ims], f"{name} {n}", 0.5) for _, name, n, ims, _ in worst[i:i + 6]]
        cv2.imwrite(os.path.join(sheets, f"worst_{i // 6}.jpg"), np.concatenate(row, 1), [1, 92])
    say("\nkey 7's worst frames (sheets/worst_*.jpg): " + ", ".join(
        f"{name} {n} ({('not covered', 'in the air', *[b for b, _ in BANDS], 'missing')[min(w, 6)]} {a:.2f})" for a, name, n, _, w in worst[:24]))
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(data, fh)
    py = "~/miniconda3/envs/rtv/bin/python"
    say(f"\nThe same again for the live_puppet.py of then (one command):\n  cd {RTV} && OMP_NUM_THREADS=4 {py} ../gen/tools/tryon_bench.py "
        f"{out}_next --before {os.path.join(out, 'results.json')}\nThis version again:\n  cd {RTV} && OMP_NUM_THREADS=4 {py} "
        f"../gen/tools/tryon_bench.py {out}_again --snap {snap}")


if __name__ == "__main__":
    main()
