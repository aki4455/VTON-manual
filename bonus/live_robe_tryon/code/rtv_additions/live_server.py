#!/usr/bin/env python
"""Live virtual try-on in a web browser, powered by RTV.

RTV's own demos (rtl_demo.py, demo.py) read a webcam plugged into the GPU machine and
draw a full-screen Qt window on its monitor. This server removes both requirements so
RTV can run on a headless GPU server:

    browser (your webcam)  --JPEG frames over a WebSocket-->  this server (GPU, RTV models)
    browser (a canvas)     <--try-on frames over the same socket--

Run it from the RTV folder in the `rtv` conda env (start_live.sh does both):

    python live_server.py                         # http://127.0.0.1:8765, reach it through an SSH tunnel
    python live_server.py --host 0.0.0.0 --https  # https://<server-ip>:8765, self-signed certificate

Browsers only give a page camera access when it is served over https:// or from
localhost, which is why the default setup is an SSH tunnel:
    ssh -N -L 8765:127.0.0.1:8765 <user>@<server>   then open http://localhost:8765
"""
import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")  # headless OpenGL; must be set before OpenGL is imported

import argparse
import asyncio
import json
import logging
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from aiohttp import WSMsgType, web

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)  # RTV loads its assets, configs and checkpoints through relative paths
sys.path.insert(0, ROOT)

import live_record

FRAME_W, FRAME_H = 576, 1024  # portrait 9:16, the frame size rtl_demo.py feeds the models
MAX_FRAMES_IN_FLIGHT = 5  # per connection; the page keeps 4 frames in flight (5 with "Higher frame rate")
NEW_SESSION_GAP_S = 1.0  # a pause in frames longer than this clears the garment's memory of earlier frames
STATS_EVERY_S = 10.0  # how often the log gets a line with the served frames per second
CKPT_DIR = os.path.join(ROOT, "rtv_ckpts")
OPTIONS = {"wide": 1.0}  # the page's "robe width" for the cut-out garments, also before one is loaded
PUPPET_DIR = os.path.join(ROOT, "assets", "puppets")  # the cut-out garments' pictures (live_puppet.py)
WEB_DIR = os.path.join(ROOT, "live_web")
CERT_DIR = os.path.join(ROOT, ".live_certs")  # outside WEB_DIR so the private key is never served

# key, label, checkpoint folder in rtv_ckpts/, kind ("upper": tight top, "loose": full-body garment)
CATALOG = [
    # Our own: trained on the MiniMax H3 training video (gen/red_robe/minimax), 576x432 crop like coat and han.
    ("robe", "red robe", "red_robe_minimax_576", "loose"),
    # The same robe trained on pairs (gen/tools/paired_dataset.py): inputs from the real video, as a live camera
    # sees a person in their own clothes; computed with the faster input settings (FAST_INPUT_GARMENTS).
    ("robe2", "red robe (new)", "red_robe_paired_576", "loose"),
    # The same again, trained with the simplified DensePose drawn from the body model (MESH_INPUT_GARMENTS): no
    # DensePose live, about 30 ms less work per frame.
    ("robe3", "red robe (fast)", "red_robe_mesh_576", "loose"),
    # The same once more, trained on the AI-made video ITSELF (gen/tools/self_dataset.py): inputs drawn from the body
    # model with its shape fixed show the pose only, not the robe's outline, so inputs and targets can be the same
    # frames and line up exactly. The pairs above did not (MiniMax's poses are off by ~4% of the body): blur.
    ("robe4", "red robe (newest)", "red_robe_self_576", "loose"),
    # The same with a third input picture: the robe's texture baked onto the body model and drawn in the live pose
    # (RTV/live_texture.py, gen/tools/texture_dataset.py; the texture is garment_texture.png in its folder).
    ("robe5", "red robe (textured)", "red_robe_tex_576", "loose"),
    # The same again, trained on cleaned targets (gen/tools/clean_targets.py: the robe goes on behind hands in front of
    # the body, no light rim) with a skip path for the texture's fine detail (RNNSkipGenerator, netG.txt in its folder).
    ("robe6", "red robe (sharper)", "red_robe_skip_576", "loose"),
    # No network: the robe's own pictures (photo for the front, AI video for sides and back) bent onto the person
    # (RTV/live_puppet.py; pictures in assets/puppets/<folder>). The size comes from the person in the frame.
    ("robe7", "red robe (cut-out)", "red_robe", "puppet"),
    # The same pictures, bent, shaded and sized by a network that learnt from an AI try-on model's pictures of thousands of
    # people in the robe (RTV/live_ai.py, live_ai_net.py; gen/tools/ai_teacher.py, key8_train.py).
    ("robe8", "red robe (AI)", "red_robe", "puppet"),
    # The same with the robe's headdress (the turban): a 3D model of it (TRELLIS, made from the robe's photo; its front is
    # the photo itself) drawn on the head every frame (live_hat.py; assets/hats/<name>/hat3d.npz from hat_views.py).
    ("robe8h", "red robe + turban (AI)", "red_robe", "puppet"),
    # The same with 3D light and fixes for side views (live_ai.make(..., depth=True), live_shade.py): the sleeves stay on
    # raised arms, the robe's sides and sleeves are lit as rounded shapes, bare arms the robe does not reach stay, and the
    # "behind a table" guess is off while the person is turned (gen/tools/depth/README.md).
    ("robe10", "red robe + turban (AI, 3D)", "red_robe", "puppet"),
    # The same with pictures that have depth (gen/red_robe/depth/README.md): the side and back pictures are cut from a new
    # AI video with real light and folds (its starting pictures re-lit with Qwen Image 2.1, its clips made with MiniMax
    # H3 along the old video's outlines), and the velvet's folds are deeper on all pictures (front_folds.py).
    ("robe11", "red robe + turban (AI, 3D, folds)", "red_robe_video2", "puppet"),
    # The same with a deeper red velvet: darker, less bright red, like the robe in the new video (make_palette.py).
    ("robe12", "red robe + turban (AI, 3D, folds, deep red)", "red_robe_video2_deep", "puppet"),
    # Keys 11 and 12 with their own networks: trained the way of key 8 on the AI teacher's pictures of each look, so the
    # network has seen these deeper folds and this red (gen/red_robe/depth/README.md, "Training"; AI_NETS below).
    # Keys 11 and 12 keep key 8's network, to compare.
    ("robe13", "red robe + turban (AI trained, 3D, folds)", "red_robe_video2", "puppet"),
    ("robe14", "red robe + turban (AI trained, 3D, folds, deep red)", "red_robe_video2_deep", "puppet"),
    # Keys 15 and 16: the turning plan's final keys (gen/red_robe/turn_final/README.md): 48 side and back pictures
    # from the turning video, smoother turning and bent elbows (options.json in their pictures' folders), their own
    # networks trained with people seen from the side and back, the turban carved from the video, placed steadier.
    ("robe15", "red robe + turban (turning)", "red_robe_turn", "puppet"),
    ("robe16", "red robe + turban (turning, deep red)", "red_robe_turn_deep", "puppet"),
    ("lab_03", "lab_03", "lab_03_vmsdp2ta", "upper"),
    ("lab_04", "lab_04", "lab_04_vmsdp2ta", "upper"),
    ("lab_07", "lab_07", "lab_07_vmsdp2ta", "upper"),
    ("jin_17", "jin_17", "jin_17_vmsdp2ta", "upper"),
    ("jin_18", "jin_18", "jin_18_vmsdp2ta", "upper"),
    ("jin_22", "jin_22", "jin_22_vmsdp2ta", "upper"),
    ("coat", "coat", "coat_seq_vmssdp2ta_576", "loose"),
    ("han", "han", "han_seq_vmssdp2ta_576", "loose"),
]
# Our own models: placed on the camera picture with live_compose.clean_overlay (no black dots), not RTV's way, and run
# in two halves on two threads (live_inputs.prepare / finish): the next frame's body model while this one's network runs.
AI_GARMENTS = {"robe8", "robe8h", "robe10", "robe11", "robe12", "robe13", "robe14", "robe15", "robe16"}  # cut-out garments with the network behind (live_ai.py)
HATS = {"robe8h": "turban", "robe10": "turban", "robe11": "turban", "robe12": "turban", "robe13": "turban", "robe14": "turban", "robe15": "turban_v4", "robe16": "turban_v4"}  # garments with a headdress: its folder in assets/hats (live_hat.py)
DEPTH_GARMENTS = {"robe10", "robe11", "robe12", "robe13", "robe14", "robe15", "robe16"}  # key 10: 3D light and side-view fixes (live_ai.make(..., depth=True), live_shade.py)
# AI garments with their own network: its folder in assets (the others use key 8's, assets/ai_robe)
AI_NETS = {"robe13": "ai_robe_video2", "robe14": "ai_robe_video2_deep", "robe15": "ai_robe_turn", "robe16": "ai_robe_turn_deep"}
OWN_GARMENTS = {"robe", "robe2", "robe3", "robe4", "robe5", "robe6"}
# Our models trained on inputs computed with live_speedups.bev_bfloat16 and DensePoseModes "fast" (DensePose at the
# frame's size, in bfloat16): they get the same inputs live. Faster: DensePose 49 -> 25 ms, BEV's network 17 -> 12 ms.
FAST_INPUT_GARMENTS = {"robe2", "robe3", "robe4", "robe5", "robe6"}
# Our models trained with the simplified DensePose drawn from the body model (live_inputs.BodyParts,
# gen/tools/paired_dataset.py --mesh-parts): DensePose is not run for them at all.
MESH_INPUT_GARMENTS = {"robe3", "robe4", "robe5", "robe6"}
# Our garments whose network memory is cleared before every frame (each frame drawn as the first of a run): sharper
# (the memory blends the previous frames' embroidery in), maybe less steady. For tests: RTV_NO_MEMORY=robe3,robe4.
NO_MEMORY_GARMENTS = {k for k in os.environ.get("RTV_NO_MEMORY", "").split(",") if k}
# Our garments on a person in other clothes: the FASHN human parser (live_parser.py, ~7 ms per frame on the GPU thread)
# finds the person's own clothes, face and hands; live_compose.Compositor hides those clothes where the garment does not
# cover them (the background learnt from the frames shown instead) and puts the real face and hands in front of the
# garment (~8 ms on the finishing thread). RTV_HIDE_OWN=0 (environment) blends as before (live_compose.clean_overlay).
HIDE_OWN_CLOTHES = os.environ.get("RTV_HIDE_OWN", "1") != "0"

log = logging.getLogger("rtv-live")


def available_garments():
    """The catalog entries whose checkpoint has been downloaded."""
    garments = []
    for key, label, ckpt, kind in CATALOG:
        if kind == "puppet":
            if key in HATS and not os.path.isfile(os.path.join(ROOT, "assets", "hats", HATS[key], "hat3d.npz")):
                log.warning("skipping %s: assets/hats/%s/hat3d.npz not found", key, HATS[key])
            elif key in AI_GARMENTS and not os.path.isfile(os.path.join(ROOT, "assets", AI_NETS.get(key, "ai_robe"), "net.pt")):
                log.warning("skipping %s: assets/%s/net.pt not found", key, AI_NETS.get(key, "ai_robe"))
            elif os.path.isfile(os.path.join(PUPPET_DIR, ckpt, "front.json")):
                garments.append({"key": key, "label": label, "ckpt": ckpt, "kind": kind})
            else:
                log.warning("skipping %s: assets/puppets/%s not found", key, ckpt)
            continue
        if not os.path.isfile(os.path.join(CKPT_DIR, ckpt, "latest_net_G.pth")):
            log.warning("skipping %s: rtv_ckpts/%s/latest_net_G.pth not found", key, ckpt)
            continue
        garments.append({"key": key, "label": label, "ckpt": ckpt, "kind": kind})
    return garments


def thumb_url(key):
    """RTV's product photo of a garment, else one in live_web/thumbs/ (looked up on each visit)."""
    if os.path.isfile(os.path.join(ROOT, "assets", "garment_images", f"{key}_white_bg.jpg")):
        return f"/assets/garment_images/{key}_white_bg.jpg"
    if os.path.isfile(os.path.join(WEB_DIR, "thumbs", f"{key}.jpg")):
        return f"/static/thumbs/{key}.jpg"
    return None


def fit_portrait(img):
    """Centre-crop to 9:16 and resize to FRAME_W x FRAME_H (the renderers have a fixed size)."""
    h, w = img.shape[:2]
    if w * FRAME_H > h * FRAME_W:  # too wide: trim the sides
        cw = h * FRAME_W // FRAME_H
        x = (w - cw) // 2
        img = img[:, x:x + cw]
    else:  # too tall: trim top and bottom
        ch = w * FRAME_H // FRAME_W
        y = (h - ch) // 2
        img = img[y:y + ch]
    return cv2.resize(img, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)


def patch_renderer_contexts():
    """Make each RTV renderer select its own OpenGL context before it draws.

    FlatRenderer creates an EGL context and makes it current only once, at creation. The
    tight garments and the loose garments each create a renderer, so after the second one
    exists the first would draw into the wrong context. RTV's files are left untouched.
    """
    import OpenGL.EGL as egl
    from OffscreenRenderer.flat_renderer import FlatRenderer

    if getattr(FlatRenderer, "_rtv_live_patched", False):
        return
    original_render = FlatRenderer.render

    def render(self, *args, **kwargs):
        egl.eglMakeCurrent(self.display, self.egl_surf, self.egl_surf, self.opengl_context)
        return original_render(self, *args, **kwargs)

    FlatRenderer.render = render
    FlatRenderer._rtv_live_patched = True


class OwnedLock:
    """Stands in for the threading.Lock inside RTV's FrameProcessor.

    FrameProcessor.__call__ releases its lock only on the success path, so an exception in
    the garment network (say, CUDA out of memory on a shared GPU) would leave it held and
    freeze the stream for good. Recording the holder lets the engine release it after such
    an error, and only when the failing thread is the one holding it.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.owner = None

    def acquire(self, blocking=True, timeout=-1):
        got = self._lock.acquire(blocking, timeout)
        if got:
            self.owner = threading.get_ident()
        return got

    def release(self):
        self.owner = None
        self._lock.release()

    def locked(self):
        return self._lock.locked()

    def release_if_mine(self):
        if self.owner == threading.get_ident():
            self.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


class TryOnEngine:
    """All RTV models. Build it and call process() on one thread only (the GPU thread),
    because the OpenGL contexts belong to the thread that uses them. request() and
    status() may be called from any thread."""

    def __init__(self, garments, speedups=True, densepose_native=False):
        """speedups: the bit-identical optimisations in live_speedups.py (False = RTV exactly as
        shipped). densepose_native: also run DensePose at the frame's own resolution (faster,
        outlines can differ by a few pixels)."""
        patch_renderer_contexts()
        # RTV's option parser creates this folder with a check-then-create, so the thread that
        # preloads garments and the one that loads the first pick can collide (FileExistsError).
        os.makedirs(os.path.join(ROOT, "checkpoints", "heatdepthmap2garment"), exist_ok=True)
        import live_speedups
        from VITON.viton_upperbody import FrameProcessor

        self.speedups = speedups
        if speedups:
            live_speedups.fast_overlay()
            live_speedups.fast_ssdp()
            live_speedups.graph_bev()
            live_speedups.fast_smpl_chain()  # identical output, no GPU waits in the body mesh

        self.upper_keys = [g["key"] for g in garments if g["kind"] == "upper"]
        self.upper_ckpt = {g["key"]: g["ckpt"] for g in garments if g["kind"] == "upper"}
        self.loose_ckpt = {g["key"]: g["ckpt"] for g in garments if g["kind"] == "loose"}
        self.puppet_folder = {g["key"]: os.path.join(PUPPET_DIR, g["ckpt"]) for g in garments if g["kind"] == "puppet"}
        self.puppets = {}  # key -> live_puppet.LivePuppet, built the first time it is picked

        # One FrameProcessor serves every tight garment: body estimation (BEV), DensePose and
        # the body renderer are shared, all garment networks wait in RAM and only the selected
        # one is moved to the GPU (RTV does that swap on a thread of its own).
        self.upper = FrameProcessor([self.upper_ckpt[k] for k in self.upper_keys])
        self.upper.lock = OwnedLock()
        self.upper_on_gpu = -1  # index last passed to FrameProcessor.set_target_garment
        t0 = time.time()
        threading.Thread(target=lambda: (self.upper.load_all.join(), log.info(
            "all tight garments preloaded into RAM in %.0fs (frames are slower until then)", time.time() - t0)),
            name="preload-watch", daemon=True).start()

        extractor = self.upper.densepose_extractor
        if densepose_native:
            live_speedups.densepose_native_resolution(extractor, FRAME_W, FRAME_H)
        self.prefetcher = None
        self.densepose_modes = None
        if speedups:
            live_speedups.speed_up_densepose(extractor)
            self.prefetcher = live_speedups.DensePosePrefetcher(extractor)
            # RTV's DensePose setting, or the fast one for FAST_INPUT_GARMENTS (switched with the active garment)
            self.densepose_modes = live_speedups.DensePoseModes(extractor, FRAME_W, FRAME_H)
            # Capture the CUDA graphs now, one at a time, rather than on the first live frames.
            blank = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
            live_speedups.unwrap_bev(self.upper.smpl_regressor)
            self.upper.smpl_regressor.forward(blank, True, size=1.45, roi_img_size=512)
            extractor.get_IUV(blank)
            self.densepose_modes.use("fast")
            extractor.get_IUV(blank)
            self.densepose_modes.use("rtv")

        self.gpu_stream = None  # the GPU thread's CUDA stream (prepare)
        self.parser = self.compositor = None  # own clothes hidden, real hands in front (HIDE_OWN_CLOTHES)
        if HIDE_OWN_CLOTHES:
            try:
                import live_compose
                import live_parser

                self.parser = live_parser.Parser()
                self.parser.masks(np.zeros((FRAME_H, FRAME_W, 3), np.uint8))  # load and warm up now
                self.compositor = live_compose.Compositor()
                log.info("our garments: own clothes hidden, real face and hands in front (human parser on %s)",
                         self.parser.kind)
            except Exception:
                log.exception("could not load the human parser; our garments are blended without it")
                self.parser = self.compositor = None

        self.loose = {}  # key -> FullBodySeqFrameProcessor, built the first time it is picked
        self.loose_loading = set()
        self.errors = {}
        self._build_lock = threading.Lock()

        self.requested = None  # what the user picked (None = no garment)
        self.active = None  # what frames are being rendered with
        self._last_error_log = 0.0
        self._session = None  # the browser window the last frame came from (LiveServer numbers them)
        self._last_frame_at = 0.0
        # Our garments whose network memory is to be cleared before their next frame: done by finish(), on the thread
        # that runs that network, never while it runs (prepare() of the next frame overlaps it).
        self._memory_reset = set()
        # Numbers the scenes (a window without a pause, with one garment): frames of one scene share the learnt
        # background. Every frame carries its number, for frames of the scene before can still be on their way through
        # the other threads when a new one begins (a flag would be used up by them: seen 2026-12-03).
        self._scene = self._composed_scene = 0

    # -- selection ---------------------------------------------------------------------
    def request(self, key):
        if key is not None and key not in self.upper_ckpt and key not in self.loose_ckpt and key not in self.puppet_folder:
            raise KeyError(key)
        self.errors.pop(key, None)  # picking a garment again retries a failed load
        self.requested = key

    def _set_upper(self, index):
        # Never repeat the current index: RTV's swap would move that model back to the CPU.
        if index != self.upper_on_gpu and self.upper_keys:  # no tight garments loaded (--garments): nothing to swap
            self.upper.set_target_garment(index)
            self.upper_on_gpu = index

    def apply_request(self):
        """Switch to the requested garment. Runs on the GPU thread: before each frame, and right
        after a pick so loading starts even when no frames are arriving."""
        want = self.requested
        if want == self.active:
            return
        if want in self.puppet_folder:
            if want not in self.puppets:
                self._load_loose_async(want, self._load_puppet)
                return
            self._set_upper(-1)
            self._memory_reset.add(want)
        elif want in self.loose_ckpt:
            proc = self.loose.get(want)
            if proc is None:
                self._load_loose_async(want)
                return  # keep rendering the current garment until this one is ready
            self._set_upper(-1)  # free the tight garment's GPU memory
            self._forget_past(want)  # re-centre on the person right away, clear the network's memory of old frames
        elif want is not None:
            self._set_upper(self.upper_keys.index(want))
        else:
            self._set_upper(-1)
        if self.densepose_modes is not None:  # the DensePose setting this garment was trained with
            self.densepose_modes.use("fast" if want in FAST_INPUT_GARMENTS else "rtv")
        self.active = want

    def _load_loose_async(self, key, load=None):
        if key in self.loose_loading or key in self.errors:
            return
        self.loose_loading.add(key)
        threading.Thread(target=load or self._load_loose, args=(key,), name=f"load-{key}", daemon=True).start()

    def _load_puppet(self, key):
        """A cut-out garment (live_puppet.py): its pictures, the joint detector and a body model of its own."""
        t0 = time.time()
        try:
            if self.parser is None:
                raise RuntimeError("the cut-out garments need the human parser (RTV_HIDE_OWN=0 or it could not be loaded)")
            import live_puppet
            from SMPL.smpl_regressor import SMPL_Regressor

            live_puppet.Fitter.wide_by = OPTIONS["wide"]
            with self._build_lock:
                body = SMPL_Regressor(use_bev=True, fix_body=True)
            if self.speedups:
                import live_speedups

                live_speedups.unwrap_bev(body)
                live_speedups.bev_bfloat16(body)
            blank = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
            body.forward(blank, False)  # capture its CUDA graph here, not on the first live frame
            kind, extra = live_puppet.LivePuppet, {}
            if key in AI_GARMENTS:
                import live_ai

                kind = live_ai.make(live_puppet.LivePuppet, depth=key in DEPTH_GARMENTS)
                if key in AI_NETS:  # (its own network)
                    net = os.path.join(ROOT, "assets", AI_NETS[key])
                    extra = dict(weights=os.path.join(net, "net.pt"), engine=os.path.join(net, "net_fp16.engine"))
            if key in HATS:
                import live_hat

                kind = live_hat.make(kind, os.path.join(ROOT, "assets", "hats", HATS[key]))
            puppet = kind(self.puppet_folder[key], body, self.parser, FRAME_W, FRAME_H, **extra)
            puppet.warm_up(blank)
            self.puppets[key] = puppet
            log.info("loaded cut-out garment %s in %.1fs (%d views)", key, time.time() - t0, len(puppet.garment.views))
        except Exception as exc:
            log.exception("could not load garment %s", key)
            self.errors[key] = f"{type(exc).__name__}: {exc}"
        finally:
            self.loose_loading.discard(key)

    def _load_loose(self, key):
        t0 = time.time()
        try:
            import VITON.viton_fullbody_seq as seq

            texture = os.path.join(CKPT_DIR, self.loose_ckpt[key], "garment_texture.png")
            textured = key in OWN_GARMENTS and os.path.isfile(texture)  # trained with its texture: 9 input channels
            with self._build_lock:  # the swaps below are module-wide, so one build at a time
                original, original_make = seq.DensePoseExtractor, seq.make_pix2pix_model
                seq.DensePoseExtractor = lambda: self.upper.densepose_extractor  # share one DensePose model
                if textured:
                    seq.make_pix2pix_model = lambda name: original_make(name, input_nc=9)
                try:
                    proc = seq.FullBodySeqFrameProcessor(self.loose_ckpt[key])
                finally:
                    seq.DensePoseExtractor, seq.make_pix2pix_model = original, original_make
            if textured:
                import live_texture

                proc.body_texture = live_texture.BodyTexture(proc.full_body, texture)  # live_inputs draws it
            fit = os.path.join(CKPT_DIR, self.loose_ckpt[key], "garment_fit.json")
            if key in OWN_GARMENTS and os.path.isfile(fit):  # the body model at the person's own size (SMPL/my_bev.py)
                with open(fit) as fh:
                    proc.smpl_regressor.regressor_model.size_ref = float(json.load(fh)["body_scale_ref"])
            if self.speedups:
                import live_speedups

                live_speedups.unwrap_bev(proc.smpl_regressor)  # identical output, less Python per frame
            if self.speedups and key in FAST_INPUT_GARMENTS:
                live_speedups.bev_bfloat16(proc.smpl_regressor)  # before the capture below
            if self.speedups:  # capture its BEV CUDA graph here, not on the first live frame
                proc.smpl_regressor.forward(np.zeros((FRAME_H, FRAME_W, 3), np.uint8), False)
            engine = os.path.join(CKPT_DIR, self.loose_ckpt[key], f"trt_step_{proc.roi_height}x{proc.roi_width}_fp16.engine")
            if self.speedups and key in OWN_GARMENTS and os.path.isfile(engine):
                # A TensorRT engine of this model (RTV/live_trt.py): faster than PyTorch, colours within 0.02 of 255
                # of float32. Falls back to bfloat16 below if it cannot be loaded.
                try:
                    import live_trt

                    live_trt.use_tensorrt(proc.viton_model, engine)
                    log.info("%s runs on TensorRT (%s)", key, os.path.basename(engine))
                except Exception:
                    log.exception("could not use the TensorRT engine for %s; using PyTorch", key)
                    engine = None
            else:
                engine = None
            if self.speedups and key in OWN_GARMENTS and engine is None:
                # Our models were trained in bfloat16 (train_fullbody.py --bf16): run them so too. 25 -> 18 ms per
                # frame for the red robe on the RTX A6000; colours differ from float32 by 0.16 of 255 on average.
                import torch

                def bf16_forward(x, net_forward=proc.viton_model.forward):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        return net_forward(x).float()

                proc.viton_model.forward = bf16_forward
            self.loose[key] = proc
            log.info("loaded loose garment %s in %.1fs", key, time.time() - t0)
        except Exception as exc:
            log.exception("could not load garment %s", key)
            self.errors[key] = f"{type(exc).__name__}: {exc}"
        finally:
            self.loose_loading.discard(key)

    def status(self):
        want = self.requested
        pending = None
        if want in self.loose_ckpt or want in self.puppet_folder:
            if want not in self.loose and want not in self.puppets and want not in self.errors:
                pending = want  # still being built; it is applied at the next frame once loaded
        elif want in self.upper_ckpt:
            model = self.upper.viton_model
            if want != self.active or model is None \
                    or model is not self.upper.viton_model_list[self.upper_keys.index(want)]:
                pending = want  # RTV is still moving this garment's network to the GPU
        return {"type": "status", "ready": True, "requested": want, "active": self.active,
                "pending": pending, "errors": dict(self.errors)}

    # -- frames ------------------------------------------------------------------------
    def prefetch(self, frame):
        """Start DensePose on a frame as soon as it arrives (any thread). It then runs while the
        GPU thread is still busy with BEV or with the previous frame."""
        if (self.prefetcher is not None and self.requested is not None
                and self.requested not in MESH_INPUT_GARMENTS and self.requested not in self.puppet_folder):  # (no DensePose)
            self.prefetcher.start(frame)

    # A frame is done in two halves, on two threads, so they overlap: prepare() on the GPU thread (it owns the OpenGL
    # contexts: garment switches, the body model, drawings; RTV's own garments entirely), then finish() on the
    # finishing thread (our garments' network, blending, JPEG). Frames go through each thread in order.
    def prepare(self, frame, session=None):
        """First half (GPU thread). session: which browser window the frame comes from; frames of another window, or
        after a pause, start the garment's memory afresh. Returns (what finish() needs, milliseconds spent)."""
        import torch

        t0 = time.perf_counter()
        if self.gpu_stream is None:  # high priority: the body model goes first, the human parser waits (lowest)
            self.gpu_stream = torch.cuda.Stream(priority=-5)
        with torch.cuda.stream(self.gpu_stream):
            return self._prepare(frame, session, t0)

    def _prepare(self, frame, session, t0):
        self.apply_request()
        key = self.active
        now = time.monotonic()
        fresh = session != self._session or now - self._last_frame_at > NEW_SESSION_GAP_S
        if fresh:
            self._forget_past(key)
            for puppet in list(self.puppets.values()):  # also those not worn right now: what they learnt is of another place
                puppet.epoch += 1
        self._session, self._last_frame_at = session, now
        result = ("done", frame, key)
        try:
            if key in self.puppets:
                proc = self.puppets[key]
                reset = 2 if fresh else int(key in self._memory_reset)  # 2: another person or camera; 1: just picked
                self._memory_reset.discard(key)
                result = ("puppet", frame, key, proc, proc.hints(frame, reset), now)
            elif key in OWN_GARMENTS:
                import live_inputs

                proc = self.loose[key]
                reset = key in self._memory_reset
                self._memory_reset.discard(key)
                inputs = live_inputs.prepare(proc, frame, mesh_parts=key in MESH_INPUT_GARMENTS)
                result = ("own", frame, key, proc, reset, inputs, self._scene)
            elif key in self.loose_ckpt:
                result = ("done", self.loose[key].forward(frame), key)
            elif key is not None:
                result = ("done", self.upper(frame), key)
        except Exception:
            self.upper.lock.release_if_mine()
            self._frame_failed(key)
        finally:
            if self.prefetcher is not None:
                self.prefetcher.discard(frame)  # drop an unused prefetch (e.g. nobody in view)
        return result, (time.perf_counter() - t0) * 1000.0

    def wants_masks(self):
        """Whether frames need the human parser's masks now (our garments, HIDE_OWN_CLOTHES)."""
        return self.parser is not None and (self.active in OWN_GARMENTS or self.requested in OWN_GARMENTS
                                            or self.needs_masks())

    def needs_masks(self):
        """Whether the masks are needed whatever the page's "Hide my own clothes" says (cut-out garments)."""
        return self.active in self.puppets or self.requested in self.puppets

    @staticmethod
    def masks_first(prepared):
        """Whether run_network() needs the masks of this frame (cut-out garments)."""
        return prepared[0] == "puppet"

    def masks(self, frame):
        """The human parser's masks of a frame (its own thread: the GPU runs it beside the body model of the GPU
        thread), or None."""
        if not self.wants_masks():
            return None
        try:
            puppet = self.puppets.get(self.active) or self.puppets.get(self.requested)
            return puppet.see(frame) if puppet is not None else self.parser.masks(frame)
        except Exception:
            log.exception("the human parser failed on a frame")
            return None

    def run_network(self, prepared, masks=None):
        """Second half, step 1 (finishing thread): the garment network of our own garments, or a cut-out garment's
        drawing (from the frame's masks). Returns (what compose() needs, milliseconds spent)."""
        t0 = time.perf_counter()
        result = ("done", prepared[1])
        if prepared[0] == "puppet":
            _, frame, key, proc, hints, at = prepared
            try:
                result = ("puppet", frame, key, proc, proc.draw(frame, hints, masks, at))
            except Exception:
                self._frame_failed(key)
        if prepared[0] == "own":
            import live_inputs

            _, frame, key, proc, reset, inputs, scene = prepared
            try:
                if (reset or key in NO_MEMORY_GARMENTS) and hasattr(proc.viton_model, "reset"):
                    proc.viton_model.reset()
                result = ("own", frame, key, live_inputs.run_network(proc, frame, inputs), scene)
            except Exception:
                self._frame_failed(key)
        return result, (time.perf_counter() - t0) * 1000.0

    def compose_image(self, drawn, masks=None):
        """Second half, step 2 without the JPEG (composing thread): our garments' picture onto the frame (with masks,
        the parser's masks of the same frame: own clothes hidden, real face and hands in front)."""
        if drawn[0] == "puppet":
            _, frame, key, proc, robe = drawn
            try:
                return proc.compose(frame, robe, masks)
            except Exception:
                self._frame_failed(key)
                return frame
        if drawn[0] != "own":
            return drawn[1]
        import live_inputs

        _, frame, key, garment, scene = drawn
        if self.compositor is not None and scene != self._composed_scene:  # another window, place or garment
            self.compositor.reset()
            self._composed_scene = scene
        try:
            return live_inputs.blend(frame, garment, self.compositor if masks is not None else None, masks)
        except Exception:
            self._frame_failed(key)
            return frame

    def compose(self, drawn, quality, masks=None):
        """Second half, step 2 (composing thread): returns (JPEG bytes, milliseconds spent)."""
        t0 = time.perf_counter()
        out = self.compose_image(drawn, masks)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return buf.tobytes(), (time.perf_counter() - t0) * 1000.0

    def finish_image(self, prepared, masks=None):
        """Second half in one go, without the JPEG: the try-on picture."""
        return self.compose_image(self.run_network(prepared, masks)[0], masks)

    def finish(self, prepared, quality, masks=None):
        """Second half in one go: (JPEG bytes, milliseconds spent)."""
        drawn, ms = self.run_network(prepared, masks)
        payload, ms2 = self.compose(drawn, quality, masks)
        return payload, ms + ms2

    def process(self, frame, session=None):
        """Both halves one after the other on the calling thread (tests, offline use): the try-on picture."""
        masks = self.masks(frame)
        return self.finish_image(self.prepare(frame, session)[0], masks)

    def process_frame(self, frame, quality, session=None):
        """Both halves one after the other, plus JPEG: (JPEG bytes, milliseconds spent)."""
        masks = self.masks(frame)
        prepared, ms = self.prepare(frame, session)
        payload, ms2 = self.finish(prepared, quality, masks)
        return payload, ms + ms2

    def _frame_failed(self, key):
        now = time.time()
        if now - self._last_error_log > 10:
            self._last_error_log = now
            log.exception("frame failed with garment %s; sending the camera image instead", key)

    def _forget_past(self, key):
        """Clear what a full-body garment remembers of earlier frames: its recurrent network's memory and its smoothed
        crop. Otherwise a new person (another window) or a resumed camera is blended with the old frames: a second,
        ghost-like garment where the earlier person stood (seen 2026-11-28 with two windows sending frames).
        GPU thread; for our garments the network's memory is cleared by finish(), before their next frame."""
        self._scene += 1  # another camera or place: the background is learnt afresh (compose_image)
        proc = self.loose.get(key)
        if proc is not None:
            proc.temporal_smoothing.past_trans = None
            if key in OWN_GARMENTS:
                self._memory_reset.add(key)
            elif hasattr(proc.viton_model, "reset"):
                proc.viton_model.reset()


def decode_frame(jpeg):
    """JPEG bytes from the browser -> BGR frame of FRAME_W x FRAME_H, and the ms it took."""
    t0 = time.perf_counter()
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("frame is not a JPEG image")
    if frame.shape[:2] != (FRAME_H, FRAME_W):
        frame = fit_portrait(frame)
    return frame, (time.perf_counter() - t0) * 1000.0


class LiveServer:
    def __init__(self, args):
        self.args = args
        self.gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")  # model loading, first halves of frames
        self.finisher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="finish")  # second halves (TryOnEngine.finish)
        self.cpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decode")  # JPEG decoding, in order
        self.parse = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parse")  # human parser, beside the GPU thread
        self.hide_own = True  # the page's "Hide my own clothes" (our garments; needs HIDE_OWN_CLOTHES)
        self.composer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="compose")  # blending and JPEG, in order
        self.garments = available_garments()
        if args.garments:  # only the chosen ones: RTV keeps every tight garment's network in RAM (~0.7 GB each)
            wanted = [k.strip() for k in args.garments.split(",") if k.strip()]
            unknown = [k for k in wanted if k not in [g["key"] for g in self.garments]]
            if unknown:
                raise SystemExit(f"--garments: unknown or not downloaded: {', '.join(unknown)}")
            self.garments = [g for g in self.garments if g["key"] in wanted]
        self.engine = None
        self.engine_error = None
        self.early_request = None  # a pick made while the models were still loading
        self.clients = {}  # websocket -> last status sent to it
        # One window at a time gets its frames processed: two would share the GPU (half the frames each) and the
        # garment (each window's pick switches it for the other). The window that last started sending holds it.
        self.owner = None
        self.owner_is_test = False  # the owner is a test client (?test=1), which any person's window replaces
        self._sessions = 0  # numbers the connections; the engine clears garment memory when the number changes
        self._stats = None  # served frames of the owner, for the log
        self.recorder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="record")  # writes recordings to the disk
        self.recordings = {}  # websocket -> its live_record.Recording (None: being made; False: to be dropped then)
        self._tasks = set()  # starts and ends of recordings (asyncio keeps no strong reference to a task)

    # -- lifecycle ---------------------------------------------------------------------
    async def on_startup(self, app):
        app["engine_task"] = asyncio.create_task(self._load_engine())
        app["status_task"] = asyncio.create_task(self._status_loop())

    async def on_cleanup(self, app):
        for name in ("engine_task", "status_task"):
            app[name].cancel()
        for ws in list(self.recordings):  # recordings not ended yet: their frames on the way, then their list
            self._background(self._stop_recording(ws))
        if self._tasks:
            await asyncio.wait(self._tasks, timeout=5)
        self.gpu.shutdown(wait=False, cancel_futures=True)
        self.finisher.shutdown(wait=False, cancel_futures=True)
        self.cpu.shutdown(wait=False, cancel_futures=True)
        self.parse.shutdown(wait=False, cancel_futures=True)
        self.composer.shutdown(wait=False, cancel_futures=True)
        self.recorder.shutdown(wait=True)  # at most a few pictures wait for the disk

    async def _load_engine(self):
        loop = asyncio.get_running_loop()
        t0 = time.time()
        log.info("loading RTV models on the GPU (the first run downloads BEV and DensePose weights)...")
        try:
            engine = await loop.run_in_executor(self.gpu, lambda: TryOnEngine(
                self.garments, speedups=not self.args.original, densepose_native=self.args.densepose_native))
        except Exception as exc:
            log.exception("could not load the RTV models")
            self.engine_error = f"{type(exc).__name__}: {exc}"
            return
        if self.early_request is not None:
            engine.request(self.early_request)
            await loop.run_in_executor(self.gpu, engine.apply_request)
        self.engine = engine
        log.info("models ready in %.1fs", time.time() - t0)

    def status(self):
        if self.engine is not None:
            return {**self.engine.status(), "record": True}  # record: the page shows its Record button
        return {"type": "status", "ready": False, "error": self.engine_error, "record": True,
                "requested": self.early_request, "active": None, "pending": None, "errors": {}}

    async def _status_loop(self):
        """Push the status to every client whenever it changes."""
        while True:
            await asyncio.sleep(0.25)
            current = self.status()
            for ws, last in list(self.clients.items()):
                if current != last and not ws.closed:
                    self.clients[ws] = current
                    try:
                        await ws.send_json(current)
                    except (ConnectionError, RuntimeError):
                        pass

    # -- HTTP --------------------------------------------------------------------------
    async def index(self, request):
        return web.FileResponse(os.path.join(WEB_DIR, "index.html"), headers={"Cache-Control": "no-store"})

    async def websocket(self, request):
        ws = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024, heartbeat=30, compress=False)
        await ws.prepare(request)
        loop = asyncio.get_running_loop()
        public = [{"key": g["key"], "label": g["label"], "kind": "loose" if g["kind"] == "puppet" else g["kind"], "thumb": thumb_url(g["key"])}
                  for g in self.garments]
        await ws.send_json({"type": "hello", "garments": public, "frame": [FRAME_W, FRAME_H],
                            "ssh_hint": ssh_hint(self.args.port)})
        self.clients[ws] = None
        self._sessions += 1
        session = self._sessions
        # A test client (live_speed_test.py, live_video.py: ws?test=1) never takes the stream from a person's window.
        is_test = request.query.get("test") == "1"
        log.info("client connected from %s (window %d%s)", request.remote, session, ", a test client" if is_test else "")
        in_flight = set()  # frame tasks of this connection
        wants_stream = True  # its first frame (and the first after a "claim") takes the stream over
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    if len(msg.data) < 4:
                        continue
                    frame_id = struct.unpack_from("<I", msg.data)[0]
                    if wants_stream or self.owner is None:
                        if not (is_test and self.owner is not None and not self.owner_is_test):
                            await self._take_over(ws, session, is_test)
                        wants_stream = False
                    if self.owner is not ws or len(in_flight) >= MAX_FRAMES_IN_FLIGHT:
                        # another window has the stream, or a flood (the page sends at most 3): an empty reply
                        await self._reply(ws, frame_id, 0.0, b"")
                        continue
                    task = asyncio.create_task(self._on_frame(ws, frame_id, msg.data[4:], loop, session))
                    in_flight.add(task)
                    task.add_done_callback(in_flight.discard)
                elif msg.type == WSMsgType.TEXT:
                    if await self._on_command(ws, msg.data) == "claim":  # the page's Start camera
                        wants_stream = True
                elif msg.type == WSMsgType.ERROR:
                    log.warning("websocket error: %s", ws.exception())
        finally:
            self.clients.pop(ws, None)
            if self.owner is ws:
                self.owner = None
            self._background(self._stop_recording(ws))
            log.info("client disconnected from %s (window %d)", request.remote, session)
        return ws

    async def _take_over(self, ws, session, is_test=False):
        old, self.owner = self.owner, ws
        self.owner_is_test = is_test
        if old is not None and old is not ws:
            log.info("window %d took the camera stream over; the other window is told to stop", session)
            self._background(self._stop_recording(old))
            if not old.closed:
                try:
                    await old.send_json({"type": "taken_over"})
                except (ConnectionError, RuntimeError):
                    pass

    def _count(self, session, ms, stages=None):
        """Log the frames per second served to the owner window, every STATS_EVERY_S. stages: the milliseconds of
        each thread's part (decode, body model, network, blending and JPEG); the slowest one sets the frame rate."""
        now = time.monotonic()
        st = self._stats
        if st is None or st["session"] != session:
            st = self._stats = {"session": session, "since": now, "ms": [], "stages": []}
        st["ms"].append(ms)
        if stages is not None:
            st["stages"].append(stages)
        if now - st["since"] >= STATS_EVERY_S:
            parts = ""
            if st["stages"]:
                m = np.median(np.array(st["stages"]), axis=0)
                parts = " (decode %.0f, body model %.0f, network %.0f, blending and JPEG %.0f)" % tuple(m)
            log.info("window %d: %.1f frames/s served, the server's time per frame %.0f ms (median)%s", session,
                     len(st["ms"]) / (now - st["since"]), float(np.median(st["ms"])), parts)
            self._stats = {"session": session, "since": now, "ms": [], "stages": []}

    async def _on_frame(self, ws, frame_id, jpeg, loop, session=None):
        # Runs as its own task, so the next frame is decoded and its DensePose started while this
        # one is still on the GPU. Decoding uses one thread, so frames reach the GPU in order.
        payload, ms = jpeg, 0.0
        rec = self.recordings.get(ws)  # this window's own recording, while it makes one (the page's Record button)
        row = rec.frame_in(frame_id) if rec else None
        garment = stages = None
        engine = self.engine
        if engine is not None:  # until the models are ready the camera image is echoed back
            try:
                frame, decode_ms = await loop.run_in_executor(self.cpu, decode_frame, jpeg)
                engine.prefetch(frame)
                masks = None
                if (self.hide_own or engine.needs_masks()) and engine.wants_masks():
                    masks = loop.run_in_executor(self.parse, engine.masks, frame)
                prepared, prepare_ms = await loop.run_in_executor(self.gpu, engine.prepare, frame, session)
                garment = prepared[2] if len(prepared) > 2 else None
                seen = await masks if masks is not None and engine.masks_first(prepared) else None
                drawn, network_ms = await loop.run_in_executor(self.finisher, engine.run_network, prepared, seen)
                masks = await masks if masks is not None else None
                payload, compose_ms = await loop.run_in_executor(self.composer, engine.compose, drawn,
                                                                 self.args.jpeg_quality, masks)
                ms = decode_ms + prepare_ms + network_ms + compose_ms
                stages = (decode_ms, prepare_ms, network_ms, compose_ms)
                self._count(session, ms, stages)
            except Exception as exc:
                log.warning("dropped frame %d: %s", frame_id, exc)
                payload = b""  # an empty reply still tells the browser the frame is done
        sent = await self._reply(ws, frame_id, ms, payload)
        if row is not None and not rec.frame_out(row, jpeg, payload, garment, stages, sent):
            self._background(self._stop_recording(ws))  # enough frames, or the folder is full

    @staticmethod
    async def _reply(ws, frame_id, ms, payload):
        """Send a result back. Returns whether it could be handed to the network."""
        # Message layout, both directions: uint32 frame id (+ float32 ms on replies), then a JPEG.
        if ws.closed:
            return False
        try:
            await ws.send_bytes(struct.pack("<If", frame_id, ms) + payload)
        except (ConnectionError, RuntimeError):
            return False
        return True

    async def _on_command(self, ws, text):
        """Handles a text message; returns its type."""
        try:
            msg = json.loads(text)
        except (ValueError, RecursionError):  # (not JSON, or a number or a nesting far too long)
            return None
        if not isinstance(msg, dict):
            return None
        if msg.get("type") == "options":  # the page's settings that the server applies
            if "hide_own" in msg:
                self.hide_own = bool(msg["hide_own"])
            if isinstance(msg.get("wide"), (int, float)) and 0 < msg["wide"] < 10:  # key 7: the robe wider or narrower than measured
                OPTIONS["wide"] = min(max(float(msg["wide"]), 0.8), 1.3)
                fitter = getattr(sys.modules.get("live_puppet"), "Fitter", None)  # (None: key 7 is not loaded yet)
                if fitter is not None:
                    fitter.wide_by = OPTIONS["wide"]
            return "options"
        if msg.get("type") == "record":  # the page's Record button: this window's own pictures, from now on
            self._background(self._start_recording(ws, msg) if msg.get("on") is True else self._stop_recording(ws))
            return "record"
        if msg.get("type") != "select":
            return msg.get("type")
        key = msg.get("garment")
        if key is not None and not isinstance(key, str):
            return None
        try:
            if self.engine is None:
                if key is not None and key not in {g["key"] for g in self.garments}:
                    raise KeyError(key)
                self.early_request = key
            else:
                self.engine.request(key)
                # Start loading now instead of at the next frame (the camera may be off). Not
                # awaited, so frames keep being read meanwhile; the status push reports progress.
                job = asyncio.get_running_loop().run_in_executor(self.gpu, self.engine.apply_request)
                job.add_done_callback(_log_failure)
        except KeyError:
            await ws.send_json({"type": "error", "message": f"unknown garment: {key}"})

    # -- recordings --------------------------------------------------------------------
    def _background(self, coro):
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _start_recording(self, ws, msg):
        """Record the frames of this window only, until it says stop or live_record.SECONDS have passed."""
        if ws in self.recordings:
            return  # it records already
        self.recordings[ws] = None  # being made
        loop = asyncio.get_running_loop()
        try:
            if self.owner is not ws:  # none of its frames are being processed: nothing to record
                raise live_record.Refused("Press Start camera in this window first.")
            about = {"page": str(msg.get("page", ""))[:200], "hide_own": self.hide_own,
                     "jpeg_quality": self.args.jpeg_quality}
            rec = await loop.run_in_executor(self.recorder, live_record.Recording, self.recorder, about)
        except (live_record.Refused, OSError) as exc:
            self.recordings.pop(ws)
            why = str(exc) if isinstance(exc, live_record.Refused) else f"The server could not make the folder ({exc})."
            await self._send(ws, {"type": "record", "on": False, "frames": 0, "message": why})
            return
        if self.recordings[ws] is False:  # stopped, closed or taken over meanwhile
            self.recordings.pop(ws)
            await rec.finish()
            await self._send(ws, {"type": "record", "on": False, "frames": 0, "message": ""})
            return
        self.recordings[ws] = rec
        rec.timer = loop.call_later(live_record.SECONDS, lambda: self._background(self._stop_recording(ws)))
        log.info("recording to %s", rec.folder)
        await self._send(ws, {"type": "record", "on": True, "seconds": live_record.SECONDS, "folder": rec.name})

    async def _stop_recording(self, ws):
        """End this window's recording, if it makes one, and tell the window what was saved."""
        if ws not in self.recordings:
            return
        rec = self.recordings[ws]
        if not rec:
            self.recordings[ws] = False  # still being made: _start_recording drops it
        elif not rec.ended:
            rec.timer.cancel()
            try:
                frames = await rec.finish()
            finally:
                self.recordings.pop(ws)
            await self._send(ws, {"type": "record", "on": False, "frames": frames, "folder": rec.name,
                                  "message": rec.problem})

    @staticmethod
    async def _send(ws, message):
        if ws.closed:
            return
        try:
            await ws.send_json(message)
        except (ConnectionError, RuntimeError):
            pass


def _log_failure(future):
    if not future.cancelled() and future.exception() is not None:
        log.error("switching garment failed", exc_info=future.exception())


def server_ip():
    """This machine's address as seen by the SSH client, or its main LAN address."""
    parts = os.environ.get("SSH_CONNECTION", "").split()
    if len(parts) == 4:
        return parts[2]
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; this only picks a route
            return s.getsockname()[0]
    except OSError:
        return socket.gethostname()


def ssh_hint(port):
    user = os.environ.get("USER") or "user"
    return f"ssh -N -L {port}:127.0.0.1:{port} {user}@{server_ip()}"


def make_ssl_context():
    cert, key = os.path.join(CERT_DIR, "cert.pem"), os.path.join(CERT_DIR, "key.pem")
    if not (os.path.isfile(cert) and os.path.isfile(key)):
        os.makedirs(CERT_DIR, mode=0o700, exist_ok=True)
        ip = server_ip()
        san = f"subjectAltName=IP:{ip},DNS:localhost" if ip.replace(".", "").isdigit() else "subjectAltName=DNS:localhost"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                        "-keyout", key, "-out", cert, "-subj", "/CN=rtv-live", "-addext", san],
                       check=True, capture_output=True)
        os.chmod(key, 0o600)
        log.info("created a self-signed certificate in %s", CERT_DIR)
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(cert, key)
    return ctx


def main():
    parser = argparse.ArgumentParser(description="Live RTV virtual try-on, streamed to a web browser.")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on (default 127.0.0.1: reach it through an SSH tunnel; "
                             "0.0.0.0 makes it reachable from other machines)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--https", action="store_true",
                        help="serve over HTTPS with a self-signed certificate, needed for camera access "
                             "when the page is opened by IP address instead of through localhost")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="quality of the frames sent back (1-100)")
    parser.add_argument("--original", action="store_true",
                        help="run RTV exactly as shipped, without the speed-ups in live_speedups.py")
    parser.add_argument("--garments",
                        help="offer only these garments, comma-separated keys, e.g. robe or robe,coat (default: all). "
                             "Less RAM and a quicker start: every tight garment (lab_*, jin_*) costs ~0.7 GB of RAM")
    parser.add_argument("--densepose-native", action="store_true",
                        help="run DensePose at the frame's own size instead of upscaling it: faster, "
                             "garment outlines can differ by a few pixels")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("aiohttp.access",):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    server = LiveServer(args)
    if not server.garments:
        sys.exit(f"No garment checkpoints found in {CKPT_DIR}. Download them first (see README.md).")

    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.on_startup.append(server.on_startup)
    app.on_cleanup.append(server.on_cleanup)
    app.router.add_get("/", server.index)
    app.router.add_get("/ws", server.websocket)
    app.router.add_static("/assets/garment_images/", os.path.join(ROOT, "assets", "garment_images"))
    app.router.add_static("/static/", WEB_DIR)

    ssl_ctx = make_ssl_context() if args.https else None
    scheme = "https" if ssl_ctx else "http"
    print("\nRTV live try-on")
    print(f"  garments: {', '.join(g['key'] for g in server.garments)}")
    if args.host in ("127.0.0.1", "localhost"):
        print("  On the computer with the webcam, open a terminal and run:")
        print(f"      {ssh_hint(args.port)}")
        print(f"  then open {scheme}://localhost:{args.port} in Chrome, Edge or Firefox.\n")
    else:
        print(f"  Open {scheme}://{server_ip()}:{args.port} on the computer with the webcam.")
        if not ssl_ctx:
            print("  Browsers block the camera on plain http:// pages other than localhost: add --https.")
        else:
            print("  The certificate is self-signed: accept the browser's warning once.")
        print()
    web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_ctx, print=None, access_log=None)


if __name__ == "__main__":
    main()
