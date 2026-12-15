#!/usr/bin/env python
"""Live virtual try-on in a web browser, powered by RTV: the two-worker variant of live_server.py.

RTV's own demos (rtl_demo.py, demo.py) read a webcam plugged into the GPU machine and
draw a full-screen Qt window on its monitor. This server removes both requirements so
RTV can run on a headless GPU server:

    browser (your webcam)  --JPEG frames over a WebSocket-->  this server --> worker processes
    browser (a canvas)     <--try-on frames over the same socket--            (GPU, RTV models)

Each worker process holds a complete copy of the RTV models and renders one frame at a
time. A frame is a chain of steps (BEV, rendering, DensePose, the garment network,
compositing) with a lot of Python in between, so one process leaves the GPU idle part
of the time; several workers taking turns return more frames per second, while each
frame takes about as long as before. Tight garments carry nothing from one frame to the
next, so any worker can render any frame. The loose, full-body garments (coat, han)
remember earlier frames (a recurrent network and temporal smoothing), so all of their
frames go to worker 0, in order.

Run it from the RTV folder in the `rtv` conda env (start_live.sh does both):

    RTV_LIVE_SERVER=live_server_workers.py ./start_live.sh          # http://127.0.0.1:8765 (SSH tunnel)
    python live_server_workers.py --host 0.0.0.0 --https           # https://<server-ip>:8765

Browsers only give a page camera access when it is served over https:// or from
localhost, which is why the default setup is an SSH tunnel:
    ssh -N -L 8765:127.0.0.1:8765 <user>@<server>   then open http://localhost:8765
"""
import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")  # headless OpenGL; must be set before OpenGL is imported
os.environ.setdefault("PYTHONUNBUFFERED", "1")  # so the workers' output reaches the log right away

import argparse
import asyncio
import json
import logging
import multiprocessing as mp
import signal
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

FRAME_W, FRAME_H = 576, 1024  # portrait 9:16, the frame size rtl_demo.py feeds the models
DEFAULT_WORKERS = 2
FRAME_TIMEOUT = 5.0  # seconds; a frame normally takes ~0.15 s, so this only catches a stuck worker
CKPT_DIR = os.path.join(ROOT, "rtv_ckpts")
WEB_DIR = os.path.join(ROOT, "live_web")
CERT_DIR = os.path.join(ROOT, ".live_certs")  # outside WEB_DIR so the private key is never served

# key, label, checkpoint folder in rtv_ckpts/, kind ("upper": tight top, "loose": full-body garment)
CATALOG = [
    ("lab_03", "lab_03", "lab_03_vmsdp2ta", "upper"),
    ("lab_04", "lab_04", "lab_04_vmsdp2ta", "upper"),
    ("lab_07", "lab_07", "lab_07_vmsdp2ta", "upper"),
    ("jin_17", "jin_17", "jin_17_vmsdp2ta", "upper"),
    ("jin_18", "jin_18", "jin_18_vmsdp2ta", "upper"),
    ("jin_22", "jin_22", "jin_22_vmsdp2ta", "upper"),
    ("coat", "coat", "coat_seq_vmssdp2ta_576", "loose"),
    ("han", "han", "han_seq_vmssdp2ta_576", "loose"),
]

log = logging.getLogger("rtv-live")


def available_garments():
    """The catalog entries whose checkpoint has been downloaded."""
    garments = []
    for key, label, ckpt, kind in CATALOG:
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
        """speedups: the optimisations in live_speedups.py (False = RTV exactly as shipped).
        densepose_native: also run DensePose at the frame's own resolution (changes outlines)."""
        patch_renderer_contexts()
        # RTV's option parser creates this folder with a check-then-create, so the thread that
        # preloads garments and the one that loads the first pick can collide (FileExistsError).
        os.makedirs(os.path.join(ROOT, "checkpoints", "heatdepthmap2garment"), exist_ok=True)
        import live_speedups
        from VITON.viton_upperbody import FrameProcessor

        self.speedups = speedups
        if speedups:
            live_speedups.fast_overlay()
            live_speedups.graph_bev()

        self.upper_keys = [g["key"] for g in garments if g["kind"] == "upper"]
        self.upper_ckpt = {g["key"]: g["ckpt"] for g in garments if g["kind"] == "upper"}
        self.loose_ckpt = {g["key"]: g["ckpt"] for g in garments if g["kind"] == "loose"}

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
        if speedups:
            live_speedups.speed_up_densepose(extractor)
            self.prefetcher = live_speedups.DensePosePrefetcher(extractor)
            # Capture the CUDA graphs now, one at a time, rather than on the first live frames.
            blank = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
            self.upper.smpl_regressor.forward(blank, True, size=1.45, roi_img_size=512)
            extractor.get_IUV(blank)

        self.loose = {}  # key -> FullBodySeqFrameProcessor, built the first time it is picked
        self.loose_loading = set()
        self.errors = {}
        self._build_lock = threading.Lock()

        self.requested = None  # what the user picked (None = no garment)
        self.active = None  # what frames are being rendered with
        self._last_error_log = 0.0

    # -- selection ---------------------------------------------------------------------
    def request(self, key):
        if key is not None and key not in self.upper_ckpt and key not in self.loose_ckpt:
            raise KeyError(key)
        self.errors.pop(key, None)  # picking a garment again retries a failed load
        self.requested = key

    def _set_upper(self, index):
        # Never repeat the current index: RTV's swap would move that model back to the CPU.
        if index != self.upper_on_gpu:
            self.upper.set_target_garment(index)
            self.upper_on_gpu = index

    def apply_request(self):
        """Switch to the requested garment. Runs on the GPU thread: before each frame, and right
        after a pick so loading starts even when no frames are arriving."""
        want = self.requested
        if want == self.active:
            return
        if want in self.loose_ckpt:
            proc = self.loose.get(want)
            if proc is None:
                self._load_loose_async(want)
                return  # keep rendering the current garment until this one is ready
            self._set_upper(-1)  # free the tight garment's GPU memory
            proc.temporal_smoothing.past_trans = None  # re-centre on the person right away
            if hasattr(proc.viton_model, "reset"):
                proc.viton_model.reset()  # clear the recurrent network's memory of old frames
        elif want is not None:
            self._set_upper(self.upper_keys.index(want))
        else:
            self._set_upper(-1)
        self.active = want

    def _load_loose_async(self, key):
        if key in self.loose_loading or key in self.errors:
            return
        self.loose_loading.add(key)
        threading.Thread(target=self._load_loose, args=(key,), name=f"load-{key}", daemon=True).start()

    def _load_loose(self, key):
        t0 = time.time()
        try:
            import VITON.viton_fullbody_seq as seq

            with self._build_lock:  # the DensePose swap below is module-wide, so one build at a time
                original = seq.DensePoseExtractor
                seq.DensePoseExtractor = lambda: self.upper.densepose_extractor  # share one DensePose model
                try:
                    proc = seq.FullBodySeqFrameProcessor(self.loose_ckpt[key])
                finally:
                    seq.DensePoseExtractor = original
            if self.speedups:  # capture its BEV CUDA graph here, not on the first live frame
                proc.smpl_regressor.forward(np.zeros((FRAME_H, FRAME_W, 3), np.uint8), False)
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
        if want in self.loose_ckpt:
            if want not in self.loose and want not in self.errors:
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
        if self.prefetcher is not None and self.requested is not None:
            self.prefetcher.start(frame)

    def process(self, frame):
        """Render the selected garment onto a BGR frame (GPU thread only)."""
        self.apply_request()
        key = self.active
        try:
            if key is None:
                return frame
            if key in self.loose_ckpt:
                return self.loose[key].forward(frame)
            return self.upper(frame)
        except Exception:
            self.upper.lock.release_if_mine()
            now = time.time()
            if now - self._last_error_log > 10:
                self._last_error_log = now
                log.exception("frame failed with garment %s; sending the camera image instead", key)
            return frame
        finally:
            if self.prefetcher is not None:
                self.prefetcher.discard(frame)  # drop an unused prefetch (e.g. nobody in view)

    def process_frame(self, frame, quality):
        """process() plus JPEG encoding; returns (jpeg bytes, milliseconds spent)."""
        t0 = time.perf_counter()
        out = self.process(frame)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return buf.tobytes(), (time.perf_counter() - t0) * 1000.0


def decode_frame(jpeg):
    """JPEG bytes from the browser -> BGR frame of FRAME_W x FRAME_H, and the ms it took."""
    t0 = time.perf_counter()
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("frame is not a JPEG image")
    if frame.shape[:2] != (FRAME_H, FRAME_W):
        frame = fit_portrait(frame)
    return frame, (time.perf_counter() - t0) * 1000.0


# -- worker processes ------------------------------------------------------------------
# Messages from the server: ("frame", job, jpeg, garment, jpeg_quality), ("select", garment),
# ("stop",). From a worker: ("status", TryOnEngine.status()), ("result", job, jpeg, ms),
# ("failed", error) when its models cannot be loaded.

def worker_main(index, inbox, outbox, options):
    """Body of worker process `index`: load a copy of the models, then render what arrives."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is for the server, which then stops us
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s w{index} %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    send_lock = threading.Lock()

    def send(msg):
        with send_lock:  # results come from the GPU thread, status from its own thread
            outbox.send(msg)

    t0 = time.time()
    try:
        engine = TryOnEngine(options["garments"], speedups=options["speedups"],
                             densepose_native=options["densepose_native"])
    except Exception as exc:
        log.exception("could not load the RTV models")
        send(("failed", f"{type(exc).__name__}: {exc}"))
        sys.stdout.flush()
        os._exit(1)
    log.info("models ready in %.1fs", time.time() - t0)

    gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")  # every model call
    decoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decode")  # JPEG decoding, in order

    def report_status():
        last = None
        while True:
            current = engine.status()
            if current != last:
                send(("status", current))
                last = current
            time.sleep(0.1)

    threading.Thread(target=report_status, name="status", daemon=True).start()

    def decode(jpeg):
        frame, ms = decode_frame(jpeg)
        engine.prefetch(frame)  # DensePose starts now, even if the GPU thread is still busy
        return frame, ms

    def render(job, decoded, quality):
        try:
            frame, decode_ms = decoded.result()
            payload, ms = engine.process_frame(frame, quality)
            send(("result", job, payload, ms + decode_ms))
        except Exception as exc:
            log.warning("dropped a frame: %s", exc)
            send(("result", job, b"", 0.0))  # an empty result still frees the browser's slot

    while True:
        try:
            msg = inbox.recv()
        except (EOFError, OSError):
            break  # the server has exited
        if msg[0] == "frame":
            _, job, jpeg, key, quality = msg
            if key != engine.requested:
                engine.request(key)  # each frame carries the pick, so no worker lags behind a switch
            gpu.submit(render, job, decoder.submit(decode, jpeg), quality)
        elif msg[0] == "select":
            engine.request(msg[1])
            gpu.submit(engine.apply_request).add_done_callback(_log_failure)  # load before frames arrive
        elif msg[0] == "stop":
            break
    sys.stdout.flush()
    os._exit(0)  # skip the slow CUDA and EGL teardown


class Worker:
    """The server's side of one worker process."""

    def __init__(self, index, options, loop):
        ctx = mp.get_context("spawn")  # CUDA cannot be used in a forked child
        inbox_read, self.inbox = ctx.Pipe(duplex=False)  # server -> worker
        self.outbox, outbox_write = ctx.Pipe(duplex=False)  # worker -> server
        self.index = index
        self.loop = loop
        self.process = ctx.Process(target=worker_main, args=(index, inbox_read, outbox_write, options),
                                   name=f"rtv-worker-{index}", daemon=True)
        self.process.start()
        inbox_read.close()  # the worker has its own copies; without ours, each side sees the other exit
        outbox_write.close()
        self.status = None  # the worker's TryOnEngine.status(); None until its models are loaded
        self.error = None
        self.alive = True
        self.restarts = 0
        self.jobs = {}  # job id -> future of (jpeg, ms); timed-out jobs stay until their result arrives
        self.last_used = 0.0
        self.on_ready = self.on_exit = None
        self._sender = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"to-worker{index}")
        threading.Thread(target=self._read, name=f"from-worker{index}", daemon=True).start()

    @property
    def ready(self):
        return self.alive and self.status is not None

    def send(self, msg):
        if not self.alive:
            return
        try:
            self._sender.submit(self._send, msg)
        except RuntimeError:  # shut down after the worker exited
            pass

    def _send(self, msg):
        try:
            self.inbox.send(msg)
        except (OSError, ValueError):
            pass  # the worker is gone; _read notices and fails its jobs

    async def render(self, job, jpeg, key, quality):
        future = self.loop.create_future()
        self.jobs[job] = future
        self.last_used = time.monotonic()
        self.send(("frame", job, jpeg, key, quality))
        return await future

    def stop(self):
        self.send(("stop",))

    def _read(self):
        while True:
            try:
                msg = self.outbox.recv()
            except (EOFError, OSError):
                break
            self._call(self._on_message, msg)
        self.process.join(5)  # for the exit code
        self._call(self._on_exit)

    def _call(self, fn, *args):
        try:
            self.loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:  # the event loop has closed: the server is shutting down
            pass

    def _on_message(self, msg):
        if msg[0] == "result":
            future = self.jobs.pop(msg[1], None)
            if future is not None and not future.done():
                future.set_result((msg[2], msg[3]))
        elif msg[0] == "status":
            first = self.status is None
            self.status = msg[1]
            if first and self.on_ready:
                self.on_ready(self)
        elif msg[0] == "failed":
            self.error = msg[1]

    def _on_exit(self):
        self.alive = False
        for future in self.jobs.values():
            if not future.done():
                future.set_exception(ConnectionError(f"worker {self.index} stopped"))
        self.jobs.clear()
        self._sender.shutdown(wait=False, cancel_futures=True)
        if self.on_exit:
            self.on_exit(self)


class LiveServer:
    def __init__(self, args):
        self.args = args
        self.garments = available_garments()
        self.kinds = {g["key"]: g["kind"] for g in self.garments}
        self.options = {"garments": self.garments, "speedups": not args.original,
                        "densepose_native": args.densepose_native}
        self.workers = []
        self.selected = None  # the garment picked in the page (None = no garment), shared by all clients
        self.clients = {}  # websocket -> last status sent to it
        self.loop = None
        self.closing = False
        self.jobs = 0
        self.started = time.monotonic()
        self.all_ready_logged = False

    # -- workers -----------------------------------------------------------------------
    async def on_startup(self, app):
        self.loop = asyncio.get_running_loop()
        log.info("starting %d worker process(es); each loads its own copy of the RTV models...", self.args.workers)
        self.workers = [self._start_worker(i) for i in range(self.args.workers)]
        app["status_task"] = asyncio.create_task(self._status_loop())

    async def on_cleanup(self, app):
        self.closing = True
        app["status_task"].cancel()
        for worker in self.workers:
            worker.stop()
        await self.loop.run_in_executor(None, self._reap)

    def _reap(self):
        deadline = time.monotonic() + 5
        for worker in self.workers:
            worker.process.join(max(0.0, deadline - time.monotonic()))
            if worker.process.is_alive():
                worker.process.terminate()

    def _start_worker(self, index, restarts=0):
        worker = Worker(index, self.options, self.loop)
        worker.restarts = restarts
        worker.on_ready = self._on_worker_ready
        worker.on_exit = self._on_worker_exit
        return worker

    def _on_worker_ready(self, worker):
        if self._serves(worker, self.selected):
            worker.send(("select", self.selected))  # a pick made while it was loading
        if not self.all_ready_logged and all(w.ready for w in self.workers):
            self.all_ready_logged = True
            log.info("all %d workers ready, %.0fs after start", len(self.workers), time.monotonic() - self.started)

    def _on_worker_exit(self, worker):
        if self.closing:
            return
        if worker.error:
            log.error("worker %d could not load the models: %s", worker.index, worker.error)
        elif worker.restarts >= 5:
            worker.error = "it stopped repeatedly"
            log.error("worker %d stopped again (exit code %s); not restarting it",
                      worker.index, worker.process.exitcode)
        else:
            log.error("worker %d stopped (exit code %s); restarting it", worker.index, worker.process.exitcode)
            self.loop.call_later(2.0, self._restart, worker)

    def _restart(self, old):
        if not self.closing and self.workers[old.index] is old:
            self.workers[old.index] = self._start_worker(old.index, old.restarts + 1)

    def _serves(self, worker, key):
        """Whether frames of garment `key` go to this worker (loose garments only use worker 0)."""
        return worker.index == 0 or self.kinds.get(key) != "loose"

    def _pick(self, key):
        """The ready worker with the fewest frames in hand; on a tie, the one idle longest."""
        candidates = [w for w in self.workers if w.ready and self._serves(w, key)]
        return min(candidates, key=lambda w: (len(w.jobs), w.last_used), default=None)

    def status(self):
        key = self.selected
        ready = [w for w in self.workers if w.ready]
        serving = [w for w in ready if self._serves(w, key)]
        if not serving:
            needed = [w for w in self.workers if self._serves(w, key)]
            error = needed[0].error if needed and all(w.error for w in needed) else None
            return {"type": "status", "ready": False, "error": error, "requested": key, "active": None,
                    "pending": None, "errors": {}, "slots": 1, "workers": len(ready)}
        errors = {}
        for w in serving:
            errors.update(w.status["errors"])
        switching = any(w.status["requested"] != key or w.status["pending"] is not None for w in serving)
        return {"type": "status", "ready": True, "requested": key,
                "active": serving[0].status["active"] if switching else key,
                "pending": key if switching and key is not None and key not in errors else None,
                "errors": errors,
                # frames the page may have in flight: one per worker, but one at a time for loose garments
                "slots": 1 if self.kinds.get(key) == "loose" else len(serving),
                "workers": len(ready)}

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
        return web.FileResponse(os.path.join(WEB_DIR, "index_workers.html"), headers={"Cache-Control": "no-store"})

    async def websocket(self, request):
        ws = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024, heartbeat=30)
        await ws.prepare(request)
        public = [{"key": g["key"], "label": g["label"], "kind": g["kind"], "thumb": thumb_url(g["key"])}
                  for g in self.garments]
        await ws.send_json({"type": "hello", "garments": public, "frame": [FRAME_W, FRAME_H],
                            "workers": self.args.workers, "ssh_hint": ssh_hint(self.args.port)})
        self.clients[ws] = None
        log.info("client connected from %s", request.remote)
        in_flight = set()  # frame tasks of this connection
        max_in_flight = self.args.workers + 2  # the page sends at most one per worker, plus one
        previous = None  # the newest frame task; each reply waits for the one before it
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    if len(msg.data) < 4:
                        continue
                    frame_id = struct.unpack_from("<I", msg.data)[0]
                    if len(in_flight) >= max_in_flight:  # refuse a flood
                        await self._reply(ws, frame_id, 0.0, b"")
                        continue
                    task = asyncio.create_task(self._on_frame(ws, frame_id, msg.data[4:], previous))
                    previous = task
                    in_flight.add(task)
                    task.add_done_callback(in_flight.discard)
                elif msg.type == WSMsgType.TEXT:
                    await self._on_command(ws, msg.data)
                elif msg.type == WSMsgType.ERROR:
                    log.warning("websocket error: %s", ws.exception())
        finally:
            self.clients.pop(ws, None)
            log.info("client disconnected from %s", request.remote)
        return ws

    async def _on_frame(self, ws, frame_id, jpeg, previous):
        key = self.selected
        worker = self._pick(key)
        payload, ms = jpeg, 0.0  # until a worker is ready, the camera image is echoed back
        if worker is not None:
            self.jobs += 1
            try:
                payload, ms = await asyncio.wait_for(
                    worker.render(self.jobs, jpeg, key, self.args.jpeg_quality), FRAME_TIMEOUT)
            except (asyncio.TimeoutError, ConnectionError) as exc:
                log.warning("dropped frame %d on worker %d: %s", frame_id, worker.index, exc or "timed out")
                payload = b""  # an empty reply still tells the browser the frame is done
        # Replies go out in the order the frames came in. With several workers a quick frame (say,
        # nobody found in it) can finish before a slower earlier one, and the page would discard
        # the late frame, so the slower, garment-carrying frames would be the ones lost.
        if previous is not None:
            await asyncio.wait([previous])
        await self._reply(ws, frame_id, ms, payload)

    @staticmethod
    async def _reply(ws, frame_id, ms, payload):
        # Message layout, both directions: uint32 frame id (+ float32 ms on replies), then a JPEG.
        if ws.closed:
            return
        try:
            await ws.send_bytes(struct.pack("<If", frame_id, ms) + payload)
        except (ConnectionError, RuntimeError):
            pass

    async def _on_command(self, ws, text):
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict) or msg.get("type") != "select":
            return
        key = msg.get("garment")
        if key is not None and (not isinstance(key, str) or key not in self.kinds):
            await ws.send_json({"type": "error", "message": f"unknown garment: {key}"})
            return
        self.selected = key
        for worker in self.workers:
            if worker.ready and self._serves(worker, key):
                worker.send(("select", key))  # start loading now, even if no frames are coming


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
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"worker processes taking turns on frames (default {DEFAULT_WORKERS}); each holds "
                             "about 3.6 GB of GPU memory and 6 GB of RAM")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="quality of the frames sent back (1-100)")
    parser.add_argument("--original", action="store_true",
                        help="run RTV exactly as shipped, without the speed-ups in live_speedups.py")
    parser.add_argument("--densepose-native", action="store_true",
                        help="run DensePose at the frame's own size instead of enlarging it first "
                             "(changes garment outlines; see LIVE.md)")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")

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
    print(f"  workers:  {args.workers}")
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
