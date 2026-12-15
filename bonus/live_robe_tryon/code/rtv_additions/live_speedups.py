"""Speed-ups for running RTV live, applied from outside so RTV's own files stay untouched.

On a GPU like the RTX A6000 the per-frame cost of RTV is mostly CPU work: launching hundreds
of small GPU kernels from Python, CPU<->GPU synchronisations and full-frame NumPy work. The
changes here remove that overhead without changing what RTV computes; the only exception is
densepose_native_resolution(), which is opt-in. (Rewritten functions were checked bit-identical
against RTV's; CUDA-graph replays run the same kernels, so frames match unmodified RTV up to the
run-to-run variation cuDNN's algorithm choice already causes.) live_server.py --original turns
all of this off.
"""
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger("rtv-live")

# Capturing a CUDA graph puts PyTorch's default CUDA random-number generator into capture mode
# for the whole process, and every graph replay advances that generator, which fails while a
# capture is running on another thread ("Offset increment outside graph capture encountered
# unexpectedly"). Loose garments capture their BEV graph on a loading thread while frames keep
# replaying graphs, so captures and replays take turns under this lock.
_GRAPH_LOCK = threading.RLock()


def _tree(fn, x):
    """Apply fn to every tensor inside nested dicts, lists and tuples."""
    if torch.is_tensor(x):
        return fn(x)
    if isinstance(x, dict):
        return {k: _tree(fn, v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_tree(fn, v) for v in x)
    return x


class CudaGraphed:
    """Replays a fixed-shape function as a CUDA graph: one launch instead of hundreds.

    A graph is captured the first time each input shape is seen. Outputs are cloned, so they
    stay valid after the next replay. Falls back to calling the function normally if capture
    is not possible.
    """

    def __init__(self, fn, name):
        self.fn = fn
        self.name = name
        self.graphs = {}
        self.failed = False

    def _capture(self, x):
        static_in = x.detach().clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(3):  # warm-up: cuDNN autotuning and lazy initialisation happen outside the graph
                self.fn(static_in)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with _GRAPH_LOCK, torch.no_grad(), torch.cuda.graph(graph, capture_error_mode="thread_local"):
            static_out = self.fn(static_in)
        log.info("captured a CUDA graph for %s, input %s", self.name, tuple(x.shape))
        return static_in, graph, static_out

    @torch.no_grad()
    def __call__(self, x):
        if self.failed:
            return self.fn(x)
        key = (tuple(x.shape), x.dtype, x.device)
        entry = self.graphs.get(key)
        if entry is None:
            try:
                entry = self.graphs[key] = self._capture(x)
            except Exception:
                log.exception("CUDA graph capture failed for %s; running it normally", self.name)
                self.failed = True
                return self.fn(x)
        static_in, graph, static_out = entry
        static_in.copy_(x)
        with _GRAPH_LOCK:
            graph.replay()
        return _tree(torch.clone, static_out)


# --------------------------------------------------------------------------- BEV (body model)
def fast_smpl_chain():
    """romp's SMPL (BEV's body mesh, every frame) walks the 24-joint chain indexing a Python list with parents[i], a
    one-number tensor on the GPU: each of the 23 steps makes the CPU wait for the GPU (a synchronisation). The same
    arithmetic with the parent indices read once as Python integers. Identical output; process-wide."""
    import romp.smpl as smpl
    import torch.nn.functional as F

    if getattr(smpl, "_rtv_fast_chain", False):
        return
    parent_lists = {}

    def batch_rigid_transform(rot_mats, joints, parents, dtype=torch.float32):
        key = (parents.data_ptr(), parents.numel(), str(parents.device))
        par = parent_lists.get(key)
        if par is None:
            par = parent_lists[key] = [int(v) for v in parents.tolist()]
        joints = torch.unsqueeze(joints, dim=-1)
        rel_joints = joints.clone()
        rel_joints[:, 1:] -= joints[:, parents[1:]]
        transforms_mat = smpl.transform_mat(rot_mats.reshape(-1, 3, 3),
                                            rel_joints.reshape(-1, 3, 1)).reshape(-1, joints.shape[1], 4, 4)
        chain = [transforms_mat[:, 0]]
        for i in range(1, len(par)):
            chain.append(torch.matmul(chain[par[i]], transforms_mat[:, i]))
        transforms = torch.stack(chain, dim=1)
        posed_joints = transforms[:, :, :3, 3]
        joints_homogen = F.pad(joints, [0, 0, 0, 1])
        rel_transforms = transforms - F.pad(torch.matmul(transforms, joints_homogen), [3, 0, 0, 0, 0, 0, 0, 0])
        return posed_joints, rel_transforms

    smpl.batch_rigid_transform = batch_rigid_transform
    smpl._rtv_fast_chain = True


def unwrap_bev(regressor):
    """Call BEV's network directly instead of through nn.DataParallel (bev/main.py wraps it). With one GPU the wrapper
    only passes the call on, after checking on every call that all ~1900 weights and buffers are on that GPU: several
    ms of Python per frame. Identical output. Per SMPL_Regressor."""
    bev = regressor.regressor_model
    if isinstance(bev.model, torch.nn.DataParallel):
        bev.model = bev.model.module


def graph_bev():
    """Run BEV's fixed-size part (HRNet backbone, localisation maps, parameter head) as a CUDA
    graph. The person detection and SMPL parameter regression after it stay as they are."""
    from bev.model import BEVv1

    if getattr(BEVv1, "_rtv_live_graphed", False):
        return

    def static_part(net, x):
        feats = net.backbone(x)
        center_maps_3d, cam_maps_3d, center_maps_fv = net.coarse2fine_localization(feats)
        return center_maps_3d, cam_maps_3d, center_maps_fv, net.param_head(feats)

    @torch.no_grad()
    def forward(self, x):  # same steps as BEVv1.forward, with the static part replayed from a graph
        graphed = self.__dict__.get("_rtv_graphed_part")
        if graphed is None:
            graphed = self._rtv_graphed_part = CudaGraphed(lambda t: static_part(self, t), "BEV")
        center_maps_3d, cam_maps_3d, center_maps_fv, front_view_features = graphed(x)
        center_preds_info_3d = self.centermap_parser.parse_3dcentermap(center_maps_3d)
        if len(center_preds_info_3d[0]) == 0:
            return None
        pred_batch_ids, pred_czyxs, center_confs = center_preds_info_3d
        cams_preds = cam_maps_3d[pred_batch_ids, :, pred_czyxs[:, 0], pred_czyxs[:, 1], pred_czyxs[:, 2]]
        params_preds, cam_czyx = self.mesh_parameter_regression(front_view_features, cams_preds, pred_batch_ids)
        return {"params_pred": params_preds.float(), "cam_czyx": cam_czyx.float(),
                "center_map": center_maps_fv.float(), "center_map_3d": center_maps_3d.float().squeeze(),
                "pred_batch_ids": pred_batch_ids, "pred_czyxs": pred_czyxs, "center_confs": center_confs}

    BEVv1.forward = forward
    BEVv1._rtv_live_graphed = True


# --------------------------------------------------------------------------- DensePose
def _resample_uv_tensors_to_bbox(u, v, labels, box_xywh_abs):
    """Same result as densepose's version, which loops over the 24 body parts with boolean-mask
    writes (each one a CPU<->GPU sync): pick each pixel's U and V from its own part with gather."""
    _, _, w, h = box_xywh_abs
    w, h = max(int(w), 1), max(int(h), 1)
    u_bbox = F.interpolate(u, (h, w), mode="bilinear", align_corners=False)
    v_bbox = F.interpolate(v, (h, w), mode="bilinear", align_corners=False)
    index = labels.long().clamp(0, u_bbox.size(1) - 1).unsqueeze(0)
    uv = torch.stack([u_bbox[0].gather(0, index)[0], v_bbox[0].gather(0, index)[0]]).float()
    return torch.where(labels > 0, uv, torch.zeros_like(uv))


def speed_up_densepose(extractor):
    """Identical-output speed-ups for RTV's DensePoseExtractor (call once per extractor)."""
    import densepose.converters.chart_output_to_chart_result as chart

    chart.resample_uv_tensors_to_bbox = _resample_uv_tensors_to_bbox

    model = extractor.predictor.model
    # The RPN anchor grid depends only on the feature-map sizes, but detectron2 rebuilds it on the
    # CPU and copies it to the GPU on every call.
    anchors = model.proposal_generator.anchor_generator
    if "_grid_anchors" not in anchors.__dict__:
        build = anchors._grid_anchors
        cache = {}

        def grid_anchors(grid_sizes):
            key = tuple(tuple(int(v) for v in size) for size in grid_sizes)
            if key not in cache:
                cache[key] = build(grid_sizes)
            return cache[key]

        anchors._grid_anchors = grid_anchors
    # ResNet-50 + FPN always sees the same padded frame size: replay it as a CUDA graph.
    if "forward" not in model.backbone.__dict__:
        model.backbone.forward = CudaGraphed(model.backbone.forward, "DensePose backbone")


def densepose_native_resolution(extractor, width, height):
    """Run DensePose at the frame's own size instead of upscaling it to detectron2's default
    800-pixel short side (576x1024 becomes 750x1333). Faster, but the garment outline can
    differ by a few pixels from unmodified RTV."""
    from detectron2.data import transforms as T

    extractor.predictor.aug = T.ResizeShortestEdge([min(width, height)] * 2, max(width, height))


class DensePosePrefetcher:
    """Runs DensePose for a frame on its own thread and CUDA stream as soon as the frame
    arrives, so it overlaps with BEV and with the previous frame's garment synthesis. When RTV
    later calls get_IUV() on that frame it gets the finished result; frames that were not
    prefetched are computed on the same thread, so the model is never used concurrently."""

    def __init__(self, extractor):
        self.compute = extractor.get_IUV
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="densepose")
        self.stream = torch.cuda.Stream()
        self.pending = {}  # id(frame) -> (frame, future)
        self.lock = threading.Lock()
        extractor.get_IUV = self.get_IUV

    def _run(self, frame, is_rgb=False):
        with torch.cuda.stream(self.stream):
            return self.compute(frame, isRGB=is_rgb)

    def start(self, frame):
        future = self.pool.submit(self._run, frame)
        with self.lock:
            self.pending[id(frame)] = (frame, future)

    def discard(self, frame):
        with self.lock:
            self.pending.pop(id(frame), None)

    def get_IUV(self, img, isRGB=False):
        with self.lock:
            entry = self.pending.pop(id(img), None)
        if entry is not None and entry[0] is img and not isRGB:
            return entry[1].result()
        return self.pool.submit(self._run, img, isRGB).result()


# --------------------------------------------------------------------------- faster inputs for our own garments
# These two change the inputs a little (unlike everything above), so they are used only for our own garments, whose
# training data (gen/tools/paired_dataset.py) is computed with them too. RTV's garments keep RTV's settings.
def bev_bfloat16(regressor):
    """Run this SMPL_Regressor's BEV network (its CUDA-graphed part) in bfloat16: 16.8 -> 12.0 ms per frame on the
    RTX A6000; the body's joints move by 1.3 px on average (576x1024 frames). Per regressor: other garments keep
    float32."""
    graph_bev()
    net = regressor.regressor_model.model
    net = getattr(net, "module", net)  # inside DataParallel

    def static_part(x):  # as in graph_bev
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = net.backbone(x)
            center_maps_3d, cam_maps_3d, center_maps_fv = net.coarse2fine_localization(feats)
            out = (center_maps_3d, cam_maps_3d, center_maps_fv, net.param_head(feats))
        return tuple(o.float() for o in out)

    net._rtv_graphed_part = CudaGraphed(static_part, "BEV (bfloat16)")


class _LockedPredictor:
    """A detectron2 predictor whose calls hold a lock (see DensePoseModes)."""

    def __init__(self, predictor, lock):
        self._predictor, self._lock = predictor, lock

    def __call__(self, image):
        with self._lock:
            return self._predictor(image)

    def __getattr__(self, name):
        return getattr(self._predictor, name)


class DensePoseModes:
    """Switches a DensePoseExtractor between RTV's setting (frame enlarged to an 800-pixel short side, float32) and
    the fast one: the frame's own size with ResNet-50 + FPN in bfloat16, 49 -> 25 ms per 576x1024 frame on the
    RTX A6000 (the simplified DensePose's body outline overlaps RTV's by 0.96; 0.8% of the body's pixels change
    part). Call after speed_up_densepose(). A switch waits for a DensePose run in progress (DensePose runs on the
    prefetch thread), so no frame is computed half in one setting and half in the other."""

    def __init__(self, extractor, width=576, height=1024):
        from detectron2.data import transforms as T

        self.predictor = extractor.predictor
        self.lock = threading.Lock()
        extractor.predictor = _LockedPredictor(self.predictor, self.lock)
        model = self.predictor.model
        backbone = type(model.backbone).forward.__get__(model.backbone)

        def bf16(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(x)
            return {k: v.float() for k, v in out.items()}

        self.modes = {"rtv": (self.predictor.aug, model.backbone.forward),
                      "fast": (T.ResizeShortestEdge([min(width, height)] * 2, max(width, height)),
                               CudaGraphed(bf16, "DensePose backbone (bfloat16, frame size)"))}
        self.current = "rtv"

    def use(self, mode):
        if mode != self.current:
            aug, forward = self.modes[mode]
            with self.lock:
                self.predictor.aug = aug
                self.predictor.model.backbone.forward = forward
                self.current = mode


# --------------------------------------------------------------------------- simplified DensePose
def fast_ssdp():
    """RTV's IUV2SSDP (the simplified DensePose the full-body garments get) as a lookup table on the body-part
    number. Its output depends only on that number (U and V are kept only on the background, part 0), so a
    256-entry table gives the same picture: checked identical on 428 DensePose pictures, 1.7 ms instead of
    21.5 ms per 832x1024 picture. (DensePose's part numbers are 0-24.)"""
    import VITON.viton_fullbody_seq as seq

    lut = np.zeros((1, 256, 3), np.uint8)
    groups = {(1, 2, 5, 6, 7, 9, 8, 10, 11, 13, 12, 14, 23, 24): (255, 255, 255),  # torso, legs, feet, head
              (15, 17): (255, 0, 0), (19, 21): (255, 255, 0), (4,): (255, 0, 255),  # left upper arm, lower arm, hand
              (16, 18): (0, 0, 255), (20, 22): (0, 255, 255), (3,): (0, 255, 0)}  # right upper arm, lower arm, hand
    for parts, colour in groups.items():
        for i in parts:
            lut[0, i] = colour

    def iuv2ssdp(IUV):
        part = np.ascontiguousarray(IUV[:, :, 0])
        out = cv2.LUT(cv2.merge([part, part, part]), lut)
        cv2.copyTo(np.ascontiguousarray(IUV), cv2.compare(part, 0, cv2.CMP_EQ), out)  # background keeps I, U, V
        return out

    seq.IUV2SSDP = iuv2ssdp


# --------------------------------------------------------------------------- compositing
def fast_overlay():
    """Same result as composition.naive_overlay.naive_overlay_alpha: its alpha is thresholded to
    0 or 1, so the blend is a masked copy. Skips converting two full frames to float."""
    from composition.naive_overlay import erode
    import VITON.viton_fullbody_seq as seq
    import VITON.viton_upperbody as upper

    def naive_overlay_alpha(raw_img, raw_target, raw_alpha):
        mask = erode((raw_alpha > 128).astype(np.uint8) * 255)
        out = raw_img.copy()
        cv2.copyTo(raw_target, mask, out)
        return out

    upper.naive_overlay_alpha = naive_overlay_alpha
    seq.naive_overlay_alpha = naive_overlay_alpha
