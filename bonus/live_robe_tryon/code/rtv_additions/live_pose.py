"""The person's joints in the camera picture (2D), fast: DWPose's whole-body model (RTMPose-l, 133 points: body, feet,
face, hands) as a TensorRT engine.

Why: the body model (BEV) gives everyone nearly the same body, and its joints are some percent of the body's height off
the real ones: garments came out too small and beside the body. These points are found in the picture itself.

- build(): the engine, from the ONNX file that comes with FASHN VTON 1.5 (python live_pose.py build).
- Pose()(frame, box=None) -> Points(xy 133 x 2 in frame pixels, score 133): the person in box (x0, y0, x1, y1); without a
  box the person of the last call is followed, or the whole frame is searched.
- names: BODY (COCO order) gives the index of each body point.

The crop is made on the CPU (cv2, about 0.5 ms), the points are read from the SimCC curves with a small local average
around the peak (smoother than the peak's bin, half a pixel of the 288 x 384 crop).
"""
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(os.path.dirname(ROOT), "third_party", "fashn-vton-1.5", "weights", "dwpose", "dw-ll_ucoco_384.onnx")
ENGINE = os.path.join(ROOT, "assets", "pose", "dwpose_384x288_fp32.engine")
IN_W, IN_H = 288, 384
BODY = dict(nose=0, l_eye=1, r_eye=2, l_ear=3, r_ear=4, l_shoulder=5, r_shoulder=6, l_elbow=7, r_elbow=8, l_wrist=9,
            r_wrist=10, l_hip=11, r_hip=12, l_knee=13, r_knee=14, l_ankle=15, r_ankle=16, l_toe=17, l_small_toe=18,
            l_heel=19, r_toe=20, r_small_toe=21, r_heel=22)  # l_ / r_: the person's own left and right
FACE, L_HAND, R_HAND = slice(23, 91), slice(91, 112), slice(112, 133)


def build(path=ENGINE, workspace_gib=4):
    import onnx
    import tensorrt_bindings as trt

    os.makedirs(os.path.dirname(path), exist_ok=True)
    model = onnx.load(ONNX)
    for v in list(model.graph.input) + list(model.graph.output):  # one person at a time: fixed batch
        v.type.tensor_type.shape.dim[0].dim_value = 1
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(model.SerializeToString()):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    # 32 bits: in 16 bits the attention layers after the last convolution overflow (the face's points came out wrong)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError("TensorRT could not build the pose engine")
    with open(path, "wb") as fh:
        fh.write(data)
    return path


class Points:
    __slots__ = ("xy", "score")

    def __init__(self, xy, score):
        self.xy, self.score = xy, score

    def __getitem__(self, name):
        return self.xy[BODY[name]]

    def s(self, name):
        return float(self.score[BODY[name]])


class Pose:
    def __init__(self, engine=ENGINE, priority=0):
        import tensorrt_bindings as trt

        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(engine, "rb").read())
        if self.engine is None:
            raise RuntimeError(f"could not load {engine} (built for another GPU or TensorRT?)")
        self.context = self.engine.create_execution_context()
        self.io = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            self.io[name] = torch.zeros(tuple(self.engine.get_tensor_shape(name)), device="cuda")
            self.context.set_tensor_address(name, self.io[name].data_ptr())
        self.input = next(n for n in self.io if not n.startswith("simcc"))
        self.stream = torch.cuda.Stream(priority=priority)
        self.mean = torch.tensor([123.675, 116.28, 103.53], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([58.395, 57.12, 57.375], device="cuda").view(1, 3, 1, 1)
        self.box = None

    def reset(self):
        self.box = None

    @staticmethod
    def crop_matrix(box):
        """2 x 3: frame -> the network's input (box grown by 25%, padded to 3:4), as DWPose."""
        x0, y0, x1, y1 = box
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 1.25, (y1 - y0) * 1.25
        s = max(w / IN_W, h / IN_H, 1e-3)  # frame pixels per input pixel
        return np.array([[1 / s, 0, IN_W / 2 - cx / s], [0, 1 / s, IN_H / 2 - cy / s]], np.float32), s, cx, cy

    @torch.no_grad()
    def __call__(self, frame, box=None):
        """frame: BGR uint8. Returns Points, or None when no person is found."""
        h, w = frame.shape[:2]
        box = box if box is not None else self.box
        if box is None:
            box = (0, 0, w, h)
        m, s, cx, cy = self.crop_matrix(box)
        crop = cv2.warpAffine(frame, m, (IN_W, IN_H), flags=cv2.INTER_AREA if s > 1.5 else cv2.INTER_LINEAR)
        with torch.cuda.stream(self.stream):
            x = torch.from_numpy(crop).cuda(non_blocking=True).permute(2, 0, 1)[None, [2, 1, 0]].float()
            self.io[self.input].copy_((x - self.mean) / self.std)
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            out = []
            for name in ("simcc_x", "simcc_y"):
                c = self.io[name][0]  # 133 x bins
                top, at = c.max(1)
                k = torch.arange(-3, 4, device=c.device)
                idx = (at[:, None] + k).clamp(0, c.shape[1] - 1)
                v = c.gather(1, idx).clamp(min=0) ** 2
                out += [(v * idx).sum(1) / v.sum(1).clamp(min=1e-6), top]
            px, sx, py, sy = torch.stack(out).cpu().numpy()
        score = np.minimum(sx, sy)
        xy = np.stack([(px / 2 - IN_W / 2) * s + cx, (py / 2 - IN_H / 2) * s + cy], 1).astype(np.float32)
        body = score[:17] > 0.3
        if body.sum() < 4:
            self.box = None
            return None
        good = xy[:23][score[:23] > 0.3]
        x0, y0 = good.min(0)
        x1, y1 = good.max(0)
        pad = 0.08 * max(x1 - x0, y1 - y0)  # the head's top and the hands are beyond the body points
        self.box = (max(x0 - pad, 0), max(y0 - 1.5 * pad, 0), min(x1 + pad, w), min(y1 + pad, h))
        return Points(xy, score)


def draw(frame, pts, thr=0.3):
    out = frame.copy()
    bones = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16))
    for a, b in bones:
        if min(pts.score[a], pts.score[b]) > thr:
            cv2.line(out, tuple(int(v) for v in pts.xy[a]), tuple(int(v) for v in pts.xy[b]), (0, 255, 0), 2, cv2.LINE_AA)
    for k in range(133):
        if pts.score[k] > thr:
            cv2.circle(out, tuple(int(v) for v in pts.xy[k]), 3 if k < 23 else 1, (0, 0, 255), -1, cv2.LINE_AA)
    return out


def speed(n=200):
    import time

    pose = Pose()
    frame = np.random.randint(0, 255, (1024, 576, 3), np.uint8)
    for _ in range(10):
        pose(frame, (0, 0, 576, 1024))
    t0 = time.perf_counter()
    for _ in range(n):
        pose(frame, (0, 0, 576, 1024))
    print(f"pose: {(time.perf_counter() - t0) / n * 1000:.1f} ms per frame")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        print("engine:", build(), flush=True)
    speed()
