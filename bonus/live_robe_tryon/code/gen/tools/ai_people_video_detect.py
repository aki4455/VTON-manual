"""Finds the people in the training clips (the turning plan, task 2), 4 frames a second: YOLOX-L, the person finder of
the FASHN teacher's pose step (third_party/fashn-vton-1.5/weights/dwpose/yolox_l.onnx), as a TensorRT engine (env rtv;
the fashn env's onnxruntime wants CUDA 13 and falls back to the CPU). The engine is built on the first run (~2 min):
data/train_people/video/yolox_l_fp16.engine.

    ~/miniconda3/envs/rtv/bin/python -u ai_people_video_detect.py        (restartable: skips the clips that are done)
reads  data/train_people/video/raw/mixkit_<id>.mp4 (ai_people_video_fetch.py; test clips and their shoots are skipped)
writes data/train_people/video/boxes/<id>.json: {"w", "h", "fps", "n", "frames": [[frame, [[x0, y0, x1, y1, score], ...]]]}
       (people with score 0.3 or more, in frame pixels). The pictures are then cut by ai_people_video_crops.py.
Pre- and post-processing as fashn_vton/dwpose/onnxdet.py (YOLOX, Apache-2.0): the frame scaled into 640 x 640, padded
with grey 114, BGR 0-255; boxes from the grid cells (strides 8, 16, 32); score = objectness x person; overlap 0.45."""
import glob, json, os, sys, time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "train_people", "video")
ONNX = os.path.join(ROOT, "third_party", "fashn-vton-1.5", "weights", "dwpose", "yolox_l.onnx")
ENGINE = os.path.join(D, "yolox_l_fp16.engine")
EVERY = 0.25  # seconds between the frames looked at
S = 640
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ai_people_video_fetch import is_test, test_ids  # noqa: E402


def build():
    import tensorrt_bindings as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(open(ONNX, "rb").read()):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError("TensorRT could not build the YOLOX engine")
    open(ENGINE + ".part", "wb").write(data)
    os.replace(ENGINE + ".part", ENGINE)


class Finder:
    def __init__(self):
        import tensorrt_bindings as trt

        if not os.path.isfile(ENGINE):
            print("building the engine", flush=True)
            build()
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(ENGINE, "rb").read())
        self.context = self.engine.create_execution_context()
        self.x = torch.zeros((1, 3, S, S), device="cuda")
        self.y = torch.zeros((1, 8400, 85), device="cuda")
        self.context.set_tensor_address("images", self.x.data_ptr())
        self.context.set_tensor_address("output", self.y.data_ptr())
        grids, strides = [], []
        for st in (8, 16, 32):
            n = S // st
            yv, xv = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
            grids.append(torch.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(torch.full((n * n, 1), st))
        self.grid = torch.cat(grids).float().cuda()
        self.stride = torch.cat(strides).float().cuda()
        self.stream = torch.cuda.Stream()

    @torch.no_grad()
    def __call__(self, frame):
        h, w = frame.shape[:2]
        r = min(S / h, S / w)
        nh, nw = int(h * r), int(w * r)
        small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        with torch.cuda.stream(self.stream):
            self.x.fill_(114)
            self.x[0, :, :nh, :nw] = torch.from_numpy(small).cuda(non_blocking=True).permute(2, 0, 1).float()
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            p = self.y[0]
            xy = (p[:, :2] + self.grid) * self.stride
            wh = torch.exp(p[:, 2:4]) * self.stride
            score = p[:, 4] * p[:, 5]
            keep = score >= 0.1
            xy, wh, score = xy[keep], wh[keep], score[keep]
            boxes = torch.cat((xy - wh / 2, xy + wh / 2), 1) / r
            k = torchvision.ops.nms(boxes, score, 0.45)
            boxes, score = boxes[k], score[k]
            ok = score >= 0.3
            out = torch.cat((boxes[ok], score[ok, None]), 1).cpu().numpy()
        self.stream.synchronize()
        return [[round(float(v), 1) for v in b[:4]] + [round(float(b[4]), 3)] for b in out]


def main():
    cv2.setNumThreads(3)
    torch.set_num_threads(3)
    finder = Finder()
    os.makedirs(os.path.join(D, "boxes"), exist_ok=True)
    clips = sorted(glob.glob(os.path.join(D, "raw", "mixkit_*.mp4")))
    t0, done, tests = time.time(), 0, test_ids()
    for f in clips:
        i = os.path.basename(f)[7:-4]
        out = os.path.join(D, "boxes", i + ".json")
        if os.path.isfile(out) or is_test(i, tests):
            continue
        cap = cv2.VideoCapture(f)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(int(round(fps * EVERY)), 1)
        frames, k, w, h = [], 0, 0, 0
        while True:
            if k % step:
                if not cap.grab():
                    break
            else:
                ok, im = cap.read()
                if not ok:
                    break
                h, w = im.shape[:2]
                frames.append([k, finder(im)])
            k += 1
        cap.release()
        json.dump(dict(w=w, h=h, fps=fps, n=k, frames=frames), open(out + ".part", "w"))
        os.replace(out + ".part", out)
        done += 1
        print(i, f"{w}x{h}", len(frames), "frames,", sum(len(b) == 1 for _, b in frames), "with one person,",
              round(time.time() - t0), "s", flush=True)
    print("detect finished:", done, "clips in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
