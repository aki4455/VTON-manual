"""The FASHN human parser (SegFormer-B4) for the live server: which pixels of the camera picture are the person's face,
hair, hands, clothes, arms, legs... (18 classes), so live_compose.py can hide the person's own clothes where the robe
does not cover them and put the real hands and face on top of the robe.

The network is rebuilt here in plain PyTorch (the live server's environment has no `transformers`), with the same
layer names as transformers' SegformerForSemanticSegmentation (5.x), from the weights gen/tools/export_parser.py saved
(assets/parser/fashn_parser.pt). For speed it runs as a 16-bit TensorRT engine:
    python live_parser.py build     # checks the rebuilt network against transformers' outputs, builds the engine
    python live_parser.py speed     # time per frame
Input: the camera frame resized to 320 x 576 (the live frames are 576 x 1024, the same 9:16). Output: each class's
probability at a quarter of that (80 x 144).

Parser(): __call__(frame) -> class probabilities (torch, on the GPU); masks(frame) -> the masks live_compose uses.
"""
import math
import os
import sys
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(ROOT, "assets", "parser", "fashn_parser.pt")
IN_H, IN_W = 576, 320
ENGINE = os.path.join(ROOT, "assets", "parser", f"fashn_{IN_H}x{IN_W}_fp16.engine")
LABELS = ["background", "face", "hair", "top", "dress", "skirt", "pants", "belt", "bag", "hat", "scarf", "glasses",
          "arms", "hands", "legs", "feet", "torso", "jewelry"]
# SegFormer-B4 (the parser's config.json)
HIDDEN, DEPTHS, HEADS, SR, PATCH, STRIDE = [64, 128, 320, 512], [3, 8, 27, 3], [1, 2, 5, 8], [8, 4, 2, 1], [7, 3, 3, 3], [4, 2, 2, 2]
DECODER = 768


# --------------------------------------------------------------------------- the network (transformers' layer names)
class PatchEmbeddings(nn.Module):
    def __init__(self, patch, stride, cin, hidden):
        super().__init__()
        self.proj = nn.Conv2d(cin, hidden, kernel_size=patch, stride=stride, padding=patch // 2)
        self.layer_norm = nn.LayerNorm(hidden)

    def forward(self, x):
        x = self.proj(x)
        h, w = x.shape[2], x.shape[3]
        return self.layer_norm(x.flatten(2).transpose(1, 2)), h, w


class SequenceReduction(nn.Module):
    def __init__(self, hidden, ratio):
        super().__init__()
        self.sequence_reduction = nn.Conv2d(hidden, hidden, kernel_size=ratio, stride=ratio)
        self.layer_norm = nn.LayerNorm(hidden)

    def forward(self, x, h, w):
        b, n, c = x.shape
        x = self.sequence_reduction(x.transpose(1, 2).reshape(b, c, h, w))
        return self.layer_norm(x.reshape(b, c, -1).transpose(1, 2))


class Attention(nn.Module):
    def __init__(self, hidden, heads, ratio):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.q_proj, self.k_proj = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.v_proj, self.o_proj = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.ratio = ratio
        if ratio > 1:
            self.sequence_reduction = SequenceReduction(hidden, ratio)

    def forward(self, x, h, w):
        b, n, c = x.shape
        q = self.q_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        kv = self.sequence_reduction(x, h, w) if self.ratio > 1 else x
        m = kv.shape[1]
        k = self.k_proj(kv).view(b, m, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(b, m, self.heads, self.head_dim).transpose(1, 2)
        a = torch.matmul(q, k.transpose(2, 3)) * (self.head_dim ** -0.5)
        out = torch.matmul(a.softmax(-1), v).transpose(1, 2).reshape(b, n, c)
        return self.o_proj(out)


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, h, w):
        b, n, c = x.shape
        return self.dwconv(x.transpose(1, 2).reshape(b, c, h, w)).flatten(2).transpose(1, 2)


class MixMLP(nn.Module):
    def __init__(self, hidden, inner):
        super().__init__()
        self.fc1, self.dwconv, self.fc2 = nn.Linear(hidden, inner), DWConv(inner), nn.Linear(inner, hidden)

    def forward(self, x, h, w):
        return self.fc2(F.gelu(self.dwconv(self.fc1(x), h, w)))


class Layer(nn.Module):
    def __init__(self, hidden, heads, ratio):
        super().__init__()
        self.layernorm_before = nn.LayerNorm(hidden)
        self.attention = Attention(hidden, heads, ratio)
        self.layernorm_after = nn.LayerNorm(hidden)
        self.mlp = MixMLP(hidden, hidden * 4)

    def forward(self, x, h, w):
        x = self.attention(self.layernorm_before(x), h, w) + x
        return self.mlp(self.layernorm_after(x), h, w) + x


class Stage(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.patch_embeddings = PatchEmbeddings(PATCH[i], STRIDE[i], 3 if i == 0 else HIDDEN[i - 1], HIDDEN[i])
        self.blocks = nn.ModuleList([Layer(HIDDEN[i], HEADS[i], SR[i]) for _ in range(DEPTHS[i])])
        self.layer_norm = nn.LayerNorm(HIDDEN[i])

    def forward(self, x):
        x, h, w = self.patch_embeddings(x)
        for block in self.blocks:
            x = block(x, h, w)
        x = self.layer_norm(x)
        return x.reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList([Stage(i) for i in range(4)])


class Projection(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.proj = nn.Linear(cin, DECODER)


class DecodeHead(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.linear_projections = nn.ModuleList([Projection(c) for c in HIDDEN])
        self.linear_fuse = nn.Conv2d(DECODER * 4, DECODER, kernel_size=1, bias=False)
        self.batch_norm = nn.BatchNorm2d(DECODER)
        self.classifier = nn.Conv2d(DECODER, classes, kernel_size=1)

    def forward(self, feats):
        size = feats[0].shape[2:]
        ups = []
        for f, p in zip(feats, self.linear_projections):
            b, c, h, w = f.shape
            f = p.proj(f.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, -1, h, w)
            ups.append(F.interpolate(f, size=size, mode="bilinear", align_corners=False))
        x = torch.relu(self.batch_norm(self.linear_fuse(torch.cat(ups[::-1], 1))))
        return self.classifier(x)


class SegFormer(nn.Module):
    """Input: RGB normalised with ImageNet's mean and std (1 x 3 x H x W). Output: class probabilities (H/4, W/4)."""

    def __init__(self, classes=len(LABELS)):
        super().__init__()
        self.segformer = Encoder()
        self.decode_head = DecodeHead(classes)

    def forward(self, x):
        feats = []
        for stage in self.segformer.stages:
            x = stage(x)
            feats.append(x)
        return self.decode_head(feats).softmax(1)


def load_network():
    data = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if data["labels"] != LABELS:
        raise RuntimeError(f"unexpected parser classes: {data['labels']}")
    net = SegFormer()
    net.load_state_dict(data["state_dict"])
    return net.eval()


# --------------------------------------------------------------------------- TensorRT
def build(path=ENGINE, workspace_gib=4):
    import tensorrt_bindings as trt

    net = load_network().float().cuda()
    onnx_path = path.replace(".engine", ".onnx")
    x = torch.zeros(1, 3, IN_H, IN_W, device="cuda")
    with torch.no_grad():
        torch.onnx.export(net, (x,), onnx_path, input_names=["x"], output_names=["p"], opset_version=17,
                          do_constant_folding=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError("TensorRT could not build the parser engine")
    with open(path, "wb") as fh:
        fh.write(data)
    os.remove(onnx_path)
    return path


class _Trt:
    def __init__(self, path):
        import tensorrt_bindings as trt

        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(path, "rb").read())
        if self.engine is None:
            raise RuntimeError(f"could not load the TensorRT engine {path} (built for another GPU or TensorRT?)")
        self.context = self.engine.create_execution_context()
        self.x = torch.zeros(tuple(self.engine.get_tensor_shape("x")), device="cuda")
        self.p = torch.zeros(tuple(self.engine.get_tensor_shape("p")), device="cuda")
        self.context.set_tensor_address("x", self.x.data_ptr())
        self.context.set_tensor_address("p", self.p.data_ptr())

    def __call__(self, x):
        stream = torch.cuda.current_stream()
        self.x.copy_(x)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return self.p.clone()


# --------------------------------------------------------------------------- live use
# Always the real camera pixels, in front of the garment:
ON_TOP = [LABELS.index(n) for n in ("face", "hair", "hands", "hat", "glasses")]
# The person's own clothes and bare skin: hidden (the background shown instead) where the garment does not cover them.
# Not in any list: background, feet (shoes stay where the garment does not cover them), jewelry.
CLOTHES = [LABELS.index(n) for n in ("top", "dress", "skirt", "pants", "belt", "bag", "scarf")]
SKIN = [LABELS.index(n) for n in ("arms", "legs", "torso")]
PROTECT_PX = 9  # bare skin this close to the face and hands is not hidden (in 576 x 1024 frames): wrists stay
# The neck: up to this far below the head (face, hair), the person's skin is not hidden, and where their own collar is
# hidden the neck's colour is shown instead of the background (live_compose). Without it the head floated on a gap.
NECK_PX = 40
HEAD = [LABELS.index(n) for n in ("face", "hair", "hat", "glasses")]
NECK_SKIN = [LABELS.index(n) for n in ("face", "torso")]


class Parser:
    def __init__(self, engine=ENGINE):
        self.lock = threading.Lock()
        self.stream = torch.cuda.Stream()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1) * 255
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1) * 255
        if os.path.isfile(engine):
            self.net = _Trt(engine)
            self.kind = "TensorRT"
        else:
            net = load_network().cuda().half()
            self.net = lambda x: net(x.half()).float()
            self.kind = "PyTorch (no engine: python live_parser.py build)"

    @torch.no_grad()
    def __call__(self, frame):
        """frame: BGR uint8 (any size; resized to 320 x 576). Returns class probabilities (1 x 18 x 144 x 80)."""
        # (one thread at a time: a garment being loaded warms this up while the live frames run)
        with self.lock, torch.cuda.stream(self.stream):
            x = torch.from_numpy(frame).cuda(non_blocking=True).permute(2, 0, 1)[None, [2, 1, 0]].float()
            x = F.interpolate(x, size=(IN_H, IN_W), mode="bilinear", align_corners=False, antialias=True)
            p = self.net((x - self.mean) / self.std)
        torch.cuda.current_stream().wait_stream(self.stream)
        return p

    @staticmethod
    def snap(mask, frame, r=4, eps=4e-4):
        """A soft mask (1 x 1 x h x w) with its edges moved to the edges of the picture (guided filter, He 2013, at half
        size): the parser's outline is coarse (7 px blocks), and around hands and hair a rim of wall or own clothes showed
        in front of the garment. frame: 1 x 3 x h x w, 0..1."""
        h, w = mask.shape[-2:]
        small = lambda m: F.interpolate(m, size=(h // 2, w // 2), mode="bilinear", align_corners=False, antialias=True)
        box = lambda m: F.avg_pool2d(m, 2 * r + 1, 1, r, count_include_pad=False)
        i, p = small(frame), small(mask)
        mi, mp = box(i), box(p)
        cov = box(i * p) - mi * mp  # 1 x 3
        pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        v = box(torch.cat([i[:, a:a + 1] * i[:, b:b + 1] for a, b in pairs], 1)) - \
            torch.cat([mi[:, a:a + 1] * mi[:, b:b + 1] for a, b in pairs], 1)
        rr, rg, rb, gg, gb, bb = [v[:, k:k + 1] for k in range(6)]
        rr, gg, bb = rr + eps, gg + eps, bb + eps
        # the inverse of the 3 x 3 covariance, written out
        a11, a12, a13 = gg * bb - gb * gb, rb * gb - rg * bb, rg * gb - rb * gg
        a22, a23, a33 = rr * bb - rb * rb, rb * rg - rr * gb, rr * gg - rg * rg
        det = (rr * a11 + rg * a12 + rb * a13).clamp(min=1e-12)
        c0, c1, c2 = cov[:, 0:1], cov[:, 1:2], cov[:, 2:3]
        a = torch.cat([a11 * c0 + a12 * c1 + a13 * c2, a12 * c0 + a22 * c1 + a23 * c2, a13 * c0 + a23 * c1 + a33 * c2], 1) / det
        b = mp - (a * mi).sum(1, keepdim=True)
        a, b = box(a), box(b)
        big = lambda m: F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
        return ((big(a) * frame).sum(1, keepdim=True) + big(b)).clamp(0, 1)

    @torch.no_grad()
    def masks(self, frame, refine=False):
        """The masks live_compose.Compositor uses (uint8, 0-255: the parser's probabilities, so soft edges):
        hide and on_top at the frame's size, background at half of it. refine: on_top's edges snapped to the picture's."""
        h, w = frame.shape[:2]
        p = self(frame)[0]
        # The parser is never fully sure: every class keeps about 1.3% everywhere, so the background reaches only
        # about 0.78. Squared and normalised again (as its softmax at twice the scale): ~0.995.
        p = p * p
        p = p / p.sum(0, keepdim=True)
        groups = torch.stack([p[CLOTHES].sum(0), p[SKIN].sum(0), p[ON_TOP].sum(0), p[HEAD].sum(0), p[NECK_SKIN].sum(0),
                              p[LABELS.index("face")], p[LABELS.index("torso")]])
        groups = F.interpolate(groups[None], size=(h, w), mode="bilinear", align_corners=False)
        r = PROTECT_PX * w // 576
        near = F.max_pool2d(groups[:, 2:3], kernel_size=2 * r + 1, stride=1, padding=r)  # face and hands, grown
        # below the head (face and hair) by up to n px, k px sideways: its skin is not hidden; below the face only:
        # the neck's colour is shown where the person's own collar is hidden (Compositor.neck_colour)
        n, k = NECK_PX * w // 576, max(NECK_PX * w // 5760, 2)
        below = lambda m: F.max_pool2d(F.pad(m, (k, k, n, 0)), kernel_size=(n + 1, 2 * k + 1), stride=1)
        protected = torch.maximum(near, below(groups[:, 3:4]))
        hide = groups[:, 0:1] + groups[:, 1:2] * (1 - protected)
        hide = F.max_pool2d(hide, kernel_size=9, stride=1, padding=4)[0, 0]  # 4 px over the person's edge
        half = [F.interpolate(m, size=(h // 2, w // 2), mode="bilinear", align_corners=False)[0, 0]
                for m in (p[None, 0:1], below(groups[:, 5:6]), groups[:, 4:5], groups[:, 5:6], groups[:, 6:7], groups[:, 3:4],
                          p[None, LABELS.index("hands")][None], p[None, LABELS.index("arms")][None])]
        top = groups[0, 2]
        if refine:
            rgb = torch.from_numpy(frame).cuda(non_blocking=True).permute(2, 0, 1)[None].float() * (1 / 255)
            top = self.snap(groups[:, 2:3], rgb)[0, 0]
        out = [(m.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy() for m in [hide, top] + half]
        return dict(zip(("hide", "on_top", "background", "neck", "neck_skin", "face", "torso", "head", "hands", "arms"), out), p=p)

    @torch.no_grad()
    def hands(self, frame):
        """Only the hands' mask, as masks() gives it (uint8, half the frame's size)."""
        h, w = frame.shape[:2]
        p = self(frame)[0]
        p = p * p
        m = (p[LABELS.index("hands")] / p.sum(0))[None, None]
        m = F.interpolate(m, size=(h // 2, w // 2), mode="bilinear", align_corners=False)[0, 0]
        return (m.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()


# --------------------------------------------------------------------------- checks
def check():
    """The rebuilt network against transformers' outputs saved by export_parser.py --check."""
    net = load_network().cuda()
    for k in range(10):
        path = WEIGHTS.replace(".pt", f"_check{k}.npz")
        if not os.path.isfile(path):
            break
        d = np.load(path)
        with torch.no_grad():
            p = net(torch.from_numpy(d["x"])[None].cuda())[0].cpu().numpy()
        agree = (p.argmax(0) == d["p"].argmax(0)).mean()
        print(f"check {k}: largest probability difference {np.abs(p - d['p']).max():.5f}, same class at {agree * 100:.2f}% "
              f"of pixels", flush=True)


def speed(n=200):
    import time

    parser = Parser()
    frame = np.random.randint(0, 255, (1024, 576, 3), np.uint8)
    for _ in range(10):
        parser.masks(frame)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        parser(frame)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(n):
        parser.masks(frame)
    t2 = time.perf_counter()
    print(f"{parser.kind}: network {(t1 - t0) / n * 1000:.1f} ms per frame, with the masks at 576x1024 "
          f"{(t2 - t1) / n * 1000:.1f} ms")


if __name__ == "__main__":
    os.chdir(ROOT)
    what = sys.argv[1] if len(sys.argv) > 1 else "speed"
    if what == "build":
        check()
        print("engine:", build(), flush=True)
        speed()
    elif what == "check":
        check()
    else:
        speed()
