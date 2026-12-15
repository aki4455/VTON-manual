"""Key 8: the live AI robe. Key 7's pipeline (live_puppet.LivePuppet: joints, parser, body model, the robe's pictures bent
onto the person) with a network behind it that learnt from an AI try-on model's pictures how the robe sits
(live_ai_net.Net): it bends the robe to the body, decides its outline, and paints folds, shadows and the room's light.

    python live_ai.py build <checkpoint>      the TensorRT engine (assets/ai_robe/net_fp16.engine) and the weights
    python live_ai.py speed
"""
import logging
import os
import sys
import threading

import numpy as np
import torch
import torch.nn.functional as F

import live_ai_net as N

ROOT = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(ROOT, "assets", "ai_robe")
WEIGHTS, ENGINE = os.path.join(FOLDER, "net.pt"), os.path.join(FOLDER, "net_fp16.engine")
log = logging.getLogger(__name__)


class _Trt:
    def __init__(self, path):
        import tensorrt_bindings as trt

        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(path, "rb").read())
        if self.engine is None:
            raise RuntimeError(f"could not load {path} (built for another GPU or TensorRT?)")
        self.context = self.engine.create_execution_context()
        self.io = {}
        for k in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(k)
            self.io[name] = torch.zeros(tuple(self.engine.get_tensor_shape(name)), device="cuda")
            self.context.set_tensor_address(name, self.io[name].data_ptr())

    def __call__(self, x, low):
        self.io["x"].copy_(x)
        self.io["low"].copy_(low)
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return tuple(self.io[k].clone() for k in ("flow", "tone", "coarse", "out"))


def load_net(path=WEIGHTS):
    net = N.Net()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["ema"])
    return net.eval().cuda()


class Robe:
    """The network on one stream of frames: the robe's picture (BGRA) from the camera picture and key 7's two layers."""

    def __init__(self, weights=WEIGHTS, engine=ENGINE, size=(1024, 576), depth=False):
        self.h, self.w = size
        # key 10 (depth=True): the sleeves stay on raised arms, and 3D light (live_shade.py)
        self.depth, self.shader = depth, None
        if depth:
            import live_shade

            self.shader = live_shade.Shader()
        self.stream = torch.cuda.Stream()
        if engine and os.path.isfile(engine):
            self.net, self.kind = _Trt(engine), "TensorRT"
        else:
            net = load_net(weights).half()
            self.net, self.kind = (lambda x, low: tuple(v.float() for v in net(x.half(), low.half())[:4])), "PyTorch"
        from live_parser import LABELS

        self.labels = LABELS
        self.bg_index = LABELS.index("background")
        # TensorRT: all GPU steps of a frame as one CUDA graph, recorded on the first frame (much less Python per frame,
        # which the server's other threads wait for); the steps one by one if that fails 3 times in a row
        self.graph, self.graph_failed, self.graph_errors = None, self.kind != "TensorRT", 0
        # While any thread records a CUDA graph, PyTorch's shared random-number generator is in "recording" mode for the
        # whole process: a graph replay or a random number elsewhere then fails ("Offset increment outside graph capture
        # encountered unexpectedly"). The server's BEV records a graph when a garment changes, so: our recording and
        # replays take turns with the server's under its lock, and the camera's grain uses our own generator.
        import live_speedups

        self.lock = live_speedups._GRAPH_LOCK
        self.gen, self.rng = torch.Generator(device="cuda"), np.random.default_rng()
        self.reset()

    HARD = 2.0

    def reset(self):
        self.last = None

    def inputs(self, frame, a, b, p, pts, turn):
        up = lambda m: torch.from_numpy(m if m.flags.writeable else m.copy()).cuda(non_blocking=True).permute(2, 0, 1)[None].float() * (1 / 255)
        cam = up(frame)[:, [2, 1, 0]]
        la, lb = up(a)[:, [2, 1, 0, 3]], up(b)[:, [2, 1, 0, 3]]
        la[:, :3] *= la[:, 3:]
        lb[:, :3] *= lb[:, 3:]
        x = F.interpolate(torch.cat([cam, la, lb], 1), size=(N.H, N.W), mode="area")
        j = torch.from_numpy(np.concatenate([pts.xy[:17] / [self.w, self.h], pts.score[:17, None]], 1).astype(np.float32)).cuda()[None]
        g = F.interpolate(N.groups_of(p[None].float(), self.labels), size=(N.H // 4, N.W // 4), mode="bilinear", align_corners=False)
        low = torch.cat([g, N.joint_maps(j, torch.tensor([float(turn)], device="cuda"))], 1)
        return la, lb, x, low

    def steady(self, maps, tone, place, t):
        """Over time: shifts and tones change slowly; what is new is followed at once when the person moves. maps: (flow,
        coarse, out); place: the body's place in the frame and the torso's length."""
        if self.last is None or len(self.last) != 4 or not 0 <= t - self.last[3] < 0.5:
            self.last = (maps, tone, place, t)
            return maps, tone
        m0, n0, p0, t0 = self.last
        d = (place - p0)[:2]  # how far the body moved (pixels of the frame)
        speed = float(np.linalg.norm(d)) / max(place[2], 30.0) * 100  # percent of the torso's length per frame
        if abs(d[0]) + abs(d[1]) > 0.3:
            s = torch.tensor([[[1.0, 0.0, -2 * d[0] / self.w], [0.0, 1.0, -2 * d[1] / self.h]]], device="cuda", dtype=torch.float32)
            m0 = [F.grid_sample(m, F.affine_grid(s, m.shape, align_corners=False), mode="bilinear", padding_mode="border", align_corners=False) for m in m0]
        k = float(np.clip(0.30 + 0.10 * speed, 0.30, 0.85))
        maps = [old + r * (new - old) for old, new, r in zip(m0, maps, (k, 0.7 * k, min(k + 0.1, 0.9)))]
        tone = n0 + 0.08 * (tone - n0)
        self.last = (maps, tone, place, t)
        return maps, tone

    @torch.no_grad()
    def __call__(self, frame, a, b, p, pts, fit, t, parts=False, noise=0.0):
        if not parts and not self.graph_failed:
            try:
                out = self._replay(frame, a, b, p, pts, fit, t, noise)
                self.graph_errors = 0
                return out
            except Exception as exc:
                self.graph_errors += 1
                self.last = None
                if self.graph_errors >= 3:
                    self.graph, self.graph_failed = None, True
                    log.warning("key 8: the CUDA graph failed 3 times in a row (%s: %s); the steps one by one from now on",
                                type(exc).__name__, exc)
                else:
                    log.warning("key 8: the CUDA graph failed (%s: %s); this frame step by step", type(exc).__name__, exc)
        with torch.cuda.stream(self.stream):
            la, lb, x, low = self.inputs(frame, a, b, p, pts, fit["turn"])
            flow, tone, coarse, out = (v.float() for v in self.net(x, low))
            q = fit["joints"]
            ms, mh = (q["l_shoulder"] + q["r_shoulder"]) / 2, (q["l_hip"] + q["r_hip"]) / 2
            (flow, coarse, out), tone = self.steady([flow, coarse, out], tone, np.array([*((ms + mh) / 2), fit["tl"]]), t)
            # (bicubic: the fine pattern stays sharp)
            ab = torch.cat([N.warp(la, flow[:, :2], "bicubic"), N.warp(lb, flow[:, 2:], "bicubic")], 1).clamp(0, 1)
            big = F.interpolate(out, size=(self.h, self.w), mode="bilinear", align_corners=False)
            r = N.assemble(flow, tone, coarse, big, ab)
            alpha = (0.5 + self.HARD * (r["alpha"] - 0.5)).clamp(0, 1)  # (a clear edge)
            robe = r["robe"]
            if self.depth:
                j = torch.from_numpy(np.concatenate([pts.xy[:17] / [self.w, self.h], pts.score[:17, None]], 1).astype(np.float32)).cuda()[None]
                alpha, robe = self._depth(r, ab, alpha, j, torch.tensor([float(fit["tl"]) / self.h], device="cuda"), p)
                r = dict(r, robe=robe, alpha_out=alpha)
            robe = robe[:, [2, 1, 0]]
            if noise > 0.2:  # the camera's grain
                robe = robe + torch.randn(robe[:, :1].shape, device=robe.device, generator=self.gen) * (noise / 255)
            rgba = torch.cat([robe, alpha], 1)[0].clamp(0, 1)
            # (contiguous here: OpenCV copies arrays in another order at every step)
            rgba = (rgba * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).contiguous()
            bg = (r["bg"][0, [2, 1, 0]].clamp(0, 1)[:, ::2, ::2] * 255).to(torch.uint8).permute(1, 2, 0).contiguous()
            rgba, bg = rgba.cpu().numpy(), bg.cpu().numpy()
        return (rgba, bg, r) if parts else (rgba, bg)

    def _depth(self, r, ab, alpha, j, tl, p):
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

    # ---- the same steps as one CUDA graph (static buffers; nothing may come from the CPU while it is recorded)
    def _steady_factors(self, place, t):
        """The CPU half of steady() for the graph: the mixing factors (flow, coarse, out), the tone's, and the shift of
        the last maps (grid units). A new start: factor 1 (the new maps as they are)."""
        if self.last is None or len(self.last) != 2 or not 0 <= t - self.last[1] < 0.5:
            self.last = (place, t)
            return (1.0, 1.0, 1.0), 1.0, (0.0, 0.0)
        d = (place - self.last[0])[:2]
        speed = float(np.linalg.norm(d)) / max(place[2], 30.0) * 100  # percent of the torso's length per frame
        shift = (-2 * d[0] / self.w, -2 * d[1] / self.h) if abs(d[0]) + abs(d[1]) > 0.3 else (0.0, 0.0)
        k = float(np.clip(0.30 + 0.10 * speed, 0.30, 0.85))
        self.last = (place, t)
        return (k, 0.7 * k, min(k + 0.1, 0.9)), 0.08, shift

    def _replay(self, frame, a, b, p, pts, fit, t, noise):
        if self.graph is None:
            self._record(p)
        st = self.st
        q = fit["joints"]
        ms, mh = (q["l_shoulder"] + q["r_shoulder"]) / 2, (q["l_hip"] + q["r_hip"]) / 2
        ks, kt, shift = self._steady_factors(np.array([*((ms + mh) / 2), fit["tl"]]), t)
        small = st["h_small"].numpy()
        small[:51] = np.concatenate([pts.xy[:17] / [self.w, self.h], pts.score[:17, None]], 1).ravel()
        small[51], small[52:55], small[55], small[56:58] = float(fit["turn"]), ks, kt, shift
        small[58] = noise / 255 if noise > 0.2 else 0.0  # the camera's grain
        small[59] = self.rng.integers(len(st["grain"]))  # (which of the grain pictures)
        small[60] = float(fit["tl"]) / self.h  # (the torso's length: key 10's light and sleeves)
        np.copyto(st["h_cam"].numpy(), frame)
        np.copyto(st["h_a"].numpy(), a)
        np.copyto(st["h_b"].numpy(), b)
        with torch.cuda.stream(self.stream):
            for k in ("cam", "a", "b", "small"):
                st[k].copy_(st["h_" + k], non_blocking=True)
            st["p"].copy_(p)  # (the parser's: done, its masks were read on the CPU)
            with self.lock:
                self.graph.replay()
            st["h_rgba"].copy_(st["rgba"], non_blocking=True)
            st["h_bg"].copy_(st["bg"], non_blocking=True)
            self.stream.synchronize()
        return st["h_rgba"].numpy().copy(), st["h_bg"].numpy().copy()

    def _record(self, p):
        h, w = self.h, self.w
        pin = lambda shape, dtype=torch.uint8: torch.empty(shape, dtype=dtype, pin_memory=True)
        st = dict(h_cam=pin((h, w, 3)), h_a=pin((h, w, 4)), h_b=pin((h, w, 4)), h_small=pin((64,), torch.float32),
                  h_rgba=pin((h, w, 4)), h_bg=pin((h // 2, w // 2, 3)))
        for k in ("cam", "a", "b", "small"):
            st[k] = torch.zeros(st["h_" + k].shape, dtype=st["h_" + k].dtype, device="cuda")
        st["p"] = torch.zeros_like(p)
        st["rgba"] = torch.zeros((h, w, 4), dtype=torch.uint8, device="cuda")
        st["bg"] = torch.zeros((h // 2, w // 2, 3), dtype=torch.uint8, device="cuda")
        for k in ("flow", "tone", "coarse", "out"):
            st[k + "0"] = torch.zeros_like(self.net.io[k])
        st["rgb"] = torch.tensor([2, 1, 0], device="cuda")
        st["rgba_order"] = torch.tensor([2, 1, 0, 3], device="cuda")
        groups = torch.zeros(len(N.GROUPS), len(self.labels), device="cuda")
        for i, g in enumerate(N.GROUPS):
            for n in g:
                groups[i, self.labels.index(n)] = 1.0
        st["groups"], st["eye"] = groups, torch.eye(2, device="cuda")
        st["small"][52:56] = 1.0
        # the camera's grain: 16 noise pictures made once, one picked at random per frame (no random numbers in the graph)
        st["grain"] = torch.randn((16, 1, h, w), device="cuda", dtype=torch.float16, generator=self.gen)
        self.st = st
        s = self.stream
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):  # (cuDNN, TensorRT and the allocator set up outside the recording)
                self._steps()
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        # thread_local: the server's other threads keep using the GPU while this one records
        with self.lock, torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
            self._steps()
        s.synchronize()
        self.graph = g
        log.info("key 8: its GPU steps recorded as one CUDA graph")

    def _steps(self):
        """What __call__ does on the GPU, from the static buffers in self.st to st["rgba"] and st["bg"]."""
        st, io, h, w = self.st, self.net.io, self.h, self.w
        sm = st["small"]
        up = lambda m, order: m.permute(2, 0, 1)[None].index_select(1, order).float() * (1 / 255)
        cam, la, lb = up(st["cam"], st["rgb"]), up(st["a"], st["rgba_order"]), up(st["b"], st["rgba_order"])
        la = torch.cat([la[:, :3] * la[:, 3:], la[:, 3:]], 1)
        lb = torch.cat([lb[:, :3] * lb[:, 3:], lb[:, 3:]], 1)
        io["x"].copy_(F.interpolate(torch.cat([cam, la, lb], 1), size=(N.H, N.W), mode="area"))
        g = torch.einsum("gc,bchw->bghw", st["groups"], st["p"][None].float())
        g = F.interpolate(g, size=(N.H // 4, N.W // 4), mode="bilinear", align_corners=False)
        io["low"].copy_(torch.cat([g, N.joint_maps(sm[:51].view(1, 17, 3), sm[51:52])], 1))
        if not self.net.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        theta = torch.cat([st["eye"], sm[56:58].view(2, 1)], 1)[None]
        maps = []
        for name, k in (("flow", sm[52]), ("coarse", sm[53]), ("out", sm[54])):
            old = st[name + "0"]
            moved = F.grid_sample(old, F.affine_grid(theta, list(old.shape), align_corners=False), mode="bilinear",
                                  padding_mode="border", align_corners=False)
            old.copy_(moved + k * (io[name] - moved))
            maps.append(old)
        tone = st["tone0"]
        tone.copy_(tone + sm[55] * (io["tone"] - tone))
        flow, coarse, out = maps
        ab = torch.cat([N.warp(la, flow[:, :2], "bicubic"), N.warp(lb, flow[:, 2:], "bicubic")], 1).clamp(0, 1)
        big = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        r = N.assemble(flow, tone, coarse, big, ab)
        alpha = (0.5 + self.HARD * (r["alpha"] - 0.5)).clamp(0, 1)
        robe = r["robe"]
        if self.depth:
            alpha, robe = self._depth(r, ab, alpha, sm[:51].view(1, 17, 3), sm[60:61], st["p"])
        robe = robe.index_select(1, st["rgb"]) + st["grain"].index_select(0, sm[59:60].long()).float() * sm[58]
        rgba = torch.cat([robe, alpha], 1)[0].clamp(0, 1)
        st["rgba"].copy_((rgba * 255 + 0.5).to(torch.uint8).permute(1, 2, 0))
        st["bg"].copy_((r["bg"][0].index_select(0, st["rgb"]).clamp(0, 1)[:, ::2, ::2] * 255).to(torch.uint8).permute(1, 2, 0))


def make(base, depth=False):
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

        def paint(self, frame, masks, fit, pts, top, t):
            if self.fitter.young <= 1:
                self.robe.reset()
            away = self.placer.away(masks["background"], pts, fit["tl"])
            k = fit["behind"] + 1
            a = self.painter.draw(fit["parts"][:k], away=away)
            b = self.painter.draw(fit["parts"][k:], away=away)
            light = fit["light"] = self.placer.light(frame, masks, t)
            robe, _ = self.robe(frame, a, b, masks["p"], pts, fit, t, noise=light["noise"])
            # where the own clothes are hidden: the room's background learnt by the placer, not the network's guess of it
            # (that left pale pieces of light clothes beside the arms; 2026-12-04)
            fit["ai"] = True
            return robe

    return LiveAI


def _plain_norm(self, x):
    """GroupNorm and LayerNorm as plain means for the export (the same numbers). TensorRT's own normalization kernels
    froze the GPU when other work ran beside them (the live server's stages: 2026-12-04, a test with four frames on the
    way froze within a second; with these plain means it ran without end)."""
    if isinstance(self, torch.nn.GroupNorm):
        y = x.reshape(x.shape[0], self.num_groups, -1)
        shape = (1, -1) + (1,) * (x.dim() - 2)
    else:
        y = x
        shape = (-1,)
    d = y - y.mean(-1, keepdim=True)
    y = (d * torch.rsqrt((d * d).mean(-1, keepdim=True) + self.eps)).reshape(x.shape)
    return y * self.weight.view(shape) + self.bias.view(shape)


def build(checkpoint, path=ENGINE, workspace_gib=4):
    import tensorrt_bindings as trt

    os.makedirs(FOLDER, exist_ok=True)
    d = torch.load(checkpoint, map_location="cpu", weights_only=True)
    torch.save(dict(ema=d["ema"]), WEIGHTS)
    net = load_net().float()

    net.requires_grad_(False)
    # the normalizations' scopes in the exported graph ("/n1/", "/flow.0/", ...): their steps run in 32 bits (in 16 bits
    # the sums of squares overflow)
    scopes = set()
    for name, m in net.named_modules():
        if isinstance(m, (torch.nn.GroupNorm, torch.nn.LayerNorm)):
            parent, leaf = name.rsplit(".", 1) if "." in name else ("", name)
            scopes.add("/" + (f"{parent.rsplit('.', 1)[-1]}.{leaf}" if leaf.isdigit() else leaf) + "/")

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x, low):
            return self.net(x, low)[:4]

    onnx_path = path.replace(".engine", ".onnx")
    x, low = torch.zeros(1, 11, N.H, N.W, device="cuda"), torch.zeros(1, N.N_LOW, N.H // 4, N.W // 4, device="cuda")
    forwards = torch.nn.GroupNorm.forward, torch.nn.LayerNorm.forward
    torch.nn.GroupNorm.forward = torch.nn.LayerNorm.forward = _plain_norm
    try:
        with torch.no_grad():
            torch.onnx.export(Wrap().eval(), (x, low), onnx_path, input_names=["x", "low"], output_names=["flow", "tone", "coarse", "out"], opset_version=17, do_constant_folding=True)
    finally:
        torch.nn.GroupNorm.forward, torch.nn.LayerNorm.forward = forwards
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(open(onnx_path, "rb").read()):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    wide = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if any(k in layer.name for k in scopes) and layer.type not in (trt.LayerType.CONSTANT, trt.LayerType.SHUFFLE):
            layer.precision = trt.float32
            for o in range(layer.num_outputs):
                if layer.get_output(o).dtype in (trt.float32, trt.float16):
                    layer.set_output_type(o, trt.float32)
            wide += 1
    if wide == 0:
        raise RuntimeError(f"no normalization steps found in the graph (scopes {sorted(scopes)})")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError("TensorRT could not build the engine")
    with open(path + ".part", "wb") as fh:
        fh.write(data)
    os.replace(path + ".part", path)
    os.remove(onnx_path)
    return path


def check_and_speed(n=100):
    """The engine against the PyTorch network, and the time per frame."""
    import time

    net, eng = load_net(), _Trt(ENGINE)
    x, low = torch.rand(1, 11, N.H, N.W, device="cuda"), torch.rand(1, N.N_LOW, N.H // 4, N.W // 4, device="cuda")
    with torch.no_grad():
        p = [v.float() for v in net(x, low)[:4]]
        q = eng(x, low)
        for name, u, v in zip(("flow (pixels)", "tone", "coarse", "out"), p, q):
            k = N.W / 2 if name.startswith("flow") else 1.0
            print(name, f"largest difference {float((u - v).abs().max()) * k:.4f}, mean {float((u - v).abs().mean()) * k:.5f}")
        for k in range(n + 10):
            if k == 10:
                torch.cuda.synchronize()
                t = time.perf_counter()
            eng(x, low)
        torch.cuda.synchronize()
    print(f"engine: {(time.perf_counter() - t) / n * 1000:.1f} ms per frame")


if __name__ == "__main__":
    os.chdir(ROOT)
    if sys.argv[1:2] == ["build"]:
        print("engine:", build(sys.argv[2]), flush=True)
    check_and_speed()
