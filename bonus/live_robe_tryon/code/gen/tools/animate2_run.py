"""Wan-Animate-2 (distilled, 10 steps) character animation: the person in --image performs the motion of
--driving, in segments of 81 frames (24 fps).

Wan-Animate-2 was written for 80 GB GPUs: at 592x1024 it keeps a key/value cache of the driving video for all
40 layers (about 41 GB in bf16) next to a 31 GB model. To run it on this shared 48 GB GPU with the same
settings, this script changes how memory is used, not what is computed:

- The transformer's weights are stored in FP8 and computed in BF16 (diffusers layerwise casting).
- The cache of the first --gpu-cache-layers layers stays on the GPU; the rest is kept in system RAM and each
  layer's part is copied to the GPU only while that layer runs. The cache is dropped before each segment is
  decoded (the next segment builds a new one).
- Each block releases its temporary tensors as soon as they are used, and runs its per-token parts (norms,
  linear layers, attention to the text, feed-forward net) on slices of 16384 tokens (LowMemoryBlocks).
  The original keeps about 7 GB of temporaries per block alive, which does not fit next to the model here.
- The driving video stays in system RAM as 8-bit frames and is converted a segment at a time
  (LazyDrivingVideo). The pipeline converts the whole video to float32 on the GPU before it starts: 1.6 GB
  for 8 s, but 15.8 GB for 89 s at 704x864, plus up to three float32 copies in system RAM while it is made
  (the first 89 s run was stopped by Linux for that).
- Each segment is saved as soon as it is decoded, and a stopped run continues after the last saved segment
  (SegmentStore).
- If the GPU still runs out of memory, the run is retried once with half as many cache layers on the GPU.
- System RAM is shared too: the run stops itself (exit code 75) if the server's available RAM falls below
  5 GiB (start_ram_guard), or if a new segment's cache would not fit in RAM with 7 GiB to spare (checked
  before each segment, so no work is lost), so the machine cannot freeze.
- The prompts are encoded first with the 11 GB text encoder, which is then unloaded.
- RoPE (position encoding) is applied in float32, a slice of tokens at a time. The original computes in
  float64 with full-size copies (about 6 GB extra) and returns float32, which made the in-context attention
  inputs float32; the attention kernel converts them to bf16 anyway, so they are now made in bf16 directly.
- Attention outside the in-context step uses PyTorch's scaled_dot_product_attention (FlashAttention-2 on this
  GPU). The original calls the separate flash-attn package, which is not installed here.

The downloaded weights (Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers, made for an earlier version of the
pull request) name the layers differently from the current code; load_transformer() renames them and checks
that all 1303 weights are matched with the same shapes.

Runs in the `vtongen` conda environment (diffusers from PR #14412).

usage: python animate2_run.py --image reference.png --driving drive.mp4 --prompt "人物外观描述：..." --out out.mp4
"""
import argparse
import gc
import inspect
import json
import math
import os
import re
import subprocess
import textwrap
import threading
import time
import types

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from diffusers import (AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanAnimate2Pipeline,  # noqa: E402
                       WanAnimate2Transformer3DModel)
from diffusers.models.transformers import transformer_wan_animate_2 as wa2  # noqa: E402
from diffusers.pipelines.wan import pipeline_wan_animate_2 as pwa2  # noqa: E402
from diffusers.pipelines.wan.pipeline_wan_animate_2 import get_frame_indices, resize_by_area  # noqa: E402
from diffusers.utils import load_image  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoTokenizer, CLIPVisionModel, UMT5EncoderModel  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.autocast("cuda", enabled=False)
def rope_apply_lowmem(x, grid_sizes, freqs, time_stride=1, chunk=8192):
    """Same rotation as wa2.rope_apply, in float32, written into a copy of x (not in place: the cache keeps the
    unrotated keys). Tokens past f*h*w (padding) stay unchanged, as in the original."""
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    out = x.clone()
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        freqs_i = torch.cat([
            freqs[0][: f * time_stride: time_stride].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(seq_len, 1, -1).to(torch.complex64)
        for s in range(0, seq_len, chunk):
            e = min(s + chunk, seq_len)
            x_c = torch.view_as_complex(x[i, s:e].to(torch.float32).reshape(e - s, n, -1, 2))
            out[i, s:e] = torch.view_as_real(x_c * freqs_i[s:e]).flatten(2).to(out.dtype)
    return out


def sdpa_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0, softmax_scale=None, q_scale=None,
                   causal=False, window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16):
    """Drop-in for wa2.flash_attention. q, k, v: [B, L, heads, head_dim]; keys past k_lens[i] are ignored."""
    assert dropout_p == 0.0 and not causal and tuple(window_size) == (-1, -1)
    out_dtype = q.dtype

    def half(t):
        return t if t.dtype in (torch.float16, torch.bfloat16) else t.to(dtype)

    q, k, v = half(q), half(k), half(v)
    q, k = q.to(v.dtype), k.to(v.dtype)
    if q_scale is not None:
        q = q * q_scale
    if q_lens is not None:
        assert int(q_lens.min()) == q.size(1), "padded queries are not supported"
    out = torch.empty_like(q)
    for i in range(q.size(0)):
        kl = k.size(1) if k_lens is None else int(k_lens[i])
        out[i:i + 1] = F.scaled_dot_product_attention(
            q[i:i + 1].transpose(1, 2), k[i:i + 1, :kl].transpose(1, 2), v[i:i + 1, :kl].transpose(1, 2),
            scale=softmax_scale).transpose(1, 2)
    return out.type(out_dtype)


RENAMES = [("to_q.", "q."), ("to_k.", "k."), ("to_v.", "v."), ("to_out.0.", "o."),
           ("add_k_proj.", "k_img."), ("add_v_proj.", "v_img."), ("norm_added_k.", "norm_k_img.")]


def rename_key(key):
    """Checkpoint name -> current code's name: blocks.N.self_attn.to_q.weight -> blocks.N.block.self_attn.q.weight.
    Names outside the blocks are the same in both."""
    m = re.match(r"(blocks\.\d+\.)(.*)", key)
    if not m:
        return key
    rest = m.group(2)
    for old, new in RENAMES:
        rest = rest.replace(old, new)
    return m.group(1) + "block." + rest


def load_transformer(path, check_only=False):
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from safetensors.torch import load_file

    with init_empty_weights():
        model = WanAnimate2Transformer3DModel.from_config(WanAnimate2Transformer3DModel.load_config(path))
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    shards = sorted(set(json.load(open(os.path.join(path, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"].values()))
    found = {}
    for shard in shards:
        with safe_open(os.path.join(path, shard), "pt") as fh:
            for k in fh.keys():
                found[rename_key(k)] = tuple(fh.get_slice(k).get_shape())
    missing, extra = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
    wrong = [k for k in expected if k in found and found[k] != expected[k]]
    if missing or extra or wrong:
        raise SystemExit(f"weights do not match: {len(missing)} missing {missing[:3]}, {len(extra)} unexpected "
                         f"{extra[:3]}, {len(wrong)} with another shape {wrong[:3]}")
    if check_only:
        return len(expected)
    state = {}
    for shard in shards:
        state.update({rename_key(k): v for k, v in load_file(os.path.join(path, shard)).items()})
    model.load_state_dict(state, strict=True, assign=True)
    del state
    return model.to(torch.bfloat16).eval()


TOKEN_CHUNK = 16384  # tokens per slice in the per-token parts of a block (16384 x 5120 floats = 0.34 GB)


def run_in_token_chunks(fn, x):
    """fn(x) computed on consecutive slices of tokens (dim 1) and joined. Only for work that treats each token
    on its own: norms, linear layers, attention from the tokens to the text and picture, the feed-forward net."""
    n = x.size(1)
    if n <= TOKEN_CHUNK:
        return fn(x)
    outs, single = None, False
    for s in range(0, n, TOKEN_CHUNK):
        part = fn(x[:, s:s + TOKEN_CHUNK])
        if outs is None:
            single = torch.is_tensor(part)
            outs = [t.new_empty((t.size(0), n) + t.shape[2:]) for t in ((part,) if single else part)]
        for o, t in zip(outs, (part,) if single else part):
            o[:, s:s + t.size(1)] = t
        del part
    return outs[0] if single else tuple(outs)


def pre_self_attention_lowmem(self, x, e):
    """wa2.AttentionBlock.pre_self_attention on slices of tokens."""
    assert e.dtype == torch.float32
    with torch.amp.autocast(device_type="cuda", dtype=torch.float32):
        e = (self.modulation + e).chunk(6, dim=1)
    assert e[0].dtype == torch.float32 and e[0].size(1) == 1, "per-token modulation is not supported"
    q, k, v = run_in_token_chunks(
        lambda xs: self.self_attn(self.norm1(xs).float() * (1 + e[1]) + e[0], method="pre_attention"), x)
    return q, k, v, e


def cross_attention_lowmem(self, x, context, context_lens, e):
    """wa2.AttentionBlock.cross_attention (attention to the text and picture, then the feed-forward net) on
    slices of tokens."""
    assert e[3].size(1) == 1, "per-token modulation is not supported"

    def part(xs):
        xs = xs + self.cross_attn(self.norm3(xs), context, context_lens)
        y = self.ffn(self.norm2(xs).float() * (1 + e[4]) + e[3])
        with torch.amp.autocast(device_type="cuda", dtype=torch.float32):
            return xs + y * e[5]

    return run_in_token_chunks(part, x)


class LowMemoryBlocks:
    """Replaces four methods of the Wan-Animate-2 blocks with versions that compute the same thing with less
    GPU memory (install() / uninstall()):
    - IncontextAttentionBlock.forward_ref and forward_gen: the same operations, but each temporary tensor is
      released as soon as it has been used (the original keeps about 7 GB of them until the block ends), the
      in-context attention inputs are filled one at a time, and the key/value cache of layers >= gpu_layers
      is kept in system RAM and copied to the GPU only while that layer runs;
    - AttentionBlock.pre_self_attention and cross_attention: run on slices of TOKEN_CHUNK tokens."""

    def __init__(self, gpu_layers):
        self.gpu_layers = gpu_layers
        self.ram_needed_gib = 0  # system RAM a segment's cache needs (set in main); checked before each segment
        self.caches = []
        me = self

        def forward_ref(blk, x_ref, index, k_cache, v_cache, context_ref, freqs_ref, grid_sizes_ref, e_ref,
                        context_lens):
            if index == 0 and me.ram_needed_gib:  # a new segment starts: does its cache fit in RAM?
                used, free = ram_gib()
                if free < me.ram_needed_gib:
                    log(f"stopping before the next segment: it needs {me.ram_needed_gib:.0f} GiB of system RAM, "
                        f"the server has {free:.1f} GiB free (this run uses {used:.1f}); saved segments are kept")
                    os._exit(RAM_GUARD_EXIT)
            q, k, v, e_ref = blk.block(x_ref, e_ref, method="pre_self_attention")
            if not any(k_cache is c for c, _ in me.caches):
                me.caches.append((k_cache, v_cache))
            q = wa2.rope_apply(q, grid_sizes_ref, freqs_ref, blk.refer_stride)
            k_rot = wa2.rope_apply(k, grid_sizes_ref, freqs_ref, blk.refer_stride)
            ref_f, ref_h, ref_w = grid_sizes_ref[0].tolist()
            xout = wa2.flash_attention(q=q, k=k_rot, v=v, k_lens=torch.tensor([ref_f * ref_h * ref_w], dtype=torch.long),
                                       window_size=blk.window_size)
            del q, k_rot
            if index >= me.gpu_layers:
                k, v = k.to("cpu"), v.to("cpu")
            k_cache[index], v_cache[index] = k, v  # keys before RoPE, as in the original
            del k, v
            y = blk.block(xout, method="post_self_attention")
            del xout
            with torch.amp.autocast(device_type="cuda", dtype=torch.float32):
                x_ref = x_ref + y * e_ref[2]
            del y
            return blk.block(x_ref, context_ref, context_lens, e_ref, method="cross_attention")

        def forward_gen(blk, x, index, k_cache, v_cache, block_mask, context, freqs, freqs_ref, grid_sizes,
                        grid_sizes_ref, origin_len, origin_area, e, context_lens):
            origin_latent_f = origin_len // 4 + 1
            origin_latent_hw = origin_area[0] * origin_area[1] // 256
            f, h, w = grid_sizes[0].tolist()
            vail_len, hw = f * h * w, h * w
            ref_f, ref_h, ref_w = grid_sizes_ref[0].tolist()
            ref_vail_len, ref_hw = ref_f * ref_h * ref_w, ref_h * ref_w

            q, k, v, e = blk.block(x, e, method="pre_self_attention")
            q = wa2.rope_apply(q, grid_sizes, freqs)
            k = wa2.rope_apply(k, grid_sizes, freqs)
            B, _, N, C = q.shape
            device, dtype = q.device, q.dtype
            target_q_len = math.ceil((origin_latent_f + 1) * origin_latent_hw / 128) * 128
            target_kv_len = target_q_len + math.ceil(origin_latent_f * origin_latent_hw / 128) * 128

            def place(dst, offset, src, frames, valid, frame_hw):
                # the original's layout: frame after frame, each frame padded to origin_latent_hw tokens
                dst[:, offset:offset + frames * origin_latent_hw].view(B, frames, origin_latent_hw, N, C)[:, :, :frame_hw] = \
                    src[:, :valid].view(B, frames, frame_hw, N, C)

            q_padding = q[:, vail_len:].clone()
            q_in = torch.zeros(B, target_q_len, N, C, device=device, dtype=dtype)
            place(q_in, 0, q, f, vail_len, hw)
            del q
            k_in = torch.zeros(B, target_kv_len, N, C, device=device, dtype=dtype)
            place(k_in, 0, k, f, vail_len, hw)
            del k
            k_ref = wa2.rope_apply(k_cache[index].to(device), grid_sizes_ref, freqs_ref, blk.refer_stride)
            place(k_in, target_q_len, k_ref, ref_f, ref_vail_len, ref_hw)
            del k_ref
            v_in = torch.zeros(B, target_kv_len, N, C, device=device, dtype=dtype)
            place(v_in, 0, v, f, vail_len, hw)
            del v
            place(v_in, target_q_len, v_cache[index].to(device), ref_f, ref_vail_len, ref_hw)
            xout = wa2.flex_attention(q=q_in, k=k_in, v=v_in, block_mask=block_mask, kernel_options=None,
                                      score_mod=wa2._get_score_mod(hw=int(origin_latent_hw), log_scale=blk.log_scale))
            del q_in, k_in, v_in
            xout = xout[:, :f * origin_latent_hw].view(B, f, origin_latent_hw, N, C)[:, :, :hw].reshape(B, f * hw, N, C)
            xout = torch.cat([xout, q_padding], dim=1)
            del q_padding
            y = blk.block(xout, method="post_self_attention")
            del xout
            with torch.amp.autocast(device_type="cuda", dtype=torch.float32):
                x = x + y * e[2]
            del y
            return blk.block(x, context, context_lens, e, method="cross_attention")

        self.patches = [(wa2.AttentionBlock, "pre_self_attention", pre_self_attention_lowmem),
                        (wa2.AttentionBlock, "cross_attention", cross_attention_lowmem),
                        (wa2.IncontextAttentionBlock, "forward_ref", forward_ref),
                        (wa2.IncontextAttentionBlock, "forward_gen", forward_gen)]
        self.originals = [(cls, name, getattr(cls, name)) for cls, name, _ in self.patches]

    def install(self):
        for cls, name, fn in self.patches:
            setattr(cls, name, fn)

    def uninstall(self):
        for cls, name, fn in self.originals:
            setattr(cls, name, fn)

    def drop(self):
        for k_cache, v_cache in self.caches:
            k_cache.clear()
            v_cache.clear()
        self.caches.clear()
        gc.collect()
        torch.cuda.empty_cache()


class LazyDrivingVideo:
    """The driving video as the pipeline prepares it ([1, 3, T, H, W], float32 in [-1, 1], on the GPU), kept as
    8-bit frames in system RAM and converted one segment at a time with the pipeline's own operations, in the
    same memory layout, so the model gets the same numbers."""

    def __init__(self, frames, height, width, device):
        self.frames, self.height, self.width, self.device = frames, height, width, device
        self.order = list(range(len(frames)))
        self.padded = False

    def __len__(self):
        return len(self.order)

    def pad_zigzag(self, n):
        """The pipeline's padding at the end of the video: its last n frames again, in reverse order."""
        real = len(self.order)
        self.order += self.order[real - n:real][::-1]
        self.padded = True

    def get(self, start, end):
        images = [pwa2.padding_resize(self.frames[i], self.height, self.width)[0] for i in self.order[start:end]]
        video = torch.tensor(np.stack(images), dtype=torch.float32)  # [T, H, W, C]
        video = video / 127.5 - 1.0
        video = video.permute(3, 0, 1, 2).unsqueeze(0).to(self.device, dtype=torch.float32)
        # The layout matters too: the VAE and CLIP pick other GPU kernels for another layout, which changes the
        # last bits of their results. Unpadded, the pipeline's video keeps the channels-last layout made by
        # permute(); its padding (torch.cat) makes it contiguous.
        return video.contiguous() if self.padded else video


LAZY_VIDEO_EDITS = [  # (the pipeline's code, its replacement): each must occur exactly once in __call__
    ("""        cond_images_np = []
        for frame in frames_np:
            img_pad, _ = padding_resize(frame, actual_h, actual_w)
            cond_images_np.append(img_pad)

        driving_video = torch.tensor(np.stack(cond_images_np), dtype=torch.float32)  # [T, H, W, C]
        driving_video = driving_video / 127.5 - 1.0  # [-1, 1]
        driving_video = driving_video.permute(3, 0, 1, 2).unsqueeze(0)  # [1, C, T, H, W]
        driving_video = driving_video.to(device, dtype=torch.float32)
""", "        driving_video = LazyDrivingVideo(frames_np, actual_h, actual_w, device)\n"),
    ("real_frame_len = driving_video.shape[2]", "real_frame_len = len(driving_video)"),
    ("""            padding_frames = driving_video[:, :, real_frame_len - num_padding : real_frame_len].flip(2)
            driving_video = torch.cat([driving_video, padding_frames], dim=2)
""", "            driving_video.pad_zigzag(num_padding)\n"),
    ("cond_pixels = driving_video[:, :, start : start + clip_len_actual].to(self.vae.dtype)",
     "cond_pixels = driving_video.get(start, start + clip_len_actual).to(self.vae.dtype)"),
    ("condition_img = driving_video[0, :, 0]", "condition_img = driving_video.get(0, 1)[0, :, 0]"),
]


def install_lazy_driving_video():
    """Replaces WanAnimate2Pipeline.__call__ with a copy of its code that uses LazyDrivingVideo; returns the
    original. Stops if the pipeline's code has changed."""
    original = WanAnimate2Pipeline.__call__
    src = inspect.getsource(original)
    for old, new in LAZY_VIDEO_EDITS:
        if src.count(old) != 1:
            raise SystemExit(f"the pipeline's code has changed; cannot apply the low-memory driving video: {old[:60]!r}")
        src = src.replace(old, new)
    namespace = dict(vars(pwa2), LazyDrivingVideo=LazyDrivingVideo)
    exec(compile(textwrap.dedent(src), f"{pwa2.__file__} (with LazyDrivingVideo)", "exec"), namespace)
    WanAnimate2Pipeline.__call__ = namespace["__call__"]
    return original


def ram_gib():
    """(system RAM this process uses, system RAM still available on the server), in GiB."""
    with open("/proc/self/status") as fh:
        rss = next(int(line.split()[1]) for line in fh if line.startswith("VmRSS:"))
    with open("/proc/meminfo") as fh:
        free = next(int(line.split()[1]) for line in fh if line.startswith("MemAvailable:"))
    return rss / 2**20, free / 2**20


def choose_gpu_layers(wanted, layers, layer_gib, frames_gib, work_gib):
    """How many layers keep their cache on the GPU: `wanted` (a negative value: as many as fit), unless the GPU
    or system RAM (both shared) cannot hold that. Leaves 2 GiB spare on the GPU next to the model's working
    memory (work_gib) and 4 GiB of RAM."""
    free_gpu = torch.cuda.mem_get_info()[0] / 2**30
    used, free_ram = ram_gib()
    most = max(0, min(layers, int((free_gpu - work_gib - 2) // layer_gib)))
    fewest = max(0, math.ceil(layers - (free_ram - frames_gib - 4) / layer_gib))
    if wanted < 0:
        wanted = most
    n = min(max(wanted, fewest), most)
    log(f"memory: GPU {free_gpu:.1f} GiB free; system RAM {free_ram:.1f} GiB free (this run uses {used:.1f}). "
        f"The cache is {layer_gib:.2f} GiB per layer: the GPU can hold {most} layers, RAM needs at least {fewest} "
        f"on the GPU; using {n} (asked for {wanted})")
    if fewest > most:
        log("warning: the cache may not fit in GPU and system RAM together")
    return n


CLIP_LEN, FIRST_NUM = 81, 1  # frames per segment and frames shared with the previous segment (pipeline defaults)


class Finished(Exception):
    """Raised once the last segment is saved: skips the pipeline's own assembly of the whole video on the GPU."""


class SegmentStore:
    """Saves the frames of each segment as soon as it is decoded (<frames_dir>/NNNN.png), and lets a later run
    continue after the last saved segment instead of starting again (install with wrap(pipe)).

    - A saved segment is not computed again: the transformer is skipped and the decoder returns the saved last
      frame, which is all the next segment uses. Random noise is still drawn for the skipped segments, so a
      continued run makes the same frames as an uninterrupted one.
    - Only the last frame of each finished segment stays on the GPU. The pipeline keeps every decoded segment
      there until the end: about 0.3 GB per segment, 8 GB for 89 s of video.
    """

    def __init__(self, frames_dir, state_dir, real_len, clip_len=CLIP_LEN, first_num=FIRST_NUM):
        assert first_num == 1, "only one shared frame between segments is supported"
        self.frames_dir, self.state_dir = frames_dir, state_dir
        self.real_len, self.clip_len, self.first_num = real_len, clip_len, first_num
        step = clip_len - first_num  # the pipeline pads the video to 1 + a multiple of this
        rest = (real_len - first_num) % step if real_len > first_num else 0
        padded = real_len + ((step - rest) if rest else 0)
        self.num_segments = (padded - first_num + step - 1) // step
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(state_dir, exist_ok=True)
        self.start()

    def path(self, k, what):
        return os.path.join(self.state_dir, f"segment_{k:03d}.{what}")

    def start(self):
        """Call before each pipeline run: finds how many segments are saved already."""
        self.segment = -1
        self.resume_from = 0
        while self.resume_from < self.num_segments and os.path.exists(self.path(self.resume_from, "done")):
            self.resume_from += 1

    def skipping(self):
        return self.segment < self.resume_from

    def first_frame(self, k):
        """Index in the whole video of segment k's first new frame (later segments repeat one frame, dropped)."""
        return 0 if k == 0 else k * (self.clip_len - self.first_num) + self.first_num

    def save(self, k, out):
        """out: decoded segment [1, 3, T, H, W] in [-1, 1], converted to 8 bits exactly as the pipeline does."""
        frames = (out[0] * 0.5 + 0.5).clamp(0, 1).float()
        frames = (frames * 255).clamp(0, 255).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        drop = 0 if k == 0 else self.first_num
        for j in range(drop, frames.shape[0]):
            g = self.first_frame(k) + j - drop
            if g < self.real_len:  # the pipeline pads the end of the video; those frames are not kept
                Image.fromarray(frames[j]).save(os.path.join(self.frames_dir, f"{g:04d}.png"), compress_level=3)
        torch.save(out[:, :, -self.first_num:].cpu(), self.path(k, "last.pt"))
        with open(self.path(k, "done.tmp"), "w") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        os.replace(self.path(k, "done.tmp"), self.path(k, "done"))

    def wrap(self, pipe, before_decode=None, after_save=None):
        forward, decode = pipe.transformer.forward, pipe._decode_vae

        def transformer_forward(*args, method, **kwargs):
            if method == "forward_ref":  # once per segment, before its denoising steps
                self.segment += 1
                if self.skipping():
                    return None
            elif method == "forward_gen" and self.skipping():
                return [torch.zeros_like(args[0][0], dtype=torch.float32)]
            return forward(*args, method=method, **kwargs)

        def decode_vae(latents, device):
            k, n_frames = self.segment, (latents.shape[1] - 1) * 4 + 1
            if self.skipping():
                last = torch.load(self.path(k, "last.pt")).to(device)
            else:
                if before_decode:
                    before_decode(k)
                out = decode(latents, device)
                assert out.shape[2] == n_frames, (tuple(out.shape), n_frames)
                self.save(k, out)
                last = out[:, :, -self.first_num:].clone()
                del out
                if after_save:
                    after_save(k)
            if k == self.num_segments - 1:
                raise Finished()
            return last.expand(-1, -1, n_frames, -1, -1)

        pipe.transformer.forward = transformer_forward
        pipe._decode_vae = decode_vae


RAM_GUARD_GIB = 5.0  # the run stops itself if the server's available RAM falls below this
RAM_GUARD_EXIT = 75  # its exit code; run_video.sh then waits for free RAM before starting again


def start_ram_guard():
    """Checks the server's available RAM every second and ends this run at once if it falls below
    RAM_GUARD_GIB. On 2026-11-24 the shared server ran out of RAM during a run (another developer's programs
    grew while this run held about 45 GiB); instead of stopping one program, Linux froze and the machine had to
    be restarted. Stopping here frees this run's RAM before that point; finished segments are kept."""
    def watch():
        while True:
            used, free = ram_gib()
            if free < RAM_GUARD_GIB:
                log(f"stopping: the server has only {free:.1f} GiB of RAM left (this run uses {used:.1f} GiB); "
                    f"saved segments are kept")
                os._exit(RAM_GUARD_EXIT)
            time.sleep(1)

    threading.Thread(target=watch, name="ram-guard", daemon=True).start()


def give_back_free_ram():
    """Returns freed memory to the system (glibc keeps it after the models are loaded and moved to the GPU)."""
    import ctypes
    before = ram_gib()[0]
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    log(f"system RAM of this run: {before:.1f} GiB, {ram_gib()[0]:.1f} GiB after returning freed memory")


def stop_me_first_if_ram_runs_out():
    """This server is shared: if system RAM runs out, Linux should stop this run, not someone else's program."""
    try:
        with open("/proc/self/oom_score_adj", "w") as fh:
            fh.write("1000")
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--driving", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--prompt-ref", default="人物动作的参考视频", help="the pipeline's default text for the driving video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="/home/user/projects/VTON-advanced/models/Wan2.2-Animate-2-14B-Distilled-Diffusers")
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=592)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--solver", default="euler")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-cache-layers", type=int, default=3,
                    help="layers whose cache stays on the GPU (about 1 GB each); the others' goes to system RAM; "
                         "-1: as many as fit (on a GPU with 80 GB or more, usually all)")
    args = ap.parse_args()
    stop_me_first_if_ram_runs_out()
    start_ram_guard()
    assert args.guidance <= 1.0, "guidance > 1 needs a negative prompt embedding; not set up here"
    import decord  # the pipeline reads the driving video with it; count its frames the same way

    vr = decord.VideoReader(args.driving)
    real_len = len(get_frame_indices(len(vr), vr.get_avg_fps(), int(len(vr) / vr.get_avg_fps() * args.fps), args.fps))
    frames_gib = real_len * np.prod(vr[0].shape) / 2**30  # the driving video's frames in RAM (8-bit)
    del vr
    _, pad = resize_by_area(np.array(load_image(args.image)), args.width * args.height, divisor=16)
    if pad["padding"]:
        raise SystemExit(f"the picture's shape does not match --width x --height ({pad}): the pipeline would add bars")
    wa2.rope_apply = rope_apply_lowmem
    wa2.flash_attention = sdpa_attention
    lowmem = LowMemoryBlocks(args.gpu_cache_layers)
    lowmem.install()
    install_lazy_driving_video()
    t0 = time.time()

    log("encoding the prompts")
    tokenizer = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(args.model, subfolder="text_encoder", torch_dtype=torch.bfloat16)
    text_encoder = text_encoder.to("cuda").eval()
    helper = types.SimpleNamespace(tokenizer=tokenizer, text_encoder=text_encoder, _execution_device=torch.device("cuda"))
    with torch.no_grad():
        embeds = {p: WanAnimate2Pipeline._get_t5_prompt_embeds(helper, p, device=torch.device("cuda"))
                  for p in [args.prompt, args.prompt_ref]}
    del helper, text_encoder
    gc.collect()
    torch.cuda.empty_cache()

    log("loading the transformer")
    transformer = load_transformer(os.path.join(args.model, "transformer"))
    transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    gc.collect()
    log("transformer weights stored in FP8; loading VAE and image encoder")
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.bfloat16)
    image_encoder = CLIPVisionModel.from_pretrained(args.model, subfolder="image_encoder", torch_dtype=torch.bfloat16)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
    pipe = WanAnimate2Pipeline(tokenizer=tokenizer, text_encoder=None, vae=vae, scheduler=scheduler,
                               image_encoder=image_encoder, transformer=transformer)
    pipe.to("cuda")
    pipe._get_t5_prompt_embeds = lambda prompt, device=None, dtype=None, max_sequence_length=512: \
        embeds[prompt if isinstance(prompt, str) else prompt[0]]
    log(f"models ready after {time.time() - t0:.0f}s; GPU memory in use {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    give_back_free_ram()
    # Cache per layer: keys and values (bf16) of one segment's driving video, (81 - 1) / 4 + 1 = 21 latent frames
    # of (height / 16) x (width / 16) tokens. Working memory measured at 592x1024: 7.3 GiB for 21 x 2368 tokens.
    tokens = ((CLIP_LEN - 1) // 4 + 1) * (args.height // 16) * (args.width // 16)
    layer_gib = 2 * tokens * transformer.config.dim * 2 / 2**30
    gpu_layers = choose_gpu_layers(args.gpu_cache_layers, transformer.config.num_layers, layer_gib, frames_gib,
                                   7.4 * tokens / (21 * 2368))

    frames_dir = os.path.splitext(args.out)[0] + "_frames"
    store = SegmentStore(frames_dir, os.path.splitext(args.out)[0] + "_segments", real_len)
    seg_t = [time.time()]

    def before_decode(k):
        lowmem.drop()
        log(f"segment {k + 1}/{store.num_segments}: decoding; peak GPU memory so far "
            f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    def after_save(k):
        used, free = ram_gib()
        log(f"segment {k + 1}/{store.num_segments} saved: frames {store.first_frame(k)}.."
            f"{min(store.first_frame(k + 1), real_len) - 1}; segment took {time.time() - seg_t[0]:.0f}s; "
            f"system RAM: this run {used:.1f} GiB, {free:.1f} GiB free")
        seg_t[0] = time.time()

    store.wrap(pipe, before_decode, after_save)
    last = [time.time()]

    def on_step(p, i, t, callback_kwargs):
        now = time.time()
        if not store.skipping():
            used, free = ram_gib()
            log(f"step {i + 1}/{args.steps} took {now - last[0]:.0f}s; "
                f"peak GPU memory so far {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB; "
                f"system RAM: this run {used:.1f} GiB, {free:.1f} GiB free")
        last[0] = now
        return callback_kwargs

    # If the GPU runs out of memory, try once more with half as many cache layers on the GPU (same result,
    # slower; more system RAM); the second try continues after the last saved segment.
    tries = [gpu_layers, gpu_layers // 2] if gpu_layers > 0 else [0]
    for attempt, gpu_layers in enumerate(tries):
        lowmem.gpu_layers = gpu_layers
        lowmem.ram_needed_gib = (transformer.config.num_layers - gpu_layers) * layer_gib + RAM_GUARD_GIB + 2
        store.start()
        if store.resume_from == store.num_segments:
            log("all segments were saved before")
            break
        t1 = seg_t[0] = time.time()
        log(f"generating {real_len} frames in {store.num_segments} segments; {store.resume_from} saved before; "
            f"the cache of {gpu_layers} layers stays on the GPU")
        try:
            with torch.no_grad():
                pipe(image=load_image(args.image), driving_video=args.driving, prompt=args.prompt,
                     prompt_ref=args.prompt_ref, height=args.height, width=args.width, clip_len=CLIP_LEN,
                     first_num=FIRST_NUM, num_inference_steps=args.steps, guidance_scale=args.guidance,
                     flow_solver=args.solver, fps=args.fps,
                     generator=torch.Generator(device="cuda").manual_seed(args.seed), callback_on_step_end=on_step)
            raise RuntimeError("the pipeline ended before the last segment")
        except Finished:
            done = store.num_segments - store.resume_from
            log(f"generated {done} segments in {time.time() - t1:.0f}s "
                f"({(time.time() - t1) / max(1, real_len * done / store.num_segments):.1f}s per frame)")
            break
        except torch.OutOfMemoryError as err:
            log(f"out of GPU memory: {str(err)[:300]}")
        lowmem.drop()
        if attempt == len(tries) - 1:
            raise SystemExit("out of GPU memory; giving up")
        log(f"retrying with the cache of {tries[attempt + 1]} layers on the GPU, without reloading the models")

    n = len([f for f in os.listdir(frames_dir) if f.endswith(".png")])
    assert n == real_len, f"{n} frames saved, {real_len} expected"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(args.fps), "-i", f"{frames_dir}/%04d.png",
                    "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", args.out], check=True)
    log(f"wrote {args.out} and {frames_dir}; total {time.time() - t0:.0f}s; "
        f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
