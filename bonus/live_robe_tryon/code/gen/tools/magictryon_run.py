"""MagicTryOn video try-on with our own inputs. This is MagicTryOn's
inference/video_tryon/predict_video_tryon_customize.py with its settings turned into arguments, and with
changes that let the 14B model run on this shared 48 GB GPU at 592x1024 and 129 frames (about 80,000 tokens)
without lowering any quality setting:

- The transformer is converted to FP8 right after loading, before the text and image encoders are loaded,
  so system RAM never holds the full BF16 model next to them.
- RoPE (the position encoding) is applied in float32, a slice of tokens at a time, in place. The authors'
  version computes in float64 (its frequency table is complex128) and holds several full-size float64 copies
  at once: about 12 GiB extra at this size, which is where the first run ran out of memory.
- The two halves of the guidance batch (negative and positive prompt) go through the transformer one after
  the other instead of together: the same computation, half the working memory. TeaCache supports this
  through its cond_flag argument (the positive half runs first and decides whether a step is skipped).
- PyTorch's expandable memory segments, against fragmentation (3.6 GiB was lost to it in the first run).

Runs in the `magictryon` conda environment.

usage: python magictryon_run.py --video person.mp4 --mask mask.mp4 --agnostic agnostic.mp4 --densepose densepose.mp4
           --cloth cloth.png --cloth-line cloth_line.png --caption "The garment is ..." --out out.mp4
"""
import argparse
import gc
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

REPO = "/home/user/projects/VTON-advanced/third_party/Magic-TryOn"
sys.path.insert(0, REPO)
os.chdir(REPO)
from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import magic_tryon.models.wan_transformer3d_tryon as wan_tryon  # noqa: E402
from magic_tryon.models import AutoencoderKLWan, CLIPModel, WanT5EncoderModel  # noqa: E402
from magic_tryon.models.cache_utils import get_teacache_coefficients  # noqa: E402
from magic_tryon.models.wan_transformer3d_tryon import WanTransformer3DModel  # noqa: E402
from magic_tryon.pipeline.pipeline_wan_tryon import WanFunInpaintPipeline  # noqa: E402
from magic_tryon.utils.fp8_optimization import (convert_model_weight_to_float8,  # noqa: E402
                                               convert_weight_dtype_wrapper)
from magic_tryon.utils.utils import (filter_kwargs, get_video_to_video_latent_tryon_full,  # noqa: E402
                                    save_videos_grid)

NEGATIVE = ("衣服质量差的，纽扣不整齐的，色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
            "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
            "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.autocast("cuda", enabled=False)
def rope_apply_inplace(x, grid_sizes, freqs, chunk=8192):
    """Same rotation as wan_tryon.rope_apply, in float32, in place on x (callers do not use x afterwards).
    Tokens past f*h*w (padding) stay unchanged, as in the original."""
    n, c = x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(seq_len, 1, -1).to(torch.complex64)
        for s in range(0, seq_len, chunk):
            e = min(s + chunk, seq_len)
            x_c = torch.view_as_complex(x[i, s:e].to(torch.float32).reshape(e - s, n, -1, 2))
            x[i, s:e] = torch.view_as_real(x_c * freqs_i[s:e]).flatten(2).to(x.dtype)
    return x


def run_guidance_halves_separately(module, steps):
    """The pipeline sends [negative, positive] as one batch of 2: x, t, clip_fea and each tensor in y have 2
    rows; context is a list of 2 text embeddings. Run the positive half first (cond_flag=True: TeaCache decides
    there whether to skip this step), then the negative half, and return both in the original order.
    Also logs each step (the pipeline's own step callback cannot be used: with any callback it fails on an
    undefined variable, prompt_embeds_2)."""
    inner = module.forward
    state = {"step": 0, "t": time.time()}

    def forward(x, t, context, seq_len, clip_fea=None, y=None, cond_flag=True):
        if x.shape[0] != 2:
            return inner(x=x, t=t, context=context, seq_len=seq_len, clip_fea=clip_fea, y=y, cond_flag=cond_flag)

        def half(k):
            return dict(x=x[k:k + 1], t=t[k:k + 1], context=list(context[k:k + 1]), seq_len=seq_len,
                        clip_fea=None if clip_fea is None else clip_fea[k:k + 1],
                        y=None if y is None else [u[k:k + 1] for u in y])

        positive = inner(**half(1), cond_flag=True)
        negative = inner(**half(0), cond_flag=False)
        state["step"] += 1
        now = time.time()
        log(f"step {state['step']}/{steps} took {now - state['t']:.0f}s; "
            f"peak GPU memory so far {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        state["t"] = now
        return torch.cat([negative, positive])

    forward.restart = lambda: state.update(step=0, t=time.time())
    module.forward = forward


wan_tryon.rope_apply = rope_apply_inplace


def stop_me_first_if_ram_runs_out():
    """This server is shared: if system RAM runs out, Linux should stop this run, not someone else's program."""
    try:
        with open("/proc/self/oom_score_adj", "w") as fh:
            fh.write("1000")
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser()
    for name in ["video", "mask", "agnostic", "densepose", "cloth", "cloth-line", "caption", "out"]:
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--model", default="/home/user/projects/VTON-advanced/models/MagicTryOn_14B_V1")
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=592)
    ap.add_argument("--frames", type=int, default=129)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--teacache", type=float, default=0.10, help="0 turns TeaCache off")
    ap.add_argument("--fallback-frames", type=int, default=81,
                    help="if the GPU runs out of memory, retry once with this many frames (0: no retry)")
    ap.add_argument("--memory", default="model_cpu_offload_and_qfloat8",
                    choices=["model_cpu_offload_and_qfloat8", "model_cpu_offload", "sequential_cpu_offload"])
    args = ap.parse_args()
    stop_me_first_if_ram_runs_out()
    dtype, device = torch.bfloat16, "cuda"
    config = OmegaConf.load("config/wan2.1/wan_civitai.yaml")
    t0 = time.time()

    log("loading transformer")
    transformer = WanTransformer3DModel.from_pretrained(
        os.path.join(args.model, config["transformer_additional_kwargs"].get("transformer_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
        low_cpu_mem_usage=True, torch_dtype=dtype)
    if args.memory == "model_cpu_offload_and_qfloat8":
        convert_model_weight_to_float8(transformer, exclude_module_name=["modulation"])
        convert_weight_dtype_wrapper(transformer, dtype)
        gc.collect()
        log("transformer converted to FP8")

    log("loading VAE, text encoder and image encoder")
    vae = AutoencoderKLWan.from_pretrained(os.path.join(args.model, config["vae_kwargs"].get("vae_subpath", "vae")),
                                           additional_kwargs=OmegaConf.to_container(config["vae_kwargs"])).to(dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(args.model, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")))
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(args.model, config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"])).to(dtype).eval()
    clip_image_encoder = CLIPModel.from_pretrained(
        os.path.join(args.model, config["image_encoder_kwargs"].get("image_encoder_subpath", "image_encoder"))).to(dtype).eval()
    scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config["scheduler_kwargs"])))
    pipeline = WanFunInpaintPipeline(transformer=transformer, vae=vae, tokenizer=tokenizer, text_encoder=text_encoder,
                                     scheduler=scheduler, clip_image_encoder=clip_image_encoder)
    if args.memory == "sequential_cpu_offload":
        pipeline.enable_sequential_cpu_offload(device=device)
    else:
        pipeline.enable_model_cpu_offload(device=device)
    if args.teacache > 0:
        # The authors' function. Because of an `or` in it, it returns the 1.3B model's coefficients for every
        # model name, so this is exactly what their own script does for the 14B model.
        coefficients = get_teacache_coefficients(args.model)
        pipeline.transformer.enable_teacache(coefficients, args.steps, args.teacache, num_skip_start_steps=5, offload=False)
    if args.guidance > 1.0:
        run_guidance_halves_separately(pipeline.transformer, args.steps)
    log(f"models ready after {time.time() - t0:.0f}s")

    sample_size = [args.height, args.width]
    prompt = "Model is wearing " + args.caption

    def generate(frames):
        video_length = int((frames - 1) // vae.config.temporal_compression_ratio * vae.config.temporal_compression_ratio) + 1
        log(f"generating {video_length} frames at {args.width}x{args.height}, {args.steps} steps, guidance {args.guidance}")
        if hasattr(pipeline.transformer.forward, "restart"):
            pipeline.transformer.forward.restart()
        with torch.no_grad():
            input_video, masked_video, mask_video, pose_video, _, clip_image, cloth_image, cloth_line_image = \
                get_video_to_video_latent_tryon_full(args.video, args.agnostic, args.mask, args.densepose,
                                                     video_length=video_length, sample_size=sample_size, fps=args.fps,
                                                     ref_image=args.cloth, line_image_path=args.cloth_line)
            sample = pipeline(prompt, num_frames=video_length, negative_prompt=NEGATIVE, height=sample_size[0],
                              width=sample_size[1], generator=torch.Generator(device=device).manual_seed(args.seed),
                              guidance_scale=args.guidance, num_inference_steps=args.steps, video=input_video,
                              masked_video=masked_video, mask_video=mask_video, pose_video=pose_video,
                              cloth_image=cloth_image, cloth_line_image=cloth_line_image, clip_image=clip_image).videos
        return sample, video_length

    attempts = [args.frames] + ([args.fallback_frames] if 0 < args.fallback_frames < args.frames else [])
    for n, frames in enumerate(attempts):
        t1, failed = time.time(), False
        try:
            sample, video_length = generate(frames)
        except torch.cuda.OutOfMemoryError as err:
            log(f"out of GPU memory with {frames} frames: {str(err)[:400]}")
            failed = True
        if not failed:
            break
        gc.collect()
        torch.cuda.empty_cache()
        if getattr(pipeline.transformer, "teacache", None) is not None:
            pipeline.transformer.teacache.reset()
        if n == len(attempts) - 1:
            raise SystemExit("out of GPU memory; giving up")
        log(f"retrying with {attempts[n + 1]} frames, without reloading the models")
    log(f"generated in {time.time() - t1:.0f}s ({(time.time() - t1) / video_length:.1f}s per frame)")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_videos_grid(sample, args.out, fps=args.fps, rescale=False)
    frames_dir = os.path.splitext(args.out)[0] + "_frames"
    os.makedirs(frames_dir, exist_ok=True)
    for i, frame in enumerate(sample[0].permute(1, 2, 3, 0).float().numpy()):
        Image.fromarray((frame * 255).clip(0, 255).round().astype(np.uint8)).save(os.path.join(frames_dir, f"{i:04d}.png"))
    log(f"wrote {args.out} and {frames_dir}; total {time.time() - t0:.0f}s; "
        f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
