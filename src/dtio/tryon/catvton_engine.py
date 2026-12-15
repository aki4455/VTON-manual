"""Engine B: CatVTON (diffusion try-on), released weights, no training.

CatVTON (Chong et al., ICLR 2025) is a Stable Diffusion 1.5 inpainting UNet with the text
cross-attention removed: the person (with the try-on area masked) and the garment photo are
joined into one image, and only the self-attention layers were fine-tuned (49.6M parameters).
We use the authors' inference code (third_party/catvton_space, CC BY-NC-SA 4.0) unchanged;
this file only loads the weights from local folders and wraps it in our try_on() interface.

Two weight sets:
  'vitonhd' -- vitonhd-16k-512: trained on VITON-HD at 384x512 (our benchmark resolution)
  'mix'     -- mix-48k-1024: trained on VITON-HD + DressCode + DeepFashion at 768x1024
"""
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter

from .. import paths

_FOLDERS = {"vitonhd": "vitonhd-16k-512", "mix": "mix-48k-1024"}


class CatVTONEngine:
    name = "catvton"

    def __init__(self, version="vitonhd", size=(384, 512), steps=20, guidance=2.5,
                 dtype=torch.bfloat16, device="cuda", repaint=True):
        if str(paths.CATVTON_CODE) not in sys.path:
            sys.path.insert(0, str(paths.CATVTON_CODE))
        from accelerate import load_checkpoint_in_model
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from model.attn_processor import SkipAttnProcessor
        from model.pipeline import CatVTONPipeline
        from model.utils import get_trainable_module, init_adapter

        self.version, self.size, self.steps, self.guidance = version, tuple(size), steps, guidance
        self.repaint = repaint
        # Build the authors' pipeline object, but load every part from our local copies
        # (their constructor would download from the Hub).
        p = CatVTONPipeline.__new__(CatVTONPipeline)
        p.device, p.weight_dtype, p.skip_safety_check = device, dtype, True
        p.noise_scheduler = DDIMScheduler.from_pretrained(paths.SD_INPAINT, subfolder="scheduler")
        p.vae = AutoencoderKL.from_pretrained(paths.SD_VAE).to(device, dtype=dtype)
        p.unet = UNet2DConditionModel.from_pretrained(paths.SD_INPAINT, subfolder="unet",
                                                      variant="fp16").to(device, dtype=dtype)
        init_adapter(p.unet, cross_attn_cls=SkipAttnProcessor)     # drop the text cross-attention
        p.attn_modules = get_trainable_module(p.unet, "attention")
        load_checkpoint_in_model(p.attn_modules, str(paths.CATVTON_WEIGHTS / _FOLDERS[version] / "attention"))
        torch.backends.cuda.matmul.allow_tf32 = True
        self.pipe = p
        self.device = device
        self.last = {}

    @torch.no_grad()
    def try_on(self, person, mask, garment, garment_mask=None, steps=None, seed=0, **_):
        """Returns the try-on image at the person's input size."""
        from utils import resize_and_padding    # CatVTON's helper (white padding to the frame)

        W, H = self.size
        in_size = person.size
        person_s = person.convert("RGB").resize((W, H), Image.LANCZOS)
        m_bin = (np.asarray(mask.convert("L").resize((W, H), Image.NEAREST)) > 127).astype(np.uint8) * 255
        garment_s = resize_and_padding(garment.convert("RGB"), (W, H))
        # as in the CatVTON demo the mask edge is softened (blur radius 9, the pipeline binarises it at 0.5);
        # we grow it first by 4 px so the softened mask still covers all of our mask
        grown = cv2.dilate(m_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        mask_pipe = Image.fromarray(grown).filter(ImageFilter.GaussianBlur(9))

        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = self.pipe(image=person_s, condition_image=garment_s, mask=mask_pipe,
                        num_inference_steps=int(steps or self.steps), guidance_scale=self.guidance,
                        height=H, width=W, generator=gen)[0]
        torch.cuda.synchronize()
        self.last = {"seconds": time.perf_counter() - t0,
                     "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30}
        self.last_raw = out
        if self.repaint:   # keep the original pixels outside our mask, with a soft 2-px seam outside it
            m = m_bin.astype(np.float32) / 255.0
            a = np.maximum(m, cv2.GaussianBlur(m, (0, 0), 2.0 * W / 384))[..., None]
            out = Image.fromarray((np.asarray(out, np.float32) * a
                                   + np.asarray(person_s, np.float32) * (1 - a)).round().astype(np.uint8))
        if out.size != in_size:
            out = out.resize(in_size, Image.LANCZOS)
        return out
