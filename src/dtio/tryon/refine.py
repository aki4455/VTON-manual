"""Engine C, designed and trained in this project: the classical warp, then a U-Net that repairs it.

The classical engine (classical.py) puts the garment in the right place, but it cannot draw what it does not
have: arms come out flat, there are no folds or shadows, and the edges are hard. Engine C keeps that geometry
and learns the rest. The network (RefineUNet, written here, trained from scratch, no pretrained weights) gets,
at 384x512:
    the person with the try-on area greyed out ........ 3 channels
    the classical engine's result ..................... 3
    the classical engine's warped garment + its alpha . 3 + 1
    the try-on mask ................................... 1
    the body points as a stick figure ................. 3
and predicts a picture (3) and a blend weight (1). Inside the mask the result is
    weight * warped garment + (1 - weight) * predicted picture
(so it can copy the garment's print exactly where the warp is right), outside the mask the original pixels
are kept. Training: scripts/12_prepare_refine_data.py and 13_train_refine.py, on the 1,732 VITON-HD
test-split people that are NOT in our 300-person benchmark.
"""
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .. import masks, paths
from .. import pose as P
from .classical import ClassicalEngine

SIZE = (384, 512)                                    # width, height: the benchmark size
WEIGHTS_DIR = paths.MODELS / "refine"
IN_CH = 14

# the stick figure: the same colour for the left and right limb, so a mirrored picture is still valid
LIMBS = [(("neck", "nose"), (255, 255, 255)),
         (("neck", "r_shoulder"), (255, 0, 0)), (("neck", "l_shoulder"), (255, 0, 0)),
         (("r_shoulder", "r_elbow"), (0, 255, 0)), (("l_shoulder", "l_elbow"), (0, 255, 0)),
         (("r_elbow", "r_wrist"), (0, 0, 255)), (("l_elbow", "l_wrist"), (0, 0, 255)),
         (("neck", "mid_hip"), (255, 255, 0)),
         (("mid_hip", "r_hip"), (255, 0, 255)), (("mid_hip", "l_hip"), (255, 0, 255))]


def skeleton(kp, w=SIZE[0], h=SIZE[1]):
    """The body points drawn as a coloured stick figure: the network's pose input."""
    img = np.zeros((h, w, 3), np.uint8)
    t = max(2, int(round(0.012 * (w + h))))
    for (a, b), c in LIMBS:
        if P.ok(kp, a) and P.ok(kp, b):
            pa, pb = P.xy(kp, a), P.xy(kp, b)
            cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), c, t, cv2.LINE_AA)
    return img


# ---------------- the network ----------------

def _norm(c):
    return nn.GroupNorm(8, c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1, self.c1 = _norm(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _norm(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class RefineUNet(nn.Module):
    """An encoder-decoder with skip connections (the U-Net idea of Ronneberger et al. 2015), written for this
    project: 5 levels (384x512 down to 24x32), residual blocks, about 21 million parameters."""

    def __init__(self, cin=IN_CH, ch=(64, 128, 256, 384, 512)):
        super().__init__()
        self.stem = nn.Conv2d(cin, ch[0], 3, padding=1)
        self.enc, self.down = nn.ModuleList(), nn.ModuleList()
        prev = ch[0]
        for c in ch[:-1]:
            self.enc.append(ResBlock(prev, c))
            self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
            prev = c
        self.mid = nn.Sequential(ResBlock(prev, ch[-1]), ResBlock(ch[-1], ch[-1]))
        self.dec = nn.ModuleList()
        prev = ch[-1]
        for c in reversed(ch[:-1]):
            self.dec.append(ResBlock(prev + c, c))
            prev = c
        self.head = nn.Sequential(_norm(prev), nn.SiLU(), nn.Conv2d(prev, 4, 3, padding=1))

    def forward(self, x):
        h = self.stem(x)
        skips = []
        for enc, down in zip(self.enc, self.down):
            h = enc(h)
            skips.append(h)
            h = down(h)
        h = self.mid(h)
        for dec in self.dec:
            s = skips.pop()
            h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = dec(torch.cat([h, s], 1))
        return self.head(h)


def compose(out, warp, walpha, mask, person):
    """Network output -> final picture (all tensors in [-1, 1], N x C x H x W)."""
    rgb = torch.tanh(out[:, :3])
    a = torch.sigmoid(out[:, 3:4]) * walpha              # it may only copy where the warp has garment
    comp = a * warp + (1 - a) * rgb
    return mask * comp + (1 - mask) * person, a


def make_input(person, classical, warp, walpha, mask, skel):
    """uint8 tensors (N x C x H x W) -> the network input in [-1, 1] plus the pieces compose() needs."""
    f = lambda t: t.float() / 127.5 - 1.0          # noqa: E731
    m = (mask.float() / 255.0 > 0.5).float()
    p, c, w = f(person), f(classical), f(warp)
    wa = walpha.float() / 255.0
    agn = p * (1 - m)                                 # the grey of grey_out() is 0 in [-1, 1]
    x = torch.cat([agn, c, w, wa, m, f(skel)], 1)
    return x, w, wa, m, p


# ---------------- the measures used in training (scripts/13_train_refine.py) ----------------

def gauss_window(size=11, sigma=1.5, device="cpu"):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return g[:, None] @ g[None, :]


def ssim_map(x, y, win=None):
    """SSIM (Wang et al. 2004) per pixel, pictures in [-1, 1] -> map in N x 1 x H x W."""
    win = gauss_window(device=x.device) if win is None else win
    x, y = (x + 1) / 2, (y + 1) / 2
    c = x.shape[1]
    w = win.expand(c, 1, *win.shape)
    pad = win.shape[-1] // 2
    mu_x, mu_y = F.conv2d(x, w, padding=pad, groups=c), F.conv2d(y, w, padding=pad, groups=c)
    sxx = F.conv2d(x * x, w, padding=pad, groups=c) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=pad, groups=c) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.mean(1, keepdim=True)


def masked_mean(v, m):
    return (v * m).sum() / (m.sum() * v.shape[1] + 1e-6)


# ---------------- the engine ----------------

class RefineEngine:
    """Same interface as the other engines: try_on(person, mask, garment, garment_mask, **hints)."""
    name = "refine"

    def __init__(self, weights="refine_unet_B.pt", device=None):
        """weights: a file in models/refine/; the default is the final model (the end of training stage 2)."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = RefineUNet().to(self.device).eval()
        state = torch.load(WEIGHTS_DIR / weights, map_location=self.device, weights_only=True)
        self.net.load_state_dict(state["model"] if "model" in state else state)
        self.classical = ClassicalEngine()
        self.last = {}

    @torch.inference_mode()
    def refine(self, person, mask, classical_out, warp_rgb, warp_alpha, kp):
        """All inputs at the same size; works at 384x512 and returns a PIL image of the person's size."""
        W0, H0 = person.size
        rs = lambda im, mode=Image.BILINEAR: np.asarray(im.resize(SIZE, mode))          # noqa: E731
        skel = skeleton(_scale_xy(kp, SIZE[0] / W0, SIZE[1] / H0))
        t = lambda a: torch.from_numpy(np.array(a)).to(self.device)                    # noqa: E731  (a writable copy)
        chw = lambda a: t(a).permute(2, 0, 1)[None] if a.ndim == 3 else t(a)[None, None]  # noqa: E731
        x, w, wa, m, p = make_input(chw(rs(person.convert("RGB"))), chw(rs(classical_out.convert("RGB"))),
                                    chw(rs(Image.fromarray(warp_rgb))),
                                    chw(rs(Image.fromarray(warp_alpha))),
                                    chw(rs(mask.convert("L"), Image.NEAREST)), chw(skel))
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            out = self.net(x)
        y, _ = compose(out.float(), w, wa, m, p)
        y = ((y[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
        res = Image.fromarray(y)
        if res.size != (W0, H0):                     # back to the photo's size; keep the original outside the mask
            res = res.resize((W0, H0), Image.BICUBIC)
            mm = np.asarray(mask.convert("L").resize((W0, H0), Image.NEAREST)) > 127
            res = Image.fromarray(np.where(mm[..., None], np.asarray(res), np.asarray(person.convert("RGB"))))
        return res

    def try_on(self, person, mask, garment, garment_mask, kp=None, keep=None, **hints):
        """hints as for the classical engine. keep (demo only): the person's real arms, put back on top where
        no sleeve covers them, as the classical engine does."""
        t0 = time.perf_counter()
        src = person if keep is not None else Image.fromarray(masks.grey_out(person, mask))   # as in training
        cl = self.classical.try_on(src, mask, garment, garment_mask, kp=kp, keep=keep, **hints)
        t1 = time.perf_counter()
        L = self.classical.last
        out = self.refine(person, mask, cl, L["warp_rgb"], L["warp_alpha"], kp)
        if keep is not None:
            k = np.asarray(keep, np.float32) * (1 - (L["sleeve_alpha"] > 0.5))
            k = cv2.GaussianBlur(k, (0, 0), 1.0)[..., None]
            out = Image.fromarray((np.asarray(out, np.float32) * (1 - k) + np.asarray(person.convert("RGB"),
                                   np.float32) * k).round().astype(np.uint8))
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.last = {"seconds": time.perf_counter() - t0, "seconds_classical": t1 - t0,
                     "seconds_network": time.perf_counter() - t1}
        return out


def _scale_xy(kp, sx, sy):
    """Keypoints for a picture resized by sx (width) and sy (height); hand point lists are scaled too."""
    return {k: ([(x * sx, y * sy) for x, y in v] if k.endswith("_hand") else (v[0] * sx, v[1] * sy, v[2]))
            for k, v in kp.items()}
