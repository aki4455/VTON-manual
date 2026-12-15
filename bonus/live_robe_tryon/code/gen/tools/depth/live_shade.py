"""Key 10's additions to the AI robe (live_ai.Robe with depth=True). All on the GPU, inside the robe's CUDA graph (fixed
kernel sizes; what changes from frame to frame comes in as tensors).

  - floor(): the sleeves stay on the arms. Where the network leaves out a sleeve that key 7 drew on the person's own arm
    (arms raised, side views: rare in the photos it learnt from), key 7's sleeve is kept.
  - shade(): 3D light. The robe's two layers (the trunk; the sleeves in front of it) are seen as rounded shapes: their
    sides turn away from a light that comes from above and in front, so they get darker; where a sleeve lies on the
    trunk, the trunk gets a soft shadow around it. The pattern itself is not touched: only its brightness changes.
"""
import math

import torch
import torch.nn.functional as F

SIGMAS = (2.0, 4.0, 8.0, 16.0, 32.0)  # blur sizes (pixels at a quarter of the frame's size); others are mixed from these
ARMS = ((5, 7, 9), (6, 8, 10))  # shoulder, elbow, wrist (COCO order)

# the light (x right, y down, z towards the camera): from the camera's side and a little from above, as a webcam user
# is mostly lit (screen, window behind the camera); so both sides of the robe turn darker alike, whatever the room.
# How much light comes from all sides (ambient), how far it wraps around the shapes, how strong the result is, and the
# sleeves' shadow on the trunk. (Chosen on test frames, 2026-12-07: "front light"; a light from the upper left looked
# wrong in rooms lit from the right.)
LIGHT = (0.0, -0.35, 1.0)
AMBIENT, WRAP, STRENGTH, CONTACT = 0.20, 0.20, 1.0, 0.30
TRUNK_ROUND, SLEEVE_ROUND, CONTACT_SIZE = 0.20, 0.05, 0.035  # (torso lengths: how wide the rounded rims are)
FLOOR_RADIUS = 0.13  # how far from the arm's line key 7's sleeve is kept (torso lengths)


def _kernels(device):
    out = []
    for s in SIGMAS:
        r = int(math.ceil(3 * s))
        x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        k = torch.exp(-0.5 * (x / s) ** 2)
        out.append((k / k.sum(), r))
    return out


class Shader:
    def __init__(self, device="cuda"):
        self.k = _kernels(device)
        L = torch.tensor(LIGHT, device=device)
        self.L = (L / L.norm()).view(1, 3, 1, 1)
        lz = float(self.L[0, 2])
        self.flat = AMBIENT + (1 - AMBIENT) * min(max((lz + WRAP) / (1 + WRAP), 0.0), 1.0)  # (a surface facing the camera: 1)

    def _blur1(self, x, i):
        k, r = self.k[i]
        c = x.shape[1]
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
        return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)

    def blur(self, x, sigma):
        """x blurred by sigma (a 1-element tensor, pixels): a mix of the two nearest fixed blurs (log scale)."""
        e = torch.log2(sigma.clamp(SIGMAS[0], SIGMAS[-1]))
        out = 0.0
        for i, s in enumerate(SIGMAS):
            w = (1 - (e - math.log2(s)).abs()).clamp(min=0)
            out = out + w.view(1, 1, 1, 1) * self._blur1(x, i)
        return out

    def dome(self, m, sigma):
        """A rounded height (pixels) over the coverage m: 0 at its edge, rising like a quarter circle over about 2 sigma."""
        t = ((self.blur(m, sigma) - 0.5) * 2).clamp(0, 1) * (m > 0.5)
        return torch.sqrt((1 - (1 - t) ** 2).clamp(min=0)) * (2 * sigma.view(1, 1, 1, 1))

    def light(self, hgt):
        gx = F.pad(hgt[..., :, 2:] - hgt[..., :, :-2], (1, 1, 0, 0), mode="replicate") * 0.5
        gy = F.pad(hgt[..., 2:, :] - hgt[..., :-2, :], (0, 0, 1, 1), mode="replicate") * 0.5
        n = torch.cat([-gx, -gy, torch.ones_like(gx)], 1)
        n = n * torch.rsqrt((n * n).sum(1, keepdim=True))
        d = (((n * self.L).sum(1, keepdim=True) + WRAP) / (1 + WRAP)).clamp(0, 1)
        return (AMBIENT + (1 - AMBIENT) * d) / self.flat

    def shade(self, cov_a, cov_b, tl):
        """cov_a, cov_b: the trunk's and the sleeves' coverage (1 x 1 x h x w at a quarter of the frame's size); tl: the
        torso's length (pixels at that size, 1-element tensor). The brightness factor (1: unchanged), same size."""
        sa = self.light(self.dome(cov_a, tl * TRUNK_ROUND))
        sb = self.light(self.dome(cov_b, tl * SLEEVE_ROUND))
        near = self.blur(cov_b, tl * CONTACT_SIZE)  # (the sleeves' soft shadow on the trunk)
        sa = sa * (1 - CONTACT * near * (1 - cov_b))
        s = sb * cov_b + sa * (1 - cov_b)
        return (1 + STRENGTH * (s - 1)).clamp(0.35, 1.2)


def arm_zone(j, tl, h, w):
    """1 x 1 x h x w: 1 within FLOOR_RADIUS torso lengths of the arms' lines (shoulder - elbow - wrist), 0 beyond a soft
    rim; arms whose joints are not sure count less. j: 1 x 17 x 3 (x, y as shares of the frame; score); tl: the torso's
    length as a share of the frame's height (1-element tensor); h, w: the size wanted (frame: 16:9 upright)."""
    dev = j.device
    ys = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) / h  # (shares of the height)
    xs = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) / w * (w / h)  # (in heights: distances are round)
    gy, gx = ys.view(h, 1), xs.view(1, w)
    p = torch.stack([j[0, :, 0] * (w / h), j[0, :, 1]], 1)  # (in heights)
    s = j[0, :, 2]
    r, soft = tl * FLOOR_RADIUS, tl * 0.04
    zone = torch.zeros(h, w, device=dev)
    for a, b, c in ARMS:
        for u, v, k in ((a, b, 1.0), (b, c, 1.0)):
            d = p[v] - p[u]
            n = (d * d).sum().clamp(min=1e-6)
            t = (((gx - p[u][0]) * d[0] + (gy - p[u][1]) * d[1]) / n).clamp(0, 1)
            dist = torch.sqrt((gx - p[u][0] - t * d[0]) ** 2 + (gy - p[u][1] - t * d[1]) ** 2)
            sure = ((torch.minimum(s[u], s[v]) - 0.25) / 0.15).clamp(0, 1)
            zone = torch.maximum(zone, ((r - dist) / soft + 0.5).clamp(0, 1) * sure)
    return zone[None, None]
