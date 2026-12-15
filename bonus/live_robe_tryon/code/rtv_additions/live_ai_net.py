"""The live AI robe's network (key 8). It learnt from the AI teacher's pictures (FASHN VTON, gen/tools/ai_teacher.py) how
the red robe sits on many different people, and does it in one quick step: from the camera picture, the parser's classes,
the joints and key 7's robe (two layers: trunk and sleeves) it says
  - how the robe must be bent (two small flow fields: trunk, sleeves),
  - where the robe is (alpha) and how light or dark it is at every place (folds, shadows, the room's light),
  - a picture of its own (g) for the places key 7's robe does not reach, and how much of it is used (1 - m),
  - a guess of the background behind the person's own clothes (bg).
The sharp pattern still comes from the photo: robe = m * gain * bent robe + (1 - m) * g.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

H, W = 512, 288  # the network's picture
GROUPS = (("background",), ("face",), ("hair", "hat", "glasses"), ("top", "dress", "scarf"), ("skirt", "pants", "belt"), ("bag", "jewelry"),
          ("arms",), ("hands",), ("legs",), ("feet",), ("torso",))
LIMBS = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16), (5, 6), (11, 12), (17, 18))  # 17, 18: middles
N_LOW = len(GROUPS) + 19 + len(LIMBS) + 2
FLOW = 40.0 / W  # the largest shift of the robe, as a share of the picture's width (times 2 in grid units)


def groups_of(p, labels):
    """The parser's 18 classes (B x 18 x h x w) joined to the network's 11 groups."""
    return torch.stack([p[:, [labels.index(n) for n in g]].sum(1) for g in GROUPS], 1)


def joint_maps(j, turn, h=H // 4, w=W // 4):
    """j: B x 17 x 3 (x, y as shares of the picture's width and height, score); turn: degrees. B x (19 + limbs + 2) x h x w."""
    b = j.shape[0]
    xy, s = j[..., :2], ((j[..., 2] - 0.2) / 0.3).clamp(0, 1)
    mid = torch.stack([(xy[:, 5] + xy[:, 6]) / 2, (xy[:, 11] + xy[:, 12]) / 2], 1)
    xy = torch.cat([xy, mid], 1)
    xy = torch.stack([xy[..., 0] * w, xy[..., 1] * h], -1)  # (no tensor from the CPU: CUDA graphs)
    s = torch.cat([s, torch.minimum(s[:, 5], s[:, 6])[:, None], torch.minimum(s[:, 11], s[:, 12])[:, None]], 1)
    gy = (torch.arange(h, device=j.device, dtype=xy.dtype) + 0.5).view(1, 1, h, 1)
    gx = (torch.arange(w, device=j.device, dtype=xy.dtype) + 0.5).view(1, 1, 1, w)
    d2 = (gx - xy[..., 0].view(b, -1, 1, 1)) ** 2 + (gy - xy[..., 1].view(b, -1, 1, 1)) ** 2
    heat = torch.exp(-d2 / (2 * 2.0 ** 2)) * s.view(b, -1, 1, 1)
    maps = [heat]
    a = torch.stack([xy[:, k] for k, _ in LIMBS], 1)
    c = torch.stack([xy[:, k] for _, k in LIMBS], 1)
    v = torch.minimum(torch.stack([s[:, k] for k, _ in LIMBS], 1), torch.stack([s[:, k] for _, k in LIMBS], 1))
    d = c - a
    n = (d ** 2).sum(-1).clamp(min=1e-4)
    px, py = gx - a[..., 0].view(b, -1, 1, 1), gy - a[..., 1].view(b, -1, 1, 1)
    t = ((px * d[..., 0].view(b, -1, 1, 1) + py * d[..., 1].view(b, -1, 1, 1)) / n.view(b, -1, 1, 1)).clamp(0, 1)
    d2 = (px - t * d[..., 0].view(b, -1, 1, 1)) ** 2 + (py - t * d[..., 1].view(b, -1, 1, 1)) ** 2
    maps.append(torch.exp(-d2 / (2 * 1.6 ** 2)) * v.view(b, -1, 1, 1))
    r = torch.deg2rad(turn.to(xy.dtype)).view(b, 1, 1, 1).expand(b, 1, h, w)
    maps += [torch.cos(r), torch.sin(r)]
    return torch.cat(maps, 1)


def warp(x, flow, mode="bilinear"):
    """x: B x C x h x w; flow: B x 2 x h' x w' (where to look: shares of the picture, -1..1 grid units)."""
    b, _, h, w = x.shape
    if flow.shape[-2:] != (h, w):
        flow = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
    ys = (torch.arange(h, device=x.device, dtype=flow.dtype) * 2 + 1) / h - 1
    xs = (torch.arange(w, device=x.device, dtype=flow.dtype) * 2 + 1) / w - 1
    base = torch.stack([xs.view(1, w).expand(h, w), ys.view(h, 1).expand(h, w)], -1)[None]
    return F.grid_sample(x, (base + flow.permute(0, 2, 3, 1)).to(x.dtype), mode=mode, padding_mode="zeros", align_corners=False)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, 1, 1)
        self.n2, self.c2 = nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, 1, 1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x):
        return x + self.c2(F.silu(self.n2(self.c1(F.silu(self.n1(x))))))


class Attention(nn.Module):
    def __init__(self, c, heads, h, w):
        super().__init__()
        self.heads, self.n1, self.n2 = heads, nn.LayerNorm(c), nn.LayerNorm(c)
        self.qkv, self.out = nn.Linear(c, 3 * c), nn.Linear(c, c)
        self.mlp = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.pos = nn.Parameter(torch.zeros(1, h * w, c))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.mlp[2].weight)

    def forward(self, x):
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2) + self.pos
        q, k, v = self.qkv(self.n1(t)).reshape(b, h * w, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        a = torch.matmul(q, k.transpose(2, 3)) * ((c // self.heads) ** -0.5)
        t = t + self.out(torch.matmul(a.softmax(-1), v).transpose(1, 2).reshape(b, h * w, c))
        t = t + self.mlp(self.n2(t))
        return t.transpose(1, 2).reshape(b, c, h, w)


def stack(c, n):
    return nn.Sequential(*[Block(c) for _ in range(n)])


class Net(nn.Module):
    def __init__(self, c=(48, 96, 192, 320, 448), n_in=11):
        super().__init__()
        c0, c1, c2, c3, c4 = c
        self.i0, self.e0 = nn.Conv2d(n_in, c0, 5, 2, 2), stack(c0, 1)
        self.low = nn.Conv2d(N_LOW, c1, 3, 1, 1)
        self.i1, self.m1, self.e1 = nn.Conv2d(c0, c1, 3, 2, 1), nn.Conv2d(2 * c1, c1, 1), stack(c1, 2)
        self.i2, self.e2 = nn.Conv2d(c1, c2, 3, 2, 1), stack(c2, 2)
        self.i3, self.e3 = nn.Conv2d(c2, c3, 3, 2, 1), stack(c3, 3)
        self.i4 = nn.Conv2d(c3, c4, 3, 2, 1)
        self.e4 = nn.Sequential(Block(c4), Attention(c4, 8, H // 32, W // 32), Block(c4), Attention(c4, 8, H // 32, W // 32), Block(c4))
        self.u3, self.d3 = nn.Conv2d(c4 + c3, c3, 3, 1, 1), stack(c3, 2)
        self.u2, self.d2 = nn.Conv2d(c3 + c2, c2, 3, 1, 1), stack(c2, 2)
        self.u1, self.d1 = nn.Conv2d(c2 + c1, c1, 3, 1, 1), stack(c1, 2)
        self.flow = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, 4, 3, 1, 1))
        self.tone = nn.Sequential(nn.Linear(c4, 64), nn.SiLU(), nn.Linear(64, 3))
        self.w0 = nn.Conv2d(8, c0, 5, 2, 2)  # the bent robe
        self.u0, self.d0 = nn.Conv2d(c1 + 2 * c0, c0, 3, 1, 1), stack(c0, 3)
        self.head = nn.Sequential(nn.GroupNorm(8, c0), nn.SiLU(), nn.Conv2d(c0, 64, 3, 1, 1), nn.PixelShuffle(2))
        self.out = nn.Conv2d(16 + 8, 7, 3, 1, 1)  # alpha, g 3, bg 3
        self.coarse = nn.Sequential(nn.GroupNorm(8, c0), nn.SiLU(), nn.Conv2d(c0, 2 * c0, 3, 2, 1), nn.SiLU(), nn.Conv2d(2 * c0, 3, 3, 1, 1))  # sleeves on top, m, gain
        for m in (self.flow[2], self.tone[2], self.out, self.coarse[4]):
            nn.init.normal_(m.weight, std=1e-3)
            nn.init.zeros_(m.bias)

    def forward(self, x, low):
        """x: B x 11 x 512 x 288 (camera rgb, trunk layer rgb alpha, sleeve layer rgb alpha; colours times alpha, all 0..1);
        low: B x N_LOW x 128 x 72. Returns flow (B x 4 x 128 x 72: trunk, sleeves; grid units), tone (B x 3), coarse
        (B x 3 x 128 x 72, raw), out (B x 7 x 512 x 288, raw), the bent layers."""
        f0 = self.e0(self.i0(x * 2 - 1))
        f1 = self.e1(self.m1(torch.cat([self.i1(f0), self.low(low)], 1)))
        f2 = self.e2(self.i2(f1))
        f3 = self.e3(self.i3(f2))
        f4 = self.e4(self.i4(f3))
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode="nearest")
        y = self.d3(self.u3(torch.cat([up(f4), f3], 1)))
        y = self.d2(self.u2(torch.cat([up(y), f2], 1)))
        y = self.d1(self.u1(torch.cat([up(y), f1], 1)))
        flow = torch.tanh(self.flow(y)) * (2 * FLOW)
        flow = flow * flow.new_tensor([1.0, W / H, 1.0, W / H]).view(1, 4, 1, 1)
        a, b = warp(x[:, 3:7], flow[:, :2]), warp(x[:, 7:11], flow[:, 2:])
        ab = torch.cat([a, b], 1)
        y = self.d0(self.u0(torch.cat([up(y), f0, self.w0(ab * 2 - 1)], 1)))
        return flow, self.tone(f4.mean((2, 3))), self.coarse(y), self.out(torch.cat([self.head(y), ab], 1)), ab


def _box(x, k):
    """The k x k box average of F.avg_pool2d(x, k, 1, k // 2) in two passes (the same numbers; at the frame's size 3.4
    times quicker)."""
    x = F.avg_pool2d(x, (k, 1), 1, (k // 2, 0))
    return F.avg_pool2d(x, (1, k), 1, (0, k // 2))


def assemble(flow, tone, coarse, out, ab):
    """The parts of the result (all at the size of out and ab): a dict. The light (gain) and the mixing (m) are coarse: they
    cannot touch single ornaments."""
    a, b = ab[:, :4], ab[:, 4:]
    c = F.interpolate(coarse, size=ab.shape[-2:], mode="bilinear", align_corners=False)
    wb = b[:, 3:4]  # (the sleeve layer always lies on the trunk layer; c's first channel is not used)
    rgb = b[:, :3] + a[:, :3] * (1 - wb)  # (colours times alpha)
    cov = (wb + a[:, 3:4] * (1 - wb)).clamp(0, 1)
    # just outside its edge the bent robe goes on with the colours at the edge (the outline is the network's)
    k = 2 * (ab.shape[-2] // 64) + 1
    near = _box(_box(torch.cat([rgb, cov], 1), k), k)
    soft = near[:, 3:4]
    ext = near[:, :3] / soft.clamp(min=0.02)
    bent = rgb + ext * (1 - cov)
    reach = torch.maximum(cov, (soft * 6).clamp(0, 1))
    gain = torch.exp(torch.tanh(c[:, 2:3]) * 0.9 + torch.tanh(tone)[:, :, None, None] * 0.3)
    m = torch.sigmoid(c[:, 1:2] + 2.0) * reach
    g = torch.sigmoid(out[:, 1:4])
    alpha = torch.sigmoid(out[:, :1] + 1.5 * (2 * cov - 1))
    robe = m * (bent * gain) + (1 - m) * g
    return dict(cov=cov, bent=bent, gain=gain, m=m, g=g, alpha=alpha, robe=robe, bg=torch.sigmoid(out[:, 4:7]))
