"""Trains a live AI garment (key 8 and after, RTV/live_ai_net.py) on the AI teacher's pictures (tools/ai_teacher.py,
tools/ai_prep.py).

    cd gen && ~/miniconda3/envs/rtv/bin/python -u tools/key8_train.py <name> [--garment red_robe] [--hours 6] [--batch 6]
        [--from <checkpoint>] [--steps N] [--turns 1,1.5,2.5,2] [--keep N]
writes out/key8/<name>/: last.pt (with the averaged weights), val_<step>.jpg (people not in the training), log.txt;
with --keep N also ema_<step>.pt every N steps (the averaged weights then, to pick the best step afterwards)
A new garment: --from the red robe's network (RTV/assets/ai_robe/net.pt): it already knows people, light and cloth.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "3")
import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "RTV"))
import live_ai_net as N
from live_parser import LABELS

sys.path.insert(0, os.path.join(ROOT, "gen", "tools"))
import garment_spec  # noqa: E402

D = os.path.join(ROOT, "data", "train_people", "prep")  # (the red robe's; main() sets the garment's)
COLOUR_MIN = 0.70  # the AI's garment has its colours (the red robe: share of red; others: garment_spec.colour_match)
SIZE_MIN = 0.10  # the AI's garment's share of the picture (a top is smaller than a robe: people seen from far away stay)
# A print (a big picture or pattern on the garment, not its cloth's colour) is left out of the light's and the mixing's
# losses, the light must stay flat over it, and the mixing must keep the cut-out's print. Without it (2026-12-05, a
# sweater with a big bow print): the AI teacher draws the print a little elsewhere on every person, so the cheapest
# answer was to switch the print off (a dark smudge with bright edges). The red robe's small ornaments never did that
# (its network n3 was trained without this): off for it.
PRINTS = False
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
H, W = N.H, N.W


def held_out(i):
    # (a person cut from a stock video, mx<clip>_<frame>: the whole clip is held out or not, so no test picture has a
    # near twin, the same person in the same place a moment later, in the training; other people as before)
    k = i.split("_")[0] if i.startswith("mx") else i
    return int(hashlib.md5(k.encode()).hexdigest(), 16) % 25 == 0


def turn_weights(turns, w):
    """--turns: how often each training picture is shown, by its turn: w = (facing under 30°, half-turned 30-59°,
    side 60-119°, back 120° and more)."""
    a = np.abs((np.asarray(turns, dtype=np.float64) + 180) % 360 - 180)
    return np.select([a < 30, a < 60, a < 120], w[:3], w[3])


class Data:
    """All prepared pictures in memory (uint8). Good ones only (check: overlap, joints moved, background, red, size)."""

    def __init__(self, want, limit=10 ** 6):
        self.want, self.limit, self.ids, self.im, self.p, self.arms, self.j, self.turn, self.tl, self.seen = want, limit, [], [], [], [], [], [], [], set()
        self.dropped = 0
        self.refresh()

    def refresh(self):
        for f in sorted(glob.glob(os.path.join(D, "*.npz"))):
            i = os.path.basename(f)[:-4]
            if ".part" in i or i in self.seen or not self.want(i) or len(self.ids) >= self.limit:
                continue
            self.seen.add(i)
            try:
                z = np.load(f)
                iou, move, bg, red, size = z["check"][:5]
                if iou < 0.62 or move > 0.30 or bg > 45 or red < COLOUR_MIN or size < SIZE_MIN:
                    self.dropped += 1
                    continue
                im = np.concatenate([z["cam"][..., ::-1], z["ai"][..., ::-1], z["a"][..., [2, 1, 0, 3]], z["b"][..., [2, 1, 0, 3]],
                                     z["alpha"][..., None], z["top"][..., None], z["top_ai"][..., None], z["hide"][..., None]], 2)
                self.im.append(torch.from_numpy(im.transpose(2, 0, 1).copy()))
                self.p.append(torch.from_numpy(z["p"]))
                q = z["p_ai"]
                self.arms.append(torch.from_numpy(q[LABELS.index("arms")][None].copy()))
                self.j.append(torch.from_numpy(z["joints"][:17].astype(np.float32)) / torch.tensor([576.0, 1024.0, 1.0]))
                self.turn.append(float(z["turn"]))
                self.tl.append(float(z["tl"]) / 1024)
                self.ids.append(i)
            except Exception as e:
                print("not read:", f, type(e).__name__, e, flush=True)

    def batch(self, idx, jpeg=False):
        g = lambda v: torch.stack([v[k] for k in idx]).cuda(non_blocking=True)
        im = torch.stack([self.im[k] for k in idx])
        if jpeg:  # a webcam's (or the tunnel's) compression
            for k in range(len(idx)):
                if np.random.rand() < 0.5:
                    c = cv2.imencode(".jpg", im[k, :3].permute(1, 2, 0).numpy(), [1, int(np.random.randint(30, 90))])[1]
                    im[k, :3] = torch.from_numpy(cv2.imdecode(c, 1)).permute(2, 0, 1)
        return dict(im=im.cuda(non_blocking=True).float() / 255, p=g(self.p).float() / 255, arms=g(self.arms).float() / 255, j=g(self.j),
                    turn=torch.tensor([self.turn[k] for k in idx]).cuda(), tl=torch.tensor([self.tl[k] for k in idx]).cuda())


def affine(b, scale, shift, rot, flip=None):
    """Random affine maps (output place -> input place, grid units), B x 2 x 3, and the forward maps for points."""
    s = torch.exp(torch.empty(b, device="cuda").uniform_(-1, 1) * math.log(1 + scale))
    r = torch.empty(b, device="cuda").uniform_(-1, 1) * math.radians(rot)
    tx, ty = torch.empty(b, device="cuda").uniform_(-1, 1) * shift, torch.empty(b, device="cuda").uniform_(-1, 1) * shift * W / H
    f = torch.ones(b, device="cuda") if flip is None else flip
    asp = H / W
    c, n = torch.cos(r), torch.sin(r)
    # place in the picture (x in units of half the width, y in half the height): x' = s R (f x) + t, with the aspect in R
    m = torch.zeros(b, 3, 3, device="cuda")
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = s * c * f, -s * n * asp, tx * 2
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = s * n * f / asp, s * c, ty * 2
    m[:, 2, 2] = 1
    return torch.linalg.inv(m)[:, :2], m[:, :2]


def move(x, theta, pad="zeros", extra=None):
    g = F.affine_grid(theta, (x.shape[0], 1, x.shape[2], x.shape[3]), align_corners=False)
    if extra is not None:
        g = g + F.interpolate(extra, size=x.shape[2:], mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
    return F.grid_sample(x, g, mode="bilinear", padding_mode=pad, align_corners=False)


def augment(s, train=True, pairs=False):
    """What the network gets and what it must reach, from a raw batch. pairs: every picture twice (first and second half of
    the batch), with the same place and light, but another noise, other joints and another place of the drawn robe: the
    result must be the same (it must not flicker)."""
    im, p, arms, j, turn, tl = s["im"], s["p"], s["arms"], s["j"].clone(), s["turn"].clone(), s["tl"].clone()
    b = im.shape[0]
    cam, ai, a, bb = im[:, :3], im[:, 3:6], im[:, 6:10].clone(), im[:, 10:14].clone()
    a[:, :3] *= a[:, 3:]
    bb[:, :3] *= bb[:, 3:]
    masks = im[:, 14:18]
    if train:
        flip = torch.where(torch.rand(b, device="cuda") < 0.5, -1.0, 1.0)
        th, fw = affine(b, 0.22, 0.08, 6.0, flip)
        both = move(torch.cat([cam, ai], 1), th, "border")
        cam, ai = both[:, :3], both[:, 3:]
        lay = move(torch.cat([a, bb, masks], 1), th, "zeros")
        a, bb, masks = lay[:, :4], lay[:, 4:8], lay[:, 8:]
        p, arms = move(p, th, "border"), move(arms, th, "zeros")
        xy = j[..., :2] * 2 - 1
        xy = torch.einsum("bij,bkj->bki", fw[:, :, :2], xy) + fw[:, None, :, 2]
        j = torch.cat([(xy + 1) / 2, j[..., 2:]], 2)
        sw = j[:, SWAP]
        j = torch.where((flip < 0).view(b, 1, 1), sw, j)
        turn = turn * flip
        tl = tl * torch.sqrt(torch.abs(torch.linalg.det(fw[:, :, :2])))
    u = lambda lo, hi, n=1: torch.empty(b, n, 1, 1, device="cuda").uniform_(lo, hi)
    if train:  # light of the room (camera and target together)
        ga, br, ch, sat = torch.exp(u(-0.28, 0.28)), torch.exp(u(-0.95, 0.25)), torch.exp(u(-0.12, 0.12, 3)), u(0.65, 1.2)

        def light(x):
            x = x.clamp(1e-3, 1) ** ga * br * ch
            m = (x * x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
            return (m + (x - m) * sat).clamp(0, 1)

        cam, ai = light(cam), light(ai)
    if pairs:
        two = lambda t: torch.cat([t, t])
        cam, ai, a, bb, masks, p, arms, j, turn, tl = (two(t) for t in (cam, ai, a, bb, masks, p, arms, j, turn, tl))
        b *= 2
    a0, b0 = a, bb
    top, top_ai, hide = masks[:, 1:2], masks[:, 2:3], masks[:, 3:4]
    if train:
        # the drawn robe is not where it should be: the network must look at the person, not trust it
        hard = (torch.rand(b, device="cuda") < 0.75).float()
        one = lambda sc, sh, ro: (lambda t: t * hard.view(b, 1, 1) + torch.eye(2, 3, device="cuda")[None] * (1 - hard.view(b, 1, 1)))(affine(b, sc, sh, ro)[0])
        wob = torch.randn(b, 2, 7, 4, device="cuda") * torch.tensor([0.030, 0.016], device="cuda").view(1, 2, 1, 1) * hard.view(b, 1, 1, 1)
        t = one(0.09, 0.018, 2.5)
        a, bb = move(a, t, "zeros", wob), move(bb, t, "zeros", wob)
        bb = move(bb, one(0.05, 0.010, 2.0), "zeros", torch.randn(b, 2, 9, 5, device="cuda") * 0.012 * hard.view(b, 1, 1, 1))
        u = lambda lo, hi, n=1: torch.empty(b, n, 1, 1, device="cuda").uniform_(lo, hi)
        # the camera: blur, noise
        if torch.rand(1).item() < 0.5:
            f = 1 / float(torch.empty(1).uniform_(1.0, 2.2))
            lowr = F.interpolate(cam, scale_factor=f, mode="bilinear", align_corners=False, antialias=True)
            cam_ = F.interpolate(lowr, size=(H, W), mode="bilinear", align_corners=False)
            k = (torch.rand(b, 1, 1, 1, device="cuda") < 0.6).float()
            cam = cam_ * k + cam * (1 - k)
        cam = (cam + torch.randn_like(cam) * u(0, 0.035)).clamp(0, 1)
        # parser and joints are not exact
        p = move(p, affine(b, 0.012, 0.006, 0.5)[0], "border") ** u(0.8, 1.3)
        p = p / p.sum(1, keepdim=True).clamp(min=1e-3)
        j = j.clone()
        j[..., :2] += torch.randn_like(j[..., :2]) * j.new_tensor([0.010, 0.0056]) * torch.rand(b, 1, 1, device="cuda")
        j[..., 2:] *= (torch.rand(b, 17, 1, device="cuda") > 0.04).float()
        turn = turn + torch.randn(b, device="cuda") * 5
    x = torch.cat([cam, a, bb], 1)
    low = torch.cat([F.interpolate(N.groups_of(p, LABELS), size=(H // 4, W // 4), mode="bilinear", align_corners=False), N.joint_maps(j, turn)], 1)
    grow = lambda m, r: F.max_pool2d(m, 2 * r + 1, 1, r)
    # places where the AI's picture says nothing: under the real hands, hair and face; a white shirt it invents at the neck
    ign = torch.maximum(grow(top, 2), grow(top_ai, 2))
    ms = (j[:, 5, :2] + j[:, 6, :2]) / 2
    yy = ((torch.arange(H, device="cuda") + 0.5) / H).view(1, 1, H, 1)
    xx = ((torch.arange(W, device="cuda") + 0.5) / W).view(1, 1, 1, W)
    near = ((xx - ms[:, 0].view(b, 1, 1, 1)).abs() * W / H < 0.36 * tl.view(b, 1, 1, 1)) & (yy < (ms[:, 1] + 0.24 * tl).view(b, 1, 1, 1))
    mx, mn = ai.max(1, keepdim=True)[0], ai.min(1, keepdim=True)[0]
    white = (near & ((mx - mn) < 0.30 * mx)).float() * masks[:, :1]
    ign = torch.maximum(ign, grow(F.avg_pool2d(white, 5, 1, 2).gt(0.4).float(), 3))
    cov0 = b0[:, 3:4] + a0[:, 3:4] * (1 - b0[:, 3:4])
    alpha = masks[:, :1]
    bare = F.interpolate(arms, size=(H, W), mode="bilinear", align_corners=False).gt(0.35).float() * (1 - top_ai)
    return dict(x=x, low=low, cam=cam, ai=ai, alpha=alpha, ign=ign.clamp(0, 1), cov0=cov0, bare=bare, hide=hide, top=top, a0=a0, b0=b0)


class VGG(torch.nn.Module):
    """Features of VGG19 (ImageNet) after several layers: how alike two pictures look."""

    def __init__(self):
        super().__init__()
        import torchvision

        net = torchvision.models.vgg19()
        net.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/vgg19-dcbb9e9d.pth"), weights_only=True))
        f = net.features
        self.parts = torch.nn.ModuleList([f[:4], f[4:9], f[9:14], f[14:23]])  # relu1_2, 2_2, 3_2, 4_2
        self.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x, out = (x - self.mean) / self.std, []
        for p in self.parts:
            x = p(x)
            out.append(x)
        return out


def alike(fx, fy, w=(0.2, 0.4, 0.8, 1.0)):
    return sum(k * F.l1_loss(a, b) for k, a, b in zip(w, fx, fy))


def print_mask(x, alpha, k=7):
    """1 where a picture (B x 3 x H x W, RGB 0-1) is clearly not its garment's main colour (alpha > 0.5: their median):
    2.5 times lighter or darker, or another colour; widened by k pixels. Shading and folds stay 0. (All pictures at once:
    a loop over them waited for the GPU every time and made a training step 0.3 s slower.)"""
    with torch.no_grad():
        x = x.float()
        Y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        ch = torch.cat([x[:, 0:1] - Y, x[:, 2:3] - Y], 1)
        sel = alpha > 0.5
        nan = torch.tensor(float("nan"), device=x.device)
        ym = torch.where(sel, Y, nan).flatten(1).nanmedian(1).values.view(-1, 1, 1, 1)
        cm = torch.where(sel, ch, nan).flatten(2).nanmedian(2).values.view(-1, 2, 1, 1)
        dy = torch.log((Y + 0.03) / (ym + 0.03)).abs()
        dc = ((ch - cm) ** 2).sum(1, keepdim=True).sqrt()
        enough = (sel.flatten(1).sum(1) >= 100).view(-1, 1, 1, 1)
        out = (((dy > 0.92) | (dc > 0.10)) & sel & enough).float()
        return F.max_pool2d(out, k, 1, k // 2)


def median_colour(x, alpha):
    """per picture the median colour of its garment (alpha > 0.5): B x 3 x 1 x 1 (0.5 if it shows too little)"""
    with torch.no_grad():
        sel = alpha > 0.5
        med = torch.where(sel, x.float(), torch.tensor(float("nan"), device=x.device)).flatten(2).nanmedian(2).values
        enough = sel.flatten(1).sum(1) >= 100
        med = torch.where(enough[:, None], med, torch.full_like(med, 0.5))
        return med.view(-1, 3, 1, 1).to(x.dtype)


def blur(x, k=9):
    return F.avg_pool2d(F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False), k, 1, k // 2, count_include_pad=False)


def crop_of(b, ch=288):
    """A random window (rows) that holds robe: rows differ per batch, not per picture."""
    y = int(torch.randint(0, (H - ch) // 16 + 1, (1,)).item()) * 16
    return slice(y, y + ch)


def loss_of(s, r, flow, vgg, lam_m, pairs=False):
    T, Ta, ok = s["ai"], s["alpha"], 1 - s["ign"]
    bare = s["bare"] * (s["cov0"] > 0.5).float() * (Ta < 0.5).float()
    want = Ta * (1 - bare) + s["cov0"] * bare
    w = ok * (1 - 0.7 * bare)
    edge = 1 + 3 * (F.max_pool2d(Ta, 9, 1, 4) + F.max_pool2d(-Ta, 9, 1, 4)).clamp(0, 1)
    L = {}
    ap = r["alpha"].float().clamp(1e-3, 1 - 1e-3)
    # (the plain difference asks for a clear yes or no, the logarithm alone for a soft "maybe")
    L["alpha"] = ((-(want * torch.log(ap) + (1 - want) * torch.log(1 - ap)) * 0.3 + (ap - want).abs() * 1.4) * w * edge).mean()
    L["cov"] = ((r["cov"] - want).abs() * w).mean()
    m = Ta * ok * (1 - bare)
    n = m.mean().clamp(min=0.02)
    mix = lambda x, k: x * k + 0.5 * (1 - k)
    mb = (m * r["cov"].detach().clamp(0, 1))
    if PRINTS:  # (the teacher's print and the cut-out's, with the cloth around and between their lines (25 px): neither
        # teaches the light or the mixing. With 7 px the print's soft edges and the coarse light still saw it: the
        # light darkened the whole bow, a filled black shape; 2026-12-05)
        p_t, p_b = print_mask(T, Ta, 25), print_mask(r["bent"].detach(), r["cov"].detach(), 25)
        plain = (1 - p_t) * (1 - p_b)
    else:
        p_b, plain = torch.zeros_like(Ta), torch.ones_like(Ta)
    # the light is learnt on blurred pictures (the AI's ornaments are never exactly where the photo's are)
    lit = r["bent"] * r["gain"]
    L["bent_l1"] = ((blur(lit * mb * plain) - blur(T * mb * plain)).abs()).mean() / n
    robe = r["m"] * lit.detach() + (1 - r["m"]) * r["g"]
    L["rgb_l1"] = ((blur(robe * m * plain, 5) - blur(T * m * plain, 5)).abs()).mean() / n
    L["g_l1"] = ((r["g"] - T).abs() * m).mean() / n
    sl = crop_of(T)
    # the bending is learnt from what the picture shows (belt, collar, seams, trims), not from its light
    geo = r["bent"] * r["gain"].detach()
    Tv = T
    if PRINTS:  # (nor from a print: the teacher draws it a little elsewhere and smaller on many people, and the bending
        # squeezed the cut-out's print to follow, 2026-12-05. Both pictures get their own cloth's colour on both prints)
        q = torch.maximum(print_mask(T, Ta, 9), print_mask(r["bent"].detach(), r["cov"].detach(), 9))
        Tv = T * (1 - q) + median_colour(T, Ta) * q
        geo = geo * (1 - q) + median_colour(geo.detach(), r["cov"].detach()) * q
    y = [t.detach() for t in vgg(mix(Tv, m)[:, :, sl])]
    L["bent_vgg"] = alike(vgg((geo * mb + Tv * (m - mb) + 0.5 * (1 - m))[:, :, sl]), y, (0.0, 0.2, 0.8, 1.2))
    L["m"] = ((1 - r["m"]) * r["cov"].detach().clamp(0, 1) * want * ok * (1 + 2 * p_b)).mean() / n
    d = lambda t: (t[:, :, 1:] - t[:, :, :-1], t[:, :, :, 1:] - t[:, :, :, :-1])
    fp = flow * flow.new_tensor([W / 2, H / 2, W / 2, H / 2]).view(1, 4, 1, 1)  # pixels
    dy, dx = d(fp)
    L["smooth"] = (dy[:, :, 1:] - dy[:, :, :-1]).abs().mean() + (dx[..., 1:] - dx[..., :-1]).abs().mean() + 0.15 * (dy.abs().mean() + dx.abs().mean())
    gy, gx = d(r["gain"])
    L["gain"] = gy.abs().mean() + gx.abs().mean()
    if PRINTS:  # (flat over a print: the light does not know about it)
        L["gain"] = L["gain"] + 6 * ((gy.abs() * p_b[:, :, 1:]).mean() + (gx.abs() * p_b[:, :, :, 1:]).mean())
    around = F.max_pool2d(s["hide"], 9, 1, 4) * (1 - F.max_pool2d(Ta, 7, 1, 3)) * ok
    L["bg"] = ((r["bg"] - T).abs() * around).mean()
    if pairs:
        h = T.shape[0] // 2
        same = lambda v, w_: ((v[:h] - v[h:]).abs() * w_[:h]).mean()
        lit_robe = r["m"] * lit + (1 - r["m"]) * r["g"]
        L["same"] = same(r["alpha"], torch.ones_like(Ta)) + 2 * same(blur(lit_robe * r["alpha"], 3), torch.ones_like(Ta)) + 0.5 * same(r["bg"], around)
    k = dict(alpha=2.0, cov=2.0, bent_l1=4.0, rgb_l1=4.0, g_l1=2.0, bent_vgg=0.8, m=lam_m, smooth=0.15, gain=0.3, bg=2.0, same=1.5)
    return sum(k[n_] * v for n_, v in L.items()), L


def picture(s, r):
    """camera | AI | key 7's robe | result | bent robe with gain | own picture | m | gain | alpha"""
    cov0 = s["cov0"]
    k7 = s["b0"][:, :3] + s["a0"][:, :3] * (1 - s["b0"][:, 3:4])
    comp7 = (k7 + s["cam"] * (1 - cov0)) * (1 - s["top"]) + s["cam"] * s["top"]
    al = r["alpha"] * (1 - s["top"])
    base = s["cam"] * (1 - s["hide"]) + r["bg"] * s["hide"]
    comp = r["robe"] * al + base * (1 - al)
    comp = comp * (1 - s["top"]) + s["cam"] * s["top"]
    t = [s["cam"], s["ai"], comp7, comp, r["bent"] * r["gain"] * r["cov"], r["g"] * al, r["m"].expand(-1, 3, -1, -1), (r["gain"] / 2).clamp(0, 1), r["alpha"].expand(-1, 3, -1, -1)]
    im = torch.cat([v.float().clamp(0, 1) for v in t], 3)
    im = torch.cat(list(im), 1)
    return (im.permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--garment", default="red_robe")
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--pairs", type=int, default=0, help="1: every picture twice per step, the results must agree")
    ap.add_argument("--from", dest="start", default="")
    ap.add_argument("--turns", default="", help="show turned people more often: weights for facing, half-turned, side, "
                    "back (e.g. 1,1.5,2.5,2); empty: every picture equally often, as before")
    ap.add_argument("--keep", type=int, default=0, help="also keep the averaged weights every N steps as ema_<step>.pt "
                    "(to pick the best step afterwards); 0: only last.pt, as before")
    args = ap.parse_args()
    turns = [float(v) for v in args.turns.split(",")] if args.turns else None
    if turns and (len(turns) != 4 or min(turns) <= 0):
        ap.error("--turns needs 4 weights above 0")
    global D, COLOUR_MIN, SIZE_MIN, PRINTS
    spec = garment_spec.load(args.garment)
    D = spec.prep_dir
    COLOUR_MIN = 0.70 if garment_spec.red_check(spec) else 0.50
    SIZE_MIN = 0.10 if spec.category == "one-pieces" else 0.04
    # (on when the cut-out has a print on a plain cloth: its trunk picture's print share below a half; a patterned
    # garment, like the red robe's embroidery all over (0.9), keeps the old way)
    folder = spec.path("puppet") or os.path.join(ROOT, "RTV", "assets", "puppets", args.garment)
    trunk = cv2.imread(os.path.join(folder, "trunk.png"), cv2.IMREAD_UNCHANGED)
    tt = torch.from_numpy(trunk[..., 2::-1].copy()).permute(2, 0, 1)[None].float() / 255
    share = float(print_mask(tt, torch.from_numpy(trunk[..., 3:4].copy()).permute(2, 0, 1)[None].float() / 255, 1)[0, 0][trunk[..., 3] > 127].mean())
    PRINTS = args.garment != "red_robe" and share < 0.5
    if "prints" in spec:  # (the spec decides: the red robe's other looks say false, to be trained exactly as key 8 was)
        PRINTS = bool(spec["prints"])
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = True
    out = os.path.join(ROOT, "gen", "out", "key8", args.name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.txt"), "a")

    def say(*a):
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in a)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    train, val = Data(lambda i: not held_out(i)), Data(held_out, 12)
    say("garment", args.garment, "from", D, "| training pictures", len(train.ids), "left out", train.dropped, "test pictures", len(val.ids),
        "| the cut-out's print share %.2f: prints %s" % (share, "left out of the light" if PRINTS else "as before"))

    def turn_shares():  # (--turns: the training pictures per turn, and how often each turn is shown)
        a = np.abs((np.asarray(train.turn) + 180) % 360 - 180)
        n = [int(((a >= lo) & (a < hi)).sum()) for lo, hi in ((0, 30), (30, 60), (60, 120), (120, 181))]
        m = [k * w for k, w in zip(n, turns)]
        return " ".join(f"{name} {k} ({v / max(sum(m), 1e-9):.0%})" for name, k, v in zip(("facing", "half-turned", "side", "back"), n, m))

    if turns:
        say("turns: weights", args.turns, "| pictures and share of the steps:", turn_shares())
    net = N.Net().cuda()
    if args.start:
        net.load_state_dict(torch.load(args.start, map_location="cuda", weights_only=True)["ema"])
    ema = N.Net().cuda().eval()
    ema.load_state_dict(net.state_dict())
    ema.requires_grad_(False)
    vgg = VGG().cuda().eval()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    t0, step, order, sums, n_sum = time.time(), 0, [], {}, 0
    last_scan = last_save = time.time()
    worked = 0.0  # seconds of work (pauses while somebody uses the live try-on do not count)
    while True:
        t1 = time.time()
        if time.time() - last_scan > 900:
            last_scan = time.time()
            train.refresh()
            say("training pictures", len(train.ids), *(("| turns:", turn_shares()) if turns else ()))
        if len(order) < args.batch:
            if turns:  # (drawn by weight: turned people come more often, some pictures twice in a round)
                w = turn_weights(train.turn, turns)
                order = np.random.choice(len(train.ids), len(train.ids), p=w / w.sum()).tolist()
            else:
                order = np.random.permutation(len(train.ids)).tolist()
        idx, order = order[:args.batch], order[args.batch:]
        done = worked / (args.hours * 3600) if not args.steps else step / args.steps
        lr = args.lr * min(1, (step + 1) / 300) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(done, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.no_grad():
            s = augment(train.batch(idx, jpeg=True), pairs=bool(args.pairs))
        with torch.autocast("cuda", torch.float16):
            flow, tone, co, o, ab = (v.float() for v in net(s["x"], s["low"]))
        r = N.assemble(flow, tone, co, o, ab)
        with torch.autocast("cuda", torch.float16):
            total, L = loss_of(s, r, flow, vgg, args.lam, bool(args.pairs))
        opt.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            k = min(0.999, (step + 1) / (step + 10))
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - k)
        for a, v in L.items():
            sums[a] = sums.get(a, 0.0) + v.detach()
        n_sum += 1
        step += 1
        worked += min(time.time() - t1, 5.0)
        if step % 100 == 0:
            say(step, f"lr {lr:.1e}", f"{worked / step * 1000:.0f} ms", " ".join(f"{a} {float(v) / n_sum:.4f}" for a, v in sums.items()))
            sums, n_sum = {}, 0
        end = done >= 1
        if step in (200, 500) or step % 1000 == 0 or end:
            ims, vs = [], []
            with torch.no_grad():
                for a in range(0, len(val.ids), 4):
                    s = augment(val.batch(list(range(a, min(a + 4, len(val.ids))))), train=False)
                    with torch.autocast("cuda", torch.float16):
                        o4 = ema(s["x"], s["low"])
                    o4 = [v.float() for v in o4]
                    r = N.assemble(*o4)
                    with torch.autocast("cuda", torch.float16):
                        _, L = loss_of(s, r, o4[0], vgg, args.lam)
                    vs.append([float(v) for v in L.values()])
                    ims.append(picture(s, r))
            say("test", step, " ".join(f"{a} {b:.4f}" for a, b in zip(L, np.mean(vs, 0))))
            cv2.imwrite(os.path.join(out, f"val_{step:06d}.jpg"), np.vstack(ims), [1, 86])
        if args.keep and step % args.keep == 0:
            torch.save(dict(ema=ema.state_dict(), step=step), os.path.join(out, f"ema_{step:06d}.part.pt"))
            os.replace(os.path.join(out, f"ema_{step:06d}.part.pt"), os.path.join(out, f"ema_{step:06d}.pt"))
        if time.time() - last_save > 600 or end:
            last_save = time.time()
            torch.save(dict(ema=ema.state_dict(), net=net.state_dict(), step=step), os.path.join(out, "last.part.pt"))
            os.replace(os.path.join(out, "last.part.pt"), os.path.join(out, "last.pt"))
        if end:
            break
    say("training finished", step, f"{(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
