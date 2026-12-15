"""Step 13 (Engine C): train our U-Net from scratch (no pretrained weights) on the 1,632 training people.

Stage A: reconstruction only -- L1 and SSIM against the real photo inside the try-on mask, plus a small push to
         copy the warped garment where it exists (so prints stay sharp).
Stage B: continues from A and adds a PatchGAN discriminator (the pix2pix idea, Isola et al. 2017; written and
         trained from scratch here) with a feature-matching term, for sharper skin, folds and edges.
Validation: 100 other people (data/refine/split.json), never trained on; the benchmark is not used at all here.
The GPU is shared: training pauses while somebody streams on the live try-on server.

usage: python scripts/13_train_refine.py --stage A --epochs 50     (what was run: about 1.5 h)
       python scripts/13_train_refine.py --stage B --epochs 50     (about 1.8 h)
Writes models/refine/refine_unet_{A,B}.pt, logs/refine_train_{A,B}.csv, results/figures/refine_val_{A,B}.jpg.
"""
import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import gpu_share, paths  # noqa: E402
from dtio.tryon.refine import WEIGHTS_DIR, RefineUNet, compose, make_input  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["A", "B"], required=True)
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--max_iters", type=int, default=0, help="stop early (speed test)")
ap.add_argument("--w_copy", type=float, default=0.1, help="weight of the push to copy the warped garment")
ap.add_argument("--init", default="refine_unet_A.pt", help="stage B starts from these stage-A weights")
ap.add_argument("--tag", default="", help="added to the output file names (for test runs)")
ap.add_argument("--keep", choices=["last", "best"], default="last",
                help="save the last checkpoint, or the one with the lowest LPIPS on the validation people")
args = ap.parse_args()
NAME = f"{args.stage}{args.tag}"

torch.manual_seed(2026)
np.random.seed(2026)
torch.backends.cudnn.benchmark = True
dev = "cuda"
D_DIR = paths.DATA / "refine" / "items"
split = json.loads((paths.DATA / "refine" / "split.json").read_text())
KINDS = {"person": "jpg", "classical": "jpg", "warp": "jpg", "walpha": "png", "mask": "png", "skel": "png"}


def load(ids):
    """All pictures of the given people, as uint8 tensors on the GPU (N x C x H x W)."""
    def one(i):
        out = {}
        for k, ext in KINDS.items():
            a = np.asarray(Image.open(D_DIR / f"{i}_{k}.{ext}"))
            out[k] = a[..., None] if a.ndim == 2 else a
        return out
    with ThreadPoolExecutor(8) as ex:
        items = list(ex.map(one, ids))
    return {k: torch.from_numpy(np.stack([it[k] for it in items])).permute(0, 3, 1, 2).contiguous().to(dev)
            for k in KINDS}


def batch_input(T, idx, flip=None):
    b = {k: v[idx] for k, v in T.items()}
    if flip is not None:                                     # mirror some pictures (all inputs together)
        f = flip.view(-1, 1, 1, 1)
        b = {k: torch.where(f, v.flip(-1), v) for k, v in b.items()}
    return make_input(b["person"], b["classical"], b["warp"], b["walpha"], b["mask"], b["skel"])


# ---------------- losses (all written here) ----------------

def _gauss(size=11, sigma=1.5):
    x = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())
    return (g[:, None] @ g[None, :]).to(dev)


WIN = _gauss()


def ssim_map(x, y):
    """SSIM (Wang et al. 2004) per pixel, pictures in [-1, 1] -> map in N x 1 x H x W."""
    x, y = (x + 1) / 2, (y + 1) / 2
    c = x.shape[1]
    w = WIN.expand(c, 1, *WIN.shape)
    pad = WIN.shape[-1] // 2
    mu_x, mu_y = F.conv2d(x, w, padding=pad, groups=c), F.conv2d(y, w, padding=pad, groups=c)
    sxx = F.conv2d(x * x, w, padding=pad, groups=c) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=pad, groups=c) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.mean(1, keepdim=True)


def masked_mean(v, m):
    return (v * m).sum() / (m.sum() * v.shape[1] + 1e-6)


def rec_losses(y, p, m, a, wa):
    l1 = masked_mean((y - p).abs(), m)
    ss = masked_mean(ssim_map(y, p), m)
    copy = masked_mean(wa - a, m)                            # >= 0: how much warped garment was NOT copied
    return l1, ss, copy


class PatchD(nn.Module):
    """A small PatchGAN discriminator (spectral norm), written for this project. Sees (picture, greyed person)."""

    def __init__(self, cin=6, ch=64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.layers = nn.ModuleList([
            nn.Sequential(sn(nn.Conv2d(cin, ch, 4, 2, 1)), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(ch, ch * 2, 4, 2, 1)), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(ch * 2, ch * 4, 4, 2, 1)), nn.LeakyReLU(0.2)),
            nn.Sequential(sn(nn.Conv2d(ch * 4, ch * 8, 4, 1, 1)), nn.LeakyReLU(0.2)),
            sn(nn.Conv2d(ch * 8, 1, 4, 1, 1))])

    def forward(self, x):
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return feats[-1], feats[:-1]


# LPIPS (pretrained AlexNet, only to measure; never trained here or used as a loss)
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity  # noqa: E402
LPIPS = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True, reduction="none").to(dev).eval()

# ---------------- data ----------------

t0 = time.time()
TR, VA = load(split["train"]), load(split["val"])
N = TR["person"].shape[0]
print(f"loaded {N} training + {VA['person'].shape[0]} validation people in {time.time() - t0:.0f} s; "
      f"GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

net = RefineUNet().to(dev).to(memory_format=torch.channels_last)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
if args.stage == "B":
    net.load_state_dict(torch.load(WEIGHTS_DIR / args.init, map_location=dev, weights_only=True)["model"])
    disc = PatchD().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr or 1e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))
else:
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr or 2e-4, betas=(0.9, 0.99), weight_decay=0.0)
iters_per_epoch = N // args.batch
total = args.epochs * iters_per_epoch if not args.max_iters else args.max_iters
base_lr = opt.param_groups[0]["lr"]
W_L1, W_SSIM, W_COPY, W_ADV, W_FM = 10.0, 2.0, args.w_copy, 0.1, 1.0


def lr_at(it):                                               # short warm-up, then cosine down to 5%
    warm = min(500, total // 10)
    if it < warm:
        return base_lr * (it + 1) / warm
    q = (it - warm) / max(1, total - warm)
    return base_lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * q)))


@torch.no_grad()
def validate():
    net.eval()
    l1s, sss, lps = [], [], []
    for s in range(0, VA["person"].shape[0], 10):
        idx = torch.arange(s, min(s + 10, VA["person"].shape[0]), device=dev)
        x, w, wa, m, p = batch_input(VA, idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x.contiguous(memory_format=torch.channels_last))
        y, a = compose(out.float(), w, wa, m, p)
        l1, ss, _ = rec_losses(y, p, m, a, wa)
        l1s.append(l1.item())
        sss.append(ssim_map(y, p).mean().item())             # SSIM over the whole picture, as in the benchmark
        lps.append(LPIPS(((y + 1) / 2).clamp(0, 1), ((p + 1) / 2).clamp(0, 1)).reshape(-1).cpu())
    net.train()
    return float(np.mean(l1s)), float(np.mean(sss)), float(torch.cat(lps).mean())


@torch.no_grad()
def val_sheet(path, n=6):
    """Validation examples: greyed person | classical | ours | real photo."""
    net.eval()
    idx = torch.arange(0, VA["person"].shape[0], VA["person"].shape[0] // n, device=dev)[:n]
    x, w, wa, m, p = batch_input(VA, idx)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(x.contiguous(memory_format=torch.channels_last))
    y, _ = compose(out.float(), w, wa, m, p)
    cl = VA["classical"][idx].float() / 127.5 - 1
    rows = torch.cat([torch.cat([x[:, :3], cl, y, p], 3)], 0)        # n x 3 x H x 4W
    grid = torch.cat(list(rows), 1)                                   # 3 x nH x 4W
    img = ((grid.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(img).resize((img.shape[1] // 2, img.shape[0] // 2), Image.LANCZOS).save(path, quality=90)
    net.train()


log_path = paths.ROOT / "logs" / f"refine_train_{NAME}.csv"
fh = open(log_path, "w", newline="")
wcsv = csv.writer(fh)
wcsv.writerow(["epoch", "iter", "seconds", "train_l1", "train_ssim", "val_l1_mask", "val_ssim", "val_lpips"])
l1v, ssv, lpv = validate()
print(f"start: validation L1 in mask {l1v:.4f}, SSIM {ssv:.4f}, LPIPS {lpv:.4f}; {total} iterations", flush=True)
wcsv.writerow([0, 0, 0, "", "", f"{l1v:.5f}", f"{ssv:.5f}", f"{lpv:.5f}"])
best_lp = float("inf")

net.train()
t_start, paused, it = time.time(), 0.0, 0
run_l1, run_ss = [], []
while it < total:
    perm = torch.randperm(N, device=dev)
    for b in range(iters_per_epoch):
        if it >= total:
            break
        if it % 25 == 0 and gpu_share.someone_streaming():
            tp = time.time()
            gpu_share.wait_until_free(quiet_s=60, log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
            paused += time.time() - tp
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        idx = perm[b * args.batch:(b + 1) * args.batch]
        flip = torch.rand(len(idx), device=dev) < 0.5
        x, w, wa, m, p = batch_input(TR, idx, flip)
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x)
        y, a = compose(out.float(), w, wa, m, p)
        l1, ss, cp = rec_losses(y, p, m, a, wa)
        loss = W_L1 * l1 + W_SSIM * (1 - ss) + W_COPY * cp
        if args.stage == "B":
            agn = x[:, :3].float()
            with torch.autocast("cuda", dtype=torch.bfloat16):          # discriminator step (hinge loss)
                d_real, f_real = disc(torch.cat([p, agn], 1))
                d_fake, _ = disc(torch.cat([y.detach(), agn], 1))
            loss_d = F.relu(1 - d_real.float()).mean() + F.relu(1 + d_fake.float()).mean()
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()
            with torch.autocast("cuda", dtype=torch.bfloat16):          # generator: fool it, match its features
                d_gen, f_gen = disc(torch.cat([y, agn], 1))
            fm = sum(F.l1_loss(a_.float(), b_.detach().float()) for a_, b_ in zip(f_gen, f_real)) / len(f_gen)
            loss = loss + W_ADV * (-d_gen.float().mean()) + W_FM * fm
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        run_l1.append(l1.item())
        run_ss.append(ss.item())
        it += 1
        if it % 200 == 0:
            el = time.time() - t_start - paused
            print(f"{time.strftime('%H:%M:%S')} iter {it}/{total}  L1 {np.mean(run_l1[-200:]):.4f}  "
                  f"SSIM(mask) {np.mean(run_ss[-200:]):.4f}  {el / it:.3f} s/iter, "
                  f"about {(total - it) * el / it / 60:.0f} min left", flush=True)
    epoch = it / iters_per_epoch
    if it % (5 * iters_per_epoch) == 0 or it >= total:
        l1v, ssv, lpv = validate()
        wcsv.writerow([f"{epoch:.0f}", it, f"{time.time() - t_start - paused:.0f}", f"{np.mean(run_l1[-iters_per_epoch:]):.5f}",
                       f"{np.mean(run_ss[-iters_per_epoch:]):.5f}", f"{l1v:.5f}", f"{ssv:.5f}", f"{lpv:.5f}"])
        fh.flush()
        print(f"epoch {epoch:.0f}: validation L1 in mask {l1v:.4f}, SSIM {ssv:.4f}, LPIPS {lpv:.4f}", flush=True)
        if args.keep == "last" or lpv < best_lp:              # "best": the lowest LPIPS on the validation people
            best_lp = min(best_lp, lpv)
            torch.save({"model": net.state_dict(), "stage": args.stage, "epoch": epoch, "iters": it,
                        "w_copy": W_COPY, "val_lpips": lpv, "keep": args.keep}, WEIGHTS_DIR / f"refine_unet_{NAME}.pt")
            print(f"  saved refine_unet_{NAME}.pt", flush=True)

fh.close()
net.load_state_dict(torch.load(WEIGHTS_DIR / f"refine_unet_{NAME}.pt", map_location=dev, weights_only=True)["model"])
val_sheet(paths.RESULTS / "figures" / f"refine_val_{NAME}.jpg")          # the kept checkpoint
print(f"done: {it} iterations, {(time.time() - t_start - paused) / 60:.1f} min training, "
      f"{paused / 60:.1f} min paused for the live server", flush=True)
