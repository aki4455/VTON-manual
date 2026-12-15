"""Image quality metrics for try-on.

Paired (the person in her own garment; the real photo exists):
  SSIM  -- structural similarity to the real photo (1 = identical)            [Wang et al., 2004]
  LPIPS -- distance in the feature space of a network, AlexNet (0 = identical) [Zhang et al., 2018]
Paired and unpaired (realism of the whole set, no per-image truth needed):
  FID   -- Frechet distance between Inception-v3 feature statistics of generated and real photos
  KID   -- kernel (MMD) version of FID; unbiased, so better for small sets like our 300 [Binkowski et al., 2018]
SSIM and LPIPS come from torchmetrics; FID and KID are computed here from the Inception-v3 pool
features (the standard FID network weights, via torchmetrics/torch-fidelity).
"""
import numpy as np
import torch
from scipy import linalg

_DEV = "cuda" if torch.cuda.is_available() else "cpu"
_inception = None
_lpips = None


def to_tensor(images):
    """list of PIL RGB -> float tensor N x 3 x H x W in [0, 1]"""
    a = np.stack([np.asarray(im.convert("RGB"), np.float32) / 255.0 for im in images])
    return torch.from_numpy(a).permute(0, 3, 1, 2)


@torch.no_grad()
def ssim_lpips(preds, targets, batch=32):
    """Per-image SSIM and LPIPS for two equally long lists of PIL images."""
    global _lpips
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    if _lpips is None:
        _lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True, reduction="none").to(_DEV)
    s_all, l_all = [], []
    for i in range(0, len(preds), batch):
        p, t = to_tensor(preds[i:i + batch]).to(_DEV), to_tensor(targets[i:i + batch]).to(_DEV)
        s_all.append(ssim(p, t, data_range=1.0, reduction="none").cpu())
        l_all.append(_lpips(p, t).reshape(-1).cpu())
    return torch.cat(s_all).numpy(), torch.cat(l_all).numpy()


@torch.no_grad()
def inception_features(images, batch=50):
    """2048-d Inception-v3 pool features (the FID network) for a list of PIL images."""
    global _inception
    from torchmetrics.image.fid import NoTrainInceptionV3
    if _inception is None:
        _inception = NoTrainInceptionV3(name="inception-v3-compat", features_list=["2048"]).to(_DEV).eval()
    out = []
    for i in range(0, len(images), batch):
        x = (to_tensor(images[i:i + batch]) * 255).round().to(torch.uint8).to(_DEV)   # the network wants uint8
        out.append(_inception(x).double().cpu())
    return torch.cat(out).numpy()


def fid(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def kid(f1, f2, subsets=100, subset_size=None, seed=0):
    """Unbiased MMD^2 with the kernel k(x, y) = (x.y / d + 1)^3, averaged over random subsets.
    Returns (mean, std)."""
    rng = np.random.default_rng(seed)
    n = subset_size or min(len(f1), len(f2), 1000)
    d = f1.shape[1]
    vals = []
    for _ in range(subsets):
        x = f1[rng.choice(len(f1), n, replace=False)]
        y = f2[rng.choice(len(f2), n, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        mmd = ((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
               - 2 * kxy.mean())
        vals.append(mmd)
    return float(np.mean(vals)), float(np.std(vals))
