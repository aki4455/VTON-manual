"""Training samples for a full-body garment model, from a dataset made by fullbody_dataset.py: short runs of
consecutive frames, cut out with RTV's full-body crop and prepared exactly as RTV's full-body try-on prepares a
camera frame (VITON/viton_fullbody_seq.py), so a model trained here runs in RTV's code unchanged.

Per frame, inside the crop (height x width):
- input, 6 channels in [-1, 1]: the body model drawing (channels reversed, as RTV's try-on does) and the
  simplified DensePose (IUV2SSDP), both warped with nearest-neighbour sampling as in RTV's try-on;
- target, 4 channels: the garment's colours in [-1, 1] (RGB; black where the mask is 0) and its mask in [0, 1]
  (RTV's convention: its try-on code reads the output's mask channel as (x + 1) / 2 and keeps x > 0.004).
The crop follows RTV's try-on: computed from the body model's joints, then smoothed over the video (0.9 old +
0.1 new). Training adds one random change of the crop per run of frames (RTV's upper-body values: rotation up
to 20 degrees, shift up to 20%, zoom 0.8-1.5, shear up to 5 degrees), so the model copes with imperfect crops.

Images are read with OpenCV, as fullbody_dataset.py wrote them; the work is done on the CPU (DataLoader workers).
Paired datasets (paired_dataset.py: inputs from a real video, targets from the AI-made one) have align.npz: per
frame, the map from the target frame onto the input frame. It is applied to the target frame and mask together
with the crop (and its random change), so they are resampled once.
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

RTV = "/home/user/projects/VTON-advanced/RTV"
if RTV not in sys.path:
    sys.path.insert(0, RTV)
from util.densepose_util import IUV2SSDP  # noqa: E402


def crop_trans(joints, out_h, out_w, s=1.4):
    """RTV's SMPL_Regressor.get_fullbody_trans2roi: the affine map from the frame to the crop (out_w x out_h)."""
    centre = joints[0]
    half_h = np.linalg.norm(joints[15] - joints[10] * 0.5 - joints[11] * 0.5) * s / 2
    half_w = half_h * (out_w / out_h)
    src = np.float32([centre + [-half_w, half_h], centre + [-half_w, -half_h], centre + [half_w, -half_h]])
    dst = np.float32([[0, out_h - 1], [0, 0], [out_w - 1, 0]])
    return cv2.getAffineTransform(src, dst)


def random_change(rng, out_h, degrees=20, translate=0.2, scale=(0.8, 1.5), shear=5):
    """RTV's get_random_affine_params (upper-body dataset), with shifts relative to the crop's height."""
    angle = np.deg2rad(rng.uniform(-degrees, degrees))
    tx, ty = rng.uniform(-translate * out_h, translate * out_h, size=2)
    k = rng.uniform(*scale)
    sx, sy = np.deg2rad(rng.uniform(-shear, shear, size=2))
    c, s = np.cos(angle) * k, np.sin(angle) * k
    m = np.array([[c + np.tan(sy) * s, -s + np.tan(sy) * c], [s + np.tan(sx) * c, c + np.tan(sx) * s]])
    return m, np.array([tx, ty])


def compose(outer, inner):
    """The 2x3 affine map 'inner, then outer'."""
    return np.concatenate([outer[:, :2] @ inner[:, :2], (outer[:, :2] @ inner[:, 2] + outer[:, 2])[:, None]], axis=1)


def apply_change(change, trans, centre):
    """RandomAffineMatrix.deform: the change is applied around the crop's centre."""
    m, t = change
    r, b = trans[:, :2], trans[:, 2]
    return np.concatenate([m @ r, (m @ (b - centre) + t + centre)[:, None]], axis=1)


class FullBodyGarmentSeq(Dataset):
    """Runs of seq_len consecutive frames in which a person was found. Item: (input [L, 6 or 9, H, W],
    target [L, 4, H, W]) as float32 tensors."""

    def __init__(self, data_dir, height, width, seq_len=8, augment=True, smooth=0.9, s=1.4, seed=None, drop_vm=0.0):
        info = json.load(open(os.path.join(data_dir, "info.json")))
        body = np.load(os.path.join(data_dir, "body.npz"))
        self.data_dir, self.frames_dir, self.masks_dir = data_dir, info["frames"], info["masks"]
        self.height, self.width, self.seq_len, self.augment = height, width, seq_len, augment
        joints = dict(zip(body["names"].tolist(), body["joints"]))
        self.order = sorted(list(joints) + info["missing"])
        self.trans, prev = {}, None
        for name in self.order:  # as RTV's TemporalSmoothing over a live stream; frames without a person keep the last
            if name in joints:
                t = crop_trans(joints[name], height, width, s)
                prev = t if prev is None else t * (1 - smooth) + prev * smooth
                self.trans[name] = prev
        exclude = set(info.get("exclude", []))  # paired datasets: frames whose target pose differs too much
        self.starts = [i for i in range(len(self.order) - seq_len + 1)
                       if all(n in joints and n not in exclude for n in self.order[i:i + seq_len])]
        self.align = None
        if os.path.exists(os.path.join(data_dir, "align.npz")):  # a paired dataset: targets come from another video
            a = np.load(os.path.join(data_dir, "align.npz"))
            self.align = dict(zip(a["names"].tolist(), a["matrices"].astype(np.float64)))
        self.rng = np.random.default_rng(seed)
        self.textured = "tex" in info  # a third input picture (6 -> 9 channels)
        self.input_nc = 9 if self.textured else 6
        # Share of runs whose body-model drawing (vm, RTV's checkerboard) is blanked: the network can then not draw
        # them from memory of the checkerboard alone and has to use the garment's texture (textured datasets only).
        self.drop_vm = drop_vm if self.textured else 0.0

    def __len__(self):
        return len(self.starts)

    def frame(self, name, trans):
        size, centre = (self.width, self.height), np.array([self.width / 2, self.height / 2])
        img = cv2.imread(os.path.join(self.frames_dir, name))
        mask = cv2.imread(os.path.join(self.masks_dir, name), cv2.IMREAD_GRAYSCALE)
        vm = cv2.imread(os.path.join(self.data_dir, "vm", name))
        ssdp_file = os.path.join(self.data_dir, "ssdp", name)  # drawn from the body model (paired_dataset.py --mesh-parts)
        ssdp = cv2.imread(ssdp_file) if os.path.isfile(ssdp_file) else IUV2SSDP(cv2.imread(os.path.join(self.data_dir, "iuv", name)))
        img = img.copy()
        img[mask == 0] = 0
        warp = lambda a, flags, t=trans: cv2.warpAffine(a, t, size, flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        target_trans = trans if self.align is None else compose(trans, self.align[name])
        img, mask = warp(img, cv2.INTER_LINEAR, target_trans), warp(mask, cv2.INTER_LINEAR, target_trans)
        vm, ssdp = warp(vm, cv2.INTER_NEAREST), warp(ssdp, cv2.INTER_NEAREST)
        pictures = [vm[:, :, ::-1], ssdp]  # vm reversed as in RTV's try-on
        if self.textured:  # the garment's texture on the body model (texture_dataset.py), reversed as vm
            pictures.append(warp(cv2.imread(os.path.join(self.data_dir, "tex", name)), cv2.INTER_LINEAR)[:, :, ::-1])
        x = np.concatenate(pictures, 2).astype(np.float32) / 127.5 - 1
        y = np.concatenate([img[:, :, ::-1].astype(np.float32) / 127.5 - 1,  # BGR -> RGB
                            mask[:, :, None].astype(np.float32) / 255], 2)
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(y.transpose(2, 0, 1).copy())

    def __getitem__(self, k):
        names = self.order[self.starts[k]:self.starts[k] + self.seq_len]
        change = random_change(self.rng, self.height) if self.augment else None
        centre = np.array([self.width / 2, self.height / 2])
        xs, ys = [], []
        for name in names:
            t = self.trans[name] if change is None else apply_change(change, self.trans[name], centre)
            x, y = self.frame(name, t)
            xs.append(x)
            ys.append(y)
        xs = torch.stack(xs)
        if self.drop_vm and self.rng.random() < self.drop_vm:
            xs[:, :3] = -1.0  # black, as the drawing's background
        return xs, torch.stack(ys)


def worker_init(worker_id):
    """Each DataLoader worker gets its own random numbers (numpy's generator is copied into every worker)."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % 2**32)
