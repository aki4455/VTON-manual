"""Cleans the training targets of a self dataset (self_dataset.py / texture_dataset.py: AI-made frames and their
garment masks) and writes a new dataset folder that uses them (inputs shared with the old one through links):

- hands in front of the garment: the garment masks leave them out (garment_masks.py: hands are not garment), so the
  network learnt to cut holes where it believes the hands are, and live, where the body model's hands are off, it
  cut holes in the wrong place. Here hand pixels (the FASHN human parser, RTV/live_parser.py) that are inside the
  garment, or in front of the body model's torso, arms or legs (the dataset's vm drawings: the body model without
  head, hands and feet), become garment, coloured from the garment around them; other hand pixels (at the sleeve
  ends, on the head, beside the body) are never garment. The live server puts the real hands in front
  (live_compose.Compositor).
- the garment's edge: its soft edge pixels are a mix of the garment and the AI video's light wall, so the network
  drew a light rim around the garment on any other background. Here they take the colours of the garment just inside
  (the mask stays soft). Only the outer edge: pixels inside the garment keep their colours.

Writes <out>/frames/, <out>/masks/ (the cleaned targets), <out>/info.json (as the old one, frames and masks pointing
here), links to the old dataset's vm/, ssdp/, tex/ and body.npz, and <out>/clean_preview/ (every 100th frame: old
target | new target, each on grey).

Runs in the `rtv` conda environment, on the GPU.

usage: python clean_targets.py --data <dataset dir> --out <new dataset dir>
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

RTV = "/home/user/projects/VTON-advanced/RTV"
PARSE_H, PARSE_W = 576, 448  # the parser's input for the 832 x 1024 AI frames (about their shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data, out = os.path.abspath(args.data), os.path.abspath(args.out)
    info = json.load(open(os.path.join(data, "info.json")))
    frames_dir, masks_dir = info["frames"], info["masks"]
    for d in ("frames", "masks", "clean_preview"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    for name in ("vm", "ssdp", "tex", "body.npz"):
        link = os.path.join(out, name)
        if os.path.exists(os.path.join(data, name)) and not os.path.lexists(link):
            os.symlink(os.path.join(data, name), link)

    sys.path.insert(0, RTV)
    import torch
    import torch.nn.functional as F

    import live_parser
    from live_compose import push_pull

    net = live_parser.load_network().cuda().half()
    hands_class = live_parser.LABELS.index("hands")
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1) * 255
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1) * 255
    names = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    t0, filled_frames, filled_px = time.time(), 0, 0
    for k, name in enumerate(names):
        img = cv2.imread(os.path.join(frames_dir, name))
        mask = cv2.imread(os.path.join(masks_dir, name), cv2.IMREAD_GRAYSCALE)
        h, w = mask.shape
        with torch.no_grad():
            x = torch.from_numpy(img).cuda().permute(2, 0, 1)[None, [2, 1, 0]].float()
            x = F.interpolate(x, size=(PARSE_H, PARSE_W), mode="bilinear", align_corners=False, antialias=True)
            p = net(((x - mean) / std).half()).float()
            p = p * p
            p = p / p.sum(1, keepdim=True)  # as live_parser.Parser.masks
            hand = F.interpolate(p[:, hands_class:hands_class + 1], size=(h, w), mode="bilinear", align_corners=False)
            hand = (hand[0, 0] > 0.4).cpu().numpy().astype(np.uint8)
        solid = (mask > 127).astype(np.uint8)
        # holes: parts of "not garment" that do not reach the frame's edge; notches: what closing the outline adds
        n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - solid, connectivity=4)
        outside = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        hole = np.ones(n, np.uint8)
        hole[outside] = 0
        enclosed = hole[labels] & (1 - solid)
        vm = cv2.imread(os.path.join(data, "vm", name))
        body = (vm.max(2) > 0).astype(np.uint8)  # the body model's torso, arms and legs (vm: no head, hands, feet)
        body = cv2.dilate(body, np.ones((9, 9), np.uint8))
        region = cv2.bitwise_or(enclosed, body) & (1 - solid)  # where the garment goes on behind a hand
        fill = cv2.dilate(hand, np.ones((5, 5), np.uint8)) & region
        fill |= cv2.dilate(fill, np.ones((7, 7), np.uint8)) & (mask > 0)  # and the garment's soft edge around it
        new_mask = mask.copy()
        # hands that are not in front of the body model (at the sleeve ends, on the head): never garment
        new_mask[(cv2.dilate(hand, np.ones((5, 5), np.uint8)) & (1 - body) & (1 - fill)) > 0] = 0
        if fill.any():
            new_mask[fill > 0] = 255
            filled_frames += 1
            filled_px += int(fill.sum())
        # colours: the garment's outer edge (up to 3 px from where it ends) and the filled hands from the garment
        # around them (pixels well inside, not a hand); everything else as it was
        core = cv2.erode((new_mask >= 250).astype(np.uint8), np.ones((5, 5), np.uint8)) & (1 - fill)
        near_out = cv2.dilate((new_mask < 20).astype(np.uint8), np.ones((7, 7), np.uint8))
        redo = (new_mask > 0) & (((near_out > 0) & (core == 0)) | (fill > 0))
        new_img = img.copy()
        if redo.any():
            colour = push_pull(img.astype(np.float32), core.astype(np.float32), levels=6)
            new_img[redo] = np.clip(colour[redo], 0, 255).astype(np.uint8)
        for sub, picture in (("frames", new_img), ("masks", new_mask)):  # whole files only (a training may be reading)
            path = os.path.join(out, sub, name)
            cv2.imwrite(path + ".tmp.png", picture)
            os.replace(path + ".tmp.png", path)
        if k % 100 == 0:
            grey = np.full_like(img, 128)
            a0 = (mask.astype(np.float32) / 255)[:, :, None]
            a1 = (new_mask.astype(np.float32) / 255)[:, :, None]
            old = (img * a0 + grey * (1 - a0)).astype(np.uint8)
            new = (new_img * a1 + grey * (1 - a1)).astype(np.uint8)
            cv2.imwrite(os.path.join(out, "clean_preview", name.replace(".png", ".jpg")),
                        np.concatenate([old, new], 1), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(names)} frames, {(time.time() - t0) / (k + 1):.3f}s each", flush=True)
    info.update(frames=os.path.join(out, "frames"), masks=os.path.join(out, "masks"),
                cleaned={"from": data, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "hand_fill_frames": filled_frames, "hand_fill_pixels": filled_px})
    with open(os.path.join(out, "info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"done: {len(names)} frames in {time.time() - t0:.0f}s; hands filled in {filled_frames} frames "
          f"({filled_px} pixels); {out}", flush=True)


if __name__ == "__main__":
    main()
