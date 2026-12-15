"""Full-body training data for one garment (an RTV-style per-garment model), from a garment video's frames and
their garment masks (garment_masks.py).

For each frame it stores what RTV's full-body try-on computes from a camera frame (VITON/viton_fullbody_seq.py):
- vm/NNNN.png: the SMPL body model (from BEV, body shape fixed) drawn with RTV's full-body pattern;
- iuv/NNNN.png: DensePose of the largest person (part index, U, V in the three channels);
- body.npz: per frame, the body model's 2D joints in the frame (RTV's full-body crop is computed from them)
  and its parameters (pose, shape, camera translation).
Images are written and read with OpenCV, so their channels stay in the order RTV uses. Frames in which BEV or
DensePose finds nobody are listed in info.json; training leaves them out. preview/ shows every Nth frame:
frame, garment cut out with its mask, body model, simplified DensePose (as the model sees it), crop box.

Runs in the `rtv` conda environment (RTV's BEV, DensePose and renderer), on the GPU, from any folder.

usage: python fullbody_dataset.py <frames dir> <masks dir> <out dir> [--preview-every 100]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

RTV = "/home/user/projects/VTON-advanced/RTV"


def crop_box(joints, s=1.4, aspect=0.75):
    """RTV's full-body crop (SMPL_Regressor.get_fullbody_trans2roi): centred on the pelvis (joint 0), as tall as
    s times the distance from the head (15) to the middle of the feet (10, 11), width = aspect x height.
    Returns the corners (left, top, right, bottom) in frame pixels."""
    centre = joints[0]
    half_h = np.linalg.norm(joints[15] - joints[10] * 0.5 - joints[11] * 0.5) * s / 2
    half_w = half_h * aspect
    return centre[0] - half_w, centre[1] - half_h, centre[0] + half_w, centre[1] + half_h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("masks")
    ap.add_argument("out")
    ap.add_argument("--preview-every", type=int, default=100)
    args = ap.parse_args()
    frames_dir, masks_dir, out = (os.path.abspath(p) for p in (args.frames, args.masks, args.out))
    names = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    no_mask = [n for n in names if not os.path.exists(os.path.join(masks_dir, n))]
    if no_mask:
        raise SystemExit(f"{len(no_mask)} frames have no mask in {masks_dir}, e.g. {no_mask[:3]}")
    for sub in ["vm", "iuv", "preview"]:
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    os.chdir(RTV)  # RTV loads its assets by relative paths
    sys.path.insert(0, RTV)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import torch
    from model.DensePose.densepose_extractor import DensePoseExtractor
    from SMPL.fullbody_smpl.FullBody import FullBodySMPL
    from SMPL.smpl_regressor import SMPL_Regressor
    from util.densepose_util import IUV2SSDP

    regressor = SMPL_Regressor(use_bev=True, fix_body=True)
    body = FullBodySMPL()
    densepose = DensePoseExtractor()
    record, missing, t0 = {}, [], time.time()
    for i, name in enumerate(names):
        img = cv2.imread(os.path.join(frames_dir, name))  # BGR, as RTV reads camera frames
        h, w = img.shape[:2]
        smpl = regressor.forward(img, False)
        iuv = densepose.get_IUV(img, isRGB=False) if smpl is not None else None
        if smpl is None or iuv is None:
            missing.append(name)
            continue
        first = torch.sort(smpl["cam_trans"][:, 2].cpu(), descending=False).indices.numpy()[0]  # the nearest person
        joints = smpl["pj2d_org"][first].cpu().numpy()
        vm = body.render(regressor.get_raw_verts(smpl), height=h, width=w)
        cv2.imwrite(os.path.join(out, "vm", name), vm)
        cv2.imwrite(os.path.join(out, "iuv", name), iuv)
        record[name] = {"joints": joints, "thetas": smpl["smpl_thetas"][first].cpu().numpy(),
                        "betas": smpl["smpl_betas"][first].cpu().numpy(), "cam_trans": smpl["cam_trans"][first].cpu().numpy()}
        if i % args.preview_every == 0:
            mask = cv2.imread(os.path.join(masks_dir, name), cv2.IMREAD_GRAYSCALE).astype(np.float32)[..., None] / 255
            cut = (img * mask + 128 * (1 - mask)).astype(np.uint8)
            ssdp = IUV2SSDP(iuv)
            shown = img.copy()
            x0, y0, x1, y1 = (int(round(v)) for v in crop_box(joints))
            cv2.rectangle(shown, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.imwrite(os.path.join(out, "preview", name.replace(".png", ".jpg")),
                        np.concatenate([shown, cut, vm[..., :3], ssdp], 1), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(names)} frames, {(time.time() - t0) / (i + 1):.2f}s each; nobody found in {len(missing)}",
                  flush=True)
    np.savez(os.path.join(out, "body.npz"), names=np.array(list(record)),
             **{k: np.stack([r[k] for r in record.values()]) for k in ["joints", "thetas", "betas", "cam_trans"]})
    info = {"frames": frames_dir, "masks": masks_dir, "size": [w, h], "count": len(names), "missing": missing,
            "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out, "info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"done: {len(record)} frames in {time.time() - t0:.0f}s; nobody found in {len(missing)} {missing[:10]}", flush=True)


if __name__ == "__main__":
    main()
