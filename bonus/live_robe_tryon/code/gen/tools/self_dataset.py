"""Full-body training data whose inputs come from the AI-made garment video ITSELF, computed as the live server
computes them for garments without DensePose ("red robe (fast)": fast BEV, simplified DensePose drawn from the body
model, RTV/live_inputs.BodyParts). Inputs and targets are then the same frames, so they line up exactly.

Why: paired_dataset.py takes the inputs from the real video and the targets from the AI-made one; MiniMax did not
copy every pose exactly (joints differ by about 4% of the body's height after the alignment), and a model trained on
pairs that do not line up learns a blurred average (the red robe's smeared embroidery). The paired data was needed
because DensePose outlines the garment a person wears (a wide robe gave a wide outline, and the model learned the
robe's width from it). Inputs drawn from the body model carry no outline: BEV runs with the body shape fixed
(fix_body: shape values 0-3 and 10 set to 0), so the drawings show the pose only, whatever the person wears.

Writes, for each frame (the frames' own size, e.g. 832x1024): vm/NNNN.png, ssdp/NNNN.png, body.npz (BEV joints and
parameters), info.json (no align.npz: targets use the inputs' crop), preview/ every Nth frame: frame with the body
model's outline (green), body model drawing, simplified DensePose.

Runs in the `rtv` conda environment, on the GPU.

usage: python self_dataset.py --frames DIR --masks DIR --out DIR [--preview-every 100] [--limit N]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

RTV = "/home/user/projects/VTON-advanced/RTV"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="the AI-made video's frames")
    ap.add_argument("--masks", required=True, help="their garment masks (garment_masks.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview-every", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (for testing)")
    args = ap.parse_args()
    frames_dir, masks_dir, out = (os.path.abspath(p) for p in (args.frames, args.masks, args.out))
    for sub in ["vm", "ssdp", "preview"]:
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    os.chdir(RTV)  # RTV loads its assets by relative paths
    sys.path.insert(0, RTV)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import torch

    import live_inputs
    import live_speedups
    from SMPL.fullbody_smpl.FullBody import FullBodySMPL
    from SMPL.smpl_regressor import SMPL_Regressor

    live_speedups.graph_bev()
    live_speedups.fast_smpl_chain()
    regressor = SMPL_Regressor(use_bev=True, fix_body=True)
    live_speedups.bev_bfloat16(regressor)  # as the live server for its fast garments
    body = FullBodySMPL()
    parts = live_inputs.BodyParts(body, regressor.smpl)

    names = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    if args.limit:
        names = names[:args.limit]
    size, record, missing, t0 = None, {}, [], time.time()
    for i, name in enumerate(names):
        img = cv2.imread(os.path.join(frames_dir, name))
        h, w = img.shape[:2]
        size = size or [w, h]
        smpl = regressor.forward(img, False)
        if smpl is None:
            missing.append(name)
            continue
        verts = regressor.get_raw_verts(smpl)
        first = torch.sort(smpl["cam_trans"][:, 2].cpu(), descending=False).indices.numpy()[0]  # the nearest person
        vm = body.render(verts, height=h, width=w)
        ssdp = parts.render(verts, h, w)
        cv2.imwrite(os.path.join(out, "vm", name), vm)
        cv2.imwrite(os.path.join(out, "ssdp", name), ssdp)
        record[name] = {"joints": smpl["pj2d_org"][first].cpu().numpy(), "thetas": smpl["smpl_thetas"][first].cpu().numpy(),
                        "betas": smpl["smpl_betas"][first].cpu().numpy(), "cam_trans": smpl["cam_trans"][first].cpu().numpy()}
        if i % args.preview_every == 0:
            check = img.copy()
            contours, _ = cv2.findContours((ssdp.max(2) > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(check, contours, -1, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(out, "preview", name.replace(".png", ".jpg")),
                        np.concatenate([check, vm[:, :, :3], ssdp], 1), [cv2.IMWRITE_JPEG_QUALITY, 88])
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(names)} frames, {(time.time() - t0) / (i + 1):.3f}s each; nobody found in {len(missing)}", flush=True)

    np.savez(os.path.join(out, "body.npz"), names=np.array(list(record)),
             **{key: np.stack([r[key] for r in record.values()]) for key in ["joints", "thetas", "betas", "cam_trans"]})
    info = {"frames": frames_dir, "masks": masks_dir, "size": size, "count": len(names), "missing": missing,
            "exclude": [], "inputs_from": "the AI-made frames themselves (fast BEV, body shape fixed)", "fast_inputs": True,
            "ssdp_from": "body model (RTV/live_inputs.BodyParts)", "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out, "info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"done: {len(record)} frames in {time.time() - t0:.0f}s; nobody found in {len(missing)} {missing[:10]}", flush=True)


if __name__ == "__main__":
    main()
