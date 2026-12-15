"""Bakes a garment's texture onto the body model from the AI-made garment video, and adds the third input picture
(the body model drawn with that texture, RTV/live_texture.py) to a dataset made by self_dataset.py.

Baking: for every --bake-every'th frame, the body model (BEV, as self_dataset.py: fast settings, shape fixed) is drawn
with UV codes, so each pixel tells which texel of the body's surface it shows. Pixels inside the garment mask give their
colour to their texel. Per texel the most frontal view wins (the triangle facing the camera; facing in steps of 0.1,
and among views about as good the first frame keeps it, so neighbouring texels come from the same frame: no speckle).
Texels never seen are filled from their neighbours (inpainting), and the colours run a few texels past the layout's
edges (no dark seams).

Writes: <out texture> (1024 x 1024 PNG, as RTV's renderer reads it), <data>/tex/NNNN.png (every frame of the dataset,
the frame's own size), <data>/tex_preview/ (every 100th: frame | textured body | garment), and "tex" in info.json.

Runs in the `rtv` conda environment, on the GPU.

usage: python texture_dataset.py --data <dataset dir made by self_dataset.py> --texture <out.png> [--bake-every 2]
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
    ap.add_argument("--data", required=True)
    ap.add_argument("--texture", required=True)
    ap.add_argument("--bake-every", type=int, default=2)
    args = ap.parse_args()
    data, tex_out = os.path.abspath(args.data), os.path.abspath(args.texture)
    info = json.load(open(os.path.join(data, "info.json")))
    frames_dir, masks_dir = info["frames"], info["masks"]
    os.makedirs(os.path.join(data, "tex"), exist_ok=True)
    os.makedirs(os.path.join(data, "tex_preview"), exist_ok=True)
    os.makedirs(os.path.dirname(tex_out), exist_ok=True)

    os.chdir(RTV)
    sys.path.insert(0, RTV)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import live_speedups
    import live_texture as lt
    from SMPL.fullbody_smpl.FullBody import FullBodySMPL
    from SMPL.smpl_regressor import SMPL_Regressor

    live_speedups.graph_bev()
    live_speedups.fast_smpl_chain()
    regressor = SMPL_Regressor(use_bev=True, fix_body=True)
    live_speedups.bev_bfloat16(regressor)  # as self_dataset.py and the live server
    body = FullBodySMPL()
    coder = lt.BodyTexture(body, lt.uv_code_file())
    face_map = lt.face_of_texel(body)
    faces = np.asarray(body.f_uv)
    n = lt.UV_N

    # 1. every frame through BEV (in order: BEV smooths over the video as when the dataset was made); bake
    names = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    verts_of, best_w, best_c = {}, np.full((n, n), -1.0, np.float32), np.zeros((n, n, 3), np.uint8)
    t0 = time.time()
    for k, name in enumerate(names):
        img = cv2.imread(os.path.join(frames_dir, name))
        smpl = regressor.forward(img, False)
        if smpl is None:
            continue
        verts = regressor.get_raw_verts(smpl)
        verts_of[name] = verts.astype(np.float32)
        if k % args.bake_every:
            continue
        h, w = img.shape[:2]
        valid, ti, tj = lt.decode_uv(coder.render(verts, h, w))
        sel = valid & (cv2.imread(os.path.join(masks_dir, name), cv2.IMREAD_GRAYSCALE) > 127)
        ys, xs = np.nonzero(sel)
        ti, tj = ti[sel], tj[sel]
        f = face_map[tj, ti]
        mv = body.uv_map_matrix.dot(verts)
        a, b, c = mv[faces[:, 0]], mv[faces[:, 1]], mv[faces[:, 2]]
        nrm = np.cross(b - a, c - a)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        centre = (a + b + c) / 3
        facing = (nrm * centre).sum(1) / (np.linalg.norm(centre, axis=1) + 1e-9)  # 1: the triangle faces the camera
        wgt = np.where(f >= 0, np.floor(facing[np.maximum(f, 0)] * 10) / 10, -1).astype(np.float32)
        order = np.argsort(wgt, kind="stable")  # within a frame the best-facing pixel of a texel is written last
        cand_w = np.full((n, n), -1.0, np.float32)
        cand_w[tj[order], ti[order]] = wgt[order]
        cand_c = np.zeros((n, n, 3), np.uint8)
        cand_c[tj[order], ti[order]] = img[ys[order], xs[order]]
        better = cand_w > best_w
        best_w[better], best_c[better] = cand_w[better], cand_c[better]
        if (k + 1) % 200 < args.bake_every:
            print(f"{k + 1}/{len(names)} frames, {(time.time() - t0) / (k + 1):.3f}s each", flush=True)
    covered = face_map >= 0
    seen = best_w > 0
    near = cv2.dilate(covered.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0  # the layout and a margin round it
    tex = best_c.copy()
    tex[~seen] = 0
    tex = cv2.inpaint(tex, (near & ~seen).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    cv2.imwrite(tex_out, tex)
    print(f"texture: {seen[covered].mean() * 100:.1f}% of the body's texels seen, median facing of the views used "
          f"{np.median(best_w[seen]):.2f}; {tex_out}", flush=True)

    # 2. the dataset's third input picture, every frame
    drawer = lt.BodyTexture(body, tex_out)
    for k, name in enumerate(names):
        if name not in verts_of:
            continue
        img = cv2.imread(os.path.join(frames_dir, name))
        h, w = img.shape[:2]
        drawn = drawer.render(verts_of[name], h, w)
        cv2.imwrite(os.path.join(data, "tex", name), drawn)
        if k % 100 == 0:
            garment = img.copy()
            garment[cv2.imread(os.path.join(masks_dir, name), cv2.IMREAD_GRAYSCALE) < 128] = 0
            cv2.imwrite(os.path.join(data, "tex_preview", name.replace(".png", ".jpg")),
                        np.concatenate([img, drawn, garment], 1), [cv2.IMWRITE_JPEG_QUALITY, 88])
    info["tex"] = {"texture": tex_out, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "bake_every": args.bake_every}
    with open(os.path.join(data, "info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"done: {len(verts_of)} textured body pictures in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
