"""Paired full-body training data for one garment: the model's inputs come from the REAL video (the person in their
own clothes, as a live camera sees them) and its targets from the AI-made video of the same moves (the garment).

Why: trained on inputs computed from the AI-made video, where the person already wears the garment, the red robe's
model learned the robe's width from that body's outline; live, a person in normal clothes has a narrower outline,
and the robe came out narrow, tube-like and with holes at the hem (gen/red_robe/minimax/diagnosis). The AI-made video
copies the real video frame by frame (MiniMax H3 follows its poses), so both exist for every moment: the inputs can be
computed exactly as the live server computes them, from a person in their own clothes. (RTV films people already
wearing the garment, so it cannot do this.)

For each frame of the real video, cut to the live server's 576x1024 portrait:
- vm/NNNN.png, iuv/NNNN.png, body.npz: as fullbody_dataset.py (body model drawing, DensePose, BEV joints and
  parameters), computed with the live server's code; with --fast-inputs, with the faster settings our own garments
  use live (live_speedups.bev_bfloat16 and DensePoseModes "fast": frame-size DensePose in bfloat16);
- align.npz: per frame, the 2x3 map from the AI-made frame (its own pixels) onto the real frame: the scale and
  shift (no rotation: both videos are upright; with --rotation also a rotation) that best fit its body joints (BEV, from the existing dataset's body.npz) onto the real ones (pelvis,
  hips, spine, neck, collars, head, shoulders: not arms and legs, whose differences are real pose differences or
  hidden by the garment), smoothed over time. fullbody_data.py applies it to the target frames and masks together
  with the crop, so they are resampled once.
- info.json: "frames" and "masks" point to the AI-made video's frames and garment masks (not copied); "exclude"
  lists frames whose arms differ too much after the alignment (the worse of the elbows and wrists more than
  --max-arm of the body's height: MiniMax did not copy that arm pose, e.g. straight arms for a bent one): training
  leaves out the runs of frames that contain them;
- preview/: every Nth frame: real frame; AI-made frame moved onto it with the real person's outline (DensePose,
  green) and joints (real red, moved AI-made blue); body model drawing; simplified DensePose.

Runs in the `rtv` conda environment, on the GPU.

usage: python paired_dataset.py --real-video V --frames DIR --masks DIR --body BODY.npz --out DIR
                                [--fast-inputs] [--preview-every 100] [--limit N] [--rotation] [--align-only]
  --align-only: redo only the alignment (and previews) from the inputs already in --out.
  Rotation is off by default: in back and side views the torso joints line up almost one behind another,
  and small joint errors then fit as rotations of up to 6 degrees (the red robe; median 0.8).
  --frames/--masks: the AI-made video's frames and garment masks (garment_masks.py), same frame numbers as the
  real video; --body: body.npz of fullbody_dataset.py run on those frames (their BEV joints, for the alignment).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

RTV = "/home/user/projects/VTON-advanced/RTV"
W, H = 576, 1024  # the live server's frame
ALIGN_JOINTS = [0, 1, 2, 3, 6, 9, 12, 13, 14, 15, 16, 17]  # SMPL: pelvis, hips, spine x3, neck, collars, head, shoulders


def similarity(src, dst):
    """Scale s, rotation R, shift t minimising sum |s R src + t - dst|^2 (Umeyama)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    u, sv, vt = np.linalg.svd(b.T @ a / len(src))
    d = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])
    r = u @ d @ vt
    s = (sv * np.diag(d)).sum() / ((a ** 2).sum() / len(src))
    return s, r, mu_d - s * r @ mu_s


def scale_shift(src, dst):
    """Scale s and shift t minimising sum |s src + t - dst|^2 (no rotation)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    s = (a * b).sum() / (a * a).sum()
    return s, np.eye(2), mu_d - s * mu_s


def robust_similarity(src, dst, rotation=False):
    """Two passes: the second without joints that fit badly (BEV's guesses can be off on single joints)."""
    fit = similarity if rotation else scale_shift
    s, r, t = fit(src, dst)
    res = np.linalg.norm((s * (r @ src.T)).T + t - dst, axis=1)
    keep = res <= max(3.0, 2.5 * np.median(res))
    if keep.sum() >= 4 and not keep.all():
        s, r, t = fit(src[keep], dst[keep])
    return s, np.arctan2(r[1, 0], r[0, 0]), t


def smooth(values, valid, median=9, mean=5):
    """Per column: fill frames without a fit from their neighbours, then a moving median and a moving mean."""
    from scipy.ndimage import median_filter, uniform_filter1d

    idx = np.arange(len(values))
    out = np.empty_like(values)
    for c in range(values.shape[1]):
        col = np.interp(idx, idx[valid], values[valid, c])
        out[:, c] = uniform_filter1d(median_filter(col, size=median, mode="nearest"), size=mean, mode="nearest")
    return out


def matrix(s, angle, tx, ty):
    c, n = np.cos(angle) * s, np.sin(angle) * s
    return np.float32([[c, -n, tx], [n, c, ty]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-video", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--body", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fast-inputs", action="store_true")
    ap.add_argument("--preview-every", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (for testing)")
    ap.add_argument("--rotation", action="store_true")
    ap.add_argument("--max-arm", type=float, default=0.12, help="leave out frames whose arms differ more (share of body height)")
    ap.add_argument("--align-only", action="store_true")
    ap.add_argument("--mesh-parts", action="store_true", help="the simplified DensePose drawn from the body model "
                    "(RTV/live_inputs.BodyParts, written to ssdp/) instead of DensePose: garments trained so need no DensePose live")
    args = ap.parse_args()
    frames_dir, masks_dir, out = (os.path.abspath(p) for p in (args.frames, args.masks, args.out))
    real_video, body_path = os.path.abspath(args.real_video), os.path.abspath(args.body)
    for sub in ["vm", "ssdp" if args.mesh_parts else "iuv", "preview"]:
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    ai = np.load(body_path)
    ai_joints = dict(zip(ai["names"].tolist(), ai["joints"]))

    os.chdir(RTV)  # RTV loads its assets by relative paths
    sys.path.insert(0, RTV)
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import torch

    import live_speedups
    from model.DensePose.densepose_extractor import DensePoseExtractor
    from SMPL.fullbody_smpl.FullBody import FullBodySMPL
    from SMPL.smpl_regressor import SMPL_Regressor
    from util.densepose_util import IUV2SSDP

    if not args.align_only:
        live_speedups.graph_bev()
        regressor = SMPL_Regressor(use_bev=True, fix_body=True)
        body = FullBodySMPL()
        if args.mesh_parts:
            import live_inputs

            parts = live_inputs.BodyParts(body, regressor.smpl)
        else:
            densepose = DensePoseExtractor()
            live_speedups.speed_up_densepose(densepose)
        if args.fast_inputs:
            live_speedups.bev_bfloat16(regressor)
            if not args.mesh_parts:
                live_speedups.DensePoseModes(densepose, W, H).use("fast")

    names = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    if args.limit:
        names = names[:args.limit]
    record, missing, fits, t0 = {}, [], {}, time.time()
    if args.align_only:
        old = np.load(os.path.join(out, "body.npz"))
        record = {n: {k: old[k][i] for k in ["joints", "thetas", "betas", "cam_trans"]} for i, n in enumerate(old["names"].tolist())}
        missing = json.load(open(os.path.join(out, "info.json")))["missing"]
    else:
        # the real video, cut like the live server's and tryon_video.py's frames: cover 576x1024, centre crop
        src = subprocess.Popen(["ffmpeg", "-v", "error", "-i", real_video, "-vf",
                                f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}", "-f", "rawvideo",
                                "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
        for i, name in enumerate(names):
            buf = src.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                raise SystemExit(f"the real video has only {i} frames; the AI-made one has {len(names)}")
            img = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
            smpl = regressor.forward(img, False)
            if args.mesh_parts:
                iuv = None if smpl is None else parts.render(regressor.get_raw_verts(smpl), H, W)
            else:
                iuv = densepose.get_IUV(img, isRGB=False) if smpl is not None else None
            if smpl is None or iuv is None:
                missing.append(name)
                continue
            first = torch.sort(smpl["cam_trans"][:, 2].cpu(), descending=False).indices.numpy()[0]  # the nearest person
            joints = smpl["pj2d_org"][first].cpu().numpy()
            vm = body.render(regressor.get_raw_verts(smpl), height=H, width=W)
            cv2.imwrite(os.path.join(out, "vm", name), vm)
            cv2.imwrite(os.path.join(out, "ssdp" if args.mesh_parts else "iuv", name), iuv)
            record[name] = {"joints": joints, "thetas": smpl["smpl_thetas"][first].cpu().numpy(),
                            "betas": smpl["smpl_betas"][first].cpu().numpy(), "cam_trans": smpl["cam_trans"][first].cpu().numpy()}
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(names)} frames, {(time.time() - t0) / (i + 1):.3f}s each; nobody found in {len(missing)}", flush=True)
        src.stdout.close()
        src.wait()

    for name in names:
        if name in record and name in ai_joints:
            fits[name] = robust_similarity(ai_joints[name][ALIGN_JOINTS].astype(np.float64),
                                           record[name]["joints"][ALIGN_JOINTS].astype(np.float64), args.rotation)
    # alignment: per-frame fits, smoothed over time
    raw = np.array([[*fits[n][:2], *fits[n][2]] if n in fits else [np.nan] * 4 for n in names])  # s, angle, tx, ty
    valid = ~np.isnan(raw[:, 0])
    smoothed = smooth(np.nan_to_num(raw), valid)
    mats = np.stack([matrix(*p) for p in smoothed])
    np.savez(os.path.join(out, "align.npz"), names=np.array(names), matrices=mats, raw=raw, smoothed=smoothed)

    # how well the joints fit before and after (as a share of the body's height)
    before, after, exclude = [], [], []
    for k, n in enumerate(names):
        if n in record and n in ai_joints:
            rj, aj = record[n]["joints"][:24], ai_joints[n][:24].astype(np.float64)
            height = np.linalg.norm(rj[15] - (rj[10] + rj[11]) / 2)
            moved = (mats[k][:, :2] @ aj.T).T + mats[k][:, 2]
            before.append(np.linalg.norm(aj - rj, axis=1)[ALIGN_JOINTS].mean() / height)
            after.append(np.linalg.norm(moved - rj, axis=1)[ALIGN_JOINTS].mean() / height)
            if np.linalg.norm(moved - rj, axis=1)[[18, 19, 20, 21]].max() / height > args.max_arm:
                exclude.append(n)
    stats = {"joint_distance_before": float(np.median(before)), "joint_distance_after": float(np.median(after)),
             "scale_median": float(np.median(smoothed[:, 0])), "angle_deg_max": float(np.degrees(np.abs(smoothed[:, 1])).max()),
             "shift_px_median": float(np.median(np.linalg.norm(smoothed[:, 2:], axis=1))),
             "excluded_for_arms": len(exclude), "max_arm": args.max_arm}

    # previews
    for k, n in enumerate(names):
        if k % args.preview_every or n not in record:
            continue
        src_img = cv2.imread(os.path.join(frames_dir, n))
        moved = cv2.warpAffine(src_img, mats[k], (W, H), flags=cv2.INTER_LINEAR)
        cap = cv2.VideoCapture(real_video)
        real_vm = cv2.imread(os.path.join(out, "vm", n))
        if args.mesh_parts:
            ssdp = cv2.imread(os.path.join(out, "ssdp", n))
            body_px = ssdp.max(2) > 0
        else:
            iuv = cv2.imread(os.path.join(out, "iuv", n))
            ssdp = IUV2SSDP(iuv)
            body_px = iuv[:, :, 0] > 0
        check = moved.copy()
        contours, _ = cv2.findContours(body_px.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(check, contours, -1, (0, 255, 0), 2)
        for p in record[n]["joints"][ALIGN_JOINTS]:
            cv2.circle(check, tuple(int(v) for v in p), 5, (0, 0, 255), -1)
        if n in ai_joints:
            for p in (mats[k][:, :2] @ ai_joints[n][ALIGN_JOINTS].T).T + mats[k][:, 2]:
                cv2.circle(check, tuple(int(v) for v in p), 4, (255, 0, 0), -1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, real = cap.read()
        cap.release()
        real = cv2.resize(real, (round(real.shape[1] * H / real.shape[0]), H))
        x0 = (real.shape[1] - W) // 2
        real = real[:, x0:x0 + W]
        cv2.imwrite(os.path.join(out, "preview", n.replace(".png", ".jpg")),
                    np.concatenate([real, check, real_vm[:, :, :3], ssdp], 1), [cv2.IMWRITE_JPEG_QUALITY, 88])

    np.savez(os.path.join(out, "body.npz"), names=np.array(list(record)),
             **{key: np.stack([r[key] for r in record.values()]) for key in ["joints", "thetas", "betas", "cam_trans"]})
    info = {"frames": frames_dir, "masks": masks_dir, "size": [W, H], "count": len(names), "missing": missing,
            "exclude": exclude,
            "inputs_from": real_video, "fast_inputs": args.fast_inputs, "targets_aligned_by": "align.npz",
            "ssdp_from": "body model (RTV/live_inputs.BodyParts)" if args.mesh_parts else "DensePose",
            "alignment": stats, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out, "info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"done: {len(record)} frames in {time.time() - t0:.0f}s; nobody found in {len(missing)} {missing[:10]}")
    print("alignment: " + json.dumps(stats))


if __name__ == "__main__":
    main()
