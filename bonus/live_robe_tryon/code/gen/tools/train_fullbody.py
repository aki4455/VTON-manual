"""Trains a full-body garment model on a dataset made by fullbody_dataset.py, with RTV's own models, losses and
optimisers (RTV publishes only its upper-body training script):
- --model rnn (default): RTV's recurrent pix2pixHD (ConvLSTM), as in its full-body garments (coat_seq, han_seq):
  trained on runs of --seq-len consecutive frames, with a loss on the motion (optical flow) between them;
- --model single: RTV's single-frame pix2pixHD (as its upper-body garments).
Losses: GAN, discriminator features, VGG, mask L1 (and, for rnn, the motion loss). Learning rate 0.0002, kept
for --epochs, then lowered to 0 over --epochs-decay. An epoch is --samples-per-epoch random runs of frames.

Checkpoints go to <out>/<name>/ (latest_net_G.pth: RTV's try-on loads it from rtv_ckpts/<name>/). The latest is
saved every --save-minutes and at the end of each epoch; --continue resumes from it. Every --sample-every steps
a picture of input, target and output is saved in <out>/<name>/samples/. Progress: <out>/<name>/train.log.

On a shared GPU: --bf16 runs the models' forward pass in bfloat16 (about half the memory for the in-between
results; same number range as float32, so no loss scaling is needed), and --gpu-memory-gib caps this process's
GPU memory, so that if it needs more, this training stops with "out of memory", not another program.

Runs in the `rtv` conda environment, from any folder.

usage: python train_fullbody.py --data <dataset dir> --name red_robe_seq_576 --out <checkpoints dir>
                                [--height 576 --width 432] [--model rnn --seq-len 8] [--epochs 20 --epochs-decay 20]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fullbody_data import RTV, FullBodyGarmentSeq, worker_init  # noqa: E402


def init_from(source, folder, input_nc, skip):
    """This model's first checkpoint from a trained one: the discriminator copied, the generator copied or, with skip,
    made into an RNNSkipGenerator whose skip path at first changes nothing (RNNSkipGenerator.identity_skip)."""
    import shutil

    import torch
    from model.pix2pixHD.networks import RNNSkipGenerator, get_norm_layer

    os.makedirs(folder, exist_ok=True)
    shutil.copy(os.path.join(source, "latest_net_D.pth"), os.path.join(folder, "latest_net_D.pth"))
    state = torch.load(os.path.join(source, "latest_net_G.pth"), map_location="cpu", weights_only=True)
    if skip:
        net = RNNSkipGenerator(input_nc, 4, 64, 4, 9, get_norm_layer("instance"))  # RTV's defaults (base_options.py)
        missing, unexpected = net.load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith("skip.") for k in missing):
            raise RuntimeError(f"{source} does not fit an RNNSkipGenerator: {missing} {unexpected}")
        state = net.state_dict()
    torch.save(state, os.path.join(folder, "latest_net_G.pth"))
    print(f"started from {source}{' (skip path added)' if skip else ''}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=576)
    ap.add_argument("--width", type=int, default=432)
    ap.add_argument("--model", choices=["rnn", "single"], default="rnn")
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--epochs-decay", type=int, default=20)
    ap.add_argument("--samples-per-epoch", type=int, default=0, help="default: frames / seq-len")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save-minutes", type=float, default=20)
    ap.add_argument("--sample-every", type=int, default=500)
    ap.add_argument("--continue", dest="resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (for a speed test)")
    ap.add_argument("--bf16", action="store_true", help="forward pass in bfloat16 (less GPU memory)")
    ap.add_argument("--gpu-memory-gib", type=float, default=0, help="cap this process's GPU memory (0: no cap)")
    ap.add_argument("--drop-vm", type=float, default=0.0, help="textured datasets: share of runs with the checkerboard "
                    "drawing blanked, so the network learns to use the garment's texture")
    ap.add_argument("--skip", action="store_true", help="rnn: the generator's last layers also see the input pictures "
                    "at full size (RNNSkipGenerator), so fine detail of the texture can reach the output")
    ap.add_argument("--init-from", help="a trained model's folder to start from (its latest_net_G/D.pth), when this "
                    "model has no checkpoint yet; with --skip its generator gets the skip path, at first passing "
                    "nothing new (the same output as the old model)")
    args = ap.parse_args()
    data, out = os.path.abspath(args.data), os.path.abspath(args.out)
    if args.model == "single":
        args.seq_len = 1

    import json
    input_nc = 9 if "tex" in json.load(open(os.path.join(data, "info.json"))) else 6  # texture_dataset.py: 3 more
    os.chdir(RTV)  # RTV's code loads some files by relative paths
    sys.path.insert(0, RTV)
    if args.init_from and not os.path.exists(os.path.join(out, args.name, "latest_net_G.pth")):
        init_from(os.path.abspath(args.init_from), os.path.join(out, args.name), input_nc, args.skip)
        args.resume = True  # RTV's model loads latest_net_G/D.pth from this model's folder
    sys.argv = [sys.argv[0], "--name", args.name, "--checkpoints_dir", out, "--gpu_ids", "0",
                "--model", "pix2pixHD_RNN_RGBA" if args.model == "rnn" else "pix2pixHD_RGBA",
                "--input_nc", str(input_nc), "--output_nc", "4", "--batchSize", str(args.batch),
                "--niter", str(args.epochs), "--niter_decay", str(args.epochs_decay), "--no_html"] + \
        (["--continue_train"] if args.resume else []) + (["--netG", "rnn_skip"] if args.skip else [])
    import numpy as np
    import torch
    from model.pix2pixHD.models import create_model
    from options.train_options import TrainOptions
    from PIL import Image

    if args.gpu_memory_gib:
        total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gib / total_gib), 0)
    opt = TrainOptions().parse()
    folder = os.path.join(out, args.name)
    os.makedirs(os.path.join(folder, "samples"), exist_ok=True)
    if args.skip:  # RTV's try-on (VITON/viton_fullbody_seq.make_pix2pix_model) reads it to build the same generator
        with open(os.path.join(folder, "netG.txt"), "w") as fh:
            fh.write("rnn_skip\n")
    log_file = open(os.path.join(folder, "train.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    dataset = FullBodyGarmentSeq(data, args.height, args.width, args.seq_len, augment=True, drop_vm=args.drop_vm)
    per_epoch = args.samples_per_epoch or max(1, len(dataset.order) // args.seq_len)
    sampler = torch.utils.data.RandomSampler(dataset, replacement=False, num_samples=per_epoch)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                                         pin_memory=True, drop_last=True, worker_init_fn=worker_init,
                                         persistent_workers=args.workers > 0)
    model = create_model(opt)
    m = model.module if hasattr(model, "module") else model
    iter_path = os.path.join(folder, "iter.txt")
    start_epoch = int(np.loadtxt(iter_path, delimiter=",", dtype=int)[0]) if args.resume and os.path.exists(iter_path) else 1
    if args.resume and start_epoch > args.epochs:  # the learning rate was lowered in the epochs already done
        for _ in range(start_epoch - 1 - args.epochs):
            m.update_learning_rate()
    total = args.epochs + args.epochs_decay
    log(f"training {args.name}: {args.model} model, {input_nc} input channels, crop {args.height}x{args.width}, runs of {args.seq_len} frames, "
        f"batch {args.batch}{', bfloat16' if args.bf16 else ''}"
        f"{f', GPU memory cap {args.gpu_memory_gib:g} GiB' if args.gpu_memory_gib else ''}; {len(dataset)} runs available, {per_epoch} per epoch; epochs {start_epoch}..{total}")

    step, t_start, last_save = 0, time.time(), time.time()
    for epoch in range(start_epoch, total + 1):
        t_epoch, sums, n = time.time(), {}, 0
        for x, y in loader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            show = args.sample_every and step % args.sample_every == 0
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
                if args.model == "rnn":
                    losses, generated = m.train_forward(x, y, infer=show)
                else:
                    losses, generated = model(x[:, 0], y[:, 0], infer=show)
            losses = [torch.mean(v) if not isinstance(v, (int, float)) else v for v in losses]
            d = dict(zip(m.loss_names, losses))
            loss_d = (d["D_fake"] + d["D_real"]) * 0.5
            loss_g = d["G_GAN"] + d.get("G_GAN_Feat", 0) + d.get("G_VGG", 0)
            m.optimizer_G.zero_grad()
            loss_g.backward()
            m.optimizer_G.step()
            m.optimizer_D.zero_grad()
            loss_d.backward()
            m.optimizer_D.step()
            for k, v in d.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            n += 1
            step += 1
            if show and generated is not None:
                g = generated.detach().float()
                g = g[0, -1] if g.dim() == 5 else g[0]
                xi, yi = x[0, -1].float(), y[0, -1].float()
                rgb = lambda t: ((t.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).byte().cpu().numpy()
                alpha = lambda t: (t.clamp(0, 1) * 255).byte().cpu().numpy()[:, :, None].repeat(3, 2)
                tiles = [rgb(xi[[2, 1, 0]]), rgb(xi[3:6])] + ([rgb(xi[6:9])] if xi.shape[0] > 6 else []) + \
                    [rgb(yi[:3]), alpha(yi[3]), rgb(g[:3]), alpha(g[3])]
                Image.fromarray(np.concatenate(tiles, 1)).save(
                    os.path.join(folder, "samples", f"e{epoch:03d}_s{step:07d}.jpg"), quality=90)
            if step % 50 == 0:
                per_step = (time.time() - t_start) / step
                left = ((total - epoch) * per_epoch // args.batch + (per_epoch // args.batch - n)) * per_step
                log(f"epoch {epoch}/{total} step {n}/{per_epoch // args.batch}: "
                    + ", ".join(f"{k} {v / n:.3f}" for k, v in sums.items())
                    + f"; {per_step:.2f}s per step; about {left / 3600:.1f} h left; "
                      f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
            if time.time() - last_save > args.save_minutes * 60:
                m.save("latest")
                np.savetxt(iter_path, (epoch, 0), delimiter=",", fmt="%d")
                last_save = time.time()
            if args.max_steps and step >= args.max_steps:
                log(f"stopping after {step} steps (--max-steps); {(time.time() - t_start) / step:.2f}s per step; "
                    f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
                return
        log(f"end of epoch {epoch}/{total}: " + ", ".join(f"{k} {v / max(n, 1):.3f}" for k, v in sums.items())
            + f"; took {time.time() - t_epoch:.0f}s")
        m.save("latest")
        if epoch % 5 == 0 or epoch == total:
            m.save(epoch)
        np.savetxt(iter_path, (epoch + 1, 0), delimiter=",", fmt="%d")
        last_save = time.time()
        if epoch > args.epochs:
            m.update_learning_rate()
    log(f"done: {total} epochs in {(time.time() - t_start) / 3600:.1f} h")


if __name__ == "__main__":
    main()
