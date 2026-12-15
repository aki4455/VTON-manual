"""Saves the FASHN human parser (SegFormer-B4, fashn-ai/fashn-human-parser in the Hugging Face cache; the one
garment_masks.py uses) as a plain PyTorch file for the live server, whose environment has no transformers:
RTV/live_parser.py rebuilds the same network in plain PyTorch, loads this file and builds a TensorRT engine from it.

Also saves the parser's class probabilities for a few test pictures (--check), so live_parser.py can check that its
network gives the same.

Classes: background, face, hair, top, dress, skirt, pants, belt, bag, hat, scarf, glasses, arms, hands, legs, feet,
torso, jewelry.

Runs in the `vtongen` conda environment (transformers).

usage: python export_parser.py [--out RTV/assets/parser/fashn_parser.pt] [--check picture.png ...]
"""
import argparse
import glob
import os

import numpy as np
import torch

RTV = "/home/user/projects/VTON-advanced/RTV"
CHECK_H, CHECK_W = 576, 320  # the live server's parser input (9:16 like its frames)


def main():
    from PIL import Image
    from transformers import SegformerForSemanticSegmentation

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RTV, "assets", "parser", "fashn_parser.pt"))
    ap.add_argument("--check", nargs="*", default=[])
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    path = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--fashn-ai--fashn-human-parser/snapshots/*/"))
    if not path:
        raise SystemExit("the FASHN human parser is not in the Hugging Face cache (fashn-ai/fashn-human-parser)")
    model = SegformerForSemanticSegmentation.from_pretrained(path[0]).eval()
    labels = [model.config.id2label[k] for k in sorted(model.config.id2label, key=int)]
    torch.save({"state_dict": model.state_dict(), "labels": labels}, args.out)
    print(f"{args.out} ({os.path.getsize(args.out) / 1e6:.0f} MB); classes: {', '.join(labels)}")
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    for k, picture in enumerate(args.check):
        img = Image.open(picture).convert("RGB").resize((CHECK_W, CHECK_H), Image.BILINEAR)
        x = (torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255 - mean) / std
        with torch.no_grad():
            p = model(pixel_values=x[None]).logits.softmax(1)[0].numpy()
        out = args.out.replace(".pt", f"_check{k}.npz")
        np.savez_compressed(out, x=x.numpy(), p=p)
        print(f"check {k}: {picture} -> {out}")


if __name__ == "__main__":
    main()
