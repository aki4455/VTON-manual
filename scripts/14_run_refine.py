"""Step 14 (Engine C): run our trained U-Net on the 300 paired and 300 unpaired benchmark pairs.

Exactly the inputs of the classical engine in step 5 (same mask, same hints); the network then repairs the
classical result. Both training stages are run: A (reconstruction losses) and B (+ discriminator).
Writes runs/refine_A/<kind>/ and runs/refine_B/<kind>/ like steps 4 and 5; step 6 scores them.
Time per image = classical part (CPU) + network part (GPU).
Also writes results/refine_info.json: the network's size, the training data and time (read by steps 9 and 10).
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, gpu_share, masks, paths  # noqa: E402
from dtio.tryon import load_engine  # noqa: E402
from dtio.tryon.refine import IN_CH, RefineUNet, masked_mean, ssim_map  # noqa: E402

split = json.loads((paths.DATA / "refine" / "split.json").read_text())
assert not (set(split["train"]) | set(split["val"])) & set(data.ids())     # no benchmark person was trained on
STAGES = [a for a in sys.argv[1:] if a in ("A", "B")] or ["A", "B"]     # e.g. "python 14_run_refine.py A"
gpu_share.wait_until_free()
for stage in STAGES:
    weights = paths.MODELS / "refine" / f"refine_unet_{stage}.pt"
    if not weights.exists():
        print("no weights for stage", stage)
        continue
    eng = load_engine("refine", weights=weights.name)
    for kind in ["paired", "unpaired"]:
        out_dir = paths.RUNS / f"refine_{stage}" / kind
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with open(out_dir / "timing.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["person", "garment", "seconds", "peak_vram_gb", "seconds_classical", "seconds_network"])
            for p, g in data.pairs(kind):
                m = data.tryon_mask(p)
                mb = np.array(m) > 127
                person = data.person(p)
                parse = data.person_parse(p)
                face = np.isin(parse, masks.DATASET["face"]) & ~mb
                skin = np.median(np.array(person)[face], 0) if face.sum() > 50 else None
                img = eng.try_on(person, m, data.garment(g), data.garment_mask(g), kp=data.keypoints(p),
                                 garment_parts=data.garment_parts(g), skin_rgb=skin,
                                 background=(parse == 0) & ~mb)
                img.save(out_dir / f"{p}__{g}.png")
                L = eng.last
                w.writerow([p, g, f"{L['seconds']:.4f}", f"{torch.cuda.max_memory_allocated() / 1e9:.2f}",
                            f"{L['seconds_classical']:.4f}", f"{L['seconds_network']:.4f}"])
        print(stage, kind, f"{time.time() - t0:.0f} s", flush=True)

# facts for the slides and the report
info = {"params": sum(q.numel() for q in RefineUNet().parameters()), "n_train": len(split["train"]),
        "n_val": len(split["val"]), "stages": {}}
for stage in ["A", "B"]:
    log = paths.ROOT / "logs" / f"refine_train_{stage}.csv"
    if not (log.exists() and (paths.RUNS / f"refine_{stage}" / "paired" / "timing.csv").exists()):
        continue
    rows = list(csv.DictReader(open(log)))
    t = list(csv.DictReader(open(paths.RUNS / f"refine_{stage}" / "paired" / "timing.csv")))
    ck = torch.load(paths.MODELS / "refine" / f"refine_unet_{stage}.pt", map_location="cpu", weights_only=True)
    info["stages"][stage] = {
        "w_copy": float(ck.get("w_copy", 0.1)),             # stage A was saved before this field existed: 0.1
        "kept_epoch": round(float(ck["epoch"])), "kept": ck.get("keep", "last"),   # which checkpoint the engine uses
        "epochs": round(float(rows[-1]["epoch"])), "iterations": int(rows[-1]["iter"]),
        "minutes": float(rows[-1]["seconds"]) / 60,
        "val_l1_mask": float(rows[-1]["val_l1_mask"]), "val_ssim": float(rows[-1]["val_ssim"]),
        "val_ssim_start": float(rows[0]["val_ssim"]),
        "sec_classical_median": float(np.median([float(r["seconds_classical"]) for r in t])),
        "sec_network_median": float(np.median([float(r["seconds_network"]) for r in t]))}
    kr = [r for r in rows[1:] if round(float(r["epoch"])) == round(float(ck["epoch"]))]
    if kr:                                                  # the validation scores of the checkpoint the engine uses
        info["stages"][stage].update({f"kept_{k}": float(kr[0][k]) for k in ("val_l1_mask", "val_ssim", "val_lpips")
                                      if k in kr[0]})
info["train_hours"] = sum(v["minutes"] for v in info["stages"].values()) / 60

# the network alone on the CPU (4 threads, float32, one 384x512 picture): could engine C run without a GPU?
if "B" in info["stages"]:
    torch.set_num_threads(4)
    cpu_net = RefineUNet().eval()
    cpu_net.load_state_dict(torch.load(paths.MODELS / "refine" / "refine_unet_B.pt", map_location="cpu",
                                       weights_only=True)["model"])
    x = torch.randn(1, IN_CH, 512, 384)
    with torch.no_grad():
        cpu_net(x)                                          # warm-up
        ts = []
        for _ in range(5):
            t0 = time.time()
            cpu_net(x)
            ts.append(time.time() - t0)
    info["sec_network_cpu4"] = float(np.median(ts))


def val_classical():
    """The classical engine on the 100 validation people, measured exactly as validation is in training
    (batches of 10, L1 inside the mask, SSIM over the whole picture): the reference line of the training curve."""
    D = paths.DATA / "refine" / "items"
    rd = lambda i, k: np.asarray(Image.open(D / f"{i}_{k}"))                              # noqa: E731
    l1s, sss = [], []
    for b in range(0, len(split["val"]), 10):
        ids = split["val"][b:b + 10]
        pp = torch.from_numpy(np.stack([rd(i, "person.jpg") for i in ids])).permute(0, 3, 1, 2).float() / 127.5 - 1
        cc = torch.from_numpy(np.stack([rd(i, "classical.jpg") for i in ids])).permute(0, 3, 1, 2).float() / 127.5 - 1
        mm = (torch.from_numpy(np.stack([rd(i, "mask.png") for i in ids]))[:, None].float() / 255 > 0.5).float()
        l1s.append(masked_mean((cc - pp).abs(), mm).item())
        sss.append(ssim_map(cc, pp).mean().item())
    return {"l1_mask": float(np.mean(l1s)), "ssim": float(np.mean(sss))}


info["val_classical"] = val_classical()
(paths.RESULTS / "refine_info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
