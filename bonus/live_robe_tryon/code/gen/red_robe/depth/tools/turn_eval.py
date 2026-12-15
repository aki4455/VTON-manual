"""The turning plan's task 4: networks against the AI teacher on people held out of the training, per turn.

    cd gen && ~/miniconda3/envs/rtv/bin/python red_robe/depth/tools/turn_eval.py <garment> <label>=<checkpoint> [...]
           [--json <file>]

The measure of gen/tools/key8_eval.py (overlap of the network's robe with the teacher's robe, 1 = the same outline;
too much / too little: shares of the teacher's robe; the same fixed random numbers), on every held-out person
(key8_train.held_out: 1 in 25 photo people, 1 in 25 video clips with all their pictures), per turn: facing (under 30°),
half-turned (30-59°), side (60-119°), back (120° and more), by the person's training file. The networks see the same
pictures, so the numbers of two networks can be compared person by person ("better": the share of people whose
overlap is higher with the first network than with the other, by more than 0.005).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/user/projects/VTON-advanced/gen/tools")
import key8_train as K  # noqa: E402
import live_ai_net as N  # noqa: E402

BINS = ["facing", "half-turned", "side", "back"]


def bin_of(turn):
    a = abs(((float(turn) + 180) % 360) - 180)
    return BINS[0] if a < 30 else BINS[1] if a < 60 else BINS[2] if a < 120 else BINS[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("garment")
    ap.add_argument("nets", nargs="+", help="label=checkpoint (a key8_train.py checkpoint with 'ema', or a net.pt)")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    spec = K.garment_spec.load(args.garment)
    K.D = spec.prep_dir
    K.COLOUR_MIN = 0.70 if K.garment_spec.red_check(spec) else 0.50
    K.SIZE_MIN = 0.10 if spec.category == "one-pieces" else 0.04
    val = K.Data(K.held_out)
    bins = [bin_of(t) for t in val.turn]
    new = [i.startswith("mx") for i in val.ids]
    res = {}
    for item in args.nets:
        label, path = item.split("=", 1)
        net = N.Net().cuda().eval()
        net.load_state_dict(torch.load(path, map_location="cuda", weights_only=True)["ema"])
        rows = []
        with torch.no_grad():
            for a in range(0, len(val.ids), 4):
                torch.manual_seed(a)
                s = K.augment(val.batch(list(range(a, min(a + 4, len(val.ids))))), train=False)
                r = N.assemble(*[v.float() for v in net(s["x"], s["low"])])
                ok = (s["ign"] < 0.5) & ~((s["bare"] > 0.5) & (s["cov0"] > 0.5))
                T, m = s["alpha"] > 0.5, r["alpha"] > 0.5
                for k in range(T.shape[0]):
                    t, v, o = T[k], m[k], ok[k]
                    i, un, n = (t & v & o).sum().item(), ((t | v) & o).sum().item(), max((t & o).sum().item(), 1)
                    rows.append([i / max(un, 1), (v & ~t & o).sum().item() / n, (t & ~v & o).sum().item() / n])
        res[label] = np.array(rows)
        del net
        torch.cuda.empty_cache()
    out = dict(garment=args.garment, people=len(val.ids), ids=val.ids, bins=bins, nets={})
    labels = list(res)
    print(f"{args.garment}: {len(val.ids)} held-out people ({sum(new)} from the video clips)")
    for label in labels:
        v = res[label]
        out["nets"][label] = dict(per_person=v.round(4).tolist())
        for group in BINS + ["turned (half-turned, side, back)", "all"]:
            sel = np.array([(b == group) or (group.startswith("turned") and b != "facing") or group == "all" for b in bins])
            if not sel.any():
                continue
            w = v[sel]
            line = (f"{label:10s} {group:33s} {sel.sum():4d} people  overlap {w[:, 0].mean():.3f} (worst tenth "
                    f"{np.percentile(w[:, 0], 10):.3f})  too much {w[:, 1].mean():.3f}  too little {w[:, 2].mean():.3f}")
            if label != labels[0]:
                d = res[labels[0]][sel, 0] - w[:, 0]
                line += f"  | {labels[0]} better for {np.mean(d > 0.005):.0%}, worse for {np.mean(d < -0.005):.0%}"
            print(line)
            out["nets"][label][group] = dict(people=int(sel.sum()), overlap=round(float(w[:, 0].mean()), 4),
                                             worst_tenth=round(float(np.percentile(w[:, 0], 10)), 4),
                                             too_much=round(float(w[:, 1].mean()), 4), too_little=round(float(w[:, 2].mean()), 4))
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
