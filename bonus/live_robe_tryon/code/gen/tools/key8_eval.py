"""How near the live AI robe (key 8) is to the AI teacher's on people who were not in the training, against key 7:
    cd gen && ~/miniconda3/envs/rtv/bin/python tools/key8_eval.py <checkpoint> [most people] [garment]
overlap (1 = the same outline), area, and how much is too much / too little (shares of the teacher's robe)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import key8_train as K
import live_ai_net as N

if len(sys.argv) > 3:  # (another garment than the red robe: its prepared pictures and colour check)
    K.D = K.garment_spec.load(sys.argv[3]).prep_dir
    K.COLOUR_MIN = 0.70 if K.garment_spec.red_check(K.garment_spec.load(sys.argv[3])) else 0.50
    K.SIZE_MIN = 0.10 if K.garment_spec.load(sys.argv[3]).category == "one-pieces" else 0.04
net = N.Net().cuda().eval()
net.load_state_dict(torch.load(sys.argv[1], map_location="cuda", weights_only=True)["ema"])
val = K.Data(K.held_out, int(sys.argv[2]) if len(sys.argv) > 2 else 200)
rows = {"key 7": [], "key 8": []}
with torch.no_grad():
    for a in range(0, len(val.ids), 4):
        torch.manual_seed(a)
        s = K.augment(val.batch(list(range(a, min(a + 4, len(val.ids))))), train=False)
        r = N.assemble(*[v.float() for v in net(s["x"], s["low"])])
        ok = (s["ign"] < 0.5) & ~((s["bare"] > 0.5) & (s["cov0"] > 0.5))
        T = s["alpha"] > 0.5
        for name, m in (("key 7", s["cov0"] > 0.5), ("key 8", r["alpha"] > 0.5)):
            for k in range(T.shape[0]):
                t, v, o = T[k], m[k], ok[k]
                i, un, n = (t & v & o).sum().item(), ((t | v) & o).sum().item(), max((t & o).sum().item(), 1)
                rows[name].append([i / max(un, 1), (v & o).sum().item() / n, (v & ~t & o).sum().item() / n, (t & ~v & o).sum().item() / n])
for name, v in rows.items():
    v = np.array(v)
    print(f"{name}: {len(v)} people, overlap {v[:, 0].mean():.3f} (worst tenth {np.percentile(v[:, 0], 10):.3f}), area {np.median(v[:, 1]):.2f}, "
          f"too much {v[:, 2].mean():.3f}, too little {v[:, 3].mean():.3f}")
