"""TRELLIS (microsoft/TRELLIS-image-large) on the turban's cut-out: a 3D turban per seed, saved as plain arrays
(mesh vertices / faces / colours, and the 3D Gaussians' places and colours). python run_trellis.py <rgba png> <out dir> seeds
Several views of the same turban (task 8: cut from the turning video by turban_cut.py), the front first:
    python run_trellis.py <png>,<png>,... <out dir> seeds [stochastic|multidiffusion]"""
import os, sys, time
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")
sys.path.insert(0, "/home/user/projects/VTON-advanced/ext/TRELLIS")
import types
_o3d = types.ModuleType("open3d"); _o3d.geometry = types.SimpleNamespace(TriangleMesh=object)
sys.modules.setdefault("open3d", _o3d)  # (only the text pipeline uses it; not installed)
# (FlexiCubes only checks its inputs' shapes with kaolin: not installed)
_k, _ku, _kt = (types.ModuleType(n) for n in ("kaolin", "kaolin.utils", "kaolin.utils.testing"))
_kt.check_tensor = lambda *a, **k: True
_k.utils, _ku.testing = _ku, _kt
for _n, _m in (("kaolin", _k), ("kaolin.utils", _ku), ("kaolin.utils.testing", _kt)):
    sys.modules.setdefault(_n, _m)
import numpy as np
import torch
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline

src, out = sys.argv[1], sys.argv[2]
seeds = [int(s) for s in sys.argv[3].split(",")]
srcs = src.split(",")
mode = sys.argv[4] if len(sys.argv) > 4 else "stochastic"
os.makedirs(out, exist_ok=True)
t0 = time.time()
pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
pipe.cuda()
print("loaded in %.0f s" % (time.time() - t0), flush=True)
images = [Image.open(p) for p in srcs]
image = images[0]
for k, im in enumerate(images):
    pipe.preprocess_image(im).save(os.path.join(out, "input_518.png" if len(images) == 1 else f"input_518_{k}.png"))
for seed in seeds:
    t0 = time.time()
    o = pipe.run(image, seed=seed, formats=["gaussian", "mesh"]) if len(images) == 1 else \
        pipe.run_multi_image(images, seed=seed, formats=["gaussian", "mesh"], mode=mode)
    m, g = o["mesh"][0], o["gaussian"][0]
    d = dict(vertices=m.vertices.float().cpu().numpy(), faces=m.faces.int().cpu().numpy())
    if getattr(m, "vertex_attrs", None) is not None:
        d["vertex_attrs"] = m.vertex_attrs.float().cpu().numpy()
    d["g_xyz"] = g.get_xyz.float().detach().cpu().numpy()
    fd = g._features_dc.float().detach().cpu().numpy().reshape(len(d["g_xyz"]), -1)
    d["g_rgb"] = np.clip(0.28209479177387814 * fd[:, :3] + 0.5, 0, 1)
    d["g_opacity"] = g.get_opacity.float().detach().cpu().numpy().reshape(-1)
    d["g_scale"] = g.get_scaling.float().detach().cpu().numpy()
    np.savez_compressed(os.path.join(out, f"seed{seed}.npz"), **d)
    print("seed", seed, "%.0f s:" % (time.time() - t0), "mesh", d["vertices"].shape, d["faces"].shape,
          "attrs", d.get("vertex_attrs", np.zeros((0, 0))).shape, "gaussians", d["g_xyz"].shape,
          "range", d["vertices"].min(0).round(3), d["vertices"].max(0).round(3), flush=True)
