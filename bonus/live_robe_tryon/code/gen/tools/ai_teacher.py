"""The AI teacher: FASHN VTON 1.5 dresses many different people in a garment (pairs for the live model, key 8 and after).

    cd gen && ~/miniconda3/envs/fashn/bin/python -u tools/ai_teacher.py [--garment red_robe]   (restartable: skips what is done)
reads  data/train_people/crops/<id>.jpg (576 x 1024) and crops_*.jsonl, and the garment's pictures (gen/garments/<name>/
garment.json, tools/garment_spec.py); writes <dressed>/<id>.jpg (486 x 864): data/train_people/dressed for the red robe,
dressed_<name> for the others. Ends with "teacher finished".

The model is the same as tools/fashn_run.py, with a faster sampler: 16 steps of a second-order method (Adams-Bashforth),
guidance only in the first 10: 5.5 s per picture instead of 12, nearly the same picture. People seen from behind get the
AI video's back view as the garment picture (the front photo would be painted on their back).
"""
import argparse
import glob
import json
import os
import queue
import random
import threading
import time

import cv2
import numpy as np
import torch
from PIL import Image

from fashn_vton import TryOnPipeline
from fashn_vton import pipeline as fp

import garment_spec

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "train_people")
CATEGORY_ID = {"tops": 1, "bottoms": 2, "one-pieces": 3}


class Teacher:
    def __init__(self, category="one-pieces"):
        self.pipe = TryOnPipeline(weights_dir=os.path.join(ROOT, "third_party", "fashn-vton-1.5", "weights"))
        self.m, self.garments, self.category = self.pipe.tryon_model, {}, category

    def garment(self, key, image, photo_type="model"):
        """image: PIL RGB. photo_type "model": worn by a person (its pose is used, the garment is cut out of the photo);
        "flat-lay": a product photo (no pose, the whole picture is the garment), as FASHN's own pipeline does."""
        p = self.pipe
        g = np.array(p.pre_resize(image, allow_upsampling=False))
        flat = photo_type == "flat-lay"
        pose = fp.draw_pose(fp.get_dummy_dw_keypoints() if flat else p.pose_model(g[..., ::-1]), g.shape[0], g.shape[1], grayscale=True)
        labels = fp.BODY_COVERAGE_TO_FASHN_LABELS.get(fp.CATEGORY_TO_BODY_COVERAGE.get(self.category))
        idx = [fp.FASHN_LABELS_TO_IDS[x] for x in labels]
        g = fp.create_garment_image(img_np=g, seg_pred=p.hp_model.predict(g), labels_to_segment_indices=idx, disable_masking=flat)
        self.garments[key] = (p.resize_pad_fn(g), p.resize_pad_fn(pose, interpolation=cv2.INTER_NEAREST_EXACT))

    def person(self, bgr):
        p = self.pipe
        a = np.array(p.pre_resize(Image.fromarray(bgr[..., ::-1]), allow_upsampling=False))
        pose = fp.draw_pose(p.pose_model(a[..., ::-1]), a.shape[0], a.shape[1], grayscale=True)
        return p.resize_pad_fn(a, mem_padding=True), p.resize_pad_fn(pose, interpolation=cv2.INTER_NEAREST_EXACT)

    @staticmethod
    def tensor(im):
        return fp.normalize_uint8_to_neg1_1(fp.numpy_to_torch(im).unsqueeze(0)).repeat(1, 1, 1, 1).to("cuda", torch.bfloat16)

    @torch.inference_mode()
    def sample(self, ca, pose, key, steps=16, guided=10, guidance=1.5, seed=42):
        g, gp = self.garments[key]
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        m = self.m
        x = torch.randn((1, m.channels_in, *m.input_shape), dtype=torch.bfloat16, device="cuda")
        kw = dict(person_poses=self.tensor(pose), garment_poses=self.tensor(gp), ca_images=self.tensor(ca),
                  garment_images=self.tensor(g), garment_categories=torch.tensor([CATEGORY_ID[self.category]], device="cuda"))
        ts, old, hold = fp.get_rf_schedule(num_steps=steps, mu=1.5), None, None
        for k in range(steps):
            t = torch.full((1,), ts[k], dtype=torch.bfloat16, device="cuda")
            if k < guided:
                r = m.forward_for_cfg(x, t, **kw)
                v = r["v_u"] + guidance * (r["v_c"] - r["v_u"])
            else:
                v = m(x, t, **kw)["x"]
            dt = ts[k + 1] - ts[k]
            step = v.float() if old is None else v.float() * (1 + dt / hold / 2) - old.float() * (dt / hold / 2)
            x = x + dt * step.to(x.dtype)
            old, hold = v, dt
        return x.float().clamp(-1, 1)[0]


def todo(out):
    rows = [json.loads(x) for f in sorted(glob.glob(os.path.join(D, "crops_*.jsonl"))) for x in open(f)]
    rows = [o for o in rows if not o["sitting"] and not os.path.exists(os.path.join(out, o["id"] + ".jpg"))]
    rank = {"front": 0, "side": 1, "back": 1}
    return sorted(rows, key=lambda o: (rank[o["view"]] if random.Random(o["id"]).random() > 0.35 else 0, random.Random(o["id"] + "x").random()))


def picture(path):
    """A garment picture as PIL RGB: transparent parts on white, at most 1600 pixels."""
    g = Image.open(path)
    if "A" in g.getbands():
        white = Image.new("RGB", g.size, "white")
        white.paste(g, mask=g.getchannel("A"))
        g = white
    g = g.convert("RGB")
    g.thumbnail((1600, 1600), Image.LANCZOS)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--garment", default="red_robe")
    spec = garment_spec.load(ap.parse_args().garment)
    torch.set_num_threads(6)
    out = spec.dressed_dir
    os.makedirs(out, exist_ok=True)
    T = Teacher(spec.category)
    T.garment("front", picture(spec.path("front")), spec.front_type)
    back = spec.path("back")
    T.garment("back", *((picture(back), spec.back_type) if back else (picture(spec.path("front")), spec.front_type)))
    print("teacher ready for", spec.name, "->", out, len(todo(out)), "pictures to do", flush=True)
    n, t0 = 0, time.time()
    while True:
        rows = todo(out)
        if not rows:
            break
        q = queue.Queue(maxsize=3)

        def load():
            for o in rows[:200]:  # (the list is read again after 200: new pictures may have come)
                try:
                    q.put((o, *T.person(cv2.imread(os.path.join(D, "crops", o["id"] + ".jpg")))))
                except Exception as e:
                    print("skipped", o["id"], type(e).__name__, e, flush=True)
                    open(os.path.join(out, o["id"] + ".jpg"), "wb").close()  # (an empty file: not tried again)
            q.put(None)

        threading.Thread(target=load, daemon=True).start()
        while True:
            it = q.get()
            if it is None:
                break
            o, ca, pose = it
            x = T.sample(ca, pose, "back" if o["view"] == "back" else "front")
            a = ((x + 1) * 127.5).round().clamp(0, 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
            p = os.path.join(out, o["id"])
            cv2.imwrite(p + ".part.jpg", a[:, 45:-45], [1, 96])  # (576 x 864 with 45 px of padding at both sides)
            os.replace(p + ".part.jpg", p + ".jpg")
            n += 1
            if n % 20 == 0:
                print(time.strftime("%H:%M:%S"), n, "pictures,", round((time.time() - t0) / n, 2), "s each,", len(rows) - 0, "in this list", flush=True)
    print("teacher finished:", n, "pictures", flush=True)


if __name__ == "__main__":
    main()
