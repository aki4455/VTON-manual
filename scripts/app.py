"""The demo: Describe It, Try It On -- one Gradio page.

  1. Your photo  -- taken with the webcam (or one of 6 demo persons from the test set); pose check.
  2. Describe it -- type what you want in Uzbek, Russian or English; see the top 5 of the catalog.
  3. Try it on   -- CatVTON, our own trained engine (Engine C) or the classical engine; the result is stamped
                   "AI-generated".

Privacy: photos are kept in memory only (Gradio's upload cache is a RAM folder, cleaned every minute);
nothing is saved. Gradio's usage analytics are switched off.
Fallback ladder (proposal's plan B): CatVTON -> cached result (demo persons) -> classical; Engine C -> classical.

Run:  python scripts/app.py   (listens on 127.0.0.1:7860; open it through the SSH tunnel)
"""
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
_tmp = Path(tempfile.gettempdir()) / "dtio_gradio"          # /tmp is a RAM disk on our server
_tmp.mkdir(exist_ok=True)
os.environ["GRADIO_TEMP_DIR"] = str(_tmp)

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import data, masks, paths  # noqa: E402
from dtio.search.methods import GarmentSearch  # noqa: E402

CATALOG = [json.loads(l) for l in open(paths.ANNOT / "catalog.jsonl", encoding="utf-8")]
BY_ID = {c["id"]: c for c in CATALOG}
try:
    RRF_K = json.loads((paths.RESULTS / "search_results.json").read_text())["best_k"]
except (OSError, KeyError):
    RRF_K = 60
SEARCH = GarmentSearch(CATALOG, rrf_k=RRF_K)
SPLITS = data.splits()
DEMO_PERSONS = SPLITS["cache_persons"]
CACHE_DIR = paths.RUNS / "cache"
QUERIES = [json.loads(l) for l in open(paths.ANNOT / "queries.jsonl", encoding="utf-8")]
# Example queries for the demo: three garments whose queries the hybrid search ranks in the top 3 in all three
# languages (checked) and that have cached try-on results. The honest averages are in the report (Table 1).
BY_QUERY = {q["id"]: q for q in QUERIES}
EXAMPLES = [[BY_QUERY[g][lang]] for g in ["08877_00", "01188_00", "07599_00"] for lang in ("uz", "ru", "en")]

ENGINES = {}


def engine(name):
    """Engines are loaded on first use (CatVTON takes ~5 s and 2-4 GB of GPU memory)."""
    if name not in ENGINES:
        from dtio.tryon import load_engine
        if name == "fast":
            ENGINES[name] = load_engine("catvton", version="vitonhd", size=(384, 512), steps=20)
        elif name == "refine":                  # Engine C: designed and trained in this project
            # REFINE_WEIGHTS: another file in models/refine/ (a preview during training); default: the final model
            ENGINES[name] = load_engine("refine", weights=os.environ.get("REFINE_WEIGHTS", "refine_unet_B.pt"))
        else:
            ENGINES[name] = load_engine("classical")
    return ENGINES[name]


_PERSON = None


def person_processor():
    global _PERSON
    if _PERSON is None:
        from dtio.person import PersonProcessor
        _PERSON = PersonProcessor()
    return _PERSON


def stamp(img, text="AI-generated"):
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img, "RGBA")
    size = max(12, img.width // 22)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:
        font = ImageFont.load_default()
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font)
    w, h = x1 - x0, y1 - y0
    pad = size // 3
    X, Y = img.width - w - 3 * pad, img.height - h - 3 * pad
    d.rectangle([X - pad, Y - pad, X + w + pad, Y + h + pad + 2], fill=(0, 0, 0, 150))
    d.text((X - x0, Y - y0), text, fill=(255, 255, 255, 255), font=font)
    return img


def overlay(person, mask):
    a = np.asarray(person.convert("RGB"), np.float32)
    m = np.asarray(mask.convert("L").resize(person.size))[..., None] > 127
    return Image.fromarray(np.where(m, a * 0.45 + np.array([40, 200, 255]) * 0.55, a).astype(np.uint8))


def log(event):
    """One line per step in logs/app.log. Never photos or query text (privacy)."""
    print(time.strftime("%H:%M:%S"), event, flush=True)


# ---------------- step 1: the person ----------------

def use_webcam(photo):
    if photo is None:
        log("photo: none taken yet")
        gr.Warning("Take a photo first: click the camera button inside the picture box, then press “Use this photo”.")
        return None, None, "Take a photo first."
    try:
        r = person_processor()(photo)
    except Exception as e:      # keep the page alive
        traceback.print_exc()
        log(f"photo: processing failed ({type(e).__name__})")
        gr.Warning(f"Could not process the photo: {e}")
        return None, None, f"Could not process the photo: {e}"
    if not r["ok"]:
        log("photo: rejected - " + r["message"])
        gr.Warning(r["message"] + " Or use a Demo person.", title="Photo not accepted")
        return None, r.get("person"), "❌ " + r["message"]
    reg = r["regions"]
    face = reg["face"] & ~(np.asarray(r["mask"]) > 127)
    skin = np.median(np.asarray(r["person"])[face], 0) if face.sum() > 50 else None
    st = {"kind": "webcam", "person": r["person"], "mask": r["mask"], "kp": r["kp"], "skin": skin,
          "keep": reg["arms"], "background": r["labels"] == 0}
    log("photo: accepted")
    return st, overlay(r["person"], r["mask"]), "✅ " + r["message"] + " The blue area will be redrawn."


def use_demo(evt: gr.SelectData):
    pid = DEMO_PERSONS[evt.index]
    log(f"photo: demo person {pid}")
    person, mask = data.person(pid), data.tryon_mask(pid)
    parse = data.person_parse(pid)
    face = np.isin(parse, masks.DATASET["face"]) & ~(np.asarray(mask) > 127)
    st = {"kind": "demo", "id": pid, "person": person, "mask": mask, "kp": data.keypoints(pid),
          "skin": np.median(np.asarray(person)[face], 0) if face.sum() > 50 else None,
          "keep": None, "background": (parse == 0) & ~(np.asarray(mask) > 127)}
    return st, overlay(person, mask), f"✅ Demo person {pid} (VITON-HD test set). The blue area will be redrawn."


# ---------------- step 2: search ----------------

def search(query, method):
    if not query or not query.strip():
        return [], None, "Type what you are looking for, in Uzbek, Russian or English."
    m = {"Hybrid (recommended)": "hybrid", "Meaning (E5)": "dense", "Keywords (BM25)": "bm25"}[method]
    hits, ms = SEARCH.search(query.strip(), k=5, method=m)
    gal = [(str(paths.SUBSET / "cloth" / f"{gid}.png"), f"{i + 1}. {BY_ID[gid]['sentence']}") for i, (gid, _) in enumerate(hits)]
    return gal, [gid for gid, _ in hits], f"Top 5 of {len(CATALOG)} garments in {ms:.0f} ms ({m}). Click one to choose it."


def choose(hits, evt: gr.SelectData):
    if not hits:
        return None, "Search first."
    gid = hits[evt.index]
    return gid, f"Chosen: **{BY_ID[gid]['sentence']}**"


# ---------------- step 3: try on ----------------

def try_on(st, gid, mode):
    if st is None:
        log("try-on: no accepted photo yet")
        gr.Warning("Step 1 first: take a photo and press “Use this photo” (it must say “Pose OK”), "
                   "or click a Demo person.", title="No photo yet")
        return None, "Step 1 first: take a photo (or pick a demo person)."
    if gid is None:
        log("try-on: no garment chosen yet")
        gr.Warning("Step 2 first: search, then click one of the five garments.", title="No garment yet")
        return None, "Step 2 first: search and click a garment."
    garment, gmask, parts = data.garment(gid), data.garment_mask(gid), data.garment_parts(gid)
    # A 768x1024 option ("mix" weights) was removed: on the benchmark it was slower, scored worse and often
    # changed the garment's colour (results/tryon_table.md, results/colour_check.md).
    order = {"CatVTON (diffusion model, GPU, 384×512, 20 steps)": ["fast", "cache", "classical"],
             "Ours: classical warp + our trained network (GPU)": ["refine", "classical"],
             "Classical (no AI model, CPU)": ["classical"]}[mode]
    notes = []
    for step in order:
        try:
            t0 = time.perf_counter()
            if step == "cache":
                f = CACHE_DIR / f"{st.get('id')}__{gid}.png"
                if st["kind"] != "demo" or not f.exists():
                    continue
                out, what = Image.open(f).convert("RGB"), "the cached CatVTON result (made before)"
            elif step == "refine":
                out = engine("refine").try_on(st["person"], st["mask"], garment, gmask, kp=st["kp"],
                                              garment_parts=parts, skin_rgb=st["skin"], keep=st["keep"],
                                              background=st["background"])
                what = "our engine C (the classical warp + our network, trained in this project)"
            elif step == "classical":
                out = engine("classical").try_on(st["person"], st["mask"], garment, gmask, kp=st["kp"],
                                                 garment_parts=parts, skin_rgb=st["skin"], keep=st["keep"],
                                                 background=st["background"])
                what = "the classical engine (perspective + thin-plate spline), CPU"
            else:
                person = Image.fromarray(masks.grey_out(st["person"], st["mask"]))
                out = engine(step).try_on(person, st["mask"], garment, gmask, seed=0)
                what = "the CatVTON model (384×512, 20 steps)"
            dt = time.perf_counter() - t0
            log(f"try-on: done with {step} in {dt:.1f} s")
            msg = f"Done in {dt:.1f} s with {what}."
            if notes:
                msg += " (" + "; ".join(notes) + ")"
            return stamp(out), msg
        except Exception as e:
            traceback.print_exc()
            log(f"try-on: {step} failed ({type(e).__name__})")
            notes.append(f"{step} failed: {type(e).__name__}")
    return None, "Sorry, every engine failed: " + "; ".join(notes)


# ---------------- the page ----------------

with gr.Blocks(title="Describe It, Try It On", delete_cache=(60, 60)) as demo:
    gr.Markdown("## Describe It, Try It On\nMultilingual garment search (Uzbek · Russian · English) connected to "
                "virtual try-on. **Results are AI-generated.** Photos are processed in memory and not stored.")
    st_person, st_hits, st_garment = gr.State(None), gr.State(None), gr.State(None)
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 1 · Your photo")
            with gr.Tab("Webcam"):
                cam = gr.Image(sources=["webcam"], type="pil", label="Stand back so your shoulders and hips are visible")
                cam_btn = gr.Button("Use this photo", variant="primary")
            with gr.Tab("Demo person"):
                demo_gal = gr.Gallery(value=[str(paths.SUBSET / "person" / f"{p}.png") for p in DEMO_PERSONS],
                                      columns=3, height=300, label="Click a person (VITON-HD test set)", allow_preview=False)
            pose_msg = gr.Markdown()
            mask_view = gr.Image(label="Try-on area (blue)", interactive=False, height=320)
        with gr.Column():
            gr.Markdown("### 2 · Describe the garment")
            query = gr.Textbox(label="Your words, in any of the three languages",
                               placeholder="masalan: oq futbolka qizil yurak bilan / белая футболка / white t-shirt")
            method = gr.Radio(["Hybrid (recommended)", "Meaning (E5)", "Keywords (BM25)"], value="Hybrid (recommended)",
                              label="Search method")
            go = gr.Button("Search", variant="primary")
            gr.Examples(EXAMPLES, inputs=[query], label="Example queries: 3 garments, each in Uzbek, Russian and English")
            hits_gal = gr.Gallery(columns=5, height=220, label="Top 5", allow_preview=False)
            search_msg = gr.Markdown()
        with gr.Column():
            gr.Markdown("### 3 · Try it on")
            mode = gr.Radio(["CatVTON (diffusion model, GPU, 384×512, 20 steps)", "Ours: classical warp + our trained network (GPU)",
                             "Classical (no AI model, CPU)"], value="CatVTON (diffusion model, GPU, 384×512, 20 steps)",
                            label="Engine")
            btn = gr.Button("Try it on", variant="primary")
            result_msg = gr.Markdown()
            result = gr.Image(label="Result", interactive=False, height=480)

    cam_btn.click(use_webcam, [cam], [st_person, mask_view, pose_msg])
    demo_gal.select(use_demo, None, [st_person, mask_view, pose_msg])
    go.click(search, [query, method], [hits_gal, st_hits, search_msg])
    query.submit(search, [query, method], [hits_gal, st_hits, search_msg])
    hits_gal.select(choose, [st_hits], [st_garment, search_msg])
    btn.click(try_on, [st_person, st_garment, mode], [result, result_msg])

if __name__ == "__main__":
    print("Loading the models, so that the first try-on is fast ...", flush=True)
    try:
        engine("fast")
        person_processor()
        engine("refine")
    except Exception:            # the page still works: the classical engine needs no GPU
        traceback.print_exc()
    demo.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=7860, share=False,
                                                    allowed_paths=[str(paths.SUBSET)])
