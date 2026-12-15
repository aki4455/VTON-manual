"""Step 10: the final report draft: report/report.docx (Word, editable) and report/report.md (same text).

All numbers come from results/*.json and all figures from results/figures/, so re-running this after
new results updates the report. Text in **bold** / *italic* uses a tiny markup.
"""
import csv
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401  (kept for easy landscape tables)
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import paths  # noqa: E402

OUT_DOCX = paths.ROOT / "report" / "report.docx"
OUT_MD = paths.ROOT / "report" / "report.md"
FIG = paths.RESULTS / "figures"
NAVY = RGBColor(0x1F, 0x20, 0x41)
TEXT_W = 6.3                                    # inches between the margins (A4, 2.5 cm margins)

S = json.loads((paths.RESULTS / "search_results.json").read_text())
T = json.loads((paths.RESULTS / "tryon_results.json").read_text())
CC_F = paths.RESULTS / "colour_check.json"
CC = json.loads(CC_F.read_text()) if CC_F.exists() else {}
MS_F = paths.RESULTS / "search_model_size.json"
MS = json.loads(MS_F.read_text()) if MS_F.exists() else {}
ST = S["per_split"]["test"]
LANGS = [("uz", "Uzbek"), ("ru", "Russian"), ("en", "English")]
METHODS = [("bm25", "BM25 (keywords)"), ("dense", "E5 (meaning)"), ("hybrid", f"Hybrid, k = {S['best_k']}")]


def run(name, kind):
    return T.get("runs", {}).get(f"{name}/{kind}")


def f2(x):
    return f"{x:.2f}"


def r5(lang, m):
    return f2(ST[lang][m]["R@5"])


STEP_RUNS = [(k, f"catvton_vitonhd_384x512_s{k}") for k in (5, 10, 20, 30, 50)]
STEP_RUNS = [(k, r) for k, r in STEP_RUNS if run(r, "paired") and run(r, "unpaired")]
C20P, C20U = run("catvton_vitonhd_384x512_s20", "paired"), run("catvton_vitonhd_384x512_s20", "unpaired")
CLP, CLU = run("classical", "paired"), run("classical", "unpaired")
MIX1024P, MIX1024U = run("catvton_mix_768x1024_s30", "paired"), run("catvton_mix_768x1024_s30", "unpaired")
MIX384P, MIX384U = run("catvton_mix_384x512_s30", "paired"), run("catvton_mix_384x512_s30", "unpaired")
REAL = T["real_photos"]["unpaired"]
# Engine C (ours): the final model is stage 2's checkpoint with the lowest validation LPIPS (a rule fixed before
# testing); stage 1 is the ablation without the discriminator. In the code the stages are called A and B (runs/refine_A, runs/refine_B).
CP, CU = run("refine_B", "paired"), run("refine_B", "unpaired")
C1P, C1U = run("refine_A", "paired"), run("refine_A", "unpaired")
INFO_F = paths.RESULTS / "refine_info.json"
INFO = json.loads(INFO_F.read_text()) if INFO_F.exists() else {}
HAVE_C = bool(CP and CU and C1P and C1U and INFO)
CT_F = paths.RESULTS / "refine_copy_test.json"           # the choice of stage 2's copy weight (validation only)
CT = json.loads(CT_F.read_text()) if CT_F.exists() else {}
PT_F = paths.RESULTS / "tryon_paired_tests.json"         # image-by-image tests on the 300 paired cases (step 6c)
PT = json.loads(PT_F.read_text())["tests"] if PT_F.exists() else {}
ALL6 = ("ssim", "lpips", "fidp", "kidp", "fid", "kid")       # every image column of Table 3
REAL4 = ("fidp", "kidp", "fid", "kid")                      # FID and KID: do the results look like real photos?


def better(a, b, keys=ALL6):
    """a = (paired, unpaired) is better than b on all the given columns."""
    ok = {"ssim": a[0]["ssim"] > b[0]["ssim"], "lpips": a[0]["lpips"] < b[0]["lpips"],
          "fidp": a[0]["fid"] < b[0]["fid"], "kidp": a[0]["kid"][0] < b[0]["kid"][0],
          "fid": a[1]["fid"] < b[1]["fid"], "kid": a[1]["kid"][0] < b[1]["kid"][0]}
    return all(ok[k] for k in keys)


def join(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


# what the abstract and Section 5.2 say about engine C: better than the classical engine in every column, and
# CatVTON (20 steps) better than engine C on FID and KID, paired and unpaired
C_OK = bool(HAVE_C and C20P and C20U and CLP and CLU and better((CP, CU), (CLP, CLU))
            and better((C20P, C20U), (CP, CU), REAL4))
# ... and on the two scores that compare with the real photo, engine C at least as good as CatVTON: higher SSIM, and
# an LPIPS whose difference from CatVTON's is either not clear (the 95% interval includes 0) or in engine C's favour
LP_C = PT.get("refine_B vs catvton_vitonhd_384x512_s20", {}).get("lpips")
C_PAIRED = bool(C_OK and LP_C and CP["ssim"] > C20P["ssim"] and LP_C["ci95"][0] < 0)
# how much of the gap between the classical engine and CatVTON (20 steps) engine C closes
GAP_FID = (CLU["fid"] - CU["fid"]) / (CLU["fid"] - C20U["fid"]) if C_OK else None
GAP_KID = (CLU["kid"][0] - CU["kid"][0]) / (CLU["kid"][0] - C20U["kid"][0]) if C_OK else None
C_TOP_SSIM = bool(HAVE_C) and CP["ssim"] > max(v["ssim"] for k, v in T["runs"].items()
                                               if "ssim" in v and not k.startswith("refine_"))
cmp = S["top5_vs_bm25_test"]
lat = S["latency_ms"]

# ------------------------------------------------------------------ the text, as blocks
B = []          # ("title"|"meta"|"h1"|"h2"|"p"|"bullets"|"table"|"figure"|"note", ...)


def h1(t):
    B.append(("h1", t))


def h2(t):
    B.append(("h2", t))


def p(t):
    B.append(("p", t))


def bullets(items):
    B.append(("bullets", items))


def table(caption, header, rows, widths, notes=None):
    B.append(("table", caption, header, rows, widths, notes))


def figure(files, width, caption, max_h=4.2):
    files = [f for f in ([files] if isinstance(files, (str, Path)) else files) if Path(f).exists()]
    if files:
        B.append(("figure", files, width, caption, max_h))


B.append(("title", "Describe It, Try It On: Multilingual Garment Search Connected to Virtual Try-On"))
B.append(("meta", "Final report (draft) · Artificial Intelligence course · Akmal Sadullayev · December 2026"))

all_ = ST["all"]
p(f"**Abstract.** Shoppers in Uzbekistan describe clothes in Uzbek, Russian or English, while shop catalogs "
  f"are often written only in English. This project builds a web demo that joins two areas of AI: multilingual text search "
  f"for a garment, and virtual try-on of the chosen garment on a webcam photo. In each area a classical baseline "
  f"is compared with a learned model on a fixed, seeded benchmark. On 99 test queries (33 per language), keyword "
  f"search (BM25) puts the right garment among the top five for {r5('uz', 'bm25')} of the Uzbek and "
  f"{r5('ru', 'bm25')} of the Russian queries; the multilingual-E5 model reaches {r5('uz', 'dense')} and "
  f"{r5('ru', 'dense')}, and a rank-fusion hybrid keeps English at {r5('en', 'hybrid')} (BM25: {r5('en', 'bm25')}). "
  + (f"On 600 VITON-HD try-on pairs, the diffusion model CatVTON beats a classical perspective and thin-plate-spline "
     f"warp on all four image metrics (for example unpaired KID×10³ {C20U['kid'][0] * 1e3:.2f} against "
     f"{CLU['kid'][0] * 1e3:.2f}) and needs about {C20P['sec_median']:.1f} s per image on a GPU. " if C20U and CLU else "")
  + (f"A small network designed and trained in this project (engine C) repairs the classical result: it improves "
     f"every metric over the classical engine and closes {GAP_FID:.0%} of the gap in unpaired FID between the "
     f"classical engine and CatVTON ({CLU['fid']:.1f} → {CU['fid']:.1f}; CatVTON {C20U['fid']:.1f}), in "
     f"{CP['sec_median']:.2f} s per image. By FID and KID, CatVTON's results still look more real"
     + (", although engine C is at least as good on SSIM and LPIPS, which compare each result with its real photo. "
        if C_PAIRED else ". ") if C_OK else "")
  + "The main limitations: the catalog text and the queries were written by AI, the test sets are small, and the "
    "planned user study was not run.")

# ------------------------------------------------------------------ 1
h1("1  Problem and goal")
p("Before a shopper can see a garment on their own body, they have to find it. Catalog filters do not always "
  "match how people describe clothes (“a loose white shirt with short sleeves”), and the gap is even larger when "
  "the shopper writes in Uzbek or Russian and the catalog is in English. The project builds one web page for both "
  "steps: the user describes a garment in Uzbek, Russian or English, the system finds matching garments in a "
  "catalog, and the chosen garment is drawn onto the user's photo (Figure 1). Each step answers one research "
  "question:")
bullets(["**RQ1 (NLP, search):** how much do multilingual sentence embeddings add to keyword search, for Uzbek, "
         "Russian and English queries against an English catalog?",
         "**RQ2 (computer vision, try-on):** how much does a diffusion model add to explicit geometric warping, "
         + ("how much of that gap can a small network trained in this project close, " if HAVE_C else "")
         + "and what does the extra quality cost in time?"])
p("The two parts are connected: the garment the user clicks in the top-5 search results is the input of the "
  "try-on, so a search error shows up as the wrong garment on the body. Both parts are built the same way: a "
  "classical baseline against a learned model, each with its own metrics."
  + (" For the try-on there is a third engine that is not in the proposal: a network designed and trained in this "
     "project that repairs the classical result (engine C)." if HAVE_C else ""))
figure(FIG / "slide_demo.jpg", 6.3,
       "Figure 1. The demo's three steps, made with the app's own functions: a demo person with the area that will "
       "be redrawn (blue) and the pose check; an Uzbek query (“navy, mustard and white striped long-sleeve top”) "
       "with its top five garments; the CatVTON result with its “AI-generated” stamp.")

# ------------------------------------------------------------------ 2
h1("2  Data")
h2("2.1  VITON-HD subset")
p("VITON-HD [5] has 13,679 pairs of a frontal person photo and the photo of the upper-body garment they wear "
  "(11,647 for training, 2,032 for testing), with garment masks, pose keypoints and parsing maps. I used a public "
  "copy of the test split (Hugging Face, *SaffalPoosh/VITON-HD-test*) whose images are 384×512 pixels (width × "
  "height) instead of the original 768×1024. With one seed (2026) I drew 300 test items. Their garments form the "
  "search catalog. Their people form the try-on benchmark: **300 paired** cases (each person with their own "
  "garment, so the real photo is the ground truth) and **300 unpaired** cases (a seeded shuffle in which every "
  "person gets someone else's garment and there is no ground truth).")
h2("2.2  Catalog text and queries")
p("Each catalog garment has one English product-style sentence (22.6 words on average) and five tags from fixed "
  "lists: type (t-shirt 102, top 88, blouse 40, bodysuit 19, crop top 17, …), colour, pattern (solid 174, text "
  "print 24, graphic print 21, striped 19, …), sleeve length (short 131, long 94, sleeveless 53, …) and neckline. "
  "For 50 seeded target garments there is one shopper-style query in each language: Uzbek (Latin script), Russian "
  "and English, with the same content, so that the language is the only difference (6.4, 6.6 and 7.7 words on "
  "average). This is known-item search: the target garment is the only correct answer among 300. The split is by "
  "garment: 17 garments (51 queries) for tuning and 33 garments (**99 queries**) for the final test.")
p("**Change from the proposal.** The proposal planned catalog text written by me and queries written by five "
  "classmates. There was not enough time, so both were written by AI agents (Claude, Anthropic): six agents wrote "
  "the catalog (50 garments each, every tag checked against the lists), and a separate agent wrote the queries "
  "from the photos only, without seeing the catalog text. Section 6 discusses what this means for the results.")

# ------------------------------------------------------------------ 3
h1("3  Method")
h2("3.1  Search")
p("All three rankers score the same 300 catalog texts (the sentence plus the five tags).")
bullets([
    "**BM25** [1], implemented in this project (no search library), with k1 = 1.2 and b = 0.75 and the IDF ln(1 + (N − n + 0.5) / (n + 0.5)), "
    "where n is the number of texts that contain the word. The tokenizer applies Unicode normalisation and lower "
    "case, removes apostrophes inside words (so that different spellings of the Uzbek letters oʻ and gʻ match), and "
    "uses a small English stemmer and stop-word list. "
    "BM25 can only match words that occur in both texts.",
    "**Meaning search** with multilingual-E5-small [2]: 118M parameters, 384-number vectors, about 100 languages. "
    "As the model card requires, texts get the prefixes “query: ” and “passage: ”; the word vectors are averaged "
    "and normalised, and garments are ranked by cosine similarity. The catalog vectors are computed once.",
    f"**Hybrid** by reciprocal rank fusion (RRF) [6]: score = 1 / (k + rank in BM25) + 1 / (k + rank in E5), where "
    f"BM25 counts only for garments with a positive BM25 score. The constant was chosen from 1, 2, 5, 10, 20, 30, "
    f"60, 100 and 200 by MRR on the tuning queries: **k = {S['best_k']}** (MRR "
    f"{max(S['k_curve_tune_mrr'].values()):.3f}; the curve is flat, between {min(S['k_curve_tune_mrr'].values()):.2f} "
    f"and {max(S['k_curve_tune_mrr'].values()):.3f})."])
h2("3.2  The try-on mask")
p("Both engines receive exactly the same mask, so the comparison is fair. Instead of CatVTON's automatic masker, "
  "the project has its own mask builder: it takes the old upper garment and the arms from the parsing map, adds a torso shape "
  "and arm shapes built from the pose keypoints, grows the area a little, and then protects the face, hair, lower "
  "body, hands and accessories. For the benchmark, the parsing map, the keypoints (OpenPose BODY_25) and the hand "
  "regions (DensePose) come with the dataset. For webcam photos, the SCHP human parser [14] and MediaPipe Pose [7] "
  "provide them, and the hands are estimated from the hand keypoints. On the 300 test people the mask covers 28% "
  "of the image on average. Inside the mask the person is painted grey; this masked photo is the input of both "
  "engines.")
h2("3.3  Engine A: classical warp")
p("Engine A follows the geometric stage of CP-VTON [8] and uses no neural network for the try-on. (1) Body targets "
  "come from the keypoints: shoulder seams, armpits, hip-level hem corners and the neck. (2) Garment control points "
  "come from the garment mask and its part labels (body, left and right sleeve): neck sides, shoulder seams, "
  "armpits, hem corners, side points and sleeve cuffs. (3) A perspective transform through four point pairs places "
  "the garment body, and a thin-plate spline [3] through all point pairs bends it smoothly onto the targets; each "
  "sleeve gets its own spline along its arm. (4) The rest of the mask is filled by image inpainting and simple "
  "skin-coloured shapes for the neck and arms (the colour is taken from the visible face), and the warped pieces "
  "are pasted with soft edges. Engine A runs on the CPU. Unlike CatVTON, it needs the person's keypoints and the "
  "garment's part labels (Figure 2, top).")
h2("3.4  Engine B: CatVTON")
p("CatVTON [4] uses the Stable Diffusion inpainting network [17] without the text encoder and cross-attention. The "
  "person image and the garment image are joined into one image, and the network repaints only the masked area, "
  "step by step from noise, while its self-attention looks at the garment (Figure 2, bottom). The model has 899M "
  "parameters, of which the authors trained 49.6M. I used two of the released weight sets without further training: "
  "“vitonhd” at 384×512, and “mix”, the set that the authors' own demo uses at 768×1024. Settings: DDIM sampling [15], classifier-free guidance [16] "
  "with scale 2.5, seed 0, bfloat16. After generation, the original pixels outside my mask are pasted back with a "
  "soft edge. Because the data copy is 384×512, the 768×1024 setting receives a 2× enlarged input, and its output is "
  "scaled back to 384×512 for evaluation. Both engines implement the same function, try_on(person, mask, garment, "
  "garment_mask) → image, so switching between them is a setting.")
if HAVE_C:
    figure([FIG / "slide_classical.jpg", FIG / "slide_catvton.jpg", FIG / "slide_refine.jpg"], 5.2,
           "Figure 2. The three engines. Top, engine A: garment control points, body targets (same colour = same "
           "point) and the result. Middle, engine B on the same pair: the masked person, the garment and the result "
           "(20 steps). Bottom, engine C on a typical paired case (the median LPIPS gain over engine A): the input, "
           "engine A's result, engine C's result and the real photo.", max_h=5.0)
else:
    figure([FIG / "slide_classical.jpg", FIG / "slide_catvton.jpg"], 5.2,
           "Figure 2. The two engines on the same pair. Top, engine A: garment control points, body targets (same "
           "colour = same point) and the result. Bottom, engine B: the masked person, the garment and the result "
           "(20 steps).")
if HAVE_C:
    sA, sB = INFO["stages"]["A"], INFO["stages"]["B"]
    h2("3.5  Engine C: a network trained in this project")
    p("Engine A puts the garment in the right place, but it cannot create what it does not have: arms under removed "
      "sleeves become flat shapes, and there are no folds, shadows or soft edges. Engine C keeps engine A's geometry "
      "and learns the rest. Its design follows the try-on module of CP-VTON [8]: a U-Net [19] that paints a new "
      "picture and also predicts a blend weight that copies the warped garment where it fits, which helps keep "
      "prints. The network's configuration, its inputs, the losses and the whole training were made in this project; "
      "no pretrained weights are used (LPIPS, FID and KID use pretrained networks only to measure).")
    bullets([
        "**Inputs (14 channels, 384×512):** the person outside the mask (the mask area is grey), engine A's result, "
        "the warped garment alone and its alpha, the mask, and the pose keypoints drawn as a stick figure in which "
        "left and right limbs share a colour, so that mirrored training pictures stay valid.",
        f"**Network:** five levels from 384×512 down to 24×32 (64 to 512 channels), residual blocks with group "
        f"normalisation [23] and SiLU, strided convolutions down, nearest-neighbour upsampling with skip "
        f"connections up; {INFO['params'] / 1e6:.1f} million parameters. Output: a picture (tanh) and a blend weight "
        f"a (sigmoid, multiplied by the garment's alpha, so it can only copy where the warp has garment). Result "
        f"inside the mask: a · warped garment + (1 − a) · picture; outside the mask the original pixels are kept.",
        f"**Training data:** the {INFO['n_train'] + INFO['n_val']:,} people of the VITON-HD test split who are not "
        f"among the 300 benchmark people, each with their own garment, so the real photo is the target. Engine A runs "
        f"on each with the same hints as in the benchmark. {INFO['n_val']} of them (seed 2026) are kept apart to "
        f"check progress, which leaves {INFO['n_train']:,} for training; the code checks that no benchmark person is "
        f"used.",
        f"**Stage 1:** 10 · L1 + 2 · (1 − SSIM) inside the mask, plus 0.1 · (garment alpha − a), a small push to copy "
        f"the warped garment. AdamW [24] with learning rate 2·10⁻⁴, a short warm-up and cosine decay, batches of 8, "
        f"random horizontal flips, bfloat16; {sA['epochs']} passes over the data ({sA['iterations']:,} steps).",
        f"**Stage 2:** continues from stage 1 and adds a PatchGAN discriminator [20] with spectral normalisation "
        f"[21], also trained from scratch. It sees the picture together with the masked person; hinge loss with "
        f"weight 0.1 and a feature-matching loss [22] with weight 1 are added to the stage-1 losses; Adam with "
        f"learning rates 10⁻⁴ (network) and 2·10⁻⁴ (discriminator); {sB['epochs']} passes ({sB['iterations']:,} steps). "
        + (f"The push to copy the warped garment is raised from 0.1 to {sB['w_copy']:g}. This weight was chosen on the "
           f"validation people only: in short runs of 400 steps from stage 1 after 20 passes, LPIPS was "
           f"{CT['runs']['0.1']['lpips']:.3f} with 0.1, {CT['runs']['1.0']['lpips']:.3f} with 1 and "
           f"{CT['runs']['3.0']['lpips']:.3f} with 3, and prints stayed visibly sharper."
           if CT and abs(sB["w_copy"] - float(CT["chosen"])) < 1e-9 else ""),
        f"**Cost:** {INFO['train_hours']:.1f} hours of training on the RTX A6000 (paused whenever the live demo "
        f"server was in use). At test time engine A runs on the CPU ({sB['sec_classical_median']:.2f} s) and the "
        f"network on the GPU ({sB['sec_network_median'] * 1000:.0f} ms)"
        + (f"; on 4 CPU threads the network alone takes {INFO['sec_network_cpu4']:.1f} s, so engine C can also run "
           f"without a GPU." if "sec_network_cpu4" in INFO else ".")])
    if sB.get("kept") == "best":
        p(f"The final model is the stage-2 checkpoint with the lowest LPIPS on the {INFO['n_val']} validation people, "
          f"checked every 5 passes (here after {sB['kept_epoch']} of the {sB['epochs']} passes). This rule was fixed "
          f"before the benchmark was run, and the benchmark people play no part in it. Stage 1 (its last checkpoint) "
          f"is reported as the ablation without the discriminator.")
    else:
        p("The final model is the end of stage 2; this was fixed before the benchmark was run. Stage 1 is reported as "
          "the ablation without the discriminator.")
h2("3.6  Demo application" if HAVE_C else "3.5  Demo application")
p("The demo is one Gradio [13] page in three steps (Figure 1): (1) a photo from the webcam with a pose check (both "
  "shoulders and hips visible, shoulders at least 12% of the image wide), or one of six demo people from the test "
  "set; (2) a free-text query and the top five garments from the chosen ranker; (3) the try-on with the chosen "
  "engine" + (" (CatVTON, engine C or the classical engine)" if HAVE_C else "") + ". Plan B is a fallback ladder inside the app: CatVTON (384×512, 20 steps) → a cache of 180 results made "
  "in advance (6 demo people × 30 garments) → the classical engine on the CPU, which always works. A high-resolution "
  "option (the “mix” weights at 768×1024) was first included, but it was removed after the benchmark: on our data it "
  "was slower, scored worse and often changed the garment's colour (Section 5.2). Every result is stamped “AI-generated”. Photos are processed in memory (temporary "
  "files live on a RAM disk and are deleted within about two minutes), and queries are not logged. Instead of a "
  "Hugging Face Space, the app runs on our GPU server and is opened through an SSH tunnel.")

# ------------------------------------------------------------------ 4
h1("4  Evaluation protocol")
bullets([
    "**Search:** Recall@1 (is the target first?), Recall@5 (is it in the five results the page shows?) and MRR "
    "(the mean of 1 / rank) per language on the 99 test queries. Tied scores get the average rank. 95% intervals "
    "come from a percentile bootstrap over the queries (2,000 resamples). Two methods are compared with an exact "
    "two-sided sign test on the queries where only one of them has the target in its top five. Latency is the "
    "median time per query on the CPU (4 threads).",
    "**Try-on:** SSIM [9] and LPIPS [10] (AlexNet features) against the real photo, paired cases only. FID [11] and "
    "KID [12] (reported ×10³, mean of 100 subsets) between the 300 results and all 2,032 real test photos as the "
    "reference, on Inception-v3 pool features. Median seconds per image and peak GPU memory on one RTX A6000 "
    "(shared with an idle live-demo server). All metrics at 384×512."
    + (" Because every engine is scored on the same 300 people, two engines are also compared image by image: a "
       "Wilcoxon signed-rank test and a 95% bootstrap interval of the mean difference (10,000 resamples)." if PT else ""),
    f"**Real-photo floor:** the 300 real photos of the subset, scored against the same reference, get FID "
    f"{REAL['fid']:.1f} and KID ≈ 0. FID is biased upwards for small sets, so with 300 images no method can go "
    f"below about {REAL['fid']:.0f}; KID does not have this bias.",
    "**Colour check (extra):** for each unpaired result, the CIELAB distance (ΔE) between the garment's median "
    "colour and the result's median colour inside the mask; above about 25 the colours are clearly different. It is "
    "rough, because the mask also contains skin, so it is only used to compare CatVTON settings with each other.",
    "**Change from the proposal:** the proposal planned a T4 GPU on Colab or Kaggle; I used our own RTX A6000."]
    + (["**Engine C** is scored exactly like the other engines. It never saw the 300 benchmark people: it was "
        "trained and checked only on the other people of the test split."] if HAVE_C else []))

# ------------------------------------------------------------------ 5
h1("5  Results")
h2("5.1  Search")
rows = []
for lang, lname in LANGS + [("all", "All 99")]:
    for m, mname in METHODS:
        d = ST[lang][m]
        ci = d["ci95"]["R@5"]
        rows.append([lname if m == "bm25" else "", mname, f2(d["R@1"]), f"{f2(d['R@5'])}  [{f2(ci[0])}–{f2(ci[1])}]",
                     f"{d['MRR']:.3f}"])
table("Table 1. Search on the 99 test queries (33 per language). 95% bootstrap intervals in brackets.",
      ["Language", "Method", "Recall@1", "Recall@5  [95% CI]", "MRR"], rows, [1.0, 1.6, 0.9, 1.75, 0.8])
p(f"In Uzbek and Russian, BM25 almost never finds the target (Recall@5 {r5('uz', 'bm25')} and {r5('ru', 'bm25')}): "
  f"only {ST['uz']['word_overlap_with_target']:.0%} of the Uzbek and {ST['ru']['word_overlap_with_target']:.0%} of "
  f"the Russian queries share even one word with their target's text, and those words (such as “top”) are common "
  f"to many garments. Meaning search reaches {r5('uz', 'dense')} and {r5('ru', 'dense')}; it wins "
  f"{cmp['dense_vs_bm25_uz']['wins']} to {cmp['dense_vs_bm25_uz']['losses']} queries against BM25 in Uzbek "
  f"(sign test p = {cmp['dense_vs_bm25_uz']['sign_test_p']:.3f}) and {cmp['dense_vs_bm25_ru']['wins']} to "
  f"{cmp['dense_vs_bm25_ru']['losses']} in Russian (p = {cmp['dense_vs_bm25_ru']['sign_test_p']:.4f}). Uzbek stays "
  f"lower than Russian, as expected for a low-resource language. In English the picture turns around: every English "
  f"query shares words with its target, BM25 reaches {r5('en', 'bm25')} and meaning search is significantly worse "
  f"({r5('en', 'dense')}; {cmp['dense_vs_bm25_en']['wins']} wins, {cmp['dense_vs_bm25_en']['losses']} losses, "
  f"p = {cmp['dense_vs_bm25_en']['sign_test_p']:.2f}). The hybrid combines the two: {r5('en', 'hybrid')} in English "
  f"(one query lost against BM25, p = {cmp['hybrid_vs_bm25_en']['sign_test_p']:.1f}) and {r5('uz', 'hybrid')} and "
  f"{r5('ru', 'hybrid')} in Uzbek and Russian. Over all 99 test queries, Recall@5 is {f2(all_['bm25']['R@5'])} "
  f"(BM25), {f2(all_['dense']['R@5'])} (E5) and **{f2(all_['hybrid']['R@5'])}** (hybrid). One query takes "
  f"{lat['bm25']['median']:.2f} ms with BM25 and {lat['hybrid']['median']:.1f} ms with the hybrid (median, CPU), "
  f"so search is interactive.")
figure(FIG / "search_recall5.png", 4.6, "Figure 3. Recall@5 by language and method (test queries).")
if MS:
    sm, bs = MS.get("e5-small"), MS.get("e5-base")
    rows = []
    for name, d, par in [("multilingual-E5-small", sm, "118M"), ("multilingual-E5-base", bs, "278M")]:
        if d:
            rows.append([name, par] + [f"{f2(d[l]['dense_R@5'])} / {f2(d[l]['hybrid_R@5'])}" for l, _ in LANGS]
                        + [f"{d['latency_ms_median']:.0f}"])
    table("Table 2. A larger embedding model (extra experiment). Recall@5 of meaning search / hybrid on the test "
          "queries; the hybrid's k is tuned again for each model.",
          ["Model", "Parameters", "Uzbek", "Russian", "English", "ms per query"], rows, [1.75, 0.95, 0.95, 0.95, 0.95, 0.75])
    p("The larger multilingual-E5-base model improves English but not Uzbek or Russian, and it is about three times "
      "slower. With 33 queries per language these differences are within the confidence intervals, so the small "
      "model is the better choice for this demo.")

h2("5.2  Try-on")
ROWS = [("Real photos (floor)", "real"), ("A  Classical (CPU)", "classical")]
if HAVE_C:
    ROWS += [("C  Ours, stage 1 (L1 + SSIM)", "refine_A"), ("C  Ours, stage 2 (+ discriminator)", "refine_B")]
ROWS += [(f"B  CatVTON vitonhd, {k} steps", r) for k, r in STEP_RUNS]
if MIX384P:
    ROWS.append(("B  CatVTON mix, 30 steps", "catvton_mix_384x512_s30"))
if MIX1024P:
    ROWS.append(("B  CatVTON mix 768×1024, 30 steps", "catvton_mix_768x1024_s30"))
rows = []
for lab, name in ROWS:
    if name == "real":
        rows.append([lab, "–", "–", f"{REAL['fid']:.1f}", "≈ 0", f"{REAL['fid']:.1f}", "≈ 0", "–", "–"])
        continue
    pp, uu = run(name, "paired"), run(name, "unpaired") or {}
    rows.append([lab, f"{pp['ssim']:.3f}", f"{pp['lpips']:.3f}", f"{pp['fid']:.1f}", f"{pp['kid'][0] * 1e3:.2f}",
                 f"{uu['fid']:.1f}" if uu else "…", f"{uu['kid'][0] * 1e3:.2f}" if uu else "…",
                 f"{pp['sec_median']:.2f}", "CPU" if name == "classical" else f"{pp['vram_gb']:.1f}"])
table("Table 3. Try-on on 300 paired and 300 unpaired cases at 384×512. ↑ higher is better, ↓ lower is better. "
      "Seconds: median per image; GPU: peak memory in GB. The 768×1024 run gets enlarged 384×512 inputs.",
      ["Engine, setting", "SSIM ↑", "LPIPS ↓", "FID ↓ paired", "KID ↓ paired", "FID ↓ unpaired", "KID ↓ unpaired",
       "Seconds", "GPU"], rows, [1.85, 0.5, 0.55, 0.58, 0.58, 0.64, 0.64, 0.55, 0.41],
      notes="KID ×10³. Published CatVTON on all 2,032 test pairs [4]: SSIM 0.870, LPIPS 0.057, FID 5.43 (paired) "
            "and 9.02 (unpaired).")
if C20P and CLP:
    p(f"CatVTON is better than the classical engine on every metric. At 20 steps: SSIM {C20P['ssim']:.3f} against "
      f"{CLP['ssim']:.3f}, LPIPS {C20P['lpips']:.3f} against {CLP['lpips']:.3f}, unpaired FID {C20U['fid']:.1f} against "
      f"{CLU['fid']:.1f}, and unpaired KID×10³ {C20U['kid'][0] * 1e3:.2f} against {CLU['kid'][0] * 1e3:.2f}. The "
      f"real-photo floor explains most of CatVTON's FID: {C20P['fid']:.1f} (paired) against {REAL['fid']:.1f} for "
      f"real photos. KID, which has no such bias, is small for CatVTON and about ten times higher for the "
      f"classical engine. The price is the hardware: CatVTON needs a GPU and {C20P['sec_median']:.1f} s per image "
      f"({C20P['vram_gb']:.1f} GB), while the classical engine needs {CLP['sec_median']:.2f} s on the CPU. CatVTON's "
      f"SSIM matches the published value (0.870); its LPIPS is higher than published (0.057), probably because the "
      f"masks differ from the paper's (the paper does not say exactly how its masks were made, nor which LPIPS "
      f"network it used).")
if HAVE_C:
    sB = INFO["stages"]["B"]
    # the sentences below state exactly these comparisons; stop here if new results change them
    assert C_OK and C_PAIRED
    lp, cl_lp = LP_C, PT["refine_B vs classical"]["lpips"]
    sgn = lambda x: f"{x:+.4f}".replace("-", "\u2212")      # noqa: E731  (a real minus sign)
    assert cl_lp["share_a_better"] > 0.5
    lp_words = ("about the same, with a very small edge for engine C" if lp["ci95"][1] > 0 and lp["diff"] < 0 else
                "about the same" if lp["ci95"][1] > 0 else "slightly lower")
    MET = [("SSIM", C1P["ssim"], CP["ssim"], True, "{:.3f}", 0.002),
           ("LPIPS", C1P["lpips"], CP["lpips"], False, "{:.3f}", 0.002),
           ("unpaired FID", C1U["fid"], CU["fid"], False, "{:.1f}", 0.5),
           ("unpaired KID×10³", C1U["kid"][0] * 1e3, CU["kid"][0] * 1e3, False, "{:.2f}",
            max(C1U["kid"][1], CU["kid"][1]) * 1e3)]           # smaller changes than this count as "about the same"
    ch = {"better": [], "worse": [], "same": []}
    for n, a, b, hi, fm, tol in MET:
        k = "same" if abs(b - a) < tol else ("better" if (b > a) == hi else "worse")
        ch[k].append(f"{n} ({fm.format(a)} → {fm.format(b)})")
    parts = [f"{w} on {join(ch[w])}" for w in ("better", "worse") if ch[w]]
    if ch["same"]:
        parts.append(f"about the same on {join(ch['same'])}")
    p(f"**Engine C (ours).** The network trained in this project improves the classical engine in every column of "
      f"Table 3: SSIM {CLP['ssim']:.3f} → {CP['ssim']:.3f}, LPIPS {CLP['lpips']:.3f} → {CP['lpips']:.3f} (lower on "
      f"{cl_lp['share_a_better']:.0%} of the 300 paired cases), unpaired FID {CLU['fid']:.1f} → {CU['fid']:.1f} and "
      f"unpaired KID×10³ {CLU['kid'][0] * 1e3:.2f} → {CU['kid'][0] * 1e3:.2f}. It needs {CP['sec_median']:.2f} s per "
      f"image ({sB['sec_classical_median']:.2f} s for engine A on the CPU, {sB['sec_network_median'] * 1000:.0f} ms "
      f"for the network on the GPU, {CP['vram_gb']:.1f} GB). By FID and KID, which judge whether the results look "
      f"like real photos, CatVTON with 20 steps is still clearly better (unpaired FID {C20U['fid']:.1f}, KID×10³ "
      f"{C20U['kid'][0] * 1e3:.2f}), but it needs {C20P['sec_median'] / CP['sec_median']:.0f} times as long. Of the "
      f"gap between the classical engine and CatVTON, engine C closes {GAP_FID:.0%} in unpaired FID and "
      f"{GAP_KID:.0%} in unpaired KID. On the two scores that compare each result with its own real photo, engine C "
      f"is at least as good as CatVTON: its SSIM is higher ({CP['ssim']:.3f} against {C20P['ssim']:.3f}"
      + ("; higher than every CatVTON setting" if C_TOP_SSIM else "")
      + f"), and its LPIPS is {lp_words} ({CP['lpips']:.3f} against {C20P['lpips']:.3f}; lower on "
        f"{lp['share_a_better']:.0%} of the 300 cases, Wilcoxon signed-rank test p = {lp['wilcoxon_p']:.3f}; mean "
        f"difference {sgn(lp['diff'])}, 95% bootstrap interval {sgn(lp['ci95'][0])} to {sgn(lp['ci95'][1])}). Engine C "
        f"was trained to stay close to the real photo (pixel, SSIM and feature losses), which is what these two scores "
        f"reward, while CatVTON draws one plausible picture; scores that compare with a reference and scores of "
        f"realism are known to disagree [18]. "
      + f"Compared with stage 1, stage 2 is {join(parts)}. Stage 2 differs from stage 1 in three ways at once (the "
        f"discriminator, the stronger push to copy the garment and {sB['epochs']} more passes), so this comparison "
        f"does not show the effect of the discriminator alone.")
STEPS_TEXT = "(The step curve is still running.)"
if [k for k, _ in STEP_RUNS] == [5, 10, 20, 30, 50]:
    R = {k: (run(r, "paired"), run(r, "unpaired")) for k, r in STEP_RUNS}
    fu = {k: R[k][1]["fid"] for k in R}
    ku = {k: R[k][1]["kid"][0] * 1e3 for k in R}
    kstd = {k: R[k][1]["kid"][1] * 1e3 for k in R}
    lp = {k: R[k][0]["lpips"] for k in R}
    ss = {k: R[k][0]["ssim"] for k in R}
    sec = {k: R[k][0]["sec_median"] for k in R}
    late = [20, 30, 50]
    fid_spread = max(fu[k] for k in late) - min(fu[k] for k in late)
    kid_spread = max(ku[k] for k in late) - min(ku[k] for k in late)
    per_step = (sec[50] - sec[5]) / 45
    # the sentences below describe this shape of the curve; stop here if new results change it
    assert fu[5] > fu[10] > fu[20] and fid_spread < 0.3 and kid_spread < min(kstd[k] for k in late)
    assert lp[5] > lp[10] > lp[20] >= lp[50] and max(ss, key=ss.get) == 10 and ss[10] > ss[50] > ss[5]
    STEPS_TEXT = (
        f"**Speed against quality (Figure 4).** Time grows linearly with the number of denoising steps, by about "
        f"{per_step:.2f} s per step: from {sec[5]:.2f} s at 5 steps to {sec[50]:.2f} s at 50 steps. Quality improves "
        f"quickly at first and then levels off. Unpaired FID is {fu[5]:.1f} at 5 steps, {fu[10]:.1f} at 10 and "
        f"{fu[20]:.1f} at 20; from 20 steps on, the values differ by less than 0.3 ({fu[30]:.1f} at 30 steps, "
        f"{fu[50]:.1f} at 50). KID×10³ falls from {ku[5]:.2f} (5 steps) to {ku[20]:.2f} (20 steps) and "
        f"{ku[30]:.2f} (30 steps); the differences from 20 steps on are smaller than the spread of KID over its "
        f"100 subsets (±{min(kstd[k] for k in late):.2f}). LPIPS behaves the same way ({lp[5]:.3f} at 5 steps, "
        f"{lp[20]:.3f} at 20, {lp[50]:.3f} at 50). SSIM is the exception: it is highest at 10 steps "
        f"({ss[10]:.3f}) and slightly lower with more steps ({ss[50]:.3f} at 50). SSIM compares pixel structure, while "
        f"LPIPS compares deep image features, which agrees better with human judgement [10], and FID and KID judge "
        f"realism; pixel scores and scores of realism are known to disagree [18]. 20 steps give almost the best quality in {sec[20] / sec[50]:.0%} of the time of 50 steps, so the "
        f"demo uses 20 steps.")
p(STEPS_TEXT)
S30P, S30U = run("catvton_vitonhd_384x512_s30", "paired"), run("catvton_vitonhd_384x512_s30", "unpaired")
if MIX384U and S30U:
    assert MIX384U["fid"] > S30U["fid"] and MIX384P["lpips"] > S30P["lpips"] and MIX384P["ssim"] < S30P["ssim"]
    p(f"**Which weights.** At 384×512, the “mix” weights are clearly worse than the “vitonhd” weights with the same "
      f"settings (30 steps): unpaired FID {MIX384U['fid']:.1f} against {S30U['fid']:.1f}, LPIPS {MIX384P['lpips']:.3f} "
      f"against {S30P['lpips']:.3f} and SSIM {MIX384P['ssim']:.3f} against {S30P['ssim']:.3f}. At this size, the "
      f"choice of weights matters more than the number of steps.")
if MIX1024U and MIX384U and C20U:
    # the sentences below state exactly these comparisons; stop here if new results change them
    assert MIX1024P["lpips"] < MIX384P["lpips"] and MIX1024P["ssim"] > MIX384P["ssim"]
    assert abs(MIX1024U["fid"] - MIX384U["fid"]) < 0.5
    assert all(C20P[m] < MIX1024P[m] for m in ("lpips", "fid")) and C20P["ssim"] > MIX1024P["ssim"]
    assert C20U["fid"] < MIX1024U["fid"] and C20U["kid"][0] < MIX1024U["kid"][0]
    p(f"The “mix” weights at 768×1024 with 30 steps take {MIX1024P['sec_median']:.1f} s per image "
      f"({MIX1024P['vram_gb']:.1f} GB). Compared with the same weights at 384×512, the larger size improves the "
      f"paired scores (LPIPS {MIX1024P['lpips']:.3f} instead of {MIX384P['lpips']:.3f}, SSIM {MIX1024P['ssim']:.3f} "
      f"instead of {MIX384P['ssim']:.3f}) but not the unpaired ones (FID {MIX1024U['fid']:.1f} against "
      f"{MIX384U['fid']:.1f}), and it stays behind the “vitonhd” weights at 384×512 on every metric. The pictures "
      f"show one reason (Figure 5, last column): it often changes the garment's colour, mostly for dark garments, "
      f"which come out brown or beige."
      + (f" The colour check confirms this: ΔE is above 25 for {CC['runs']['catvton_mix_768x1024_s30']['big_dark']:.0%} "
         f"of the {CC['n_dark']} dark garments with these weights, against "
         f"{CC['runs']['catvton_vitonhd_384x512_s30']['big_dark']:.0%} with the “vitonhd” weights (30 steps)."
         if CC else "")
      + " Because its input is an enlarged 384×512 photo, this setting cannot show what the model does with real "
        "high-resolution photos, and the cause of the colour change was not found. The demo therefore does not use it.")
figure(FIG / "speed_quality.png", 6.3,
       "Figure 4. Speed against quality: CatVTON with the “vitonhd” weights at 384×512 and different numbers of "
       "denoising steps (blue line)" + (" and with the “mix” weights and 30 steps (red squares)" if (MIX384U or MIX1024U) else "")
       + ("; engine C after training stages 1 and 2 (teal diamonds)" if HAVE_C else "")
       + ". Dashed line: real photos. The classical engine's values are in the panel titles. Time on a log scale.")
OBS_TEXT = ("**Where the engines fail (Figures 5 and 6).** The classical engine keeps the garment's print and colours, "
            "but it cannot create new content: arms that were covered by sleeves become flat, blurry skin-coloured "
            "shapes, there are no folds or shadows, and where the warped garment does not cover the whole mask, the "
            "rest is filled with blur (Figure 6, left). CatVTON's results look natural, but small text "
            "and logos are redrawn imperfectly (letters smeared or changed), and where the mask reaches into the lower "
            "garment it can change the garment's length and paint over part of a skirt (Figure 6, right, middle row). "
            "The same close-up photo is among the three worst results of both engines.")
# the last sentence names one person (04611_00, a close-up photo, looked at): keep it only if the data say so
FAIL_F = FIG / "failures.json"
FAIL = json.loads(FAIL_F.read_text()) if FAIL_F.exists() else {}
FAIL_ENG = ["classical", "catvton_vitonhd_384x512_s50"] + (["refine_B"] if HAVE_C else [])
if not all("04611_00" in FAIL.get(e, []) for e in FAIL_ENG):
    OBS_TEXT = OBS_TEXT.replace(" The same close-up photo is among the three worst results of both engines.", "")
    assert "close-up" not in OBS_TEXT
# engine C's typical errors, written after looking at its benchmark pictures (Figures 5 and 6)
OBS_C = ("Engine C fills the gaps of the classical result with skin, arms and garment, and plain garments look "
         "believable. Its typical errors: busy prints such as checks, stripes, flowers and animal patterns are "
         "copied but smeared, small logos and text fade, and where the mask reaches into a dress it leaves a dark "
         "blur (Figure 6, middle). Where the old garment was bigger than the new one, for example with wide or long "
         "sleeves, parts of its shape can stay as dark, blurry areas (Figure 5, last row).")
if HAVE_C:
    OBS_TEXT = OBS_TEXT.replace("of both engines.", "of all three engines.") + " " + OBS_C
if OBS_TEXT:
    p(OBS_TEXT)
figure(FIG / "qualitative_unpaired.jpg", 6.3, "Figure 5. Unpaired examples: each person in someone else's garment, "
                                              "with the classical engine, " + ("engine C (ours), " if HAVE_C else "")
                                              + "and CatVTON settings. The last column (the "
                                              "“mix” weights at 768×1024) shows its colour changes.", max_h=6.0)
figure(FIG / "failures.jpg", 6.3, "Figure 6. The three worst paired results of each engine by LPIPS: classical "
                                  + ("(left), engine C (middle) and CatVTON with 50 steps (right)." if HAVE_C else
                                     "(left) and CatVTON with 50 steps (right)."), max_h=4.6)

if HAVE_C:
    TA = list(csv.DictReader(open(paths.ROOT / "logs" / "refine_train_A.csv")))
    TB = list(csv.DictReader(open(paths.ROOT / "logs" / "refine_train_B.csv")))
    sB = INFO["stages"]["B"]
    ra = TA[1:]                                              # row 0: the untrained network

    def v(r, k):
        return float(r[k])

    i_l1 = min(range(len(ra)), key=lambda i: v(ra[i], "val_l1_mask"))
    i_ss = max(range(len(ra)), key=lambda i: v(ra[i], "val_ssim"))
    # the sentences below describe this shape: validation L1 lowest before the end while the training L1 kept falling
    assert i_l1 < len(ra) - 1 and v(ra[-1], "train_l1") < v(ra[i_l1], "train_l1") < v(ra[0], "train_l1")
    kept = [r for r in TB[1:] if round(v(r, "epoch")) == sB["kept_epoch"]]
    TRAIN_TEXT = (
        f"**Engine C's training (Figure 7).** In stage 1, the validation SSIM rose from {v(TA[0], 'val_ssim'):.3f} for "
        f"the untrained network to {v(ra[i_ss], 'val_ssim'):.3f} after {ra[i_ss]['epoch']} passes; the classical "
        f"engine scores {INFO['val_classical']['ssim']:.3f} on the same people. The validation L1 error was lowest "
        f"after {ra[i_l1]['epoch']} passes ({v(ra[i_l1], 'val_l1_mask'):.4f}) and then rose slightly "
        f"({v(ra[-1], 'val_l1_mask'):.4f} after {ra[-1]['epoch']}), while the training L1 kept falling "
        f"({v(ra[i_l1], 'train_l1'):.4f} → {v(ra[-1], 'train_l1'):.4f}): the network began to fit its "
        f"{INFO['n_train']:,} training people more closely than new people (over-fitting). Stage 2 guards against "
        f"this by keeping the checkpoint with the lowest validation LPIPS")
    if sB.get("kept") == "best" and kept and "val_lpips" in TB[0]:
        TRAIN_TEXT += (f": LPIPS was {v(TB[0], 'val_lpips'):.3f} at its start (the end of stage 1) and lowest after "
                       f"{sB['kept_epoch']} of its {sB['epochs']} passes ({v(kept[0], 'val_lpips'):.3f})")
        if v(kept[0], "val_l1_mask") > v(TB[0], "val_l1_mask") and v(kept[0], "val_ssim") < v(TB[0], "val_ssim"):
            TRAIN_TEXT += (f", while L1 and SSIM became slightly worse (L1 {v(TB[0], 'val_l1_mask'):.4f} → "
                           f"{v(kept[0], 'val_l1_mask'):.4f}, SSIM {v(TB[0], 'val_ssim'):.3f} → "
                           f"{v(kept[0], 'val_ssim'):.3f}): stage 2 trades a little pixel accuracy for more realistic "
                           f"detail [18].")
        else:
            TRAIN_TEXT += "."
    else:
        TRAIN_TEXT += "."
    p(TRAIN_TEXT)
    figure(FIG / "refine_training.png", 6.3,
           f"Figure 7. Engine C's training: the scores of the {INFO['n_val']} validation people after every 5 passes "
           f"over the training data. Left: SSIM of the whole picture; right: L1 error inside the mask. Stage 2 (red) "
           f"continues from the end of stage 1 (teal). Dashed line: the classical engine on the same people"
           + ("; star: the stage-2 checkpoint that became engine C." if sB.get("kept") == "best" else "."), max_h=3.0)

h2("5.3  Success criteria")
n_steps = len(STEP_RUNS)
rows = [
    ["1. Dense or hybrid search beats BM25 on Recall@5 for Uzbek and Russian and is not worse for English",
     f"Met by the hybrid: uz {r5('uz', 'hybrid')} vs {r5('uz', 'bm25')}, ru {r5('ru', 'hybrid')} vs {r5('ru', 'bm25')}; "
     f"en {r5('en', 'hybrid')} vs {r5('en', 'bm25')} (one query, p = 1.0). Not met by E5 alone (English worse)."],
    ["2. CatVTON beats the classical engine on all four image metrics and in the user study",
     "Image metrics: met (Table 3). User study: not run."],
    ["3. At least 70% of end-to-end requests rated “yes”", "Not tested (no user study)."],
    ["4. A speed–quality curve over denoising steps is shown",
     f"Met: {n_steps} step settings (Figure 4)" + (", two weight sets and two resolutions." if MIX1024U else
                                                    (" and two weight sets." if MIX384U else "."))
     if n_steps >= 3 else "Runs still in progress."]]
table("Table 4. The proposal's success criteria.", ["Criterion", "Result"], rows, [3.3, 3.0])

# ------------------------------------------------------------------ 6
h1("6  Discussion and limitations")
bullets([
    "**AI-written queries and catalog.** Both texts come from the same kind of model, so they share vocabulary. "
    "This favours BM25 in English, and real shoppers' queries are likely to be shorter, noisier and more varied. "
    "The English BM25 score (0.97) is therefore probably optimistic, and the absolute numbers should be checked "
    "with real queries.",
    "**Small test sets.** 33 queries per language give wide intervals (Table 1): the large Uzbek and Russian "
    "effects are significant, small differences such as hybrid against BM25 in English are not decidable. 300 "
    "images make FID biased (floor 23.8), so FID is not comparable with the paper's 2,032-image values; KID is.",
    ("**Masks and inputs.** The masks are probably not the paper's, which can change LPIPS. The classical engine and "
     "engine C receive the dataset's keypoints and the garment's part labels, an advantage CatVTON does not get; "
     "their results still look less real." if HAVE_C else
     "**Masks and inputs.** The masks are probably not the paper's, which can change LPIPS. The classical engine receives "
     "the dataset's keypoints and the garment's part labels, an advantage CatVTON does not get; it still loses."),
    "**Resolution and timing.** The data copy is 384×512, so the 768×1024 setting only enlarges it. Times were "
    "measured on a GPU that also hosted an idle live-demo server.",
    "**No user study.** The user-study parts of criteria 2 and 3 remain open; the demo is ready for one."]
    + (["**Engine C's training.** It learned only from paired cases (each person in their own garment), because "
        "only those have a real photo as the answer, so unpaired cases, where the new garment has another shape, are "
        f"further from what it saw. It had {INFO['n_train']:,} training people at 384×512, it inherits engine A's "
        "placement errors, and it was trained once, so how much the results vary between training runs is unknown."]
       if HAVE_C else [])
    + [
    "**Data bias.** VITON-HD shows mostly young women in frontal poses with plain backgrounds; webcam photos of "
    "other people, poses and rooms will be harder for both the mask and the engines.",
    "**Next steps:** collect real queries in the three languages; run the user study; translate the catalog "
    "text or fine-tune E5 on garment descriptions (the proposal's stretch goal); evaluate on all 2,032 test "
    "pairs; test on varied webcam photos"
    + ("; train engine C on the 11,647 people of the VITON-HD training split." if HAVE_C else ".")])

# ------------------------------------------------------------------ 7
h1("7  Ethics")
p("Body photos are private. The demo accepts person photos only from the webcam (no uploads), so it cannot easily "
  "be used to edit photos of people who did not agree; it keeps photos only in memory and stamps every result "
  "“AI-generated”. Search queries are not logged and contain no personal data. VITON-HD (CC BY-NC 4.0) and CatVTON "
  "(CC BY-NC-SA 4.0) allow non-commercial research use only, so the project is for academic purposes. No volunteer "
  "photos were collected, because the user study was not run.")

# ------------------------------------------------------------------ 8
h1("8  AI-use statement")
p("With my professor's permission, I used an AI coding agent (Claude, by Anthropic) in this project. It wrote the "
  "code in the project folder" + (" (including engine C's network and training code, and it started the training "
                                  "runs)" if HAVE_C else "") + ", the 300 catalog descriptions and the 150 test queries (by separate agents), and "
  "drafts of this report and the slides, under my direction. My part was the project idea and the proposal, the "
  "decisions on scope and design (what to compare, how to measure, which settings to use), reviewing the results "
  "and figures, and the final text. The proposal said that I would write the code myself; this changed with the "
  "professor's permission. Third-party code, models and data are listed in README.md.")

# ------------------------------------------------------------------ 9
h1("9  Bonus: live webcam try-on (separate from this study)")
p("During the semester I also directed an AI coding agent to build a live webcam try-on on top of the open-source "
  "RTV system: a phone or PC camera stream is dressed in a garment at 20–24 frames per second (RTV as shipped ran at "
  "5–6 on our server), including a long red robe with a turban that also works from the side and the back. It is not "
  "part of the experiment above; the code (about 39,000 lines, written by the AI agent) and its own README are in "
  "bonus/live_robe_tryon/.")

# ------------------------------------------------------------------ references
h1("References")
REFS = [
    "S. Robertson, H. Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in "
    "Information Retrieval, 2009.",
    "L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, F. Wei. Multilingual E5 Text Embeddings: A Technical Report. "
    "arXiv:2402.05672, 2024.",
    "F. L. Bookstein. Principal Warps: Thin-Plate Splines and the Decomposition of Deformations. IEEE TPAMI, 1989.",
    "Z. Chong et al. CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models. ICLR 2025.",
    "S. Choi, S. Park, M. Lee, J. Choo. VITON-HD: High-Resolution Virtual Try-On via Misalignment-Aware "
    "Normalization. CVPR 2021.",
    "G. V. Cormack, C. L. A. Clarke, S. Büttcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank "
    "Learning Methods. SIGIR 2009.",
    "V. Bazarevsky et al. BlazePose: On-device Real-time Body Pose Tracking. CVPR Workshops 2020.",
    "B. Wang, H. Zheng, X. Liang, Y. Chen, L. Lin, M. Yang. Toward Characteristic-Preserving Image-based Virtual "
    "Try-On Network (CP-VTON). ECCV 2018.",
    "Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. Image Quality Assessment: From Error Visibility to "
    "Structural Similarity. IEEE Transactions on Image Processing, 2004.",
    "R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang. The Unreasonable Effectiveness of Deep Features as a "
    "Perceptual Metric. CVPR 2018.",
    "M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter. GANs Trained by a Two Time-Scale Update Rule "
    "Converge to a Local Nash Equilibrium. NeurIPS 2017.",
    "M. Bińkowski, D. J. Sutherland, M. Arbel, A. Gretton. Demystifying MMD GANs. ICLR 2018.",
    "A. Abid et al. Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild. arXiv:1906.02569, 2019.",
    "P. Li, Y. Xu, Y. Wei, Y. Yang. Self-Correction for Human Parsing. IEEE TPAMI, 2020.",
    "J. Song, C. Meng, S. Ermon. Denoising Diffusion Implicit Models. ICLR 2021.",
    "J. Ho, T. Salimans. Classifier-Free Diffusion Guidance. arXiv:2207.12598, 2022.",
    "R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. High-Resolution Image Synthesis with Latent Diffusion "
    "Models. CVPR 2022.",
    "Y. Blau, T. Michaeli. The Perception-Distortion Tradeoff. CVPR 2018.",
]
if HAVE_C:
    REFS += [
        "O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. "
        "MICCAI 2015.",
        "P. Isola, J.-Y. Zhu, T. Zhou, A. A. Efros. Image-to-Image Translation with Conditional Adversarial Networks "
        "(pix2pix). CVPR 2017.",
        "T. Miyato, T. Kataoka, M. Koyama, Y. Yoshida. Spectral Normalization for Generative Adversarial Networks. "
        "ICLR 2018.",
        "T.-C. Wang, M.-Y. Liu, J.-Y. Zhu, A. Tao, J. Kautz, B. Catanzaro. High-Resolution Image Synthesis and "
        "Semantic Manipulation with Conditional GANs (pix2pixHD). CVPR 2018.",
        "Y. Wu, K. He. Group Normalization. ECCV 2018.",
        "I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization (AdamW). ICLR 2019.",
    ]
B.append(("refs", REFS))

# ------------------------------------------------------------------ writers
RUN_RE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*)")


def runs_of(t):
    for part in RUN_RE.split(t):
        if not part:
            continue
        if part.startswith("**"):
            yield part[2:-2], True, False
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            yield part[1:-1], False, True
        else:
            yield part, False, False


def add_runs(par, t, size=None, color=None):
    for txt, b, i in runs_of(t):
        r = par.add_run(txt)
        r.bold, r.italic = b or None, i or None
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color


def shade(cell, hexfill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hexfill)
    tcPr.append(sh)


def page_number_footer(section):
    par = section.footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    par._p.append(fld)


def write_docx():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Mm(25)
    page_number_footer(sec)
    st = doc.styles
    st["Normal"].font.name = "Calibri"
    st["Normal"].font.size = Pt(11)
    st["Normal"].paragraph_format.space_after = Pt(6)
    st["Normal"].paragraph_format.line_spacing = 1.1
    for name, size, before, after in [("Title", 20, 0, 6), ("Heading 1", 15, 16, 6), ("Heading 2", 12.5, 10, 4)]:
        s = st[name]
        s.font.name, s.font.size, s.font.bold = "Calibri", Pt(size), True
        s.font.color.rgb = NAVY
        s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
        s.paragraph_format.keep_with_next = True
        rpr = s.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(a), "Calibri")
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
    st["Title"].paragraph_format.space_after = Pt(4)
    for kind, *rest in B:
        if kind == "title":
            doc.add_paragraph(rest[0], style="Title")
        elif kind == "meta":
            par = doc.add_paragraph()
            add_runs(par, rest[0], size=10.5, color=RGBColor(0x5C, 0x5F, 0x7A))
        elif kind == "h1":
            doc.add_heading(rest[0], level=1)
        elif kind == "h2":
            doc.add_heading(rest[0], level=2)
        elif kind == "p":
            add_runs(doc.add_paragraph(), rest[0])
        elif kind == "bullets":
            for it in rest[0]:
                par = doc.add_paragraph(style="List Bullet")
                add_runs(par, it)
        elif kind == "table":
            caption, header, rows, widths, notes = rest
            cap = doc.add_paragraph()
            add_runs(cap, caption, size=9.5)
            cap.paragraph_format.keep_with_next = True
            cap.paragraph_format.space_before = Pt(6)
            tb = doc.add_table(rows=len(rows) + 1, cols=len(header))
            tb.style = "Table Grid"
            tb.alignment = WD_TABLE_ALIGNMENT.CENTER
            tb.autofit = False
            for ri, row in enumerate([header] + rows):
                for ci, val in enumerate(row):
                    cell = tb.cell(ri, ci)
                    cell.width = Inches(widths[ci])
                    par = cell.paragraphs[0]
                    par.paragraph_format.space_after = Pt(0)
                    par.paragraph_format.line_spacing = 1.0
                    if ci > 0 and len(header) > 2:
                        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    add_runs(par, val, size=9 if len(header) > 6 else 9.5,
                             color=RGBColor(0xFF, 0xFF, 0xFF) if ri == 0 else None)
                    if ri == 0:
                        for r in par.runs:
                            r.bold = True
                        shade(cell, "1F2041")
                    elif ri % 2 == 0:
                        shade(cell, "F1F2F6")
            for ci, w in enumerate(widths):
                tb.columns[ci].width = Inches(w)
            if notes:
                par = doc.add_paragraph()
                add_runs(par, notes, size=9, color=RGBColor(0x5C, 0x5F, 0x7A))
            else:
                doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif kind == "figure":
            files, width, caption, max_h = rest
            for f in files:
                with Image.open(f) as im:
                    aspect = im.height / im.width
                w = min(width, TEXT_W, max_h / aspect)          # never taller than max_h inches
                par = doc.add_paragraph()
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                par.paragraph_format.keep_with_next = True
                par.paragraph_format.space_after = Pt(2)
                par.add_run().add_picture(str(f), width=Inches(w))
            cap = doc.add_paragraph()
            add_runs(cap, caption, size=9.5, color=RGBColor(0x3A, 0x3C, 0x55))
            cap.paragraph_format.space_after = Pt(10)
        elif kind == "refs":
            for i, ref in enumerate(rest[0], start=1):
                par = doc.add_paragraph()
                par.paragraph_format.left_indent = Inches(0.35)
                par.paragraph_format.first_line_indent = Inches(-0.35)
                par.paragraph_format.space_after = Pt(2)
                add_runs(par, f"[{i}]  {ref}", size=9.5)
    zoom = doc.settings.element.find(qn("w:zoom"))      # the default template lacks the required percent attribute
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")
    doc.core_properties.title = "Describe It, Try It On"
    doc.core_properties.author = "Akmal Sadullayev"
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print("wrote", OUT_DOCX)


def write_md():
    L = []
    for kind, *rest in B:
        if kind == "title":
            L += [f"# {rest[0]}", ""]
        elif kind == "meta":
            L += [f"*{rest[0]}*", ""]
        elif kind == "h1":
            L += [f"## {rest[0]}", ""]
        elif kind == "h2":
            L += [f"### {rest[0]}", ""]
        elif kind == "p":
            L += [rest[0], ""]
        elif kind == "bullets":
            L += [f"- {it}" for it in rest[0]] + [""]
        elif kind == "table":
            caption, header, rows, widths, notes = rest
            L += [f"*{caption}*", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            L += ["| " + " | ".join(r) + " |" for r in rows]
            L += ([""] + [f"*{notes}*"] if notes else []) + [""]
        elif kind == "figure":
            files, width, caption, _ = rest
            L += [f"![]({Path('..') / Path(f).relative_to(paths.ROOT)})" for f in files] + ["", f"*{caption}*", ""]
        elif kind == "refs":
            L += [f"{i}. {r}" for i, r in enumerate(rest[0], start=1)] + [""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT_MD)


write_docx()
write_md()
