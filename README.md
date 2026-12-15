# Describe It, Try It On

**Multilingual garment search connected to virtual try-on** — final project, AI course.
Student: Akmal Sadullayev. Proposal: `final_proposal (1).pdf`.

> **How this was built.** With my professor's permission, the code was written by an AI coding agent
> (Claude, Anthropic) under my direction. The catalog descriptions and the test queries were also
> written by AI agents (see `annotations/README.md`). Third-party code and models are listed below and
> kept apart in `third_party/` and `models/`. Engine C's network was designed and trained in this project,
> from scratch (no pretrained weights); its weights are in `models/refine/`.

## What it does

1. **Describe it**: you type what you want in **Uzbek, Russian or English** ("oq futbolka qizil yurak bilan").
2. **Find it**: the system ranks a 300-garment catalog (English text only) with three methods:
   keyword search (BM25), meaning search (multilingual-E5) and a hybrid of both.
3. **Try it on**: your webcam photo is dressed in the chosen garment by one of three engines:
   a classical geometric warp (A: no AI model, CPU), CatVTON (B: a diffusion model, GPU), or our own
   network that repairs the classical result (C: a U-Net designed and trained in this project, GPU).

## Folder map

| Path | What |
|---|---|
| `src/dtio/` | our code: `search/` (BM25, E5, hybrid), `tryon/` (classical engine, our network `refine.py`, CatVTON wrapper), `masks.py` (try-on mask), `pose.py`, `person.py` (webcam photo), `metrics.py` (FID/KID), `data.py` |
| `scripts/` | the steps, numbered in run order, and `app.py` (the demo page) |
| `annotations/` | AI-written catalog text (300 garments) and queries (50 garments × 3 languages) |
| `results/` | tables (`*.md`), numbers (`*.json`) and figures |
| `report/` | final report and slides |
| `bonus/live_robe_tryon/` | the bonus: our live webcam try-on built on RTV (labelled separately) |
| `data/`, `models/`, `runs/` | downloaded data and weights (step 0), generated images; not in git. `data/refine/` is engine C's training set, `models/refine/` its trained weights |
| `logs/` | engine C's training logs (`refine_train_A.csv`, `refine_train_B.csv`), read by the figures, slides and report |
| `third_party/catvton_space/` | CatVTON authors' inference code (CC BY-NC-SA 4.0), unchanged |

## How to run

Environment: conda env `vtongen` (Python 3.11, PyTorch 2.7, CUDA), packages in `requirements.txt`
(plus diffusers 0.40 dev, opencv 5.1, and conda-forge `libgles` for MediaPipe on a headless server).

The data and the weights are not in git. Step 0 downloads them from their authors' pages (about 4 GB).
Engine C's own weights (90 MB each) come from steps 12–13 (about 3.3 h on one GPU).

```bash
PY=~/miniconda3/envs/vtongen/bin/python
$PY scripts/00_download.py              # VITON-HD test split + third-party weights; --dry-run lists them first
$PY scripts/01_prepare_data.py          # seeded 300-item subset, our try-on masks, pairs, splits
$PY scripts/02_merge_annotations.py     # check + merge the catalog text and the queries
$PY scripts/03_eval_search.py           # search: Recall@1/5, MRR per language, latency
$PY scripts/03b_search_model_size.py    # extra: multilingual-E5-small vs E5-base
$PY scripts/04_run_catvton.py --version vitonhd --size 384x512 --steps 20 50 10 30 5   # GPU, ~1 h
$PY scripts/04_run_catvton.py --version mix --size 384x512 --steps 30                   # GPU, ~15 min
$PY scripts/04_run_catvton.py --version mix --size 768x1024 --steps 30                  # GPU, ~1.5 h
$PY scripts/05_run_classical.py         # CPU, ~2 min
$PY scripts/06_eval_tryon.py            # SSIM, LPIPS, FID, KID, time, GPU memory
$PY scripts/06b_colour_check.py         # extra: does the try-on keep the garment's colour?
$PY scripts/07_make_figures.py          # example pictures for the report
$PY scripts/07b_slide_figures.py        # pictures for the slides (uses the GPU once for the demo picture)
$PY scripts/08_build_cache.py           # the demo's fallback cache (6 persons × 30 garments)
# engine C (ours): build the training set, train in two stages, run the benchmark, then score it
$PY scripts/12_prepare_refine_data.py   # the 1,732 test-split people outside the benchmark; CPU, ~1.5 min
$PY scripts/13_train_refine.py --stage A --epochs 50   # stage 1: L1 + SSIM; GPU, ~1.7 h
$PY scripts/13_train_refine.py --stage B --epochs 50 --w_copy 3 --keep best   # stage 2: + discriminator; GPU, ~1.6 h
$PY scripts/14_run_refine.py            # the 600 benchmark pairs with both stages, + results/refine_info.json
$PY scripts/06_eval_tryon.py            # scores the new runs (the others are cached)
$PY scripts/06c_paired_test.py          # image by image: engine C against CatVTON and the classical engine
$PY scripts/09_make_slides.py           # report/slides.pptx (14 slides, speaker notes)
$PY scripts/10_make_report.py           # report/report.docx and report/report.md
$PY scripts/app.py                      # the demo page on 127.0.0.1:7860 (CatVTON 384×512 20 steps, engine C, or classical)
```

Only the demo: steps 0 and 1, then `scripts/app.py` (without engine C's weights, the page uses the classical
engine instead; step 8 adds the cached CatVTON results that the page falls back to).
Steps 4, 8, 13 and 14 wait automatically while someone uses the live try-on server on the same GPU.
Steps 6c and 7–10 run after step 14, so the tests, figures, slides and report include engine C.

To open the demo from your PC, add `-L 7860:127.0.0.1:7860` to the SSH tunnel and open
http://localhost:7860 (the webcam works on localhost).

## Data and models (third party)

| What | Source | Licence / use |
|---|---|---|
| VITON-HD test split (2,032 pairs, 384×512 copy) | Choi et al. 2021, via Hugging Face `SaffalPoosh/VITON-HD-test` | research only (original: CC BY-NC 4.0) |
| CatVTON weights + inference code | Chong et al. 2025, `zhengchong/CatVTON` | CC BY-NC-SA 4.0 |
| Stable Diffusion 1.5 inpainting UNet, sd-vae-ft-mse | Runway / Stability AI | CreativeML OpenRAIL-M / MIT |
| multilingual-e5-small | Wang et al. 2024, `intfloat` | MIT |
| SCHP human parsing (LIP) | Li et al. 2020, weights from CatVTON's repository | MIT |
| MediaPipe Pose Landmarker (heavy) | Google | Apache 2.0 |
| FID Inception-v3 weights | via torchmetrics / torch-fidelity | Apache 2.0 |

## Results

**Search**: Recall@5 (is the right garment among the 5 shown?) on the test queries, 33 per language.

| Method | Uzbek | Russian | English | All 99 |
|---|---|---|---|---|
| BM25 (keywords) | 0.03 | 0.00 | 0.97 | 0.33 |
| multilingual-E5-small (meaning) | 0.27 | 0.39 | 0.79 | 0.48 |
| Hybrid (rank fusion, k = 20) | 0.24 | 0.39 | 0.94 | 0.53 |

**Try-on**: 300 paired and 300 unpaired VITON-HD test pairs at 384×512.

| Engine | SSIM ↑ | LPIPS ↓ | FID unpaired ↓ | KID×10³ unpaired ↓ | Time per image |
|---|---|---|---|---|---|
| Classical warp | 0.845 | 0.181 | 47.5 | 14.4 | 0.15 s (CPU) |
| **Ours: classical warp + our trained network (engine C)** | 0.894 | 0.111 | 35.9 | 5.4 | 0.19 s (CPU + GPU) |
| CatVTON, 20 steps | 0.871 | 0.114 | 30.6 | 1.5 | 1.1 s (GPU) |
| Real photos (the floor for 300 images) | – | – | 23.8 | ≈ 0 | – |

Engine C closes 69% of the unpaired-FID gap between the classical warp and CatVTON. Its SSIM is higher and its LPIPS about the same as CatVTON's (image-by-image test: `results/tryon_paired_tests.json`), but by FID and KID CatVTON still looks more real.

All settings, confidence intervals and the speed–quality curve: `results/search_table.md`,
`results/tryon_table.md` and the report (`report/report.docx`, same text in `report/report.md`).
Slides: `report/slides.pptx`.
