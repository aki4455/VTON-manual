"""Step 0: download the dataset and the third-party weights into data/ and models/ (none of it is in git).

Each part comes from its authors' own Hugging Face page (licences: README.md), except MediaPipe's pose model
(from Google's server). Files that are already there are skipped; --dry-run only lists what would be downloaded.
Engine C's weights were trained in this project (steps 12-13); REFINE_REPO is the Hugging Face repo with them.

  python scripts/00_download.py              # all that steps 1-14 and the demo need (about 4 GB)
  python scripts/00_download.py --e5-base    # also multilingual-E5-base (1.1 GB), only for step 3b
"""
import argparse
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtio import paths  # noqa: E402

REFINE_REPO = None   # the Hugging Face repo with engine C's weights

E5 = ["README.md", "config.json", "model.safetensors", "sentencepiece.bpe.model", "special_tokens_map.json",
      "tokenizer.json", "tokenizer_config.json"]
PARTS = [  # (repo, repo type, folder, files)
    ("SaffalPoosh/VITON-HD-test", "dataset", paths.PARQUET_DIR.parent, ["README.md", "data/*.parquet"]),
    ("intfloat/multilingual-e5-small", "model", paths.E5_DIR,
     E5 + ["modules.json", "sentence_bert_config.json", "1_Pooling/config.json"]),
    ("zhengchong/CatVTON", "model", paths.CATVTON_WEIGHTS,
     ["README.md", "config.json", "vitonhd-16k-512/attention/*", "mix-48k-1024/attention/*",
      "SCHP/exp-schp-201908261155-lip.pth"]),
    ("stable-diffusion-v1-5/stable-diffusion-inpainting", "model", paths.SD_INPAINT,
     ["README.md", "model_index.json", "scheduler/scheduler_config.json", "unet/config.json",
      "unet/diffusion_pytorch_model.fp16.safetensors"]),
    ("stabilityai/sd-vae-ft-mse", "model", paths.SD_VAE,
     ["README.md", "config.json", "diffusion_pytorch_model.safetensors"]),
]
POSE_FILE = paths.MODELS / "mediapipe" / "pose_landmarker_heavy.task"
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/"
            "pose_landmarker_heavy.task")

ap = argparse.ArgumentParser()
ap.add_argument("--e5-base", action="store_true", help="also multilingual-E5-base, only for step 3b")
ap.add_argument("--dry-run", action="store_true", help="only list what would be downloaded")
args = ap.parse_args()
if args.e5_base:
    PARTS.append(("intfloat/multilingual-e5-base", "model", paths.MODELS / "multilingual-e5-base", E5))
if REFINE_REPO:
    PARTS.append((REFINE_REPO, "model", paths.MODELS / "refine", ["README.md", "refine_unet_A.pt", "refine_unet_B.pt"]))

for repo, kind, folder, files in PARTS:
    out = snapshot_download(repo, repo_type=kind, local_dir=folder, allow_patterns=files, dry_run=args.dry_run)
    if args.dry_run:
        todo = [f for f in out if f.will_download]
        print(f"{repo}: {len(out)} files, {len(todo)} to download ({sum(f.file_size or 0 for f in todo) / 1e9:.2f} GB)")
    else:
        print(f"done {repo} -> {folder.relative_to(paths.ROOT)}")

if POSE_FILE.exists():
    print(f"MediaPipe pose model: already in {POSE_FILE.relative_to(paths.ROOT)}")
elif args.dry_run:
    print(f"MediaPipe pose model: 1 file to download ({POSE_URL})")
else:
    POSE_FILE.parent.mkdir(parents=True, exist_ok=True)
    part = POSE_FILE.with_suffix(".part")
    urllib.request.urlretrieve(POSE_URL, part)
    part.rename(POSE_FILE)
    print(f"done MediaPipe pose model -> {POSE_FILE.relative_to(paths.ROOT)}")

weights = paths.MODELS / "refine" / "refine_unet_B.pt"
if not weights.exists():
    print(f"Note: engine C's weights ({weights.relative_to(paths.ROOT)}) are missing: train them with steps 12-13 "
          "(about 3.3 h on one GPU).")
