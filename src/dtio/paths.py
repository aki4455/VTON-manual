"""All folders of the project in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # .../assignment_exam
DATA = ROOT / "data"
PARQUET_DIR = DATA / "viton_hd_test_parquet" / "data"  # VITON-HD test split (2,032 pairs, 384x512)
SUBSET = DATA / "subset"                             # our seeded 300-pair subset
MODELS = ROOT / "models"
E5_DIR = MODELS / "multilingual-e5-small"
CATVTON_WEIGHTS = MODELS / "catvton"
SD_INPAINT = MODELS / "sd15-inpainting"
SD_VAE = MODELS / "sd-vae-ft-mse"
CATVTON_CODE = ROOT / "third_party" / "catvton_space"
ANNOT = ROOT / "annotations"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"                                 # generated try-on images
LIVE_LOG = ROOT.parent / "RTV" / "live_server.log"   # the live try-on server's log (GPU sharing)
