"""Reading the VITON-HD test split (parquet copy) and our seeded subset."""
import io
import json

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from . import paths, pose

SEED = 2026          # one seed for every random choice in the project
N_SUBSET = 300       # garments in the catalog = person/garment pairs in the try-on benchmark


def parquet_files():
    return sorted(paths.PARQUET_DIR.glob("*.parquet"))


def iter_rows(columns):
    """Yield dict rows of the full test split (2,032 rows), only the given columns."""
    for f in parquet_files():
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            for row in pf.read_row_group(g, columns=columns).to_pylist():
                yield row


def to_image(cell, mode="RGB"):
    return Image.open(io.BytesIO(cell["bytes"])).convert(mode)


def item_id(row):
    """'03884_00.png' -> '03884_00'"""
    return row["image"]["path"].rsplit(".", 1)[0]


# ---------- the extracted subset (data/subset) ----------

def ids():
    return (paths.SUBSET / "ids.txt").read_text().split()


def pairs(kind):
    """kind = 'paired' or 'unpaired' -> list of (person_id, garment_id)."""
    lines = (paths.SUBSET / f"pairs_{kind}.txt").read_text().splitlines()
    return [tuple(l.split()) for l in lines if l.strip()]


def person(i):
    return Image.open(paths.SUBSET / "person" / f"{i}.png").convert("RGB")


def garment(i):
    return Image.open(paths.SUBSET / "cloth" / f"{i}.png").convert("RGB")


def garment_mask(i):
    return Image.open(paths.SUBSET / "cloth_mask" / f"{i}.png").convert("L")


def garment_parts(i):
    """Garment parsing: 5 body, 21/22 sleeves, 24 neckband, 25 inside of the back."""
    return np.array(Image.open(paths.SUBSET / "cloth_parse" / f"{i}.png"))


def person_parse(i):
    return np.array(Image.open(paths.SUBSET / "parse" / f"{i}.png"))


def person_dense(i):
    return np.array(Image.open(paths.SUBSET / "dense" / f"{i}.png"))


def keypoints(i):
    return pose.from_openpose((paths.SUBSET / "pose" / f"{i}.json").read_text())


def tryon_mask(i):
    return Image.open(paths.SUBSET / "mask" / f"{i}.png").convert("L")


def splits():
    return json.loads((paths.SUBSET / "splits.json").read_text())
