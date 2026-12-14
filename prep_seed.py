"""prep_seed.py - ensure empty labels for negatives, write configs/data_seed.yaml."""
from pathlib import Path

import yaml

# ---------------- CONFIG ----------------
WORK_DIR = Path("data/label_work")
TRAIN_DIRS = ["train_seed", "negatives"]
VAL_DIR = "train_seed"        # only to satisfy Ultralytics; ignore its metrics
CLASSES = ["Standing_Pole", "Broken_Pole", "Spaghetti_Wires"]
OUT = Path("configs/data_seed.yaml")
IMG_EXTS = {".jpg", ".jpeg", ".png"}
# ----------------------------------------

neg_imgs = WORK_DIR / "negatives" / "images"
neg_lbls = WORK_DIR / "negatives" / "labels"
neg_lbls.mkdir(parents=True, exist_ok=True)
n_neg = 0
for p in neg_imgs.iterdir():
    if p.suffix.lower() in IMG_EXTS:
        (neg_lbls / f"{p.stem}.txt").touch()
        n_neg += 1

for d in TRAIN_DIRS:
    n_img = sum(1 for p in (WORK_DIR / d / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
    n_lbl = len(list((WORK_DIR / d / "labels").glob("*.txt")))
    print(f"{d}: {n_img} images, {n_lbl} label files")

cfg = {
    "path": str(WORK_DIR.resolve()),
    "train": [f"{d}/images" for d in TRAIN_DIRS],
    "val": f"{VAL_DIR}/images",
    "names": dict(enumerate(CLASSES)),
}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"negatives: {n_neg}; wrote {OUT}")