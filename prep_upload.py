"""prep_upload.py - flat Roboflow upload folders (images + labels + data.yaml) per role."""
import shutil
from pathlib import Path

import yaml

# ---------------- CONFIG ----------------
WORK_DIR = Path("data/label_work")
OUT_DIR = Path("data/roboflow_upload")
ROLES = ["train_auto", "valid_auto"]
CLASSES = ["Standing_Pole", "Broken_Pole", "Spaghetti_Wires"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}
# ----------------------------------------

for role in ROLES:
    dst = OUT_DIR / role
    dst.mkdir(parents=True, exist_ok=True)
    n_img = n_lbl = 0
    for ip in sorted((WORK_DIR / role / "images").iterdir()):
        if ip.suffix.lower() not in IMG_EXTS:
            continue
        shutil.copy2(ip, dst / ip.name)
        n_img += 1
        lp = WORK_DIR / role / "labels" / f"{ip.stem}.txt"
        if lp.exists():
            shutil.copy2(lp, dst / lp.name)
            n_lbl += 1
    (dst / "data.yaml").write_text(yaml.safe_dump(
        {"nc": len(CLASSES), "names": CLASSES}, sort_keys=False))
    print(f"{role}: {n_img} images, {n_lbl} label files -> {dst}")