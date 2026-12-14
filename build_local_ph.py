"""build_local_ph.py - assemble data/local_ph from reviewed label_work roles."""
import shutil
from collections import Counter
from pathlib import Path

import yaml

# ---------------- CONFIG ----------------
WORK_DIR = Path("data/label_work")
OUT = Path("data/local_ph")
YAML_OUT = Path("configs/data_local.yaml")
SPLITS = {"train": ["train_seed", "train_auto", "negatives"],
          "valid": ["valid_auto"],
          "test": ["test_manual"]}
EMPTY_OK = {"negatives"}          # roles where a missing label means background
CLASSES = ["Standing_Pole", "Broken_Pole", "Spaghetti_Wires"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}
# ----------------------------------------


def to_polygon(line):
    v = line.split()
    c, n = v[0], list(map(float, v[1:]))
    if len(n) == 4:                       # box -> 4-point polygon
        xc, yc, w, h = n
        n = [xc - w / 2, yc - h / 2, xc + w / 2, yc - h / 2,
             xc + w / 2, yc + h / 2, xc - w / 2, yc + h / 2]
    return c + " " + " ".join(f"{x:.6f}" for x in n)


if OUT.exists() and any(OUT.iterdir()):
    raise SystemExit(f"{OUT} already exists; delete it first to rebuild.")

for split, roles in SPLITS.items():
    img_out, lbl_out = OUT / split / "images", OUT / split / "labels"
    img_out.mkdir(parents=True)
    lbl_out.mkdir(parents=True)
    n_img, cls_count, skipped = 0, Counter(), []
    for role in roles:
        for ip in sorted((WORK_DIR / role / "images").iterdir()):
            if ip.suffix.lower() not in IMG_EXTS:
                continue
            lp = WORK_DIR / role / "labels" / f"{ip.stem}.txt"
            if lp.exists():
                rows = [to_polygon(l) for l in lp.read_text().splitlines() if l.strip()]
            elif role in EMPTY_OK:
                rows = []
            else:
                skipped.append(ip.name)
                continue
            shutil.copy2(ip, img_out / ip.name)
            (lbl_out / f"{ip.stem}.txt").write_text("\n".join(rows))
            cls_count.update(CLASSES[int(r.split()[0])] for r in rows)
            n_img += 1
    print(f"{split}: {n_img} images, instances {dict(cls_count)}")
    if skipped:
        print(f"  WARNING {len(skipped)} frames skipped (no label file): {skipped[:10]}")

YAML_OUT.parent.mkdir(parents=True, exist_ok=True)
YAML_OUT.write_text(yaml.safe_dump({
    "path": str(OUT.resolve()), "train": "train/images", "val": "valid/images",
    "test": "test/images", "names": dict(enumerate(CLASSES))}, sort_keys=False))
print(f"wrote {YAML_OUT}")