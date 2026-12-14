"""import_roboflow.py - map a Roboflow YOLO export into data/label_work/<role>/labels."""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

# ---------------- CONFIG ----------------
WORK_DIR = Path("data/label_work")
ROLES = ["test_manual", "train_seed", "train_auto", "valid_auto"]
CLASSES = ["Standing_Pole", "Broken_Pole", "Spaghetti_Wires"]
SPLITS = ["train", "valid", "test"]       # Roboflow's own splits; ignored, all merged
IMG_EXTS = {".jpg", ".jpeg", ".png"}
EXT_SUFFIX = re.compile(r"_(jpg|jpeg|png)$", re.I)
# ----------------------------------------

ap = argparse.ArgumentParser()
ap.add_argument("export", help="path to unzipped Roboflow export")
exp = Path(ap.parse_args().export)

names = yaml.safe_load((exp / "data.yaml").read_text())["names"]
names = list(names.values()) if isinstance(names, dict) else names
bad = [n for n in names if n not in CLASSES]
if bad:
    sys.exit(f"Export has classes not in CLASSES: {bad}. Fix names or CLASSES.")
cmap = {i: CLASSES.index(n) for i, n in enumerate(names)}

where = {}                                 # original image stem -> role
for role in ROLES:
    for p in (WORK_DIR / role / "images").iterdir():
        if p.suffix.lower() in IMG_EXTS:
            where[p.stem] = role

counts, unmatched, written = Counter(), [], set()
for s in SPLITS:
    for lp in (exp / s / "labels").glob("*.txt"):
        base = lp.name.split(".rf.")[0] if ".rf." in lp.name else lp.stem
        stem = EXT_SUFFIX.sub("", base)
        role = where.get(stem)
        if role is None:
            unmatched.append(lp.name)
            continue
        if stem in written:
            print(f"duplicate for {stem} (was augmentation on?)")
        rows = []
        for line in lp.read_text().splitlines():
            v = line.split()
            if v:
                c = cmap[int(v[0])]
                rows.append(" ".join([str(c)] + v[1:]))
                counts[CLASSES[c]] += 1
        out = WORK_DIR / role / "labels"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{stem}.txt").write_text("\n".join(rows))
        written.add(stem)

missing = sorted(set(where) - written)
print(f"labeled {len(written)}/{len(where)} images; instances: {dict(counts)}")
print(f"no label file ({len(missing)}): {missing[:15]}")
print(f"unmatched export files ({len(unmatched)}): {unmatched[:10]}")