"""check_labels.py - polygon/box counts per role + overlay samples."""
import random
from pathlib import Path

import cv2
import numpy as np

# ---------------- CONFIG ----------------
WORK_DIR = Path("data/label_work")
ROLES = ["test_manual", "train_seed", "train_auto", "valid_auto"]
CLASSES = ["Standing_Pole", "Broken_Pole", "Spaghetti_Wires"]
N_SAMPLES = 10
OUT = WORK_DIR / "_check"
RNG_SEED = 0
# ----------------------------------------

OUT.mkdir(exist_ok=True)
items = []
for role in ROLES:
    n_poly = n_box = 0
    for lp in (WORK_DIR / role / "labels").glob("*.txt"):
        for line in lp.read_text().splitlines():
            if line.split():
                n_poly += len(line.split()) > 5
                n_box += len(line.split()) == 5
        items.append((role, lp))
    print(f"{role}: polygon rows {n_poly}, box rows {n_box}")

random.Random(RNG_SEED).shuffle(items)
for role, lp in items[:N_SAMPLES]:
    ip = next((WORK_DIR / role / "images").glob(lp.stem + ".*"))
    img = cv2.imread(str(ip))
    h, w = img.shape[:2]
    for line in lp.read_text().splitlines():
        v = line.split()
        if not v:
            continue
        c, n = int(v[0]), list(map(float, v[1:]))
        pts = np.array(n, dtype=np.float32).reshape(-1, 2) * [w, h]
        if len(n) == 4:
            xc, yc, bw, bh = pts[0][0], pts[0][1], pts[1][0], pts[1][1]
            pts = np.array([[xc - bw / 2, yc - bh / 2], [xc + bw / 2, yc - bh / 2],
                            [xc + bw / 2, yc + bh / 2], [xc - bw / 2, yc + bh / 2]])
        cv2.polylines(img, [pts.astype(np.int32)], True, (0, 255, 0), 2)
        cv2.putText(img, CLASSES[c], tuple(pts[0].astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(str(OUT / f"{role}_{ip.name}"), img)
print(f"overlays in {OUT}")