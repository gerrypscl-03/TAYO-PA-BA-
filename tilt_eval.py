"""tilt_eval.py - compare seg-model pole tilt with hand-clicked tilt."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------- CONFIG ----------------
POLE_CLASSES = {0, 1}
FIT_FRAC = 0.65      # fit the axis on the lower fraction of each pole mask
CONF = 0.25
MIN_COVER = 0.5      # fraction of the clicked line that must lie inside the mask
GATE_DEG = 8.0
# ----------------------------------------


def manual_tilt(p):
    return math.degrees(math.atan2(p["x_top"] - p["x_bottom"], p["y_bottom"] - p["y_top"]))


def line_coverage(poly, p, n=25):
    """Fraction of the clicked top->base line that falls inside the mask polygon."""
    cnt = poly.astype(np.float32).reshape(-1, 1, 2)
    hits = 0
    for t in np.linspace(0, 1, n):
        x = p["x_top"] + t * (p["x_bottom"] - p["x_top"])
        y = p["y_top"] + t * (p["y_bottom"] - p["y_top"])
        hits += cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0
    return hits / n


def mask_tilt(poly, shape, fit_frac):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [poly.astype(np.int32)], 1)
    ys, xs = np.nonzero(m)
    cut = ys.max() - fit_frac * (ys.max() - ys.min())
    keep = ys >= cut
    pts = np.column_stack([xs[keep], ys[keep]]).astype(np.float32)
    vx, vy, _, _ = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    if vy > 0:
        vx, vy = -vx, -vy
    return math.degrees(math.atan2(vx, -vy))   # positive = top leans right


ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--images", required=True)
ap.add_argument("--manual", default="data/tilt/tilt_manual.csv")
ap.add_argument("--out", default="data/tilt/tilt_eval.csv")
ap.add_argument("--conf", type=float, default=CONF)
ap.add_argument("--fit-frac", type=float, default=FIT_FRAC)
ap.add_argument("--min-cover", type=float, default=MIN_COVER)
args = ap.parse_args()

model = YOLO(args.weights)

by_file, swapped = defaultdict(list), []
with open(args.manual, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        p = {k: (float(v) if k != "file" else v) for k, v in r.items()}
        if p["y_top"] > p["y_bottom"]:   # top must be above base (image y grows downward)
            p["x_top"], p["y_top"], p["x_bottom"], p["y_bottom"] = (
                p["x_bottom"], p["y_bottom"], p["x_top"], p["y_top"])
            swapped.append(p["file"])
        by_file[p["file"]].append(p)

total = sum(len(v) for v in by_file.values())
results, unmatched = [], []
for file, poles in by_file.items():
    img = cv2.imread(str(Path(args.images) / file))
    if img is None:
        print(f"WARNING: cannot read {file}; {len(poles)} pole(s) skipped")
        unmatched += [file] * len(poles)
        continue
    r = model.predict(img, conf=args.conf, verbose=False)[0]
    cands = []
    if r.masks is not None:
        cands = [poly for poly, c in zip(r.masks.xy, r.boxes.cls.tolist())
                 if int(c) in POLE_CLASSES and len(poly) >= 3]
    for p in poles:
        best, cover = None, 0.0
        for poly in cands:
            c = line_coverage(poly, p)
            if c > cover:
                best, cover = poly, c
        if best is None or cover < args.min_cover:
            unmatched.append(file)
            continue
        gt = manual_tilt(p)
        pred = mask_tilt(best, img.shape, args.fit_frac)
        results.append({"file": file, "manual_deg": round(gt, 2),
                        "pred_deg": round(pred, 2), "abs_err": round(abs(pred - gt), 2),
                        "cover": round(cover, 2)})

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["file", "manual_deg", "pred_deg", "abs_err", "cover"])
    w.writeheader()
    w.writerows(results)

if swapped:
    print(f"auto-swapped top/base on {len(swapped)} row(s): {sorted(set(swapped))}")
print(f"detection: matched {len(results)}/{total} poles "
      f"({100 * len(results) / max(total, 1):.0f}%), {len(unmatched)} unmatched")
if unmatched:
    print("unmatched files:", sorted(set(unmatched)))
if not results:
    raise SystemExit("no matched poles; cannot compute MAE (try a lower --conf)")

errs = np.array([r["abs_err"] for r in results])
base = np.array([abs(r["manual_deg"]) for r in results])
print(f"FIT_FRAC={args.fit_frac:g} conf={args.conf:g} | MAE {errs.mean():.1f} deg | "
      f"median {np.median(errs):.1f} | within {GATE_DEG:g} deg: {(errs <= GATE_DEG).mean() * 100:.0f}%")
print(f"baseline MAE if always predicting 0 deg: {base.mean():.1f}")
print("GATE", "PASS" if errs.mean() <= GATE_DEG else "FAIL")