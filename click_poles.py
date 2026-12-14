"""click_poles.py - click top then base of each pole; writes the manual tilt CSV."""
import argparse
import csv
from pathlib import Path

import cv2

# ---------------- CONFIG ----------------
OUT = "data/tilt/tilt_manual.csv"
IMG_EXTS = {".jpg", ".jpeg", ".png"}
WINDOW = "click: top, then base | u undo | n next | q save+quit"
FIELDS = ["file", "x_top", "y_top", "x_bottom", "y_bottom"]
# ----------------------------------------

ap = argparse.ArgumentParser()
ap.add_argument("images")
ap.add_argument("--out", default=OUT)
args = ap.parse_args()

imgs = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXTS)
rows, pts = [], []


def on_mouse(event, x, y, *_):
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append((x, y))


def save():
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"saved {len(rows)} poles -> {args.out}")


cv2.namedWindow(WINDOW)
cv2.setMouseCallback(WINDOW, on_mouse)
quit_now = False
for ip in imgs:
    img = cv2.imread(str(ip))
    pts.clear()
    while True:
        view = img.copy()
        for i, p in enumerate(pts):
            cv2.circle(view, p, 4, (0, 255, 0), -1)
            if i % 2 == 1:
                cv2.line(view, pts[i - 1], p, (0, 255, 0), 2)
        cv2.imshow(WINDOW, view)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and pts:
            pts.pop()
        elif k == ord("n"):
            break
        elif k == ord("q"):
            quit_now = True
            break
    for i in range(0, len(pts) - 1, 2):
        (xt, yt), (xb, yb) = pts[i], pts[i + 1]
        rows.append({"file": ip.name, "x_top": xt, "y_top": yt,
                     "x_bottom": xb, "y_bottom": yb})
    if quit_now:
        break
cv2.destroyAllWindows()
save()