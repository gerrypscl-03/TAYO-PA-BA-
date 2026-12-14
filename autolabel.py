"""autolabel.py - seed detector -> pole polygons (SAM) + wire boxes, merged per image."""
from pathlib import Path

from ultralytics import YOLO
from ultralytics.data.annotator import auto_annotate

# ---------------- CONFIG ----------------
WORK_DIR = Path("data/label_work")
ROLES = ["train_auto", "valid_auto"]
SEED_WEIGHTS = "runs/detect/seed2/weights/best.pt"
SAM = "mobile_sam.pt"
POLE_CLASSES = [0, 1]
WIRE_CLASS = 2
POLE_CONF = 0.15
WIRE_CONF = 0.10
# ----------------------------------------

model = YOLO(SEED_WEIGHTS)
for role in ROLES:
    img_dir = WORK_DIR / role / "images"
    pole_dir = WORK_DIR / role / "pole_polys"
    lbl_dir = WORK_DIR / role / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    auto_annotate(data=str(img_dir), det_model=SEED_WEIGHTS, sam_model=SAM,
                  conf=POLE_CONF, classes=POLE_CLASSES, output_dir=str(pole_dir))

    for r in model.predict(str(img_dir), classes=[WIRE_CLASS], conf=WIRE_CONF,
                           stream=True, verbose=False):
        stem = Path(r.path).stem
        pf = pole_dir / f"{stem}.txt"
        lines = pf.read_text().splitlines() if pf.exists() else []
        for c, (xc, yc, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
            x1, y1, x2, y2 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
            lines.append(f"{int(c)} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} "
                         f"{x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}")
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines))
    print(role, "done")