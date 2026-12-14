from pathlib import Path
import cv2
from ultralytics import YOLO

# Class-specific thresholds tuned from BoxF1_curve.png
CLASS_CONF = {
    0: 0.35,  # Standing_Pole
    1: 0.25,  # Broken_Pole
    2: 0.18,  # Spaghetti_Wires
}
NAMES = {0: "Standing_Pole", 1: "Broken_Pole", 2: "Spaghetti_Wires"}
COLORS = {0: (255, 160, 0), 1: (0, 0, 255), 2: (0, 220, 255)}

model = YOLO("runs/detect/armC/weights/best.pt")
out_dir = Path("runs/detect/armC_valid_filtered")
out_dir.mkdir(parents=True, exist_ok=True)

# Predict with the lowest threshold across classes (0.18)
results = model.predict(
    source="data/local_ph/valid/images",
    imgsz=640,
    conf=min(CLASS_CONF.values()),
    save=False,
)

for r in results:
    img = r.orig_img.copy()
    kept = []

    for box in r.boxes:
        cls_id = int(box.cls[0])
        score = float(box.conf[0])
        if score < CLASS_CONF.get(cls_id, 0.25):
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        kept.append((cls_id, score, (x1, y1, x2, y2)))

        color = COLORS[cls_id]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img,
            f"{NAMES[cls_id]} {score:.2f}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    cv2.imwrite(str(out_dir / Path(r.path).name), img)

print(f"Saved filtered predictions to {out_dir}")