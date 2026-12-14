import sys
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

name = sys.argv[1] if len(sys.argv) > 1 else "8-Sagad_002520.jpg"
img = cv2.imread(f"data/local_ph/valid/images/{name}")
m = pd.read_csv("data/tilt/tilt_manual_valid.csv").query("file == @name")
r = YOLO("runs/segment/seg/weights/best.pt").predict(img, conf=0.25, verbose=False)[0]

if r.masks is not None:
    for poly, c in zip(r.masks.xy, r.boxes.cls.tolist()):
        cv2.polylines(img, [poly.astype(np.int32)], True, (255, 0, 0) if int(c) in (0, 1) else (0, 165, 255), 2)
for _, p in m.iterrows():
    cv2.line(img, (int(p.x_top), int(p.y_top)), (int(p.x_bottom), int(p.y_bottom)), (0, 255, 0), 2)

cv2.imwrite(f"data/tilt/debug_{name}", img)
print("saved data/tilt/debug_" + name)