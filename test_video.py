"""test_video.py - run RiskEngine frame-by-frame on a video and save an annotated .mp4."""
import sys
from pathlib import Path
import cv2
from risk import RiskEngine, draw

vid_path = Path(sys.argv[1])
cap = cv2.VideoCapture(str(vid_path))
if not cap.isOpened():
    raise SystemExit(f"Could not open video: {vid_path}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

out_dir = Path("outputs/video_tests")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / f"scored_{vid_path.stem}.mp4"
writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

eng = RiskEngine()
frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    poles = eng.score(frame)
    writer.write(draw(frame, poles))
    frame_idx += 1
    if frame_idx % 30 == 0 or frame_idx == total:
        print(f"Processed {frame_idx}/{total} frames...", end="\r")

cap.release()
writer.release()
print(f"\nSaved annotated video -> {out_path}")