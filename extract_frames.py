"""extract_frames.py - extract frames from every video in a folder, one output folder per clip."""
import argparse
import csv
import re
import sys
from pathlib import Path

import cv2

# ---------------- CONFIG ----------------
VIDEO_DIR = "data/raw/video"
OUT_DIR = "data/interim/frames"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
INTERVAL_S = 3.0          # seconds between kept frames
BLUR_MIN = 60.0           # Laplacian variance threshold; 0 disables the filter
JPEG_QUALITY = 95
FALLBACK_FPS = 30.0
MANIFEST = "manifest.csv"
# ----------------------------------------


def slug(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")


def blur_score(frame):
    return cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def process_video(path, out_root, interval, blur_min):
    clip = slug(path.stem)
    clip_dir = out_root / clip
    clip_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"  cannot open {path.name}")
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or FALLBACK_FPS
    step = max(1, round(fps * interval))

    rows, idx, skipped = [], 0, 0
    while cap.grab():
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                score = blur_score(frame)
                if score >= blur_min:
                    fname = f"{clip}_{idx:06d}.jpg"
                    fpath = clip_dir / fname
                    cv2.imwrite(str(fpath), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    rows.append({"clip": clip, "frame_idx": idx,
                                 "time_s": round(idx / fps, 2),
                                 "blur": round(score, 1), "file": str(fpath)})
                else:
                    skipped += 1
        idx += 1
    cap.release()
    print(f"  {path.name}: kept {len(rows)}, skipped {skipped} blurry ({idx} frames read)")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=VIDEO_DIR)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--interval", type=float, default=INTERVAL_S)
    ap.add_argument("--blur-min", type=float, default=BLUR_MIN)
    args = ap.parse_args()

    video_dir, out_root = Path(args.videos), Path(args.out)
    videos = sorted(p for p in video_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        sys.exit(f"No videos found in {video_dir}")
    out_root.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for i, v in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] {v.name}")
        all_rows += process_video(v, out_root, args.interval, args.blur_min)

    manifest = out_root / MANIFEST
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "frame_idx", "time_s", "blur", "file"])
        w.writeheader()
        w.writerows(all_rows)
    print(f"done: {len(all_rows)} frames from {len(videos)} clips -> {out_root}")


if __name__ == "__main__":
    main()