"""screen_frames.py - move blurry or near-duplicate frames into a rejected folder."""
import argparse
import shutil
from pathlib import Path
import cv2
import numpy as np

# ---------------- CONFIG ----------------
DEFAULT_IN_DIR = "data/interim/frames"
DEFAULT_REJECT_DIR = "data/interim/rejected"
BLUR_THRESHOLD = 80.0      # lower = more blurry (raise to 100-120 if too many blurry frames remain)
DIFF_THRESHOLD = 6.0       # lower = stricter duplicate check (mean pixel diff 0-255 vs previous kept frame)
EXTS = {".jpg", ".jpeg", ".png"}
# ----------------------------------------


def blur_score(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def frame_diff(a, b):
    a_small = cv2.resize(a, (160, 90))
    b_small = cv2.resize(b, (160, 90))
    return float(np.mean(np.abs(a_small.astype(np.float32) - b_small.astype(np.float32))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_IN_DIR)
    ap.add_argument("--rejected", default=DEFAULT_REJECT_DIR)
    ap.add_argument("--blur", type=float, default=BLUR_THRESHOLD)
    ap.add_argument("--diff", type=float, default=DIFF_THRESHOLD)
    args = ap.parse_args()

    src_root = Path(args.src)
    rej_root = Path(args.rejected)
    kept, rejected = 0, 0

    # Process each video subfolder independently so sequences never cross
    folders = [src_root] + sorted(p for p in src_root.iterdir() if p.is_dir())
    for folder in folders:
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
        prev_gray = None
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            reason = None
            if blur_score(gray) < args.blur:
                reason = "blur"
            elif prev_gray is not None and frame_diff(gray, prev_gray) < args.diff:
                reason = "dup"

            if reason:
                dest = rej_root / reason / folder.name
                dest.mkdir(parents=True, exist_ok=True)
                shutil.move(str(img_path), str(dest / img_path.name))
                rejected += 1
            else:
                prev_gray = gray
                kept += 1

    print(f"Done: kept {kept} frames, moved {rejected} to {rej_root}")


if __name__ == "__main__":
    main()