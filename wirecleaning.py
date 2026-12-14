import cv2, numpy as np
from pathlib import Path

SRC = Path("datasets/wires/train")
OUT = Path("data/interim/wire_tiles/train")
CLASS_MAP = {0: 2}              # wires-only -> Spaghetti_Wires
SEAM_RANGE = (0.35, 0.65)       # where the collage seam can sit
MIN_KEEP, MIN_PX = 0.5, 8       # min box fraction kept in a tile, min side in px
EXTS = {".jpg", ".jpeg", ".png"}

def seam(gray, axis):
    e = np.abs(np.diff(gray.astype(np.float32), axis=axis)).mean(axis=1 - axis)
    lo, hi = (int(len(e) * f) for f in SEAM_RANGE)
    return lo + int(np.argmax(e[lo:hi])) + 1

def read_boxes(p, w, h):
    out = []
    for line in (p.read_text().splitlines() if p.exists() else []):
        v = line.split()
        if not v: continue
        c, n = int(v[0]), list(map(float, v[1:]))
        if len(n) == 4:
            xc, yc, bw, bh = n
            xs, ys = [xc - bw / 2, xc + bw / 2], [yc - bh / 2, yc + bh / 2]
        else:                   # polygon -> enclosing box
            xs, ys = n[0::2], n[1::2]
        out.append((c, min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h))
    return out

(OUT / "images").mkdir(parents=True, exist_ok=True)
(OUT / "labels").mkdir(parents=True, exist_ok=True)
seen = set()
for ip in sorted((SRC / "images").iterdir()):
    key = ip.name.split(".rf.")[0]
    if ip.suffix.lower() not in EXTS or key in seen:   # 1 copy per source photo
        continue
    seen.add(key)
    img = cv2.imread(str(ip)); h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sx, sy = seam(g, 1), seam(g, 0)
    boxes = read_boxes(SRC / "labels" / f"{ip.stem}.txt", w, h)
    for i, (x0, x1) in enumerate([(0, sx), (sx, w)]):
        for j, (y0, y1) in enumerate([(0, sy), (sy, h)]):
            tw, th, rows = x1 - x0, y1 - y0, []
            for c, bx1, by1, bx2, by2 in boxes:
                ix1, iy1, ix2, iy2 = max(bx1, x0), max(by1, y0), min(bx2, x1), min(by2, y1)
                if ix2 - ix1 < MIN_PX or iy2 - iy1 < MIN_PX: continue
                if (ix2-ix1)*(iy2-iy1) < MIN_KEEP*(bx2-bx1)*(by2-by1): continue
                rows.append(f"{CLASS_MAP[c]} {((ix1+ix2)/2-x0)/tw:.6f} {((iy1+iy2)/2-y0)/th:.6f} "
                            f"{(ix2-ix1)/tw:.6f} {(iy2-iy1)/th:.6f}")
            name = f"{key}_t{i}{j}"
            cv2.imwrite(str(OUT / "images" / f"{name}.jpg"), img[y0:y1, x0:x1])
            (OUT / "labels" / f"{name}.txt").write_text("\n".join(rows))
print(f"{len(seen)} source photos -> {len(seen) * 4} tiles in {OUT}")