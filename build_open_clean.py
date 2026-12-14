import shutil, yaml
from collections import Counter
from pathlib import Path

POLE_SRC = Path("datasets/pole_clean")
POLE_YAML = Path("datasets/pole/data.yaml")      # original class order
WIRE_TILES = Path("data/interim/wire_tiles/train")
OUT = Path("data/open_clean")
YAML_OUT = Path("configs/data_pretrain.yaml")
CLASSES = ["Standing_Pole", "Broken_Pole", "Spaghetti_Wires"]
WIRE_CLASS = CLASSES.index("Spaghetti_Wires")
SPLITS = ["train", "valid", "test"]
MAX_COPIES_TRAIN = 3                              # per source photo
EXTS = {".jpg", ".jpeg", ".png"}

names = yaml.safe_load(POLE_YAML.read_text())["names"]
names = list(names.values()) if isinstance(names, dict) else names
POLE_MAP = {i: CLASSES.index(n) for i, n in enumerate(names)}

def convert(line, cmap):
    v = line.split()
    c, n = cmap[int(v[0])], list(map(float, v[1:]))
    if len(n) > 4:                                # polygon -> box for detection
        xs, ys = n[0::2], n[1::2]
        n = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
             max(xs) - min(xs), max(ys) - min(ys)]
    return f"{c} " + " ".join(f"{x:.6f}" for x in n)

def copy_split(src, split, cmap, cap=None):
    img_out, lbl_out = (OUT / split / d for d in ("images", "labels"))
    img_out.mkdir(parents=True, exist_ok=True); lbl_out.mkdir(parents=True, exist_ok=True)
    seen, n = Counter(), 0
    for ip in sorted((src / "images").iterdir()):
        if ip.suffix.lower() not in EXTS: continue
        key = ip.name.split(".rf.")[0]
        if cap and seen[key] >= cap: continue
        seen[key] += 1
        lp = src / "labels" / f"{ip.stem}.txt"
        rows = [convert(l, cmap) for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
        shutil.copy2(ip, img_out / ip.name)
        (lbl_out / f"{ip.stem}.txt").write_text("\n".join(rows))
        n += 1
    print(f"{split} <- {src}: {n} images")

for s in SPLITS:
    copy_split(POLE_SRC / s, s, POLE_MAP, MAX_COPIES_TRAIN if s == "train" else None)
copy_split(WIRE_TILES, "train", {WIRE_CLASS: WIRE_CLASS})   # wires: train only

YAML_OUT.parent.mkdir(parents=True, exist_ok=True)
YAML_OUT.write_text(yaml.safe_dump({
    "path": str(OUT.resolve()), "train": "train/images", "val": "valid/images",
    "test": "test/images", "names": dict(enumerate(CLASSES))}, sort_keys=False))