"""make_splits.py - group-level splits + labeling roles from data/interim/frames."""
import argparse
import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

# ---------------- CONFIG ----------------
FRAMES_DIR = "data/interim/frames"
MLY_FOLDER = "9-Mapillary"                        # folder name holding Mapillary images
MLY_META = "data/raw/mapillary/metadata.csv"      # maps image id -> sequence
OUT_CSV = "configs/local_splits.csv"
WORK_DIR = Path("data/label_work")
QUOTA = {"test": 75, "valid": 80, "train": 245}   # frames kept per split
SHARE = {"test": 0.2, "valid": 0.2}               # share of all frames; rest -> train
SEED_N = 60                                       # hand-labeled seed frames (from train)
RNG_SEED = 42
ROLE = {"test": "test_manual", "valid": "valid_auto"}
IMG_EXTS = {".jpg", ".jpeg", ".png"}
# ----------------------------------------


def even_pick(items, n):
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def load_groups():
    seq_of = {}
    if Path(MLY_META).exists():
        for r in csv.DictReader(open(MLY_META, encoding="utf-8")):
            seq_of[r["id"]] = r["sequence"]
    else:
        print(f"warning: {MLY_META} not found; Mapillary frames become one group")
    groups = defaultdict(list)
    for d in sorted(p for p in Path(FRAMES_DIR).iterdir() if p.is_dir()):
        files = sorted(str(f) for f in d.iterdir() if f.suffix.lower() in IMG_EXTS)
        if d.name == MLY_FOLDER:
            for f in files:
                groups[f"mly_{seq_of.get(Path(f).stem, 'unknown')}"].append(f)
        elif files:
            groups[d.name] = files
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs="*", default=[], help="force these groups into test")
    ap.add_argument("--valid", nargs="*", default=[], help="force these groups into valid")
    args = ap.parse_args()

    if WORK_DIR.exists() and any(WORK_DIR.iterdir()):
        sys.exit(f"{WORK_DIR} already exists; delete it first to re-split.")

    groups = load_groups()
    names = sorted(groups)
    for g in args.test + args.valid:
        if g not in groups:
            sys.exit(f"unknown group '{g}'. available: {names}")

    split_of = {g: "test" for g in args.test} | {g: "valid" for g in args.valid}
    filled = {s: sum(len(groups[g]) for g, v in split_of.items() if v == s) for s in SHARE}
    total = sum(len(v) for v in groups.values())

    pool = [g for g in names if g not in split_of]
    random.Random(RNG_SEED).shuffle(pool)
    for g in pool:
        for s in SHARE:
            if filled[s] < SHARE[s] * total:
                split_of[g] = s
                filled[s] += len(groups[g])
                break
        else:
            split_of[g] = "train"

    rows = []
    for s, quota in QUOTA.items():
        items = sorted((f, g) for g in names if split_of[g] == s for f in groups[g])
        items = even_pick(items, quota)
        seed = {f for f, _ in even_pick(items, SEED_N)} if s == "train" else set()
        for f, g in items:
            role = ROLE.get(s) or ("train_seed" if f in seed else "train_auto")
            rows.append({"file": f, "group": g, "split": s, "role": role})
            dst = WORK_DIR / role / "images"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / Path(f).name)

    Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "group", "split", "role"])
        w.writeheader()
        w.writerows(rows)

    for s in QUOTA:
        gs = sorted({r["group"] for r in rows if r["split"] == s})
        print(f"{s}: {sum(r['split'] == s for r in rows)} frames from {gs}")


if __name__ == "__main__":
    main()