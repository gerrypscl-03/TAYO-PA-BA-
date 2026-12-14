import cv2, numpy as np, pandas as pd
from pathlib import Path

OUT = Path("eda_out"); OUT.mkdir(exist_ok=True)
ROOT = Path("datasets/pole")
IMG_EXT = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "valid", "test")
FRACS = (0.8, 0.1, 0.1)          # new train/valid/test share, by source photo
SEED = 0

# ---- load image table ----
csv = OUT / "images.csv"
if csv.exists():
    imgs = pd.read_csv(csv)
else:
    imgs = pd.DataFrame([dict(ds="pole", split=s, path=str(p))
                         for s in SPLITS if (ROOT / s / "images").exists()
                         for p in (ROOT / s / "images").iterdir() if p.suffix.lower() in IMG_EXT])
imgs["src"] = imgs.path.map(lambda p: Path(p).name.split(".rf.")[0])
p = imgs[imgs.ds == "pole"].copy()


def contact_sheet(paths, cols=4, size=320):
    ims = [cv2.resize(im, (size, size)) for im in (cv2.imread(x) for x in paths) if im is not None]
    if not ims:
        return None
    while len(ims) % cols:
        ims.append(np.zeros_like(ims[0]))
    return np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)])


# ---- 1) is the leakage real? ----
multi = p.groupby("src").split.nunique()
print(f"Source photos in >1 split: {(multi > 1).sum()} of {len(multi)}")

for ex in multi[multi > 1].index[:3]:
    rows = p[p.src == ex]
    print(f"\n{ex}: {rows.split.value_counts().to_dict()}")
    sheet = contact_sheet(rows.path.tolist()[:8])
    if sheet is not None:
        cv2.imwrite(str(OUT / f"leak_example_{ex[:40]}.jpg"), sheet)

import shutil, yaml

# ---- 2) re-split by source photo ----
rng = np.random.default_rng(SEED)
srcs = np.array(sorted(p.src.unique()), dtype=object)
rng.shuffle(srcs)
bounds = np.cumsum([int(f * len(srcs)) for f in FRACS[:-1]])
assign = {s: split for split, chunk in zip(SPLITS, np.split(srcs, bounds)) for s in chunk}
p["new_split"] = p.src.map(assign)

# valid/test: ONE image per source photo, preferring one that was originally in valid/test
p["was_eval"] = p.split.isin(["valid", "test"])
p["r"] = rng.random(len(p))
eval_keep = (p[p.new_split != "train"]
             .sort_values(["was_eval", "r"], ascending=[False, True])
             .drop_duplicates("src").index)
final = p[(p.new_split == "train") | p.index.isin(eval_keep)]

print("Images per split:\n", final.new_split.value_counts())
print("Source photos per split:\n", final.groupby("new_split").src.nunique())
print("Leakage:", (final.groupby("src").new_split.nunique() > 1).sum())
final[["path", "src", "split", "new_split"]].to_csv(OUT / "pole_resplit.csv", index=False)

# ---- 3) write the clean dataset (images + labels + data.yaml) ----
DEST = Path("datasets/pole_clean")
for r in final.itertuples():
    img = Path(r.path)
    lbl = img.parent.parent / "labels" / f"{img.stem}.txt"
    for kind, f in (("images", img), ("labels", lbl)):
        d = DEST / r.new_split / kind
        d.mkdir(parents=True, exist_ok=True)
        if f.exists():
            shutil.copy2(f, d / f.name)

cfg = yaml.safe_load((ROOT / "data.yaml").read_text())
cfg.update(path=str(DEST.resolve()), train="train/images", val="valid/images", test="test/images")
(DEST / "data.yaml").write_text(yaml.safe_dump(cfg))
print("Wrote", DEST)