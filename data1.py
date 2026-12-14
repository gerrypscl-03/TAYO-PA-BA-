"""EDA for utility-pole + wires detection datasets (YOLO format)."""
import itertools
import yaml, cv2, numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from PIL import Image
from scipy.stats import ks_2samp

# ============================ CONFIG ============================
ROOTS = {"pole": Path("datasets/pole_clean"), "wires": Path("datasets/wires")}
LOCAL = Path("datasets/local_ph/images")      # your own PH frames (unlabeled is fine)
OUT = Path("eda_out"); OUT.mkdir(exist_ok=True)
SPLITS = ("train", "valid", "test")
IMG_EXT = {".jpg", ".jpeg", ".png"}
CLASS_RULES = {"utility_pole": ["pole", "post"], "cable_bundle": ["wire", "cable"]}
SMALL_AREA = 0.01          # box area / image area below this = "small"
THIN_PX = (8, 16)          # short-side thresholds (px) for thin-object check
DARK_V = 0.3               # mean HSV value below this = dark image
BLUR_PCT = 0.05            # flag the blurriest 5% (relative, not a fixed score)
MAX_PER_DOMAIN = 400       # images sampled per domain for embeddings
SEED = 0
sns.set_theme(style="whitegrid")


# ===================== STEP 0: LOAD EVERYTHING ===================
def parse_label(path):
    """YOLO txt -> list of (cls, xc, yc, w, h, is_polygon). Handles bbox and polygon rows."""
    rows = []
    for line in path.read_text().strip().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, v = int(float(p[0])), list(map(float, p[1:]))
        if len(v) == 4:
            xc, yc, w, h = v
        else:
            xs, ys = np.array(v[0::2]), np.array(v[1::2])
            xc, yc = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            w, h = xs.max() - xs.min(), ys.max() - ys.min()
        rows.append((c, xc, yc, w, h, len(v) > 4))
    return rows


def load(name, root):
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
    imgs, boxes = [], []
    for split in SPLITS:
        idir, ldir = root / split / "images", root / split / "labels"
        if not idir.exists():
            continue
        for ip in sorted(idir.iterdir()):
            if ip.suffix.lower() not in IMG_EXT:
                continue
            W, H = Image.open(ip).size
            lp = ldir / f"{ip.stem}.txt"
            bx = parse_label(lp) if lp.exists() else []
            imgs.append(dict(ds=name, split=split, path=str(ip), W=W, H=H,
                             has_label_file=lp.exists(), n_boxes=len(bx)))
            for c, xc, yc, w, h, poly in bx:
                boxes.append(dict(ds=name, split=split, path=str(ip), W=W, H=H,
                                  cls=names[c] if c < len(names) else f"id_{c}",
                                  xc=xc, yc=yc, w=w, h=h, poly=poly))
    return pd.DataFrame(imgs), pd.DataFrame(boxes)


parts = [load(n, r) for n, r in ROOTS.items()]
imgs = pd.concat([p[0] for p in parts], ignore_index=True)
boxes = pd.concat([p[1] for p in parts], ignore_index=True)

print("\n=== Images per dataset/split ===")
print(imgs.groupby(["ds", "split"]).size().unstack(fill_value=0))
print("\n=== Share of polygon labels (vs plain boxes) ===")
print(boxes.groupby("ds").poly.mean().round(3))


# ================= STEP 1: SCHEMA + INTEGRITY ====================
def harmonize(n):
    n = n.lower()
    return next((t for t, ks in CLASS_RULES.items() if any(k in n for k in ks)), None)


boxes["cls_unified"] = boxes.cls.map(harmonize)
print("\n=== Raw class -> unified class counts ===")
print(pd.crosstab([boxes.ds, boxes.cls], boxes.cls_unified.fillna("UNMAPPED")))

b = boxes
coords = b[["xc", "yc", "w", "h"]]
checks = {
    "out_of_range":  ((coords < 0) | (coords > 1)).any(axis=1),
    "zero_size":     (b.w <= 0) | (b.h <= 0),
    "outside_frame": (b.xc - b.w / 2 < -1e-3) | (b.xc + b.w / 2 > 1 + 1e-3)
                     | (b.yc - b.h / 2 < -1e-3) | (b.yc + b.h / 2 > 1 + 1e-3),
    "tiny_box":      (b.w * b.h) < 1e-5,
    "duplicate_box": b.duplicated(["path", "cls", "xc", "yc", "w", "h"]),
}
integrity = pd.DataFrame({k: v.groupby(b.ds).sum() for k, v in checks.items()})
print("\n=== Integrity issues (box counts) ===")
print(integrity)
print("\n=== Images with no label file ===")
print(imgs[~imgs.has_label_file].groupby("ds").size())
print("\n=== Background images (%) ===")
print((imgs.groupby("ds").n_boxes.apply(lambda s: (s == 0).mean() * 100)).round(1))

# Roboflow augmentation copies + split leakage: files are named <orig>.rf.<hash>.jpg
imgs["src"] = imgs.path.map(lambda p: Path(p).name.split(".rf.")[0])
g = imgs.groupby(["ds", "src"])
print("\n=== Images per source photo (augmentation copies) ===")
print(g.size().describe().round(2))
leak = g.split.nunique()
print(f"Source photos appearing in >1 split: {(leak > 1).sum()} of {len(leak)}")


# =================== STEP 2: BOX GEOMETRY ========================
b["ar"] = (b.h * b.H) / (b.w * b.W)          # pixel aspect ratio H/W
b["area"] = b.w * b.h                         # fraction of image
b["short_px"] = np.minimum(b.w * b.W, b.h * b.H)
b["long_px"] = np.maximum(b.w * b.W, b.h * b.H)

fig, ax = plt.subplots(1, 3, figsize=(18, 5))
sns.scatterplot(data=b.sample(min(len(b), 5000), random_state=SEED), x="w", y="h",
                hue="cls_unified", s=8, ax=ax[0]); ax[0].set_title("Width vs height (normalized)")
sns.histplot(data=b, x="ar", hue="cls_unified", log_scale=True, bins=60, ax=ax[1]); ax[1].set_title("Aspect ratio H/W (px)")
sns.histplot(data=b, x="area", hue="cls_unified", log_scale=True, bins=60, ax=ax[2]); ax[2].set_title("Box area / image area")
plt.tight_layout(); plt.savefig(OUT / "geometry.png", dpi=130); plt.show()

fig, ax = plt.subplots(1, len(ROOTS), figsize=(6 * len(ROOTS), 5), squeeze=False)
for a, (n, d) in zip(ax[0], b.groupby("ds")):
    a.hist2d(d.xc, d.yc, bins=40, range=[[0, 1], [0, 1]], cmap="magma")
    a.invert_yaxis(); a.set_title(f"Centroid heatmap: {n}")
plt.tight_layout(); plt.savefig(OUT / "centroids.png", dpi=130); plt.show()

print("\n=== Geometry summary per unified class ===")
print(b.groupby(["ds", "cls_unified"], dropna=False).agg(
    n=("ar", "size"), ar_median=("ar", "median"),
    pct_small=("area", lambda s: (s < SMALL_AREA).mean() * 100),
    pct_tiny=("area", lambda s: (s < SMALL_AREA / 10).mean() * 100),
    short_px_median=("short_px", "median")).round(2))

print("\n=== Image resolutions (top 5 per dataset) ===")
for n, d in imgs.groupby("ds"):
    print(n, d[["W", "H"]].value_counts().head(5).to_dict())

print("\n=== Thin-object check (share of boxes with short side below N px) ===")
for n, d in b.groupby("ds"):
    print(n, {f"<{t}px": round((d.short_px < t).mean(), 3) for t in THIN_PX})


def has_bars(path, thr=8):
    im = cv2.imread(path, 0)
    if im is None:
        return False
    r, c = im.mean(axis=1), im.mean(axis=0)
    return bool((r[:5].mean() < thr and r[-5:].mean() < thr) or (c[:5].mean() < thr and c[-5:].mean() < thr))


print("\n=== Letterbox bars (share of sampled images) ===")
for n, d in imgs.groupby("ds"):
    s = d.sample(min(200, len(d)), random_state=SEED)
    print(n, round(np.mean([has_bars(p) for p in s.path]), 3))


# ================ STEP 3: IMAGE QUALITY / ENVIRONMENT ============
def quality(path):
    im = cv2.imread(path)
    if im is None:
        return dict(path=path, ok=False)
    h, w = im.shape[:2]
    gray = cv2.cvtColor(cv2.resize(im, (640, max(1, int(640 * h / w)))), cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    return dict(path=path, ok=True, W=w, H=h, aspect=w / h,
                v=hsv[..., 2].mean() / 255, s=hsv[..., 1].mean() / 255, hue=hsv[..., 0].mean() * 2,
                blur=cv2.Laplacian(gray, cv2.CV_64F).var())


q = pd.DataFrame([quality(p) for p in imgs.path]).merge(imgs[["path", "ds", "split"]], on="path")
print(f"\nUnreadable images: {(~q.ok).sum()}")
q = q[q.ok].copy()
q["blur"] = q.blur.clip(lower=1e-3)

print("\n=== Quality stats per dataset ===")
print(q.groupby("ds")[["W", "H", "v", "s", "blur"]].describe().T.round(2))

fig, ax = plt.subplots(1, 3, figsize=(18, 4))
for a, col in zip(ax, ["v", "s", "blur"]):
    sns.kdeplot(data=q, x=col, hue="ds", common_norm=False, log_scale=(col == "blur"), ax=a)
plt.tight_layout(); plt.savefig(OUT / "quality.png", dpi=130); plt.show()

thr = q.blur.quantile(BLUR_PCT)
q["blurry"] = q.blur < thr
q["dark"] = q.v < DARK_V
print(f"\nBlur threshold (p{int(BLUR_PCT*100)}): {thr:.1f}")
print(q.groupby("ds")[["blurry", "dark"]].mean().round(3))


def contact_sheet(paths, cols=4, size=320):
    ims = []
    for p in paths:
        im = cv2.imread(p)
        if im is not None:
            ims.append(cv2.resize(im, (size, size)))
    if not ims:
        return None
    while len(ims) % cols:
        ims.append(np.zeros_like(ims[0]))
    return np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)])


for name, frame in {"blurriest": q.nsmallest(16, "blur"), "darkest": q.nsmallest(16, "v")}.items():
    sheet = contact_sheet(frame.path.tolist())
    if sheet is not None:
        cv2.imwrite(str(OUT / f"sheet_{name}.jpg"), sheet)
for n, d in imgs.groupby("ds"):
    sheet = contact_sheet(d.sample(min(16, len(d)), random_state=SEED).path.tolist())
    if sheet is not None:
        cv2.imwrite(str(OUT / f"sheet_random_{n}.jpg"), sheet)   # eyeball stretching / style


# ===================== STEP 4: DOMAIN SHIFT ======================
import torch, torchvision as tv
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(SEED)
domains = {n: d.path.tolist() for n, d in imgs.groupby("ds")}
if LOCAL.exists():
    domains["local_ph"] = [str(p) for p in LOCAL.iterdir() if p.suffix.lower() in IMG_EXT]
domains = {k: [str(x) for x in rng.choice(v, min(len(v), MAX_PER_DOMAIN), replace=False)]
           for k, v in domains.items() if len(v) > 0}
if "local_ph" not in domains:
    print(f"\n[!] No local images found in {LOCAL}; comparing open datasets with each other only.")

device = "cuda" if torch.cuda.is_available() else "cpu"
weights = tv.models.ResNet18_Weights.DEFAULT
net = tv.models.resnet18(weights=weights); net.fc = torch.nn.Identity(); net.eval().to(device)
tf = weights.transforms()


@torch.no_grad()
def embed(paths, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]).to(device)
        out.append(net(x).cpu().numpy())
    return np.vstack(out)


E = {k: embed(v) for k, v in domains.items()}
X = np.vstack(list(E.values()))
labels = np.concatenate([[k] * len(v) for k, v in E.items()])

try:
    import umap
    Z = umap.UMAP(n_neighbors=15, random_state=SEED).fit_transform(X)
except ImportError:
    from sklearn.manifold import TSNE
    Z = TSNE(perplexity=30, random_state=SEED).fit_transform(X)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=Z[:, 0], y=Z[:, 1], hue=labels, s=14)
plt.title("Feature-space projection by domain")
plt.tight_layout(); plt.savefig(OUT / "domain_projection.png", dpi=130); plt.show()


def domain_auc(a, c):
    Xp = np.vstack([E[a], E[c]])
    y = np.r_[np.zeros(len(E[a])), np.ones(len(E[c]))]
    return cross_val_score(LogisticRegression(max_iter=2000), Xp, y, cv=5, scoring="roc_auc").mean()


print("\n=== Domain classifier AUC (0.5 = indistinguishable, >0.9 = big gap) ===")
for a, c in itertools.combinations(E, 2):
    print(f"{a} vs {c}: {domain_auc(a, c):.3f}")

if "local_ph" in domains:
    lq = pd.DataFrame([quality(p) for p in domains["local_ph"]])
    lq = lq[lq.ok]
    print("\n=== KS statistic vs local_ph (0 = same distribution, 1 = disjoint) ===")
    for col in ["v", "s", "blur", "aspect"]:
        print(col, {n: round(ks_2samp(q[q.ds == n][col] if col != "aspect" else q[q.ds == n]["W"] / q[q.ds == n]["H"],
                                      lq[col] if col != "aspect" else lq["aspect"]).statistic, 3)
                    for n in ROOTS})

        q2 = q.merge(imgs[["path", "src"]], on="path")
per_photo = q2.groupby(["ds", "src"])[["v", "s", "blur"]].median().reset_index()
print(per_photo.groupby("ds")[["v", "s", "blur"]].describe().T.round(2))

paths_all = [p for v in domains.values() for p in v]
lab = np.asarray(labels)
groups = {
    "cluster_topleft": (Z[:, 0] < 3.0) & (Z[:, 1] > 11.0),
    "pole_in_wires":   (lab == "pole") & (Z[:, 1] < 7),
    "wires_in_pole":   (lab == "wires") & (Z[:, 1] > 8),
}
 
# ====================== SAVE REPORTS =============================
imgs.to_csv(OUT / "images.csv", index=False)
boxes.to_csv(OUT / "boxes.csv", index=False)
q.to_csv(OUT / "quality.csv", index=False)
integrity.to_csv(OUT / "integrity.csv")
print(f"\nDone. Plots, contact sheets and CSVs are in ./{OUT}/")