import os
import numpy as np
import pandas as pd

dis = pd.read_csv("outputs/disagreement_breakdown.csv")
rv = pd.read_csv("outputs/risk_valid.csv")
key = pd.read_csv("outputs/rater_packet_private/key.csv")
man = pd.read_csv("data/tilt/tilt_manual_valid.csv")

man["man_tilt"] = np.degrees(
    np.arctan2(man["x_top"] - man["x_bottom"], man["y_bottom"] - man["y_top"])
)

# Normalize basename column across key, risk_valid, and manual clicks
fk = "file_key" if "file_key" in key.columns else [c for c in key.columns if "file" in c.lower()][0]
key["bname"] = key[fk].astype(str).apply(os.path.basename)

fr = [c for c in rv.columns if "file" in c.lower()][0]
rv["bname"] = rv[fr].astype(str).apply(os.path.basename)

man["bname"] = man["file"].astype(str).apply(os.path.basename)

df = dis.merge(key[["item_id", "bname"]].drop_duplicates("item_id"), on="item_id", how="left")

jk = ["bname", "pole_idx"] if "pole_idx" in df.columns and "pole_idx" in rv.columns else ["bname"]
mcols = [c for c in rv.columns if any(k in c.lower() for k in ("cover", "iou", "mask", "area", "score", "conf", "cls"))]
df = df.merge(rv[jk + mcols].drop_duplicates(jk), on=jk, how="left")

man_s = (
    man.groupby("bname")["man_tilt"]
    .apply(lambda s: ", ".join(f"{v:.2f}" for v in s))
    .reset_index()
)
df = df.merge(man_s, on="bname", how="left")

show = [c for c in ["item_id", "bname", "pole_idx", "A", "B", "rule_tier", "tilt_deg", "man_tilt"] + mcols if c in df.columns]
print(df[show].to_string(index=False))