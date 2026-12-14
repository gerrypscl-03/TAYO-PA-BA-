"""
Build the blind two-rater packet from the scored `valid` poles.

Reads   : outputs/risk_valid.csv  (one row per pole, with a pixel box)
Writes  : outputs/rater_packet/images/<item_id>.png   (neutral cyan ID box only)
          outputs/rater_packet/rater_A.csv, rater_B.csv (empty `tier` column)
          outputs/rater_packet_private/key.csv           (rule tier; NEVER share)

Nothing in the packet folder contains a tier, tilt, wire load, or fit-line.
"""
import argparse
import os
import shutil
import sys

import cv2
import numpy as np
import pandas as pd

CYAN = (255, 255, 0)  # BGR
BOX_NAME_SETS = [
    ("x1", "y1", "x2", "y2"),
    ("xmin", "ymin", "xmax", "ymax"),
    ("box_x1", "box_y1", "box_x2", "box_y2"),
    ("x_min", "y_min", "x_max", "y_max"),
]
RATER_COLS = ["item_id", "packet_image", "source_file", "pole_idx", "tier", "notes"]


def find_box_cols(df, override):
    if override:
        cols = tuple(override)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            sys.exit(f"--box_cols not found in CSV: {missing}")
        return cols
    for names in BOX_NAME_SETS:
        if all(n in df.columns for n in names):
            return names
    sys.exit(
        "No pole box columns found in the risk CSV.\n"
        f"Columns present: {list(df.columns)}\n"
        "Pass them explicitly, e.g. --box_cols x1 y1 x2 y2"
    )


def resolve_image(img_dir, name):
    path = os.path.join(img_dir, os.path.basename(str(name)))
    if not os.path.isfile(path):
        sys.exit(f"Image not found: {path}")
    return path


def draw_id_box(img, box, label, thickness_frac=0.004):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    t = max(2, int(round(max(h, w) * thickness_frac)))
    cv2.rectangle(img, (x1, y1), (x2, y2), CYAN, t)

    scale = max(0.6, max(h, w) / 1400)
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
    ty = y1 - 6 if y1 - th - base - 6 >= 0 else y2 + th + base + 6
    cv2.rectangle(img, (x1, ty - th - base), (x1 + tw + 6, ty + base), CYAN, -1)
    cv2.putText(img, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t, cv2.LINE_AA)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--risk_csv", default="outputs/risk_valid.csv")
    p.add_argument("--img_dir", default="data/local_ph/valid/images")
    p.add_argument("--out_dir", default="outputs/rater_packet")
    p.add_argument("--private_dir", default="outputs/rater_packet_private")
    p.add_argument("--file_col", default="file")
    p.add_argument("--idx_col", default="pole_idx")
    p.add_argument("--tier_col", default="tier")
    p.add_argument("--box_cols", nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--seed", type=int, default=0, help="shuffle seed (recorded in key.csv)")
    p.add_argument("--max_side", type=int, default=0, help="downscale longest side; 0 = keep")
    p.add_argument("--rubric", default="docs/rubric.md", help="copied into the packet if it exists")
    p.add_argument("--force", action="store_true", help="overwrite an existing packet")
    args = p.parse_args()

    if os.path.exists(args.out_dir) and not args.force:
        sys.exit(f"{args.out_dir} already exists. Re-running would reshuffle IDs; use --force if intended.")

    df = pd.read_csv(args.risk_csv)
    for c in (args.file_col, args.idx_col, args.tier_col):
        if c not in df.columns:
            sys.exit(f"Column '{c}' missing from {args.risk_csv}. Present: {list(df.columns)}")
    bx = find_box_cols(df, args.box_cols)

    df = df.dropna(subset=list(bx)).reset_index(drop=True)
    order = np.random.default_rng(args.seed).permutation(len(df))
    df = df.iloc[order].reset_index(drop=True)

    pad = max(2, len(str(len(df) - 1)))
    df["item_id"] = [f"{i:0{pad}d}" for i in range(len(df))]

    img_out = os.path.join(args.out_dir, "images")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(args.private_dir, exist_ok=True)

    cache = {}
    rows = []
    for _, r in df.iterrows():
        src = resolve_image(args.img_dir, r[args.file_col])
        if src not in cache:
            img = cv2.imread(src)
            if img is None:
                sys.exit(f"Could not read image: {src}")
            cache = {src: img}  # keep one image in memory at a time
        img = cache[src].copy()
        box = np.array([r[c] for c in bx], dtype=float)

        scale = 1.0
        if args.max_side and max(img.shape[:2]) > args.max_side:
            scale = args.max_side / max(img.shape[:2])
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        img = draw_id_box(img, box * scale, r["item_id"])

        fname = f"{r['item_id']}.png"
        cv2.imwrite(os.path.join(img_out, fname), img)
        rows.append({
            "item_id": r["item_id"],
            "packet_image": f"images/{fname}",
            "source_file": os.path.basename(str(r[args.file_col])),
            "pole_idx": int(r[args.idx_col]),
            "tier": "",
            "notes": "",
        })

    packet = pd.DataFrame(rows, columns=RATER_COLS)
    packet.to_csv(os.path.join(args.out_dir, "rater_A.csv"), index=False)
    packet.to_csv(os.path.join(args.out_dir, "rater_B.csv"), index=False)

    key = packet[["item_id", "source_file", "pole_idx"]].copy()
    key["rule_tier"] = df[args.tier_col].values
    key["seed"] = args.seed
    key.to_csv(os.path.join(args.private_dir, "key.csv"), index=False)

    if args.rubric and os.path.isfile(args.rubric):
        shutil.copy(args.rubric, os.path.join(args.out_dir, "rubric.md"))

    # Blinding self-checks
    leaked = [c for c in packet.columns if c.lower() in {"rule_tier", "tilt_deg", "wire_load", "reasons"}]
    assert not leaked, f"leaky columns in packet: {leaked}"
    assert (packet["tier"] == "").all(), "tier column must start empty"
    assert packet["item_id"].is_unique

    print(f"{len(packet)} poles from {packet['source_file'].nunique()} images -> {args.out_dir}")
    print(f"Box columns used: {bx}")
    print(f"Private key (do not share): {os.path.join(args.private_dir, 'key.csv')}")
    print("Tier counts in key (for your eyes only):")
    print(key["rule_tier"].value_counts().to_string())


if __name__ == "__main__":
    main()