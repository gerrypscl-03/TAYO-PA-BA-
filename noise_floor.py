import argparse
import numpy as np
import pandas as pd


def to_tilt(df, tilt_col, pts):
    """Return image-space tilt in degrees from vertical (positive = leaning right)."""
    if tilt_col and tilt_col in df.columns:
        return df[tilt_col].astype(float)
    x1, y1, x2, y2 = pts  # base point, top point
    dx = df[x2].astype(float) - df[x1].astype(float)
    dy = df[y1].astype(float) - df[y2].astype(float)  # image y grows downward
    return np.degrees(np.arctan2(dx, dy))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--r1", default="data/tilt/tilt_manual.csv")
    p.add_argument("--r2", default="data/tilt/tilt_manual_rater2.csv")
    p.add_argument("--key_cols", nargs="+", default=["image"])
    p.add_argument("--tilt_col", default=None, help="tilt column if the CSVs store an angle")
    p.add_argument("--pts", nargs=4, default=["x_base", "y_base", "x_top", "y_top"],
                   help="base/top click columns if there is no tilt column")
    p.add_argument("--model_csv", default="outputs/risk_valid.csv")
    p.add_argument("--model_key_cols", nargs="+", default=["file"])
    p.add_argument("--model_tilt_col", default="tilt_deg")
    p.add_argument("--out", default="outputs/noise_floor.csv")
    args = p.parse_args()

    a = pd.read_csv(args.r1)
    b = pd.read_csv(args.r2)
    a["t1"] = to_tilt(a, args.tilt_col, args.pts)
    b["t2"] = to_tilt(b, args.tilt_col, args.pts)

    df = a[args.key_cols + ["t1"]].merge(
        b[args.key_cols + ["t2"]], on=args.key_cols, how="inner", validate="1:1"
    )
    assert len(df) > 0, "no overlapping poles between the two click files"

    df["abs_diff"] = (df["t1"] - df["t2"]).abs()
    df["signed_diff"] = df["t2"] - df["t1"]

    print(f"Overlapping poles: {len(df)}")
    print(f"Human-vs-human tilt difference (deg): "
          f"MAE={df['abs_diff'].mean():.2f}  median={df['abs_diff'].median():.2f}  "
          f"max={df['abs_diff'].max():.2f}  bias(mean signed)={df['signed_diff'].mean():+.2f}")
    print(f"Within 8 deg: {(df['abs_diff'] <= 8.0).mean() * 100:.0f}%")

    # Model vs each rater on the same poles
    m = pd.read_csv(args.model_csv)
    m = m.rename(columns=dict(zip(args.model_key_cols, args.key_cols)))
    if set(args.key_cols) <= set(m.columns) and args.model_tilt_col in m.columns:
        m = m[args.key_cols + [args.model_tilt_col]].dropna()
        d = df.merge(m, on=args.key_cols, how="inner")
        if len(d):
            d["model_err_r1"] = (d[args.model_tilt_col] - d["t1"]).abs()
            d["model_err_r2"] = (d[args.model_tilt_col] - d["t2"]).abs()
            print(f"Model vs rater1 MAE={d['model_err_r1'].mean():.2f} | "
                  f"vs rater2 MAE={d['model_err_r2'].mean():.2f}  (n={len(d)})")
            df = d
        else:
            print("Model comparison skipped: no matching keys.")

    df.to_csv(args.out, index=False)
    print(f"Per-pole table -> {args.out}")


if __name__ == "__main__":
    main()