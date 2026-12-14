# pick_noise_floor_subset.py
import argparse

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rater1", default="data/tilt/tilt_manual.csv")
    p.add_argument("--key_cols", nargs="+", default=["image"],
                   help="columns that identify a pole in the click CSV")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/tilt/noise_floor_subset.csv")
    args = p.parse_args()

    df = pd.read_csv(args.rater1)
    keys = df[args.key_cols].drop_duplicates()
    n = min(args.n, len(keys))
    keys.sample(n=n, random_state=args.seed).sort_values(args.key_cols).to_csv(args.out, index=False)
    print(f"{n} of {len(keys)} poles -> {args.out}")


if __name__ == "__main__":
    main()