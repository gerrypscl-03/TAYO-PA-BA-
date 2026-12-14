import argparse
import os

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

TIERS = ["Safe", "Moderate", "Critical"]


def norm_tier(s):
    return s.astype(str).str.strip().str.capitalize()


def load_rater(path, id_col, label_col, name):
    df = pd.read_csv(path, dtype={id_col: str})
    df[id_col] = df[id_col].str.strip().str.zfill(2)
    df[label_col] = norm_tier(df[label_col])
    return df.rename(columns={id_col: "id", label_col: name})


def load_rules(path, file_col, idx_col, tier_col):
    df = pd.read_csv(path)
    df = df.rename(columns={file_col: "file_key", idx_col: "pole_idx", tier_col: "rule"})
    df["file_key"] = df["file_key"].astype(str).map(os.path.basename)
    df["pole_idx"] = df["pole_idx"].astype(int)
    df["rule"] = norm_tier(df["rule"])
    return df[["file_key", "pole_idx", "rule"]]


def report(a, b, title):
    pct = (a == b).mean() * 100
    k = cohen_kappa_score(a, b, labels=TIERS)
    kw = cohen_kappa_score(a, b, labels=TIERS, weights="quadratic")
    cm = pd.DataFrame(
        confusion_matrix(a, b, labels=TIERS),
        index=[f"{t} (row)" for t in TIERS],
        columns=TIERS,
    )
    print(f"\n== {title} ==")
    print(f"n={len(a)}  agreement={pct:.1f}%  kappa={k:.3f}  weighted_kappa={kw:.3f}")
    print(cm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rater_a", default="outputs/rater_packet/rater_A.csv")
    p.add_argument("--rater_b", default="outputs/rater_packet/rater_B.csv")
    p.add_argument("--rules", default="outputs/risk_valid.csv")
    p.add_argument("--id_col", default="item_id")
    p.add_argument("--label_col", default="tier")
    p.add_argument("--packet_file_col", default="source_file")
    p.add_argument("--packet_idx_col", default="pole_idx")
    p.add_argument("--rule_file_col", default="file")
    p.add_argument("--rule_idx_col", default="pole_idx")
    p.add_argument("--rule_tier_col", default="tier")
    p.add_argument("--out", default="outputs/agreement_table.csv")
    args = p.parse_args()

    A = load_rater(args.rater_a, args.id_col, args.label_col, "A")
    B = load_rater(args.rater_b, args.id_col, args.label_col, "B")[["id", "B"]]
    R = load_rules(args.rules, args.rule_file_col, args.rule_idx_col, args.rule_tier_col)

    # Join key from the packet itself, so each pole matches deterministically
    A["file_key"] = A[args.packet_file_col].astype(str).map(os.path.basename)
    A["pole_idx"] = A[args.packet_idx_col].astype(int)
    A = A[["id", "file_key", "pole_idx", "A"]]

    df = A.merge(B, on="id", how="inner", validate="1:1")
    df = df.merge(R, on=["file_key", "pole_idx"], how="left", validate="m:1")

    n_packet = len(A)
    assert len(df) == n_packet, f"rater merge lost rows: {len(df)} of {n_packet}"
    assert df["rule"].notna().all(), (
        "unmatched poles (check file/pole_idx between packet and risk CSV):\n"
        + df.loc[df["rule"].isna(), ["id", "file_key", "pole_idx"]].to_string(index=False)
    )
    for c in ("A", "B", "rule"):
        bad = set(df[c]) - set(TIERS)
        assert not bad, f"unexpected labels in {c}: {bad}"

    report(df["A"], df["B"], "Human A vs Human B")
    report(df["A"], df["rule"], "Rater A vs Rule")
    report(df["B"], df["rule"], "Rater B vs Rule")

    cons = df[df["A"] == df["B"]]
    report(cons["A"], cons["rule"], "Rule vs Human Consensus (A==B only)")

    three_way = df[(df["A"] != df["rule"]) & (df["B"] != df["rule"])]
    print(f"\nPoles where rule disagrees with both raters: {len(three_way)}")
    print(three_way[["id", "file_key", "pole_idx", "A", "B", "rule"]].to_string(index=False))

    df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()