import pandas as pd

key = pd.read_csv("outputs/rater_packet_private/key.csv")
ra = pd.read_csv("outputs/rater_packet/rater_A.csv")
rb = pd.read_csv("outputs/rater_packet/rater_B.csv")
rv = pd.read_csv("outputs/risk_valid.csv")

# Detect tier column names automatically
tier_a = [c for c in ra.columns if "tier" in c.lower() or "label" in c.lower() or "risk" in c.lower()][-1]
tier_b = [c for c in rb.columns if "tier" in c.lower() or "label" in c.lower() or "risk" in c.lower()][-1]
id_col = key.columns[0]

df = key.merge(ra[[id_col, tier_a]].rename(columns={tier_a: "A"}), on=id_col)
df = df.merge(rb[[id_col, tier_b]].rename(columns={tier_b: "B"}), on=id_col)

# Join with risk_valid.csv if metrics aren't already in key.csv
if "tilt_deg" not in df.columns:
    file_col_k = [c for c in df.columns if "file" in c.lower()][0]
    file_col_r = [c for c in rv.columns if "file" in c.lower()][0]
    join_keys = [file_col_k, "pole_idx"] if "pole_idx" in df.columns and "pole_idx" in rv.columns else [file_col_k]
    rv_renamed = rv.rename(columns={file_col_r: file_col_k})
    extra_cols = [c for c in ["tilt_deg", "wire_load", "reasons", "cls_name"] if c in rv_renamed.columns]
    df = df.merge(rv_renamed[join_keys + extra_cols].drop_duplicates(join_keys), on=join_keys, how="left")

dis = df[(df["rule_tier"] != df["A"]) & (df["rule_tier"] != df["B"])].copy()
print(f"Total disagreements where rule != A and rule != B: {len(dis)}")

cols = [c for c in [id_col, "file_key", "file", "pole_idx", "A", "B", "rule_tier", "tilt_deg", "wire_load", "reasons"] if c in dis.columns]
print(dis[cols].to_string(index=False))

if "reasons" in dis.columns:
    print("\n--- Trigger Breakdown (reasons value counts) ---")
    print(dis["reasons"].value_counts(dropna=False))

dis.to_csv("outputs/disagreement_breakdown.csv", index=False)
print("\nSaved -> outputs/disagreement_breakdown.csv")