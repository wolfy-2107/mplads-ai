"""
Batch duplication detector - MPLADS AI hub.

Earlier testing showed that "many records with the same MP + category +
amount + date" is NOT itself a fraud signal - it's the normal shape of a
standardized infrastructure rollout (e.g. 115 streetlights across 115
villages, each with a distinct village name, contact person, and phone
number in its description). Flagging that pattern alone would be wrong.

The genuinely suspicious version of this pattern is narrower: a batch
where the description text is IDENTICAL across many records with NO
distinguishing detail (no place name, no recipient, nothing to verify
against) - meaning there's no way to confirm each sanction corresponds
to a real, distinct instance of work, as opposed to one purchase/work
artificially split into many sanctions.

This module flags that narrower, more defensible pattern only.

Run:
    python duplicate_batch.py sanctioned_full.csv
"""

import sys
import pandas as pd


def flag_duplicate_batches(df, min_batch_size=5, min_dup_ratio=0.5, max_unique_allowed=3):
    df = df.copy()
    group_cols = ["mp_code", "Work category", "Sanction Amount ( ₹ )", "Sanction Date"]

    df["batch_size"] = df.groupby(group_cols)["work_id"].transform("size")
    df["batch_n_missing_desc"] = df.groupby(group_cols)["Work description"].transform(
        lambda s: s.isna().sum()
    )
    df["batch_n_unique_desc"] = df.groupby(group_cols)["Work description"].transform(
        lambda s: s.dropna().nunique()
    )

    def dup_flag(row):
        if row["batch_size"] < min_batch_size:
            return False
        n_with_desc = row["batch_size"] - row["batch_n_missing_desc"]
        if n_with_desc == 0:
            return False  # can't assess duplication with no descriptions at all
        dup_ratio = 1 - (row["batch_n_unique_desc"] / n_with_desc)
        return dup_ratio >= min_dup_ratio and row["batch_n_unique_desc"] <= max_unique_allowed

    df["duplicate_batch_flagged"] = df.apply(dup_flag, axis=1)

    def reason(row):
        if not row["duplicate_batch_flagged"]:
            return ""
        return (f"Part of a batch of {int(row['batch_size'])} sanctions (same MP, category, "
                f"amount Rs {row['Sanction Amount ( ₹ )']:,.0f}, date {row['Sanction Date']}) "
                f"sharing only {int(row['batch_n_unique_desc'])} distinct description(s) - "
                f"no per-record detail to verify these are separate real instances of work")

    df["duplicate_batch_reason"] = df.apply(reason, axis=1)
    return df


if __name__ == "__main__":
    src_path = sys.argv[1] if len(sys.argv) > 1 else "sanctioned_full.csv"
    df = pd.read_csv(src_path)

    df = flag_duplicate_batches(df)

    flagged = df[df["duplicate_batch_flagged"]]
    print(f"Records flagged: {len(flagged)} / {len(df)}")
    print(f"Distinct batches flagged: {flagged.groupby(['mp_code','Work category','Sanction Amount ( ₹ )','Sanction Date']).ngroups}")

    print("\n=== Flagged batches (one row per batch) ===")
    summary = flagged.drop_duplicates(
        subset=["mp_code", "Work category", "Sanction Amount ( ₹ )", "Sanction Date"]
    )[["location", "house", "Work category", "Sanction Amount ( ₹ )", "batch_size",
       "batch_n_unique_desc", "duplicate_batch_reason"]]
    print(summary.sort_values("batch_size", ascending=False).head(10).to_string(index=False))

    df.to_csv("sanctioned_batch_flagged.csv", index=False)
    print("\nSaved sanctioned_batch_flagged.csv")
