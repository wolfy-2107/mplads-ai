"""
Unified detection layer - MPLADS AI hub.

Runs every detector we've built and merges them into ONE flags list per
project, each entry tagged with its type so the dashboard can show what
KIND of detector caught it:

  cost_outlier        - rule-based, IQR fence on amount within category
  ml_anomaly          - Isolation Forest, multivariate (amount+category+house+year)
  category_mismatch   - TF-IDF semantic similarity vs Annexure VIII
  duplicate_batch     - structural, identical-description batch with no
                        per-record distinguishing detail
  timeline_anomaly    - completion date impossible/implausible vs sanction date

Run:
    python detect_all.py
(reads the 5 real data files from ../data by default, same layout as api.py)
"""

import os
import pandas as pd

from pipeline import load_sanctioned, load_completed, load_annexure, flag_timeline_anomalies
from ml_anomaly import ml_anomaly_score, semantic_category_match
from duplicate_batch import flag_duplicate_batches


def flag_amount_outliers(df, amount_col, group_col="closest_approved_category"):
    """Groups by the SPECIFIC project type (e.g. 'Street lights', 'Construction
    of community centers'), not the broad Work category field - the latter has
    only 5 buckets and lumps 98% of all records into 'Normal/Others', which
    would compare a streetlight installation's cost against a community hall's
    cost as if they were the same kind of project. closest_approved_category
    (already computed via TF-IDF matching against Annexure VIII) gives ~87
    genuinely comparable project types instead."""
    df = df.copy()
    df["amount_outlier"] = False
    df["amount_outlier_reason"] = ""
    if group_col not in df.columns:
        # semantic_category_match hasn't run yet on this dataframe - caller
        # must run it first so amount comparisons are apples-to-apples
        raise ValueError(f"Expected '{group_col}' column - run semantic_category_match "
                          f"before flag_amount_outliers.")
    for cat, sub in df.groupby(group_col):
        vals = sub[amount_col].dropna()
        if len(vals) < 5:
            continue
        q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
        iqr = q3 - q1
        upper = q3 + 3 * iqr
        mask = df[group_col].eq(cat) & (df[amount_col] > upper)
        df.loc[mask, "amount_outlier"] = True
        df.loc[mask, "amount_outlier_reason"] = (
            f"Amount is far above the norm for '{cat}' works specifically "
            f"(over Rs {upper:,.0f}) - not just its broad category")
    return df


def run_all_detectors(data_dir):
    sanctioned = load_sanctioned(
        os.path.join(data_dir, "Works_Sanctioned_LS.csv"),
        os.path.join(data_dir, "Works_Sanctioned_RS.csv"),
    )
    completed = load_completed(
        os.path.join(data_dir, "Works_Completed_LS.csv"),
        os.path.join(data_dir, "Works_Completed_RS.csv"),
    )
    annexure = load_annexure(os.path.join(data_dir, "Annexure-VIII.xlsx"))

    # semantic category matching must run BEFORE cost-outlier detection now,
    # since cost outliers are computed per specific project type (closest_approved_category),
    # not the broad Work category field
    import re
    WORK_ID_RE = re.compile(r"^\s*WS/\s*(MP\d+)/(\d{4}-\d{4})/(\d+)-(.*)$")
    def activity_from_work(w):
        if not isinstance(w, str):
            return None
        m = WORK_ID_RE.match(w)
        return m.group(4).strip().lower() if m else None
    sanctioned["activity_name"] = sanctioned["Work"].apply(activity_from_work)
    sanctioned = semantic_category_match(sanctioned, annexure)

    # rule-based
    sanctioned = flag_amount_outliers(sanctioned, "Sanction Amount ( ₹ )")
    merged = flag_timeline_anomalies(sanctioned, completed)

    # ML
    sanctioned = ml_anomaly_score(sanctioned)

    # structural
    sanctioned = flag_duplicate_batches(sanctioned)

    # bring timeline flag back onto the fully-flagged sanctioned frame via merge
    # (duplicate work_id keys exist in the real data - a plain index assignment
    # breaks on non-unique keys, so use merge with dedup on the lookup side)
    timeline_lookup = (
        merged[["mp_code", "financial_year", "work_id", "timeline_flag"]]
        .drop_duplicates(subset=["mp_code", "financial_year", "work_id"])
    )
    sanctioned = sanctioned.merge(
        timeline_lookup, on=["mp_code", "financial_year", "work_id"], how="left"
    )

    return build_flags_list(sanctioned), completed


def explain_ml_flag(row, category_percentiles, combo_counts):
    """Isolation Forest only outputs a score - it doesn't say WHY a record
    looks unusual. This inspects the same features the model saw (amount
    percentile within its SPECIFIC project type, not the broad category -
    see flag_amount_outliers for why that distinction matters - and how rare
    the category+house+year combination is) and reports whichever is the
    more extreme, concrete reason."""
    reasons = []

    cat = row.get("closest_approved_category")
    pct = category_percentiles.get(cat, {}).get(row.name)
    if pct is not None:
        if pct >= 0.97:
            reasons.append(f"its amount is higher than {pct*100:.0f}% of other '{cat}' works specifically")
        elif pct <= 0.03:
            reasons.append(f"its amount is lower than {(1-pct)*100:.0f}% of other '{cat}' works specifically")

    combo_key = (cat, row.get("house"), row.get("financial_year"))
    count = combo_counts.get(combo_key, 0)
    if count <= 3:
        reasons.append(f"only {count} other record(s) in the entire dataset share this exact "
                        f"project type + house + financial year combination")

    if not reasons:
        reasons.append(f"the combination of Rs {row.get('Sanction Amount ( ₹ )', 0):,.0f} for "
                        f"'{cat}', {row.get('house')}, {row.get('financial_year')} is jointly "
                        f"unusual even though no single value is extreme on its own")

    return ("Multivariate anomaly model flagged this record because " + " and ".join(reasons) +
            f" (anomaly score {row.get('ml_anomaly_score', 0):.2f} of 1.00)")


def build_flags_list(df):
    """Adds an 'flags' column: a list of {type, reason} dicts per row."""
    df = df.copy()

    # precompute the context needed to explain WHY each ML flag fired,
    # grouped by the SPECIFIC project type, not the broad Work category
    category_percentiles = {}
    for cat, sub in df.groupby("closest_approved_category"):
        category_percentiles[cat] = sub["Sanction Amount ( ₹ )"].rank(pct=True).to_dict()
    combo_counts = df.groupby(["closest_approved_category", "house", "financial_year"]).size().to_dict()

    all_flags = []
    for _, row in df.iterrows():
        flags = []
        if row.get("amount_outlier"):
            flags.append({"type": "cost_outlier", "reason": row["amount_outlier_reason"]})
        if row.get("ml_flagged"):
            flags.append({
                "type": "ml_anomaly",
                "reason": explain_ml_flag(row, category_percentiles, combo_counts),
            })
        if row.get("category_semantically_unapproved"):
            flags.append({
                "type": "category_mismatch",
                "reason": f"Work type doesn't closely match any approved Annexure VIII category "
                          f"(closest: '{row.get('closest_approved_category','')}', "
                          f"similarity {row.get('category_similarity_score',0):.2f})",
            })
        if row.get("duplicate_batch_flagged"):
            flags.append({"type": "duplicate_batch", "reason": row["duplicate_batch_reason"]})
        if isinstance(row.get("timeline_flag"), str) and row.get("timeline_flag"):
            flags.append({"type": "timeline_anomaly", "reason": row["timeline_flag"]})
        all_flags.append(flags)
    df["flags"] = all_flags
    df["n_flags"] = df["flags"].apply(len)
    return df


if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    sanctioned, completed = run_all_detectors(data_dir)

    total_flagged = (sanctioned["n_flags"] > 0).sum()
    print(f"Total records with at least one flag: {total_flagged} / {len(sanctioned)}")
    print(f"\nFlag type breakdown:")
    for flag_type in ["cost_outlier", "ml_anomaly", "category_mismatch", "duplicate_batch", "timeline_anomaly"]:
        count = sanctioned["flags"].apply(lambda fl: any(f["type"] == flag_type for f in fl)).sum()
        print(f"  {flag_type}: {count}")

    print("\n=== Top 5 records with the most flags (multiple detectors agreeing) ===")
    top = sanctioned.sort_values("n_flags", ascending=False).head(5)
    for _, row in top.iterrows():
        print(f"\n{row['location']} - Rs {row['Sanction Amount ( ₹ )']:,.0f} ({row['n_flags']} flags)")
        for f in row["flags"]:
            print(f"  [{f['type']}] {f['reason']}")

    sanctioned.to_csv("sanctioned_all_flags.csv", index=False)
    print("\nSaved sanctioned_all_flags.csv")
