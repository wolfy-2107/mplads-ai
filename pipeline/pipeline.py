"""
MPLADS AI hub - full ingestion + anomaly detection on real official data.
Handles both houses (Lok Sabha / Rajya Sabha) for both Sanctioned and
Completed works, plus the Annexure VIII category master as a validator.

Run:
  python3 pipeline.py \
    Works_Sanctioned_LS.csv Works_Sanctioned_RS.csv \
    Works_Completed_LS.csv Works_Completed_RS.csv \
    Annexure_VIII.xlsx
"""

import re
import sys
import pandas as pd

WORK_ID_RE = re.compile(r"^\s*WS/\s*(MP\d+)/(\d{4}-\d{4})/(\d+)-(.*)$")
# strips trailing parenthetical term-of-office annotations, e.g.
# "Shri Javed Ali Khan (2022-28) (NaN-NaN)" -> "Shri Javed Ali Khan"
MP_TERM_RE = re.compile(r"^(.*?)(?:\s*\([^)]*\)){1,2}\s*$")


def parse_work_id(work_str):
    if not isinstance(work_str, str):
        return pd.Series([None, None, None])
    m = WORK_ID_RE.match(work_str)
    if not m:
        return pd.Series([None, None, None])
    mp_code, fy, work_id, _desc = m.groups()
    return pd.Series([mp_code, fy, work_id])


def clean_mp_name(name):
    if not isinstance(name, str):
        return name
    m = MP_TERM_RE.match(name.strip())
    return m.group(1).strip() if m else name.strip()


def read_csv_clean(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


# ---------- Sanctioned ----------

def load_sanctioned(ls_path, rs_path):
    ls = read_csv_clean(ls_path)
    ls["house"] = "Lok Sabha"
    ls["location"] = ls["Constituency"]
    ls["mp_status"] = "Elected MP"

    rs = read_csv_clean(rs_path)
    rs["house"] = "Rajya Sabha"
    rs["Hon'ble Members of Parliament"] = rs["Hon'ble Members of Parliament"].apply(clean_mp_name)
    rs["location"] = rs["State"]
    rs["mp_status"] = rs["Elected/Nominated"].replace("", pd.NA)

    cols = ["Work category", "Work", "State", "IDA", "Hon'ble Members of Parliament",
            "house", "location", "mp_status", "Work description",
            "Recommended date", "Sanction Date", "Sanction Amount ( ₹ )", "Work Status"]
    combined = pd.concat([ls[cols], rs[cols]], ignore_index=True)

    combined["Sanction Amount ( ₹ )"] = pd.to_numeric(combined["Sanction Amount ( ₹ )"], errors="coerce")
    combined["Recommended date"] = pd.to_datetime(combined["Recommended date"], errors="coerce", format="mixed")
    combined["Sanction Date"] = pd.to_datetime(combined["Sanction Date"], errors="coerce", format="mixed")
    combined[["mp_code", "financial_year", "work_id"]] = combined["Work"].apply(parse_work_id)
    return combined


# ---------- Completed ----------

def load_completed(ls_path, rs_path):
    ls = read_csv_clean(ls_path)
    ls["house"] = "Lok Sabha"
    ls["location"] = ls["Constituency"]

    rs = read_csv_clean(rs_path)
    rs["house"] = "Rajya Sabha"
    rs["Hon'ble Members of Parliament"] = rs["Hon'ble Members of Parliament"].apply(clean_mp_name)
    rs["location"] = rs["State"]

    cols = ["Work Category", "Work", "State", "IDA", "Work Description",
            "Hon'ble Members of Parliament", "house", "location",
            "Completion Date", "Amount Disbursed ( ₹ )"]
    combined = pd.concat([ls[cols], rs[cols]], ignore_index=True)

    combined["Amount Disbursed ( ₹ )"] = pd.to_numeric(combined["Amount Disbursed ( ₹ )"], errors="coerce")
    combined["Completion Date"] = pd.to_datetime(combined["Completion Date"], errors="coerce", format="mixed")
    combined[["mp_code", "financial_year", "work_id"]] = combined["Work"].apply(parse_work_id)
    return combined


# ---------- Annexure VIII (category master) ----------

def load_annexure(path):
    df = pd.read_excel(path)
    df.columns = [c.strip() for c in df.columns]
    return df


# ---------- Analysis ----------

def flag_amount_outliers(df, amount_col, group_col="Work category"):
    df = df.copy()
    df["amount_outlier"] = False
    df["amount_outlier_reason"] = ""
    for cat, sub in df.groupby(group_col):
        vals = sub[amount_col].dropna()
        if len(vals) < 5:
            continue
        q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
        iqr = q3 - q1
        upper = q3 + 3 * iqr
        mask = df[group_col].eq(cat) & (df[amount_col] > upper)
        df.loc[mask, "amount_outlier"] = True
        df.loc[mask, "amount_outlier_reason"] = f"amount > {upper:,.0f} (3xIQR fence for '{cat}')"
    return df


def flag_unapproved_category(sanctioned, annexure):
    approved = set(annexure["Activity Name"].dropna().str.strip().str.lower())

    def activity_from_work(w):
        # use the same regex used for work_id parsing so we split AFTER the
        # numeric id, not on the first '-' (which falls inside the FY, e.g. "2024-2025")
        if not isinstance(w, str):
            return None
        m = WORK_ID_RE.match(w)
        return m.group(4).strip().lower() if m else None

    sanctioned = sanctioned.copy()
    sanctioned["activity_name"] = sanctioned["Work"].apply(activity_from_work)
    sanctioned["category_unapproved"] = sanctioned["activity_name"].notna() & ~sanctioned["activity_name"].isin(approved)
    return sanctioned


def flag_timeline_anomalies(sanctioned, completed):
    key = ["mp_code", "financial_year", "work_id"]
    merged = sanctioned.merge(
        completed[key + ["Completion Date", "Amount Disbursed ( ₹ )"]],
        on=key, how="left", suffixes=("", "_completed")
    )
    merged["days_sanction_to_completion"] = (merged["Completion Date"] - merged["Sanction Date"]).dt.days

    merged["timeline_flag"] = ""
    bad = merged["days_sanction_to_completion"] < 0
    merged.loc[bad, "timeline_flag"] = "completion date before sanction date"
    instant = (merged["days_sanction_to_completion"].between(0, 1)) & (
        merged["Sanction Amount ( ₹ )"] > merged["Sanction Amount ( ₹ )"].median()
    )
    merged.loc[instant, "timeline_flag"] = "completed within 1 day of sanction, above-median amount"

    merged["amount_mismatch_pct"] = (
        (merged["Amount Disbursed ( ₹ )"] - merged["Sanction Amount ( ₹ )"]) / merged["Sanction Amount ( ₹ )"]
    )
    return merged


def location_summary(sanctioned, completed):
    agg_dict = {
        "total_sanctioned": ("Sanction Amount ( ₹ )", "sum"),
        "n_sanctioned": ("Sanction Amount ( ₹ )", "count"),
    }
    # only aggregate flag columns that actually exist on this dataframe -
    # different callers (pipeline.py alone vs. detect_all.py's unified flags)
    # produce different flag columns, so don't hard-code one set.
    if "amount_outlier" in sanctioned.columns:
        agg_dict["n_amount_outliers"] = ("amount_outlier", "sum")
    if "category_unapproved" in sanctioned.columns:
        agg_dict["n_unapproved_category"] = ("category_unapproved", "sum")
    if "n_flags" in sanctioned.columns:
        agg_dict["n_flagged_projects"] = ("n_flags", lambda s: (s > 0).sum())

    s = sanctioned.groupby(["house", "location"]).agg(**agg_dict)
    c = completed.groupby(["house", "location"]).agg(
        total_disbursed=("Amount Disbursed ( ₹ )", "sum"),
        n_completed=("Amount Disbursed ( ₹ )", "count"),
    )
    out = s.join(c, how="outer").fillna(0)
    denom = out["total_sanctioned"].replace(0, float("nan"))
    out["utilization_pct"] = (out["total_disbursed"] / denom * 100).round(1)
    return out.sort_values("total_sanctioned", ascending=False)


if __name__ == "__main__":
    ls_s, rs_s, ls_c, rs_c, annex = sys.argv[1:6]

    sanctioned = load_sanctioned(ls_s, rs_s)
    completed = load_completed(ls_c, rs_c)
    annexure = load_annexure(annex)

    print(f"Sanctioned: {len(sanctioned)} rows ({(sanctioned['house']=='Lok Sabha').sum()} LS, "
          f"{(sanctioned['house']=='Rajya Sabha').sum()} RS)")
    print(f"Completed:  {len(completed)} rows ({(completed['house']=='Lok Sabha').sum()} LS, "
          f"{(completed['house']=='Rajya Sabha').sum()} RS)")

    sanctioned = flag_amount_outliers(sanctioned, "Sanction Amount ( ₹ )")
    sanctioned = flag_unapproved_category(sanctioned, annexure)
    merged = flag_timeline_anomalies(sanctioned, completed)

    print(f"\nAmount outliers: {sanctioned['amount_outlier'].sum()}")
    print(f"Unapproved-category flags: {sanctioned['category_unapproved'].sum()}")

    flagged = merged[merged["timeline_flag"] != ""]
    print(f"Timeline anomalies: {len(flagged)} / {merged['Completion Date'].notna().sum()} matched-completion records")
    print(f"\n=== Top 10 timeline anomalies ===")
    print(flagged[["house", "location", "work_id", "Sanction Date", "Completion Date",
                    "days_sanction_to_completion", "timeline_flag"]].head(10).to_string(index=False))

    summary = location_summary(sanctioned, completed)
    print(f"\n=== Top 10 locations by total sanctioned ===")
    print(summary.head(10).to_string())

    sanctioned.to_csv("sanctioned_full.csv", index=False)
    completed.to_csv("completed_full.csv", index=False)
    merged.to_csv("sanctioned_completed_joined_full.csv", index=False)
    summary.to_csv("location_summary_full.csv")
    print("\nSaved: sanctioned_full.csv, completed_full.csv, "
          "sanctioned_completed_joined_full.csv, location_summary_full.csv")
