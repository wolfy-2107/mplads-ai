"""
DSR-grounded cost estimation v2 - MPLADS AI hub, using semantic embeddings.

Same purpose as dsr_estimate.py, but replaces TF-IDF (proven, via actual
testing, to confidently match wrong items - "mast light" -> "Fire Stop" -
because it only sees literal word overlap) with sentence embeddings, which
match on MEANING. Run embed_dsr.py first to build the embedding cache.

HONEST NOTE: I could not run this end-to-end myself - this environment has
no internet access to download the embedding model. The sanity-check block
in embed_dsr.py is not optional - actually look at its output before
trusting this on your full dataset, the same way I caught the TF-IDF
failure by testing before shipping it. If the sanity check still shows bad
matches, tell me the actual output rather than assuming it's fine.

Run (after embed_dsr.py has produced its two output files):
    python dsr_estimate_v2.py sanctioned_full.csv
"""

import sys
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util

from scale_extract import extract_scale
from embed_dsr import MODEL_NAME

UNIT_COMPATIBILITY = {
    "length_metres": {"metre", "meter", "rmt", "r.m."},
    "capacity_litres": {"litre", "liter"},
    "unit_count": {"each", "nos", "no", "each set", "pair", "set"},
}


def load_dsr_index():
    dsr_df = pd.read_csv("dsr_items_aligned.csv")
    embeddings = np.load("dsr_embeddings.npy")
    if len(dsr_df) != len(embeddings):
        raise ValueError("dsr_items_aligned.csv and dsr_embeddings.npy are out of sync - "
                          "re-run embed_dsr.py to regenerate both together.")
    return dsr_df, embeddings


def find_best_match(desc, model, dsr_df, dsr_embeddings, top_k=10):
    if not isinstance(desc, str) or not desc.strip():
        return []
    q_emb = model.encode([desc], normalize_embeddings=True)
    sims = util.cos_sim(q_emb, dsr_embeddings).numpy().flatten()
    top_idx = sims.argsort()[::-1][:top_k]
    return [
        {"code": dsr_df.iloc[i]["code"], "description": dsr_df.iloc[i]["description"],
         "unit": dsr_df.iloc[i]["unit"], "rate": dsr_df.iloc[i]["rate"], "similarity": float(sims[i])}
        for i in top_idx
    ]


def estimate_cost(row, model, dsr_df, dsr_embeddings, min_similarity=0.45):
    """min_similarity=0.45 is a STARTING point for cosine similarity on
    normalized sentence embeddings, not a validated final number - embedding
    similarity scales differently from TF-IDF's. Calibrate this against the
    sanity-check output in embed_dsr.py before trusting results at scale:
    if genuinely correct matches score lower than this, lower the threshold;
    if wrong matches still get through, raise it."""
    desc = row.get("Work description", "")
    scales = extract_scale(desc)
    if not scales:
        return None

    candidates = find_best_match(desc, model, dsr_df, dsr_embeddings, top_k=10)
    for cand in candidates:
        if cand["similarity"] < min_similarity:
            continue
        for scale_key, compatible_units in UNIT_COMPATIBILITY.items():
            if scale_key in scales and cand["unit"] in compatible_units:
                quantity = scales[scale_key]
                expected_cost = quantity * cand["rate"]
                return {
                    "matched_code": cand["code"], "matched_description": cand["description"],
                    "matched_unit": cand["unit"], "matched_rate": cand["rate"],
                    "similarity": round(cand["similarity"], 3),
                    "scale_key": scale_key, "quantity": quantity, "expected_cost": expected_cost,
                }
    return None


def flag_dsr_deviation(df, model, dsr_df, dsr_embeddings, ratio_threshold=3.0):
    results = [estimate_cost(row, model, dsr_df, dsr_embeddings) for _, row in df.iterrows()]
    df = df.copy()
    df["dsr_estimate"] = results
    df["dsr_has_estimate"] = df["dsr_estimate"].apply(lambda e: e is not None)

    def compute_flag(row):
        est = row["dsr_estimate"]
        if est is None or not est["expected_cost"]:
            return False, ""
        actual = row.get("Sanction Amount ( ₹ )", 0) or 0
        expected = est["expected_cost"]
        if expected <= 0:
            return False, ""
        ratio = actual / expected
        if ratio >= ratio_threshold or ratio <= 1 / ratio_threshold:
            direction = "higher" if ratio > 1 else "lower"
            return True, (
                f"DSR-grounded estimate (semantic match): [{est['matched_code']}] "
                f"\"{est['matched_description'][:80]}...\" (similarity {est['similarity']}), "
                f"official rate Rs {est['matched_rate']:,.2f}/{est['matched_unit']} x "
                f"{est['quantity']:.0f} {est['scale_key'].replace('_',' ')} = expected "
                f"Rs {expected:,.0f}. Actual is {ratio:.1f}x {direction} than this estimate."
            )
        return False, ""

    flags_reasons = df.apply(compute_flag, axis=1, result_type="expand")
    df["dsr_flagged"] = flags_reasons[0]
    df["dsr_flag_reason"] = flags_reasons[1]
    return df


if __name__ == "__main__":
    sanctioned_path = sys.argv[1] if len(sys.argv) > 1 else "sanctioned_full.csv"
    df = pd.read_csv(sanctioned_path)

    dsr_df, dsr_embeddings = load_dsr_index()
    model = SentenceTransformer(MODEL_NAME)

    print(f"DSR catalog: {len(dsr_df)} items | Projects: {len(df)}")
    print("Matching every project against the DSR catalog by semantic similarity...")

    df = flag_dsr_deviation(df, model, dsr_df, dsr_embeddings)

    print(f"\nProjects with a usable estimate: {df['dsr_has_estimate'].sum()} "
          f"({df['dsr_has_estimate'].mean()*100:.1f}%)")
    print(f"Projects flagged by DSR deviation: {df['dsr_flagged'].sum()}")

    print("\n=== Sample flagged cases (CHECK these make sense before trusting the module) ===")
    for _, row in df[df["dsr_flagged"]].head(8).iterrows():
        print(f"\n{row['location']} - Rs {row['Sanction Amount ( ₹ )']:,.0f}")
        print(f"  Description: {str(row['Work description'])[:100]}")
        print(f"  {row['dsr_flag_reason']}")

    df.drop(columns=["dsr_estimate"]).to_csv("sanctioned_dsr_flagged_v2.csv", index=False)
    print("\nSaved sanctioned_dsr_flagged_v2.csv")
