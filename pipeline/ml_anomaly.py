"""
ML upgrade - MPLADS AI hub.

Two genuinely unsupervised ML additions (no labeled fraud data exists to
train a supervised model against, so unsupervised is the honest choice):

1. Isolation Forest: multivariate anomaly detection across amount, category,
   house, and timing together - catches combinations that look normal on
   any single dimension (which is all the existing IQR check sees) but
   unusual jointly.

2. TF-IDF semantic category matching: replaces the brittle exact-text
   match against Annexure VIII with cosine similarity, so wording
   differences ("solar street light" vs "solar street lighting") don't
   produce false "unapproved category" flags the way exact matching did.

Run:
    python ml_anomaly.py sanctioned_full.csv Annexure-VIII.xlsx
"""

import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import OrdinalEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------- 1. Isolation Forest: multivariate anomaly score ----------

def ml_anomaly_score(df, contamination=0.03):
    """Fits an Isolation Forest over amount + SPECIFIC project type + house +
    financial year jointly. Uses closest_approved_category (the ~87 specific
    Annexure VIII activity types from semantic_category_match) rather than the
    broad Work category field (only 5 buckets, 98% of records in one of them) -
    otherwise the model would judge a streetlight's cost against a community
    hall's cost as if they were the same kind of project.
    Returns the original df with two new columns: ml_anomaly_score
    (higher = more unusual) and ml_flagged (bool)."""
    df = df.copy()
    if "closest_approved_category" not in df.columns:
        raise ValueError("Expected 'closest_approved_category' column - run "
                          "semantic_category_match before ml_anomaly_score.")

    features = pd.DataFrame(index=df.index)
    features["log_amount"] = np.log1p(df["Sanction Amount ( ₹ )"].fillna(0))

    cat_cols = ["closest_approved_category", "house", "financial_year"]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoded = encoder.fit_transform(df[cat_cols].astype(str))
    for i, col in enumerate(cat_cols):
        features[col] = encoded[:, i]

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,   # expect ~3% of records to be genuinely unusual
        random_state=42,
    )
    model.fit(features)

    # decision_function: higher = more normal. Flip sign so higher = more anomalous,
    # then rescale roughly to 0-1 for readability.
    raw_score = -model.decision_function(features)
    df["ml_anomaly_score"] = (raw_score - raw_score.min()) / (raw_score.max() - raw_score.min())
    df["ml_flagged"] = model.predict(features) == -1  # -1 = outlier, 1 = inlier
    return df


# ---------- 2. TF-IDF semantic category matching ----------

def semantic_category_match(sanctioned, annexure, threshold=0.15):
    """Replaces exact-string category matching with cosine similarity on
    TF-IDF vectors of the parsed activity name (from the Work ID string,
    e.g. 'Construction of buildings for community cultural activities')
    vs. approved Annexure VIII activity names.

    NOTE: deliberately NOT using the 'Work description' column here - that
    field is frequently just a location note (e.g. "Gram Sabha X, near Y's
    house"), not a description of the work type, so comparing it against
    category names produces near-universal false mismatches. activity_name
    (parsed from the Work string in pipeline.py) is the actual work-type text."""
    sanctioned = sanctioned.copy()
    approved_names = annexure["Activity Name"].dropna().astype(str).tolist()

    if "activity_name" not in sanctioned.columns:
        raise ValueError("Expected an 'activity_name' column (from pipeline.py's "
                          "flag_unapproved_category step) - run that first.")
    activities = sanctioned["activity_name"].fillna("").astype(str).tolist()

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    all_text = approved_names + activities
    tfidf = vectorizer.fit_transform(all_text)

    approved_vecs = tfidf[:len(approved_names)]
    activity_vecs = tfidf[len(approved_names):]

    sims = cosine_similarity(activity_vecs, approved_vecs)
    best_match_score = sims.max(axis=1)
    best_match_idx = sims.argmax(axis=1)

    sanctioned["category_similarity_score"] = best_match_score
    sanctioned["closest_approved_category"] = [approved_names[i] for i in best_match_idx]
    sanctioned["category_semantically_unapproved"] = best_match_score < threshold
    return sanctioned


if __name__ == "__main__":
    sanctioned_path = sys.argv[1] if len(sys.argv) > 1 else "sanctioned_full.csv"
    annexure_path = sys.argv[2] if len(sys.argv) > 2 else "Annexure-VIII.xlsx"

    df = pd.read_csv(sanctioned_path)
    annexure = pd.read_excel(annexure_path)
    annexure.columns = [c.strip() for c in annexure.columns]

    print("Running Isolation Forest...")
    df = ml_anomaly_score(df)
    print(f"  {df['ml_flagged'].sum()} records flagged as multivariate outliers "
          f"({df['ml_flagged'].mean()*100:.1f}% of {len(df)})")

    print("\nRunning semantic category matching...")
    df = semantic_category_match(df, annexure)
    old_flags = df["category_unapproved"].sum() if "category_unapproved" in df.columns else None
    new_flags = df["category_semantically_unapproved"].sum()
    print(f"  {new_flags} records below similarity threshold "
          f"(vs {old_flags} under the old exact-match check, if present)")

    print("\n=== Top 10 by ML anomaly score ===")
    cols = ["location", "house", "Work category", "Sanction Amount ( ₹ )", "ml_anomaly_score"]
    print(df.sort_values("ml_anomaly_score", ascending=False)[cols].head(10).to_string(index=False))

    print("\n=== Sample of category matches (worst 5) ===")
    show_cols = ["Work description", "closest_approved_category", "category_similarity_score"]
    print(df.sort_values("category_similarity_score")[show_cols].head(5).to_string(index=False))

    df.to_csv("sanctioned_ml.csv", index=False)
    print("\nSaved sanctioned_ml.csv")
