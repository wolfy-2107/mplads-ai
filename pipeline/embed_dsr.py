"""
DSR embedding builder - MPLADS AI hub.

Encodes every DSR catalog item into a semantic embedding vector using
sentence-transformers, instead of TF-IDF's literal word-overlap matching.
Embeddings capture MEANING ("8 metre mast light" and "high mast lighting
pole" are recognized as related even with zero shared vocabulary), which
is what TF-IDF testing proved incapable of for this specific problem
(informal MPLADS narrative text vs formal DSR engineering-spec text).

Run ONCE (re-run only if dsr_items.csv changes):
    pip install sentence-transformers
    python embed_dsr.py dsr_items.csv

First run downloads the model (~80MB, needs internet once, then cached
locally). Produces dsr_embeddings.npy + keeps dsr_items.csv as the
row-aligned lookup (row i of the embeddings matches row i of the CSV).
"""

import sys
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, well-tested for semantic similarity - no GPU needed


def build_embeddings(dsr_df, model_name=MODEL_NAME):
    model = SentenceTransformer(model_name)
    descriptions = dsr_df["description"].fillna("").tolist()
    print(f"Encoding {len(descriptions)} DSR items with {model_name}...")
    embeddings = model.encode(descriptions, show_progress_bar=True, normalize_embeddings=True)
    return embeddings, model


if __name__ == "__main__":
    dsr_path = sys.argv[1] if len(sys.argv) > 1 else "dsr_items.csv"
    dsr_df = pd.read_csv(dsr_path).dropna(subset=["rate"]).reset_index(drop=True)

    embeddings, model = build_embeddings(dsr_df)

    np.save("dsr_embeddings.npy", embeddings)
    dsr_df.to_csv("dsr_items_aligned.csv", index=False)  # guaranteed same row order as the .npy
    print(f"\nSaved dsr_embeddings.npy {embeddings.shape} and dsr_items_aligned.csv")

    print("\n" + "="*70)
    print("SANITY CHECK - verify these look right before trusting the full run.")
    print("="*70)
    from sentence_transformers import util
    test_cases = [
        "Construction of 275 metre CC road at Kesamudram village",
        "Providing and laying interlocking paver block road 500 meters",
        "Construction of overhead water tank of 5000 litre capacity",
        "8 Meter LED Mini Mast Light installation",
        "Solar Street Light 9m with 4 LED",
    ]
    query_emb = model.encode(test_cases, normalize_embeddings=True)
    sims = util.cos_sim(query_emb, embeddings).numpy()
    for i, q in enumerate(test_cases):
        top5 = sims[i].argsort()[::-1][:5]
        print(f"\nQUERY: {q}")
        for idx in top5:
            row = dsr_df.iloc[idx]
            print(f"  sim={sims[i][idx]:.3f}  [{row['code']}] {row['description'][:70]}  -> Rs{row['rate']}/{row['unit']}")
    print("\n" + "="*70)
    print("If these top matches look genuinely relevant (unlike the TF-IDF")
    print("version, which matched 'mast light' to 'Fire Stop'), proceed to")
    print("run dsr_estimate_v2.py on your full dataset. If they still look")
    print("wrong, tell me the actual output and we'll adjust before trusting it.")
    print("="*70)
