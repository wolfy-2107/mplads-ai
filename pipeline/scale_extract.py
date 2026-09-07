"""
Scale extraction - MPLADS AI hub.

Fixes the "dam looks like a fraud" problem: comparing a project's cost
against OTHER projects in its category fails when project SCALE varies
hugely within one category (a 500m embankment vs a 5000L water tank are
both "Normal/Others" or even both "water works", but cost nothing alike).

The correct fix is NOT training an ML model to predict cost from your own
sanctioned amounts - that's circular, since it would learn to treat
already-inflated costs as normal. Instead: extract the actual physical
scale from the description (independent of cost), then compare against
an OFFICIAL government rate per unit (CPWD/State PWD Schedule of Rates) -
completely independent of what any MP has ever sanctioned.

This module does step 1 (scale extraction). Step 2 (rate lookup) needs a
real CPWD/State PWD Schedule of Rates PDF - see the note at the bottom.

Run:
    python scale_extract.py sanctioned_full.csv
"""

import re
import sys
import pandas as pd

SCALE_PATTERNS = {
    "length_metres": re.compile(r"(\d[\d,]*)\s*(?:running\s+)?(?:metre|meter|mtr)s?\b", re.IGNORECASE),
    "capacity_litres": re.compile(r"(\d[\d,]*)\s*(?:lakh\s+)?li(?:ter|tre)s?\b", re.IGNORECASE),
    "unit_count": re.compile(r"(\d+)\s*nos?\.?\b", re.IGNORECASE),
    "village_count": re.compile(r"(\d+)\s*(?:different\s+)?villages?\b", re.IGNORECASE),
}


def extract_scale(description):
    """Returns a dict of whichever scale signals are found in the text.
    A description can match more than one (e.g. '10 nos. water tanks of
    5000 litres each') - all detected signals are kept, since the rate
    lookup step decides which one is the relevant unit for that work type."""
    if not isinstance(description, str):
        return {}
    found = {}
    for name, pattern in SCALE_PATTERNS.items():
        m = pattern.search(description)
        if m:
            try:
                found[name] = float(m.group(1).replace(",", ""))
            except ValueError:
                pass
    return found


def add_scale_columns(df, desc_col="Work description"):
    df = df.copy()
    scales = df[desc_col].apply(extract_scale)
    for key in SCALE_PATTERNS:
        df[f"scale_{key}"] = scales.apply(lambda d: d.get(key))
    df["has_scale_signal"] = scales.apply(lambda d: len(d) > 0)

    # IMPORTANT: not every "N metres" mention is a cost-scaling length.
    # "8 Meter LED Mast Light" - the 8m is the POLE HEIGHT, a near-fixed
    # cost item (fixture + foundation dominate, not linear length) - very
    # different from "275 metre CC road", where length genuinely drives
    # material/labour cost linearly. Comparing both as "Rs per metre" would
    # produce nonsense (and re-create the exact false-positive problem this
    # module exists to fix). This flags which length-signals are trustworthy
    # for a linear rate calculation, based on the work type.
    LINEAR_LENGTH_KEYWORDS = re.compile(
        r"road|canal|drain|pipeline|embankment|footpath|boundary\s*wall|fenc|culvert|bridge",
        re.IGNORECASE,
    )
    FIXED_COST_KEYWORDS = re.compile(
        r"light|mast|pole|pump|tank(?!\s*capacity)|signage|board|statue",
        re.IGNORECASE,
    )

    def length_is_linear_cost_driver(row):
        if pd.isna(row.get("scale_length_metres")):
            return None
        desc = str(row.get(desc_col, ""))
        if FIXED_COST_KEYWORDS.search(desc) and not LINEAR_LENGTH_KEYWORDS.search(desc):
            return False   # e.g. "8 Meter Mast Light" - height, not a cost-scaling length
        if LINEAR_LENGTH_KEYWORDS.search(desc):
            return True    # e.g. "275 metre CC road" - length genuinely drives cost
        return None         # ambiguous - don't use for rate comparison either way

    df["length_is_linear_cost_driver"] = df.apply(length_is_linear_cost_driver, axis=1)
    return df


if __name__ == "__main__":
    src_path = sys.argv[1] if len(sys.argv) > 1 else "sanctioned_full.csv"
    df = pd.read_csv(src_path)
    df = add_scale_columns(df)

    print(f"Records with at least one extractable scale signal: "
          f"{df['has_scale_signal'].sum()} / {len(df)} ({df['has_scale_signal'].mean()*100:.1f}%)")
    for key in SCALE_PATTERNS:
        col = f"scale_{key}"
        print(f"  {key}: {df[col].notna().sum()} records")

    print("\n=== Sample: TRUE linear-cost length works (road/canal/pipeline etc) ===")
    linear = df[df["length_is_linear_cost_driver"] == True][
        ["Work description", "scale_length_metres", "Sanction Amount ( ₹ )"]
    ].head(8).copy()
    linear["implied_rs_per_metre"] = (linear["Sanction Amount ( ₹ )"] / linear["scale_length_metres"]).round(0)
    print(linear.to_string(index=False))
    n_linear = (df["length_is_linear_cost_driver"] == True).sum()
    n_fixed = (df["length_is_linear_cost_driver"] == False).sum()
    print(f"\nOf {df['scale_length_metres'].notna().sum()} records with a metre value: "
          f"{n_linear} are genuine linear-cost lengths, {n_fixed} are fixed-cost items "
          f"(pole height, fixture size etc) where a per-metre rate would be meaningless.")

    df.to_csv("sanctioned_with_scale.csv", index=False)
    print("\nSaved sanctioned_with_scale.csv")

    print("\n" + "="*70)
    print("NEXT STEP (needs you): download one real CPWD or State PWD Schedule")
    print("of Rates PDF (search e.g. 'Delhi Schedule of Rates pdf' or your")
    print("state's PWD SoR). Once uploaded, I'll parse it into a Rs/unit")
    print("lookup table and compute: expected_cost = scale x official_rate,")
    print("then flag sanctioned amounts far from that INDEPENDENT estimate -")
    print("not from what other MPs happened to sanction.")
    print("="*70)
