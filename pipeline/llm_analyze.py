"""
LLM project analysis - MPLADS AI hub (Google Gemini free-tier version).

Every other module in this pipeline produces STRUCTURED signals (a score,
a ratio, a matched item). This module is different: it gives an actual LLM
the full context of one project - description, amount, category, and every
signal the other detectors already found - and asks it to genuinely READ
and REASON about it, the way an experienced human analyst would: weighing
evidence, noticing when a flag looks like a false positive, writing an
honest, hedged, specific paragraph - not a templated sentence with numbers
substituted in.

Uses Google Gemini's free API tier (no credit card, no expiration, ~1,500
requests/day on Flash models) - genuinely free, unlike most LLM APIs.

This is deliberately NOT run on all 18,000 records - run it on your top N
most-flagged/highest-anomaly projects as a final "expert review" layer.

Setup:
    pip install google-genai
    Get a free key at https://aistudio.google.com/apikey (just needs a
    Google account - no credit card, no billing setup)
    Set it as an environment variable: GEMINI_API_KEY=AI...
    (must be set in the SAME terminal session you run this script from -
    it does not carry over to a new terminal window)

Run:
    python llm_analyze.py sanctioned_all_flags.csv --top 20
"""

import os
import sys
import json
import argparse
import pandas as pd
from google import genai
from google.genai import types

SYSTEM_PROMPT = """You are an experienced, skeptical but fair public-spending auditor reviewing \
individual records from India's MPLADS scheme (a fund where Members of Parliament sanction local \
infrastructure works). You will be given one project's raw data plus whatever automated flags a \
rule-based and machine-learning detection pipeline already raised on it.

Your job: read everything given, and write a short, genuinely reasoned analysis - not a restatement \
of the flags. Specifically:
- Say plainly whether this looks concerning, and WHY, citing the actual numbers you were given.
- If an automated flag looks like it might be a false positive (e.g. a scale/unit mismatch, a \
plausible non-fraud explanation, a low-confidence match), say so directly and explain why - honesty \
about weak evidence is more valuable than agreeing with every flag.
- If multiple independent signals agree, say that explicitly - that's stronger evidence than any \
one flag alone.
- If the amount, description or pattern seems genuinely unremarkable despite a flag, say that too.
- Keep it to 3-5 sentences. Be concrete and specific, not generic. Do not hedge with vague language \
like "further investigation may be warranted" as a substitute for an actual opinion - give your \
actual read of the evidence, while being clear about your uncertainty where it genuinely exists.
- You are not making a legal accusation - you are giving an analyst's read for a human reviewer."""


def build_project_context(row):
    """Assembles everything the other detectors already know about this
    project into one block the LLM can actually reason over."""
    mp_name = row.get("Hon'ble Members of Parliament", "unknown")
    lines = [
        f"Location: {row.get('location')} ({row.get('house')})",
        f"MP: {mp_name}",
        f"Category: {row.get('Work category')}",
        f"Description: {row.get('Work description')}",
        f"Sanctioned amount: Rs {row.get('Sanction Amount ( ₹ )', 0):,.0f}",
        f"Sanction date: {row.get('Sanction Date')}",
        f"Work status: {row.get('Work Status')}",
    ]
    if row.get("n_flags", 0) and isinstance(row.get("flags"), (list, str)):
        flags = row["flags"]
        if isinstance(flags, str):
            try:
                flags = json.loads(flags.replace("'", '"'))
            except Exception:
                flags = []
        lines.append(f"\nAutomated flags raised ({len(flags)}):")
        for f in flags:
            lines.append(f"  - [{f.get('type')}] {f.get('reason')}")
    else:
        lines.append("\nNo automated flags raised on this record.")
    return "\n".join(lines)


def analyze_project(client, model_name, row):
    context = build_project_context(row)
    response = client.models.generate_content(
        model=model_name,
        contents=f"Analyze this MPLADS project record:\n\n{context}",
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return response.text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", nargs="?", default="sanctioned_all_flags.csv")
    parser.add_argument("--top", type=int, default=20, help="how many top-flagged projects to analyze")
    parser.add_argument("--model", default="gemini-3.6-flash",
                         help="gemini-2.5-flash (free tier default) or gemini-2.5-flash-lite (higher free rate limit)")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: set GEMINI_API_KEY as an environment variable first (in THIS terminal session -")
        print("it does not persist across terminal windows or after closing one).")
        print("Get a free key (no credit card) at https://aistudio.google.com/apikey")
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    df = pd.read_csv(args.csv_path)
    if "n_flags" not in df.columns:
        print("ERROR: expected an 'n_flags' column - run detect_all.py first to produce it.")
        sys.exit(1)

    top = df.sort_values("n_flags", ascending=False).head(args.top)
    print(f"Analyzing top {len(top)} most-flagged projects with {args.model} (free tier)...\n")

    results = []
    for i, (_, row) in enumerate(top.iterrows(), 1):
        print(f"[{i}/{len(top)}] {row['location']} - Rs {row['Sanction Amount ( ₹ )']:,.0f}")
        try:
            analysis = analyze_project(client, args.model, row)
        except Exception as e:
            analysis = f"[LLM call failed: {e}]"
        print(f"  {analysis}\n")
        results.append({"location": row["location"], "amount": row["Sanction Amount ( ₹ )"],
                         "n_flags": row["n_flags"], "llm_analysis": analysis})

    pd.DataFrame(results).to_csv("llm_analysis_results.csv", index=False)
    print("Saved llm_analysis_results.csv")
