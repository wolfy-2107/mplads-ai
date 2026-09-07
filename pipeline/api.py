"""
MPLADS AI hub - API layer, v2.
Now backed by detect_all.py's unified detection: cost outliers, Isolation
Forest ML anomalies, TF-IDF semantic category mismatches, duplicate-batch
detection, and timeline anomalies - all merged into one flags list per project.

Run from the pipeline folder:
    python -m uvicorn api:app --reload

Then open http://127.0.0.1:8000/docs in a browser to test it interactively.
"""

import os
import pandas as pd
import google.generativeai as genai
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from detect_all import run_all_detectors
from pipeline import location_summary

app = FastAPI(title="MPLADS Fraud Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
_state = {}

# Configure Gemini with your API key from environment
GEMINI_API_KEY = "AQ.Ab8RN6IKH4j5tzugXo1MrAxUehAqVN5NPqF5pGKrMwhqRP4ELA"
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


@app.on_event("startup")
def load_everything():
    sanctioned, completed = run_all_detectors(DATA_DIR)
    summary = location_summary(sanctioned, completed)

    _state["sanctioned"] = sanctioned
    _state["completed"] = completed
    _state["summary"] = summary
    print(f"Loaded {len(sanctioned)} sanctioned, {len(completed)} completed records.")
    print(f"Records with at least one flag: {(sanctioned['n_flags'] > 0).sum()}")
    print("API ready.")


@app.get("/")
def root():
    return {"status": "ok", "message": "MPLADS API is running. See /docs for endpoints."}


@app.get("/constituencies")
def list_constituencies():
    locs = sorted(_state["sanctioned"]["location"].dropna().unique().tolist())
    return {"count": len(locs), "locations": locs}


@app.get("/states")
def list_states():
    """State-level aggregates for the map view: totals, flag density, and
    the list of real constituencies in that state (for the drill-down
    panel after zooming in). Rajya Sabha rows are excluded from the
    constituency list since their 'location' is the state itself, not a
    real constituency."""
    sanctioned = _state["sanctioned"]
    df = sanctioned[sanctioned["State"].notna() & (sanctioned["State"].str.strip() != "")]

    grouped = df.groupby("State").agg(
        total_sanctioned=("Sanction Amount ( ₹ )", "sum"),
        n_sanctioned=("Sanction Amount ( ₹ )", "count"),
        n_flagged=("n_flags", lambda s: int((s > 0).sum())),
    ).reset_index()

    ls_only = df[df["house"] == "Lok Sabha"]
    const_map = ls_only.groupby("State")["location"].unique().apply(lambda a: sorted(set(a))).to_dict()

    result = []
    for _, row in grouped.iterrows():
        n_sanctioned = int(row["n_sanctioned"])
        n_flagged = int(row["n_flagged"])
        result.append({
            "state": row["State"].strip(),
            "total_sanctioned": row["total_sanctioned"],
            "n_sanctioned": n_sanctioned,
            "n_flagged": n_flagged,
            "flagged_ratio": round(n_flagged / n_sanctioned, 4) if n_sanctioned else 0,
            "constituencies": const_map.get(row["State"], []),
        })
    return {"states": result}


@app.get("/constituency/{name}")
def get_constituency(name: str):
    sanctioned = _state["sanctioned"]
    summary = _state["summary"].reset_index()

    match = summary[summary["location"].str.lower() == name.lower()]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"No data found for '{name}'. "
                             f"Check /constituencies for valid names.")
    row = match.iloc[0].to_dict()

    loc_projects = sanctioned[sanctioned["location"].str.lower() == name.lower()].copy()

    projects = []
    for _, p in loc_projects.iterrows():
        projects.append({
            "house": p["house"],
            "mp": p["Hon'ble Members of Parliament"],
            "category": p["Work category"],
            "description": p["Work description"] if pd.notna(p["Work description"]) else "",
            "amount": p["Sanction Amount ( ₹ )"],
            "sanction_date": str(p["Sanction Date"])[:10] if pd.notna(p["Sanction Date"]) else None,
            "status": p["Work Status"],
            "flags": p["flags"],       # list of {type, reason} from every detector
            "n_flags": p["n_flags"],
        })

    # sort so the most-flagged (multiple detectors agreeing) projects show first
    projects.sort(key=lambda x: x["n_flags"], reverse=True)

    flag_type_counts = {}
    for p in projects:
        for f in p["flags"]:
            flag_type_counts[f["type"]] = flag_type_counts.get(f["type"], 0) + 1

    return {
        "location": row["location"],
        "house": row["house"],
        "total_sanctioned": row["total_sanctioned"],
        "total_disbursed": row["total_disbursed"],
        "n_sanctioned": row["n_sanctioned"],
        "n_completed": row["n_completed"],
        "utilization_pct": row.get("utilization_pct"),
        "flag_type_counts": flag_type_counts,
        "total_flags": sum(flag_type_counts.values()),
        "projects": projects,
    }


@app.get("/constituency/{name}/ai-audit")
def get_ai_audit(name: str):
    if not GEMINI_API_KEY:
        return {"audit": "GEMINI_API_KEY environment variable is not set on the server. Please set it to generate live AI audits."}

    sanctioned = _state.get("sanctioned")
    if sanctioned is None:
        raise HTTPException(status_code=500, detail="Data not loaded")

    loc_projects = sanctioned[sanctioned["location"].str.lower() == name.lower()]
    if loc_projects.empty:
        raise HTTPException(status_code=404, detail="Constituency not found")

    # Filter to projects that actually have flags
    flagged = loc_projects[loc_projects["n_flags"] > 0]

    if flagged.empty:
        return {"audit": "No anomalies flagged for this constituency. Fund allocation appears standard."}

    # Prepare project summary for Gemini prompt
    sample = []
    for _, r in flagged.head(10).iterrows():
        flags_list = r.get("flags", [])
        reasons = [f.get("reason", "") for f in flags_list] if isinstance(flags_list, list) else []
        sample.append(
            f"- Project: {r.get('Work description', 'N/A')} | Amount: ₹{r.get('Sanction Amount ( ₹ )', 0):,} | Flags: {', '.join(reasons)}"
        )
    projects_text = "\n".join(sample)

    prompt = f"""
You are an expert government public finance forensic auditor inspecting Indian MPLADS funds.
Analyze the following flagged projects for the constituency '{name}':

{projects_text}

Provide a concise forensic briefing (around 150-200 words):
1. **Key Vulnerabilities**: Summarize what patterns or leakages are suspected (e.g. cost inflating, split tenders, duplicate batches).
2. **Red Flag Severity**: Rate risk as High, Medium, or Low.
3. **Auditor Action Items**: Two specific steps the Comptroller or District Collector should inspect on the ground.
Keep it objective, direct, and professional.
"""
    try:
        model = genai.GenerativeModel("gemini-3.6-flash")
        response = model.generate_content(prompt)
        return {"audit": response.text}
    except Exception as e:
        return {"audit": f"AI Audit could not be generated: {str(e)}"}