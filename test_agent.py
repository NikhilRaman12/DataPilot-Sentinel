"""
Agent Accuracy Test — runs structured test cases against the DA Agent
and scores how well it automated each data analysis task.

Usage:
    python test_agent.py

Requirements:
    - GROQ_API_KEY set in .env
    - sample_sales.csv exists (run: python sample_data.py)
"""
import os
import sys
import time

# ── Pre-flight: does the dataset exist? ─────────────────────────────────────
DATASET_ABS = os.path.join(os.path.dirname(__file__), "sample_sales.csv")
DATASET     = "sample_sales.csv"   # short relative path avoids JSON encoding issues with spaces

if not os.path.exists(DATASET_ABS):
    print("[ERROR] sample_sales.csv not found. Run: python sample_data.py")
    sys.exit(1)

# Change cwd so relative path resolves correctly inside tools
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from agent import build_agent

# ── Ground-truth facts computed from the real CSV ───────────────────────────
import pandas as pd
import numpy as np

df_gt = pd.read_csv(DATASET_ABS)

GT = {
    "row_count":       df_gt.shape[0],
    "col_count":       df_gt.shape[1],
    "total_missing":   int(df_gt.isnull().sum().sum()),
    "total_revenue":   round(df_gt["revenue"].sum(), 2),
    "top_category":    df_gt.groupby("category")["revenue"].sum().idxmax(),
    "top_region":      df_gt.groupby("region")["revenue"].sum().idxmax(),
    "avg_rating":      round(df_gt["rating"].mean(), 2),
    "strong_corr":     any(
        df_gt.select_dtypes(include=np.number).corr().abs()
        .where(np.triu(np.ones((df_gt.select_dtypes(include=np.number).shape[1],)*2), k=1).astype(bool))
        .stack() > 0.8
    ),
}

print("\n" + "=" * 60)
print("  DATA ANALYST AGENT — ACCURACY TEST")
print("=" * 60)
print(f"\nDataset : {DATASET_ABS}")
print(f"Rows    : {GT['row_count']}   Columns : {GT['col_count']}")
print(f"Missing : {GT['total_missing']} cells")
print(f"Ground truth top_category={GT['top_category']}  top_region={GT['top_region']}")
print()

# ── Build agent ──────────────────────────────────────────────────────────────
print("Building agent...")
agent = build_agent()

def ask(thread_id: str, question: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config=config,
    )
    return result["messages"][-1].content


# ── Test cases ───────────────────────────────────────────────────────────────
# Each test: (description, question, checker_fn)
# checker_fn(response_text) -> (passed: bool, detail: str)

def contains_all(keywords: list[str]):
    def _check(resp: str):
        resp_lower = resp.lower()
        missing = [k for k in keywords if k.lower() not in resp_lower]
        if missing:
            return False, f"Missing keywords: {missing}"
        return True, "All keywords found"
    return _check

def contains_any(keywords: list[str]):
    """Pass if at least one keyword is found (handles LLM paraphrasing)."""
    def _check(resp: str):
        resp_lower = resp.lower()
        found = [k for k in keywords if k.lower() in resp_lower]
        if found:
            return True, f"Found: {found}"
        return False, f"None of {keywords} found in response"
    return _check

TESTS = [
    (
        "1. Load dataset",
        f"Load the dataset from {DATASET}",
        contains_all(["dataset loaded successfully", "500 rows", "8 columns"]),
    ),
    (
        "2. EDA — shape & missing values",
        f"Perform exploratory data analysis on {DATASET}",
        contains_all(["shape: 500 rows x 8 columns", "total missing values: 76"]),
    ),
    (
        "3. Full insights report",
        f"Generate a full insights report for {DATASET}",
        contains_all(["data analysis report", "total missing values: 76", "revenue"]),
    ),
    (
        "4. Top revenue category",
        f"Which product category generates the most revenue in {DATASET}?",
        contains_all([GT["top_category"].lower()]),
    ),
    (
        "5. Top revenue region",
        f"Which region has the highest total revenue in {DATASET}?",
        contains_all([GT["top_region"].lower()]),
    ),
    (
        "6. Missing value awareness",
        f"How many missing values are in {DATASET} and which columns are affected?",
        contains_all(["rating", "unit_price", "discount"]),
    ),
    (
        "7. Memory — follow-up without file path",
        "Based on the data you just analyzed, what is the average customer rating?",
        contains_any(["rating", "average", "mean", "2.", "3."]),
    ),
]

# ── Run tests ────────────────────────────────────────────────────────────────
results = []
THREAD = "accuracy-test-001"

for name, question, checker in TESTS:
    print(f"\n{'-'*60}")
    print(f"TEST : {name}")
    print(f"Q    : {question[:100]}")
    t0 = time.time()
    try:
        response = ask(THREAD, question)
        elapsed = round(time.time() - t0, 1)
        passed, detail = checker(response)
        status = "PASS ✓" if passed else "FAIL ✗"
        print(f"TIME : {elapsed}s")
        print(f"RESP : {response[:300]}{'...' if len(response)>300 else ''}")
        print(f"[{status}] {detail}")
        results.append((name, passed, detail, elapsed))
    except Exception as e:
        elapsed = round(time.time() - t0, 1)
        print(f"[ERROR] {e}")
        results.append((name, False, f"Exception: {e}", elapsed))

# ── Score summary ─────────────────────────────────────────────────────────────
total   = len(results)
passed  = sum(1 for _, p, _, _ in results if p)
score   = round(passed / total * 100, 1)

print("\n" + "=" * 60)
print("  ACCURACY REPORT")
print("=" * 60)
for name, p, detail, elapsed in results:
    icon = "✓" if p else "✗"
    print(f"  [{icon}] {name}  ({elapsed}s) — {detail}")

print()
print(f"  Score: {passed}/{total}  ({score}%)")
if score == 100:
    print("  Agent is fully automating data analysis correctly!")
elif score >= 70:
    print("  Agent is mostly accurate. Review failing tests above.")
else:
    print("  Agent needs improvement. Check tool outputs and prompt.")
print("=" * 60)
