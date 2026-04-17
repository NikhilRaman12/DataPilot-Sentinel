"""
tools.py — LangChain tool wrappers for the Data Analyst Agent.

Each tool is a thin adapter over analyst.py (pure pandas) and loader.py
(file I/O).  Tools carry no business logic of their own — they just load
data, delegate to the analyst engine, and format a human-readable string.

Thread-safety note: the dataset cache (_cache) and last-path tracker
(_last_path) use a simple dict + list approach that is safe for the
single-threaded Gradio queue used in app.py.
"""

from __future__ import annotations

import pandas as pd
from langchain_core.tools import tool

from analyst import profile, top_by_column, column_average, find_col
from loader import load_dataframe

# ---------------------------------------------------------------------------
# Internal dataset cache — loaded once per unique file path per process.
# ---------------------------------------------------------------------------
_cache: dict[str, pd.DataFrame] = {}
_last_path: list[str] = [""]  # mutable singleton to track most recent load


def _get_df(file_path: str = "") -> pd.DataFrame:
    """Resolve path, load from cache or disk, and return DataFrame."""
    path = (file_path or "").strip() or _last_path[0]
    if not path:
        raise ValueError("No dataset loaded yet. Please provide a file path.")
    if path not in _cache:
        _cache[path] = load_dataframe(path)
    _last_path[0] = path
    return _cache[path]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool
def python_load(file_path: str) -> str:
    """Load a dataset (CSV, Excel, JSON, SQL, or SQLite) for analysis.
    Input: absolute or relative path to the file."""
    try:
        df = _get_df(file_path)
        p = profile(df)
        cols = ", ".join(c for c, _ in p.schema)
        return (
            f"Dataset loaded successfully.\n"
            f"File: {file_path}\n"
            f"Shape: {p.rows:,} rows x {p.cols} columns\n"
            f"Columns: {cols}"
        )
    except FileNotFoundError:
        return f"File not found: '{file_path}'. Check the path and try again."
    except Exception as e:
        return f"Error loading file: {e}"


@tool
def analyze_data(file_path: str = "") -> str:
    """Perform exploratory data analysis (EDA) on the loaded dataset.
    Input: file path (optional if a dataset was already loaded)."""
    try:
        df = _get_df(file_path)
        p = profile(df)

        missing_info = (
            "\n".join(f"  {c}: {n}" for c, n in p.missing_by_col.items())
            or "  None — dataset is complete"
        )
        duplicate_info = f"{p.duplicate_rows:,} ({p.duplicate_pct}%)"
        outlier_info = (
            "\n".join(f"  {c}: {n}" for c, n in p.outliers_by_col.items())
            or "  None detected by IQR rule"
        )
        corr_info = (
            "\n".join(f"  {a} ↔ {b}: |r|={v:.2f}" for a, b, v in p.top_correlations[:5])
            or "  Not enough numeric columns for correlation."
        )
        stats = p.numeric_stats.to_string() if not p.numeric_stats.empty else "No numeric columns."

        return (
            f"Shape: {p.rows:,} rows x {p.cols} columns\n"
            f"Total missing values: {p.missing_total:,}\n"
            f"Missing cells: {p.missing_total:,} ({p.missing_pct}%)\n\n"
            f"Missing by column:\n{missing_info}\n\n"
            f"Duplicate rows: {duplicate_info}\n\n"
            f"Outliers by numeric column (IQR):\n{outlier_info}\n\n"
            f"Top correlations:\n{corr_info}\n\n"
            f"Numeric statistics:\n{stats}"
        )
    except Exception as e:
        return f"EDA error: {e}"


@tool
def generate_report(file_path: str = "") -> str:
    """Generate a structured business insights report from the loaded dataset.
    Input: file path (optional)."""
    try:
        df = _get_df(file_path)
        p = profile(df)

        n_numeric = sum(1 for _, t in p.schema if any(k in t for k in ("float", "int")))
        n_cat = sum(1 for _, t in p.schema if "object" in t)

        lines = [
            f"Shape: {p.rows:,} rows × {p.cols} columns",
            f"Total missing values: {p.missing_total:,}",
            f"Missing: {p.missing_total:,} cells ({p.missing_pct}%)",
            f"Duplicate rows: {p.duplicate_rows:,} ({p.duplicate_pct}%)",
            f"Outlier columns flagged (IQR): {len(p.outliers_by_col)}",
            f"Numeric columns: {n_numeric}  |  Categorical columns: {n_cat}",
        ]

        for a, b, v in p.top_correlations[:5]:
            strength = "Strong" if v >= 0.8 else "Moderate" if v >= 0.4 else "Weak"
            lines.append(f"Correlation {a} ↔ {b}: |r|={v:.2f} ({strength})")

        if p.sales_kpi:
            kpi = p.sales_kpi
            lines.append(
                f"{kpi.col} — total: {kpi.total:,.2f} | avg: {kpi.mean:,.2f} | peak: {kpi.peak:,.2f}"
            )

        if p.date_range:
            mn, mx, nd = p.date_range
            lines.append(f"Time coverage: {mn} → {mx} ({nd:,} unique dates)")

        return "=== DATA ANALYSIS REPORT ===\n\n" + "\n".join(f"• {l}" for l in lines)
    except Exception as e:
        return f"Report error: {e}"


@tool
def top_revenue_category(file_path: str = "") -> str:
    """Return the category with the highest total revenue/sales.
    Input: file path (optional)."""
    try:
        df = _get_df(file_path)
        cat_col = find_col(df, ["category"])
        rev_col = find_col(df, ["revenue", "sales", "weekly_sales", "amount"])
        if not cat_col or not rev_col:
            return "Required columns not found. Expected: category + revenue/sales/amount."
        top, val = top_by_column(df, cat_col, rev_col)
        return f"Top category: {top}  (total {rev_col}: {val:,.2f})"
    except Exception as e:
        return f"Error: {e}"


@tool
def top_revenue_region(file_path: str = "") -> str:
    """Return the region with the highest total revenue/sales.
    Input: file path (optional)."""
    try:
        df = _get_df(file_path)
        reg_col = find_col(df, ["region", "state", "country", "area"])
        rev_col = find_col(df, ["revenue", "sales", "weekly_sales", "amount"])
        if not reg_col or not rev_col:
            return "Required columns not found. Expected: region/state + revenue/sales."
        top, val = top_by_column(df, reg_col, rev_col)
        return f"Top region: {top}  (total {rev_col}: {val:,.2f})"
    except Exception as e:
        return f"Error: {e}"


@tool
def missing_value_summary(file_path: str = "") -> str:
    """Return total missing values and per-column missing counts.
    Input: file path (optional)."""
    try:
        df = _get_df(file_path)
        p = profile(df)
        if not p.missing_by_col:
            return "Total missing values: 0. Dataset is complete — no imputation needed."
        details = " | ".join(f"{c}={n}" for c, n in p.missing_by_col.items())
        return f"Total missing: {p.missing_total:,}. By column: {details}"
    except Exception as e:
        return f"Error: {e}"


@tool
def average_column_value(column_name: str, file_path: str = "") -> str:
    """Return the average value of a numeric column.
    Input: column_name (required), file_path (optional)."""
    try:
        df = _get_df(file_path)
        actual_col = find_col(df, [column_name])
        if not actual_col:
            return f"Column '{column_name}' not found. Available: {', '.join(df.columns)}"
        avg = column_average(df, actual_col)
        return f"Average {actual_col}: {avg:,.4f}"
    except Exception as e:
        return f"Error: {e}"


@tool
def executive_summary(file_path: str = "") -> str:
    """Return a concise executive summary with key KPIs and insights.
    Input: file path (optional)."""
    try:
        df = _get_df(file_path)
        p = profile(df)

        lines: list[str] = [
            f"Dataset: {p.rows:,} rows × {p.cols} columns",
            f"Data quality: {p.missing_total:,} missing cells ({p.missing_pct}%)",
            f"Duplicates: {p.duplicate_rows:,} rows ({p.duplicate_pct}%)",
            f"Outlier columns (IQR): {len(p.outliers_by_col)}",
        ]

        if p.date_range:
            mn, mx, nd = p.date_range
            lines.append(f"Time coverage: {mn} → {mx} ({nd:,} unique dates)")

        if p.sales_kpi:
            kpi = p.sales_kpi
            lines.append(
                f"{kpi.col}: total={kpi.total:,.2f} | avg={kpi.mean:,.2f} | peak={kpi.peak:,.2f}"
            )
            if kpi.top_group:
                store, val = kpi.top_group
                lines.append(f"Top group: {store}  ({kpi.col} = {val:,.2f})")
            if kpi.holiday_delta is not None:
                trend = "higher" if kpi.holiday_delta > 0 else "lower"
                lines.append(
                    f"Holiday effect: avg {kpi.col} is {abs(kpi.holiday_delta):,.2f} {trend} on holiday weeks"
                )

        if p.top_correlations:
            a, b, v = p.top_correlations[0]
            lines.append(f"Strongest correlation: {a} ↔ {b} (|r|={v:.2f})")

        # Pad with category frequency info if still short
        if len(lines) < 6:
            for cat, _ in p.schema:
                if df[cat].dtype == "object":
                    top_val = df[cat].value_counts(dropna=False)
                    if not top_val.empty:
                        lines.append(
                            f"Most frequent {cat}: '{top_val.index[0]}' ({int(top_val.iloc[0]):,} rows)"
                        )
                    if len(lines) >= 6:
                        break

        return "\n".join(f"• {l}" for l in lines)
    except Exception as e:
        return f"Error: {e}"