"""
ui.py — Gradio markdown rendering helpers.

All functions are pure: they accept a DataProfile (or DataFrame) and return
a formatted markdown string.  Zero I/O, zero LLM calls, trivially testable.
"""

from __future__ import annotations

import pandas as pd

from analyst import DataProfile
from trust import Certification, CorrelationEvidence


# ---------------------------------------------------------------------------
# Low-level primitive
# ---------------------------------------------------------------------------


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    """Build a GitHub-flavoured markdown table from headers + row lists."""
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)
    return f"{head}\n{sep}\n{body}" if rows else f"{head}\n{sep}\n| — |"


# ---------------------------------------------------------------------------
# Panel builders
# ---------------------------------------------------------------------------


def build_load_panel(p: DataProfile, filename: str, job_id: str) -> str:
    """Markdown for the Dataset Profile + Schema panel."""
    profile_rows = [
        ["Job ID", job_id],
        ["File", filename],
        ["Rows", f"{p.rows:,}"],
        ["Columns", str(p.cols)],
        ["Missing Cells", f"{p.missing_total:,}"],
        ["Missing %", f"{p.missing_pct}%"],
    ]
    schema_rows = [[col, dtype] for col, dtype in p.schema]

    return (
        "### Dataset Profile\n\n"
        + md_table(["Field", "Value"], profile_rows)
        + "\n\n### Schema\n\n"
        + md_table(["Column", "Dtype"], schema_rows)
    )


def build_eda_panel(p: DataProfile) -> str:
    """Markdown for the EDA Summary panel."""
    # Missing values table
    missing_rows = (
        [[col, str(n)] for col, n in p.missing_by_col.items()]
        or [["(no missing values)", "0"]]
    )

    duplicate_rows = [["Duplicate rows", f"{p.duplicate_rows:,}"], ["Duplicate %", f"{p.duplicate_pct}%"]]

    outlier_rows = (
        [[col, str(n)] for col, n in p.outliers_by_col.items()]
        or [["(none by IQR rule)", "0"]]
    )

    # Numeric statistics table
    stats_rows: list[list[str]] = []
    if not p.numeric_stats.empty:
        for col, row in p.numeric_stats.iterrows():
            stats_rows.append(
                [
                    str(col),
                    f"{row.get('mean', float('nan')):.2f}",
                    f"{row.get('std', float('nan')):.2f}",
                    f"{row.get('min', float('nan')):.2f}",
                    f"{row.get('max', float('nan')):.2f}",
                ]
            )

    # Top correlations (inline bullets — more readable than a wide table)
    if p.top_correlations:
        corr_lines = "\n".join(
            f"- **{a}** ↔ **{b}**: |r| = {v:.2f}"
            for a, b, v in p.top_correlations[:6]
        )
    else:
        corr_lines = "- Not enough numeric columns for correlation."

    return (
        "### Missing Values\n\n"
        + md_table(["Column", "Missing Count"], missing_rows)
        + "\n\n### Duplicates\n\n"
        + md_table(["Metric", "Value"], duplicate_rows)
        + "\n\n### Outliers (IQR Rule)\n\n"
        + md_table(["Column", "Outlier Count"], outlier_rows)
        + "\n\n### Numeric Statistics\n\n"
        + md_table(["Column", "Mean", "Std", "Min", "Max"], stats_rows)
        + "\n\n### Top Correlations\n\n"
        + corr_lines
    )


def build_report_panel(
    df: pd.DataFrame,
    p: DataProfile,
    sig_corr: list[CorrelationEvidence] | None = None,
) -> str:
    """Markdown for the Insights Report panel."""
    # Overview table
    n_numeric = sum(1 for _, t in p.schema if any(k in t for k in ("float", "int")))
    n_cat = sum(1 for _, t in p.schema if "object" in t)
    overview_rows = [
        ["Rows", f"{p.rows:,}"],
        ["Columns", str(p.cols)],
        ["Numeric columns", str(n_numeric)],
        ["Categorical columns", str(n_cat)],
        ["Missing cells", f"{p.missing_total:,}"],
        ["Missing %", f"{p.missing_pct}%"],
    ]

    # Column statistics table
    col_rows: list[list[str]] = []
    numeric = df.select_dtypes(include="number")
    for col, dtype in p.schema:
        n_miss = p.missing_by_col.get(col, 0)
        if col in numeric.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            col_rows.append(
                [col, dtype, f"{s.min():.2f}", f"{s.max():.2f}", f"{s.mean():.2f}", f"{s.std():.2f}", str(n_miss)]
            )
        else:
            n_uniq = df[col].nunique(dropna=True)
            col_rows.append([col, dtype, "—", "—", f"{n_uniq} unique", "—", str(n_miss)])

    # Correlation pairs table
    corr_rows: list[list[str]] = []
    for a, b, v in p.top_correlations[:10]:
        strength = "Strong" if v >= 0.8 else "Moderate" if v >= 0.4 else "Weak"
        corr_rows.append([a, b, f"{v:.4f}", strength])

    parts = [
        "### Insights Report",
        "",
        "**Dataset Overview**",
        "",
        md_table(["Metric", "Value"], overview_rows),
        "",
        "**Column Statistics**",
        "",
        md_table(["Column", "Dtype", "Min", "Max", "Mean / Unique", "Std", "Missing"], col_rows),
    ]
    if corr_rows:
        parts += [
            "",
            "**Correlation Pairs**",
            "",
            md_table(["Column A", "Column B", "|r|", "Strength"], corr_rows),
        ]

    if sig_corr:
        sig_rows = [
            [x.col_a, x.col_b, f"{x.r:.4f}", f"{x.p_value:.3e}", f"{x.p_adj:.3e}"]
            for x in sig_corr[:10]
        ]
        parts += [
            "",
            "**Statistically Significant Correlations (FDR-corrected)**",
            "",
            md_table(["Column A", "Column B", "r", "p-value", "adjusted p-value"], sig_rows),
        ]

    return "\n".join(parts)


def build_summary_panel(p: DataProfile, cert: Certification | None = None) -> str:
    """Markdown for the Executive Summary panel."""
    bullets: list[str] = [
        f"- **Dataset size:** {p.rows:,} rows × {p.cols} columns",
        f"- **Data quality:** {p.missing_total:,} missing cells ({p.missing_pct}% of all values)",
    ]

    if p.date_range:
        mn, mx, nd = p.date_range
        bullets.append(f"- **Time coverage:** {mn} → {mx}  ({nd:,} unique dates)")

    if p.sales_kpi:
        kpi = p.sales_kpi
        bullets.append(
            f"- **{kpi.col} performance:** "
            f"total = {kpi.total:,.2f} | avg = {kpi.mean:,.2f} | peak = {kpi.peak:,.2f}"
        )
        if kpi.top_group:
            label, val = kpi.top_group
            bullets.append(f"- **Top group:** {label}  (total {kpi.col} = {val:,.2f})")
        if kpi.holiday_delta is not None:
            trend = "higher" if kpi.holiday_delta > 0 else "lower"
            bullets.append(
                f"- **Holiday effect:** avg {kpi.col} is {abs(kpi.holiday_delta):,.2f} {trend} on holiday weeks"
            )

    if p.top_correlations:
        a, b, v = p.top_correlations[0]
        bullets.append(f"- **Strongest correlation:** {a} ↔ {b}  (|r| = {v:.2f})")

    if cert is not None:
        bullets.append(f"- **Reliability verdict:** {cert.verdict} ({cert.confidence} confidence)")
        bullets.append(f"- **Quality score:** {cert.quality_score}/100")
        bullets.append(f"- **Auto-block status:** {'Blocked' if cert.blocked else 'Allowed'}")
        failed = [g for g in cert.gates if not g.passed]
        if failed:
            bullets.append("- **Gate alerts:** " + "; ".join([f"{g.name}: {g.message}" for g in failed[:3]]))

    parts = ["### Executive Summary", "", "\n".join(bullets)]

    if p.category_breakdown is not None and not p.category_breakdown.empty:
        cat_rows = [
            [str(r["Category Column"]), str(r["Top Value"]), f"{float(r.iloc[-1]):,.2f}"]
            for _, r in p.category_breakdown.iterrows()
        ]
        headers = list(p.category_breakdown.columns)
        parts += ["", "**Category Breakdown**", "", md_table(headers, cat_rows)]

    return "\n".join(parts)
