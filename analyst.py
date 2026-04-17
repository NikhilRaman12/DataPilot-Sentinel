"""
analyst.py — Pure deterministic data-analysis engine.

No LangChain / LLM dependencies — just pandas + numpy.
All public functions are stateless: they accept a DataFrame and return
structured Python objects.  This makes them trivially testable and reusable
from tools, UI, notebooks, or any other caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SalesKPI:
    col: str
    total: float
    mean: float
    peak: float
    top_group: Optional[tuple[str, float]]   # (group_label, total_sales)
    holiday_delta: Optional[float]           # avg_holiday − avg_non_holiday


@dataclass
class DataProfile:
    """Complete, reproducible profile of a DataFrame."""

    rows: int
    cols: int
    missing_total: int
    missing_pct: float

    # Schema  [(column_name, dtype_string), ...]
    schema: list[tuple[str, str]]

    # Per-column missing counts (only columns with > 0)
    missing_by_col: dict[str, int]

    # Duplicate row metrics
    duplicate_rows: int
    duplicate_pct: float

    # describe() on numeric columns (transposed for readability)
    numeric_stats: pd.DataFrame

    # Sorted descending by |r| — (col_a, col_b, r)
    top_correlations: list[tuple[str, str, float]]

    # (min_date_str, max_date_str, n_unique) or None
    date_range: Optional[tuple[str, str, int]]

    # Sales / revenue KPIs or None
    sales_kpi: Optional[SalesKPI]

    # Top category breakdown or None
    category_breakdown: Optional[pd.DataFrame]

    # Per-column outlier counts (IQR rule, numeric columns only, only cols with > 0)
    outliers_by_col: dict[str, int]


# ---------------------------------------------------------------------------
# Core API
# ---------------------------------------------------------------------------


def profile(df: pd.DataFrame) -> DataProfile:
    """Compute a complete DataProfile from any DataFrame."""
    rows, cols = df.shape
    missing_total = int(df.isnull().sum().sum())
    missing_pct = round(missing_total / max(df.size, 1) * 100, 2)

    schema = list(zip(df.columns.tolist(), df.dtypes.astype(str).tolist()))
    missing_by_col = {c: int(n) for c, n in df.isnull().sum().items() if n > 0}
    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = round(duplicate_rows / max(rows, 1) * 100, 2)

    numeric = df.select_dtypes(include=np.number)
    numeric_stats = numeric.describe().T if not numeric.empty else pd.DataFrame()
    outliers_by_col = _compute_outliers_iqr(numeric)

    top_correlations = _compute_correlations(numeric)
    date_range = _detect_date_range(df)
    sales_kpi = _compute_sales_kpi(df)
    category_breakdown = _compute_category_breakdown(df, sales_kpi)

    return DataProfile(
        rows=rows,
        cols=cols,
        missing_total=missing_total,
        missing_pct=missing_pct,
        schema=schema,
        missing_by_col=missing_by_col,
        duplicate_rows=duplicate_rows,
        duplicate_pct=duplicate_pct,
        numeric_stats=numeric_stats,
        top_correlations=top_correlations,
        date_range=date_range,
        sales_kpi=sales_kpi,
        category_breakdown=category_breakdown,
        outliers_by_col=outliers_by_col,
    )


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Return a preprocessed copy + audit summary.

    Steps:
    1) Add missing-value audit columns.
    2) Impute missing values (numeric median, categorical mode/Unknown).
    3) Drop exact duplicate rows.
    4) Cap numeric outliers using hybrid IQR + Z-score + robust MAD.
    """
    out = impute(df)

    before_rows = int(out.shape[0])
    out = out.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_rows - int(out.shape[0])

    outliers_capped = 0
    numeric_cols = out.select_dtypes(include=np.number).columns.tolist()
    for col in numeric_cols:
        if col.startswith("_"):
            continue

        s = pd.to_numeric(out[col], errors="coerce")
        lower, upper, mask = _hybrid_outlier_fence(s)
        if lower is None or upper is None:
            continue
        count = int(mask.sum())
        if count > 0:
            outliers_capped += count
            out[col] = s.clip(lower=lower, upper=upper)

    report: dict[str, int | float] = {
        "rows_in": int(df.shape[0]),
        "rows_out": int(out.shape[0]),
        "duplicates_removed": int(duplicates_removed),
        "outliers_capped": int(outliers_capped),
        "missing_cells_before": int(df.isnull().sum().sum()),
        "missing_cells_after": int(out.isnull().sum().sum()),
    }
    return out, report


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with missing values imputed + audit columns.

    Numeric columns  → filled with column median.
    Categorical cols → filled with column mode (or 'Unknown').
    Adds '_missing_count_per_row' and '_had_missing_values' columns.
    """
    out = df.copy()
    out["_missing_count_per_row"] = out.isnull().sum(axis=1)
    out["_had_missing_values"] = out["_missing_count_per_row"] > 0

    for col in out.select_dtypes(include=np.number).columns:
        if out[col].isnull().any():
            out[col] = out[col].fillna(out[col].median())

    for col in out.select_dtypes(exclude=np.number).columns:
        if col.startswith("_"):
            continue
        if out[col].isnull().any():
            mode = out[col].mode(dropna=True)
            out[col] = out[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")

    return out


def top_by_column(
    df: pd.DataFrame, group_col: str, value_col: str
) -> tuple[str, float]:
    """Return (top_group_label, total_value) for the group with the highest sum."""
    totals = (
        df.assign(_v=pd.to_numeric(df[value_col], errors="coerce"))
        .groupby(group_col, dropna=False)["_v"]
        .sum()
        .sort_values(ascending=False)
    )
    return str(totals.index[0]), round(float(totals.iloc[0]), 2)


def column_average(df: pd.DataFrame, col: str) -> float:
    """Return mean of a numeric column (coercing non-numeric values)."""
    return float(pd.to_numeric(df[col], errors="coerce").dropna().mean())


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Case-insensitive search for the first matching column name."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _compute_correlations(
    numeric: pd.DataFrame,
) -> list[tuple[str, str, float]]:
    if numeric.shape[1] < 2:
        return []
    corr = numeric.corr().abs()
    pairs = [
        (c1, c2, round(float(corr.loc[c1, c2]), 4))
        for i, c1 in enumerate(corr.columns)
        for c2 in corr.columns[i + 1 :]
        if pd.notna(corr.loc[c1, c2])
    ]
    return sorted(pairs, key=lambda x: x[2], reverse=True)


def _compute_outliers_iqr(numeric: pd.DataFrame) -> dict[str, int]:
    """Count outliers per numeric column using the 1.5×IQR rule."""
    outliers: dict[str, int] = {}
    for col in numeric.columns:
        s = pd.to_numeric(numeric[col], errors="coerce").dropna()
        if s.empty:
            continue
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n = int(((s < lower) | (s > upper)).sum())
        if n > 0:
            outliers[col] = n
    return outliers


def _hybrid_outlier_fence(
    s: pd.Series,
) -> tuple[float | None, float | None, pd.Series]:
    """Compute robust clipping fences from IQR, Z-score, and MAD methods."""
    s_num = pd.to_numeric(s, errors="coerce")
    valid = s_num.dropna()
    if valid.empty:
        return None, None, s_num.notna() & False

    q1 = valid.quantile(0.25)
    q3 = valid.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        iqr_lower, iqr_upper = valid.min(), valid.max()
    else:
        iqr_lower = q1 - 1.5 * iqr
        iqr_upper = q3 + 1.5 * iqr

    std = valid.std(ddof=0)
    if std == 0 or pd.isna(std):
        z_lower, z_upper = valid.min(), valid.max()
    else:
        mu = valid.mean()
        z_lower = mu - 3.0 * std
        z_upper = mu + 3.0 * std

    med = valid.median()
    mad = (valid - med).abs().median()
    if mad == 0 or pd.isna(mad):
        mad_lower, mad_upper = valid.min(), valid.max()
    else:
        # 3.5 robust-z threshold translated to value space.
        delta = 3.5 * mad / 0.6745
        mad_lower = med - delta
        mad_upper = med + delta

    lower = float(max(iqr_lower, z_lower, mad_lower))
    upper = float(min(iqr_upper, z_upper, mad_upper))
    if lower >= upper:
        lower = float(valid.min())
        upper = float(valid.max())

    mask = (s_num < lower) | (s_num > upper)
    return lower, upper, mask.fillna(False)


def _detect_date_range(df: pd.DataFrame) -> Optional[tuple[str, str, int]]:
    date_cols = [c for c in df.columns if "date" in c.lower()]
    if not date_cols:
        return None
    parsed = pd.to_datetime(df[date_cols[0]], errors="coerce", dayfirst=True).dropna()
    if parsed.empty:
        return None
    return str(parsed.min().date()), str(parsed.max().date()), int(parsed.nunique())


def _compute_sales_kpi(df: pd.DataFrame) -> Optional[SalesKPI]:
    sales_col = find_col(df, ["weekly_sales", "sales", "revenue", "amount"])
    if not sales_col:
        return None

    s = pd.to_numeric(df[sales_col], errors="coerce").dropna()
    if s.empty:
        return None

    # Top group (store preferred, then any categorical column)
    top_group: Optional[tuple[str, float]] = None
    group_col = find_col(df, ["store", "region", "category", "department"])
    if group_col:
        grp = (
            df.assign(_s=pd.to_numeric(df[sales_col], errors="coerce"))
            .groupby(group_col, dropna=False)["_s"]
            .sum()
        )
        top_group = (str(grp.idxmax()), round(float(grp.max()), 2))

    # Holiday impact (flag column with 0/1 values)
    holiday_delta: Optional[float] = None
    holiday_col = find_col(df, ["holiday_flag", "is_holiday", "holiday"])
    if holiday_col:
        hgrp = (
            df.assign(_s=pd.to_numeric(df[sales_col], errors="coerce"))
            .groupby(holiday_col, dropna=False)["_s"]
            .mean()
        )
        if {0, 1}.issubset(set(hgrp.index)):
            holiday_delta = round(float(hgrp.loc[1] - hgrp.loc[0]), 2)

    return SalesKPI(
        col=sales_col,
        total=round(float(s.sum()), 2),
        mean=round(float(s.mean()), 2),
        peak=round(float(s.max()), 2),
        top_group=top_group,
        holiday_delta=holiday_delta,
    )


def _compute_category_breakdown(
    df: pd.DataFrame, kpi: Optional[SalesKPI]
) -> Optional[pd.DataFrame]:
    if kpi is None:
        return None
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    if not cat_cols:
        return None

    rows = []
    for cat in cat_cols[:3]:
        grp = (
            df.assign(_s=pd.to_numeric(df[kpi.col], errors="coerce"))
            .groupby(cat, dropna=False)["_s"]
            .sum()
            .sort_values(ascending=False)
        )
        if not grp.empty:
            rows.append(
                {
                    "Category Column": cat,
                    "Top Value": str(grp.index[0]),
                    f"Total {kpi.col}": round(float(grp.iloc[0]), 2),
                }
            )

    return pd.DataFrame(rows) if rows else None
