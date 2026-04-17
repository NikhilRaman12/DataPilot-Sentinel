"""
trust.py — Reliability, evidence, and gate-based certification.

This module adds enterprise-grade trust controls:
1) statistically adjusted significance (Benjamini-Hochberg FDR),
2) evidence ledger entries for major claims,
3) hard readiness gates with a final certification verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from analyst import DataProfile


@dataclass
class CorrelationEvidence:
    col_a: str
    col_b: str
    r: float
    p_value: float
    p_adj: float
    significant: bool


@dataclass
class GateResult:
    name: str
    passed: bool
    severity: str
    message: str


@dataclass
class Certification:
    verdict: str
    confidence: str
    quality_score: int
    blocked: bool
    gates: list[GateResult]


@dataclass
class ContractValidation:
    profile_type: str
    passed: bool
    missing_required: list[str]


def compute_significant_correlations(
    df: pd.DataFrame,
    alpha: float = 0.05,
    min_abs_r: float = 0.3,
) -> list[CorrelationEvidence]:
    """Compute Pearson correlations with FDR-adjusted p-values.

    Returns only statistically significant pairs with |r| >= min_abs_r.
    """
    num = df.select_dtypes(include=np.number)
    cols = list(num.columns)
    if len(cols) < 2:
        return []

    pairs: list[tuple[str, str, float, float]] = []
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1 :]:
            sub = num[[c1, c2]].dropna()
            if len(sub) < 10:
                continue
            r, p = pearsonr(sub[c1], sub[c2])
            if np.isnan(r) or np.isnan(p):
                continue
            pairs.append((c1, c2, float(r), float(p)))

    if not pairs:
        return []

    pvals = [p for _, _, _, p in pairs]
    p_adj = _benjamini_hochberg(pvals)

    out: list[CorrelationEvidence] = []
    for (c1, c2, r, p), q in zip(pairs, p_adj):
        sig = (abs(r) >= min_abs_r) and (q < alpha)
        if sig:
            out.append(
                CorrelationEvidence(
                    col_a=c1,
                    col_b=c2,
                    r=round(r, 4),
                    p_value=round(p, 8),
                    p_adj=round(q, 8),
                    significant=True,
                )
            )

    return sorted(out, key=lambda x: abs(x.r), reverse=True)


def build_evidence_ledger(
    p: DataProfile,
    sig_corr: list[CorrelationEvidence],
    outlier_diag: dict[str, dict[str, int]] | None = None,
    cert: Certification | None = None,
) -> list[dict]:
    """Create evidence records that back each major claim."""
    ledger: list[dict] = []

    ledger.append(
        {
            "claim": "dataset_shape",
            "metric": "rows_cols",
            "value": {"rows": p.rows, "cols": p.cols},
            "confidence": "high",
        }
    )
    ledger.append(
        {
            "claim": "missingness",
            "metric": "missing_pct",
            "value": p.missing_pct,
            "confidence": "high",
        }
    )

    if p.sales_kpi:
        ledger.append(
            {
                "claim": "sales_kpi",
                "metric": p.sales_kpi.col,
                "value": {
                    "total": p.sales_kpi.total,
                    "mean": p.sales_kpi.mean,
                    "peak": p.sales_kpi.peak,
                },
                "confidence": "high",
            }
        )

    if sig_corr:
        top = sig_corr[0]
        ledger.append(
            {
                "claim": "top_significant_correlation",
                "metric": f"{top.col_a}<->{top.col_b}",
                "value": {"r": top.r, "p": top.p_value, "p_adj": top.p_adj},
                "confidence": "high" if abs(top.r) >= 0.6 else "medium",
            }
        )

    if outlier_diag:
        ledger.append(
            {
                "claim": "outlier_diagnostics",
                "metric": "hybrid_iqr_zscore_mad",
                "value": outlier_diag,
                "confidence": "medium",
            }
        )

    if cert is not None:
        ledger.append(
            {
                "claim": "quality_score",
                "metric": "deterministic_gate_score",
                "value": {
                    "quality_score": cert.quality_score,
                    "blocked": cert.blocked,
                    "verdict": cert.verdict,
                },
                "confidence": cert.confidence,
            }
        )

    return ledger


def certify_dataset(
    df: pd.DataFrame,
    p: DataProfile,
    sig_corr: list[CorrelationEvidence],
) -> Certification:
    """Gate-based trust certification for EDA readiness."""
    gates: list[GateResult] = []

    # Gate 0: schema contract
    contract = validate_dataset_contract(df)
    gates.append(
        GateResult(
            name="schema_contract",
            passed=contract.passed,
            severity="critical",
            message=(
                f"Profile={contract.profile_type}. "
                + ("Contract satisfied." if contract.passed else f"Missing required columns: {', '.join(contract.missing_required)}")
            ),
        )
    )

    # Gate 1: sample sufficiency
    sufficient_rows = p.rows >= 100
    gates.append(
        GateResult(
            name="sample_sufficiency",
            passed=sufficient_rows,
            severity="critical",
            message=(
                f"Rows={p.rows}. {'Sufficient sample size.' if sufficient_rows else 'Too few rows for stable inference.'}"
            ),
        )
    )

    # Gate 2: missingness
    acceptable_missing = p.missing_pct <= 30
    gates.append(
        GateResult(
            name="missingness",
            passed=acceptable_missing,
            severity="critical" if p.missing_pct > 50 else "high",
            message=(
                f"Missing={p.missing_pct}%. "
                f"{'Within threshold.' if acceptable_missing else 'High missingness may bias analysis.'}"
            ),
        )
    )

    # Gate 3: duplicates
    dup_pct = round(float(df.duplicated().mean() * 100), 2)
    low_duplicates = dup_pct <= 20
    gates.append(
        GateResult(
            name="duplicates",
            passed=low_duplicates,
            severity="medium",
            message=(
                f"Duplicates={dup_pct}%. "
                f"{'Acceptable.' if low_duplicates else 'High duplication can distort KPIs.'}"
            ),
        )
    )

    # Gate 4: statistical signal
    has_signal = len(sig_corr) > 0
    gates.append(
        GateResult(
            name="statistical_signal",
            passed=has_signal,
            severity="low",
            message=(
                "Significant correlations found after FDR correction."
                if has_signal
                else "No robust significant correlations detected after FDR correction."
            ),
        )
    )

    # Gate 5: consistency checks
    consistency_issues = _consistency_issues(df)
    consistency_ok = len(consistency_issues) == 0
    gates.append(
        GateResult(
            name="consistency",
            passed=consistency_ok,
            severity="high",
            message=(
                "No consistency violations detected."
                if consistency_ok
                else f"Consistency issues: {', '.join(consistency_issues[:5])}"
            ),
        )
    )

    # Gate 6: distribution stability / drift proxy
    drift_score = _distribution_drift_proxy(df)
    drift_ok = drift_score <= 0.35
    gates.append(
        GateResult(
            name="distribution_stability",
            passed=drift_ok,
            severity="medium",
            message=(
                f"Drift proxy={drift_score:.2f}. "
                + ("Stable numeric distributions." if drift_ok else "Potential distribution instability detected.")
            ),
        )
    )

    critical_failed = any((not g.passed) and g.severity == "critical" for g in gates)
    total_failed = sum(1 for g in gates if not g.passed)

    quality_score = _compute_quality_score(gates)
    blocked = critical_failed or quality_score < 70

    if blocked:
        verdict = "NOT_READY"
        confidence = "low"
    elif total_failed >= 2 or quality_score < 85:
        verdict = "CONDITIONALLY_READY"
        confidence = "medium"
    else:
        verdict = "READY"
        confidence = "high"

    return Certification(
        verdict=verdict,
        confidence=confidence,
        quality_score=quality_score,
        blocked=blocked,
        gates=gates,
    )


def validate_dataset_contract(df: pd.DataFrame) -> ContractValidation:
    """Validate schema against lightweight dataset contracts.

    Contracts are profile-based and intentionally permissive to support
    heterogeneous business datasets while still enforcing minimum rigor.
    """
    profile_type = infer_profile_type(df)
    lower_cols = {c.lower() for c in df.columns}

    contract_map: dict[str, list[list[str]]] = {
        "sales": [["region"], ["category"], ["revenue", "sales", "amount"]],
        "timeseries": [["date"], ["value", "sales", "revenue", "amount"]],
        "generic": [["id", "order_id", "record_id"], ["value", "amount", "revenue", "sales"]],
    }

    groups = contract_map.get(profile_type, contract_map["generic"])
    missing_required: list[str] = []
    for alternatives in groups:
        if not any(a in lower_cols for a in alternatives):
            missing_required.append("/".join(alternatives))

    return ContractValidation(
        profile_type=profile_type,
        passed=len(missing_required) == 0,
        missing_required=missing_required,
    )


def infer_profile_type(df: pd.DataFrame) -> str:
    """Infer a coarse dataset profile from column names."""
    lower_cols = {c.lower() for c in df.columns}
    has_sales = any(c in lower_cols for c in ["revenue", "sales", "amount"])
    has_cat = any(c in lower_cols for c in ["category", "region", "store", "department"])
    has_date = any("date" in c for c in lower_cols)

    if has_sales and has_cat:
        return "sales"
    if has_date:
        return "timeseries"
    return "generic"


def compute_outlier_diagnostics(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Return per-column outlier counts for IQR, Z-score, and robust MAD."""
    num = df.select_dtypes(include=np.number)
    diagnostics: dict[str, dict[str, int]] = {}

    for col in num.columns:
        s = pd.to_numeric(num[col], errors="coerce").dropna()
        if s.empty:
            continue

        # IQR
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            n_iqr = 0
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            n_iqr = int(((s < lower) | (s > upper)).sum())

        # Z-score
        std = s.std(ddof=0)
        if std == 0 or pd.isna(std):
            n_z = 0
        else:
            z = (s - s.mean()) / std
            n_z = int((z.abs() > 3.0).sum())

        # MAD
        med = s.median()
        mad = (s - med).abs().median()
        if mad == 0 or pd.isna(mad):
            n_mad = 0
        else:
            robust_z = 0.6745 * (s - med) / mad
            n_mad = int((robust_z.abs() > 3.5).sum())

        if n_iqr or n_z or n_mad:
            diagnostics[col] = {"iqr": n_iqr, "zscore": n_z, "mad": n_mad}

    return diagnostics


def _consistency_issues(df: pd.DataFrame) -> list[str]:
    """Detect common business-rule consistency violations."""
    issues: list[str] = []
    lower_map = {c.lower(): c for c in df.columns}

    def _numeric(col_name: str) -> pd.Series | None:
        actual = lower_map.get(col_name)
        if not actual:
            return None
        return pd.to_numeric(df[actual], errors="coerce")

    quantity = _numeric("quantity")
    if quantity is not None and int((quantity < 0).fillna(False).sum()) > 0:
        issues.append("quantity<0")

    price = _numeric("unit_price")
    if price is not None and int((price < 0).fillna(False).sum()) > 0:
        issues.append("unit_price<0")

    discount = _numeric("discount")
    if discount is not None and int(((discount < 0) | (discount > 1)).fillna(False).sum()) > 0:
        issues.append("discount_outside_0_1")

    rating = _numeric("rating")
    if rating is not None and int(((rating < 0) | (rating > 5)).fillna(False).sum()) > 0:
        issues.append("rating_outside_0_5")

    # Revenue consistency: revenue ≈ quantity * unit_price * (1-discount)
    revenue = _numeric("revenue")
    if quantity is not None and price is not None and discount is not None and revenue is not None:
        expected = quantity * price * (1 - discount)
        valid = expected.notna() & revenue.notna() & (expected.abs() > 1e-9)
        if int(valid.sum()) >= 10:
            rel_err = ((revenue[valid] - expected[valid]).abs() / expected[valid].abs()).fillna(0)
            if float((rel_err > 0.15).mean()) > 0.25:
                issues.append("revenue_formula_mismatch")

    return issues


def _distribution_drift_proxy(df: pd.DataFrame) -> float:
    """Estimate instability as average disagreement between outlier detectors.

    This is a baseline-free drift proxy for single-snapshot datasets.
    """
    diagnostics = compute_outlier_diagnostics(df)
    if not diagnostics:
        return 0.0

    vals: list[float] = []
    for stats in diagnostics.values():
        arr = np.array([stats["iqr"], stats["zscore"], stats["mad"]], dtype=float)
        mx = max(float(arr.max()), 1.0)
        spread = float(arr.max() - arr.min()) / mx
        vals.append(spread)
    return float(np.mean(vals)) if vals else 0.0


def _compute_quality_score(gates: list[GateResult]) -> int:
    """Deterministic 0-100 score derived from failed gate severities."""
    penalties = {"critical": 30, "high": 18, "medium": 10, "low": 5}
    score = 100
    for g in gates:
        if not g.passed:
            score -= penalties.get(g.severity, 8)
    return int(max(0, min(100, score)))


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    ranked = np.array(p_values, dtype=float)[order]

    q = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * m / rank
        prev = min(prev, val)
        q[i] = min(prev, 1.0)

    out = np.empty(m, dtype=float)
    out[order] = q
    return out.tolist()
