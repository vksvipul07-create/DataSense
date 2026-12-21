"""
intelligence.py — Business Intelligence Engine
Uses data-driven profiling (not keyword matching) to understand
what a dataset is about and produce plain-English business insights.
Works for any dataset in any domain.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def _fmt(val) -> str:
    if val is None:
        return "N/A"
    try:
        val = float(val)
    except (TypeError, ValueError):
        return str(val)
    if np.isnan(val):
        return "N/A"
    if val == 0:
        return "0"
    neg = val < 0
    v = abs(val)
    if v >= 1e7:
        s = f"{v/1e7:.2f} Cr"
    elif v >= 1e5:
        s = f"{v/1e5:.2f} L"
    elif v >= 1e3:
        s = f"{v:,.0f}"
    elif v == int(v):
        s = f"{int(v):,}"
    else:
        s = f"{v:.2f}"
    return f"-{s}" if neg else s


def _pct_chg(new, old) -> str:
    if old == 0:
        return "N/A"
    chg = (new - old) / abs(old) * 100
    sign = "+" if chg >= 0 else ""
    return f"{sign}{chg:.1f}%"


def run_business_intelligence(df: pd.DataFrame, profile: dict) -> dict:
    """
    Master analysis function. Accepts a profiled dataframe.
    Returns: headline, findings list, recommendations list, detected_columns summary.
    """
    findings = []
    recommendations = []

    main_metric = profile.get("main_metric")
    dims = profile.get("dimensions", [])
    date_col = profile.get("date_col")
    domain = profile.get("domain_hint", "generic")

    dims = [d for d in dims if d in df.columns]

    if not main_metric or main_metric not in df.columns:
        return {
            "headline": f"Dataset with {len(df):,} records loaded. No clear numeric metric detected for analysis.",
            "findings": ["Upload a dataset with numeric columns to see business insights."],
            "recommendations": [],
            "detected_columns": [],
        }

    metric_label = str(main_metric).replace("_", " ").title()
    metric_total = float(df[main_metric].sum())
    metric_avg = float(df[main_metric].mean())

    # ── Headline ───────────────────────────────────────────────────────────────
    headline_parts = [f"Dataset covers {_fmt(metric_total)} in total {metric_label} across {len(df):,} records."]
    if dims:
        try:
            g = df.groupby(dims[0])[main_metric].sum().sort_values(ascending=False)
            top_name = g.index[0]
            top_pct = g.iloc[0] / metric_total * 100
            headline_parts.append(f"Leading {str(dims[0]).replace('_',' ').title()}: '{top_name}' ({top_pct:.0f}% of total).")
        except Exception:
            pass
    headline = " ".join(headline_parts)

    # ── Finding 1: Overall metric summary ─────────────────────────────────────
    findings.append(
        f"Total {metric_label} is {_fmt(metric_total)} across {len(df):,} records, "
        f"averaging {_fmt(metric_avg)} per record."
    )

    # ── Finding 2–N: Top/bottom by each dimension ──────────────────────────────
    for dim in dims[:5]:
        try:
            if df[dim].nunique() < 2:
                continue
            grouped = df.groupby(dim)[main_metric].sum().sort_values(ascending=False)
            total = float(grouped.sum())
            if total == 0:
                continue
            top_name = grouped.index[0]
            top_val = float(grouped.iloc[0])
            top_pct = top_val / total * 100
            bottom_name = grouped.index[-1]
            bottom_val = float(grouped.iloc[-1])
            dim_label = str(dim).replace("_", " ").title()

            findings.append(
                f"Top {dim_label}: '{top_name}' — {_fmt(top_val)} ({top_pct:.0f}% of total). "
                f"Bottom: '{bottom_name}' — {_fmt(bottom_val)}."
            )

            # 80/20 insight
            if len(grouped) >= 5:
                cumsum = grouped.cumsum()
                top_80_count = int((cumsum <= total * 0.8).sum()) + 1
                top_80_pct = float(grouped.head(top_80_count).sum()) / total * 100
                findings.append(
                    f"80/20 — {dim_label}: {top_80_count} out of {len(grouped)} "
                    f"{'account' if top_80_count == 1 else 'combined account'} for {top_80_pct:.0f}% of {metric_label}."
                )

            # Gap between top and bottom
            gap = top_val - bottom_val
            gap_pct = gap / abs(bottom_val) * 100 if bottom_val != 0 else 0
            if gap_pct > 50:
                recommendations.append(
                    f"[HIGH] '{top_name}' outperforms '{bottom_name}' in {dim_label} by {gap_pct:.0f}%. "
                    f"Investigate what drives '{top_name}' and apply those learnings to underperformers."
                )

        except Exception:
            continue

    # ── Time trend ─────────────────────────────────────────────────────────────
    if date_col and date_col in df.columns:
        try:
            df_t = df[[date_col, main_metric]].copy()
            df_t[date_col] = pd.to_datetime(df_t[date_col], errors="coerce")
            df_t = df_t.dropna()
            df_t["_p"] = df_t[date_col].dt.to_period("M")
            monthly = df_t.groupby("_p")[main_metric].sum().sort_index()

            if len(monthly) >= 2:
                best_period = str(monthly.idxmax())
                worst_period = str(monthly.idxmin())
                best_val = float(monthly.max())
                worst_val = float(monthly.min())
                latest = float(monthly.iloc[-1])
                prev = float(monthly.iloc[-2])
                mom = _pct_chg(latest, prev)

                findings.append(
                    f"Best month: {best_period} with {_fmt(best_val)} in {metric_label}. "
                    f"Weakest month: {worst_period} with {_fmt(worst_val)}."
                )
                findings.append(
                    f"Most recent period ({monthly.index[-1]}): {_fmt(latest)} — "
                    f"{mom} vs previous period."
                )

                # Overall trend direction
                first_val = float(monthly.iloc[0])
                overall_chg = (latest - first_val) / abs(first_val) * 100 if first_val != 0 else 0
                direction = "growing" if overall_chg >= 0 else "declining"
                findings.append(
                    f"{metric_label} is overall {direction} ({_pct_chg(latest, first_val)}) "
                    f"from {monthly.index[0]} to {monthly.index[-1]}."
                )

                # Last 3 months trend
                if len(monthly) >= 3:
                    last3 = monthly.iloc[-3:].values
                    if last3[-1] < last3[0]:
                        recommendations.append(
                            f"[HIGH] {metric_label} has declined over the last 3 periods "
                            f"({_fmt(last3[0])} → {_fmt(last3[-1])}). Investigate root cause immediately."
                        )
                    else:
                        recommendations.append(
                            f"[MEDIUM] {metric_label} is on an upward trend over the last 3 periods. "
                            f"Set a formal monthly target to sustain momentum."
                        )

                # Period-over-period growth by dimension
                if dims and len(monthly) >= 2:
                    p1, p2 = monthly.index[-2], monthly.index[-1]
                    for dim in dims[:2]:
                        try:
                            g1 = df_t[df_t["_p"] == p1].merge(
                                df[[dim, main_metric]], left_index=True, right_index=True, how='left'
                            ) if False else df[df_t["_p"].values == p1].groupby(dim)[main_metric].sum()

                            df_m = df.copy()
                            df_m["_p"] = df_t["_p"].values if len(df_t) == len(df) else None
                            if df_m["_p"].isna().all():
                                break

                            g1 = df_m[df_m["_p"] == p1].groupby(dim)[main_metric].sum()
                            g2 = df_m[df_m["_p"] == p2].groupby(dim)[main_metric].sum()
                            common = g1.index.intersection(g2.index)
                            if len(common) < 2:
                                continue
                            changes = ((g2[common] - g1[common]) / g1[common].abs() * 100).sort_values(ascending=False)
                            top_grower = changes.index[0]
                            top_growth = changes.iloc[0]
                            dim_label = str(dim).replace("_", " ").title()
                            if abs(top_growth) > 10:
                                findings.append(
                                    f"Fastest growing {dim_label} ({p1}→{p2}): '{top_grower}' "
                                    f"({top_growth:+.1f}% change in {metric_label})."
                                )
                            if len(changes) >= 2 and changes.iloc[-1] < -10:
                                decliner = changes.index[-1]
                                decline = changes.iloc[-1]
                                findings.append(
                                    f"Biggest decline in {dim_label}: '{decliner}' "
                                    f"({decline:+.1f}% — needs attention)."
                                )
                        except Exception:
                            continue

        except Exception:
            pass

    # ── Target vs Actual ──────────────────────────────────────────────────────
    target_col = None
    for col in df.select_dtypes(include=[np.number]).columns:
        if any(w in str(col).lower() for w in ['target', 'budget', 'goal', 'quota', 'plan', 'forecast']):
            target_col = col
            break

    if target_col and target_col != main_metric:
        try:
            paired = df[[main_metric, target_col]].dropna()
            total_actual = float(paired[main_metric].sum())
            total_target = float(paired[target_col].sum())
            if total_target > 0:
                achievement = total_actual / total_target * 100
                above = int((paired[main_metric] >= paired[target_col]).sum())
                above_pct = above / len(paired) * 100

                findings.append(
                    f"Target achievement: {achievement:.0f}% — "
                    f"{_fmt(total_actual)} actual vs {_fmt(total_target)} target."
                )
                findings.append(
                    f"{above_pct:.0f}% of records ({above:,} of {len(paired):,}) met or exceeded their target."
                )

                gap = total_target - total_actual
                if gap > 0:
                    recommendations.append(
                        f"[HIGH] {_fmt(gap)} gap remains between target and actual {metric_label}. "
                        f"Identify which segments are falling short and build a recovery plan."
                    )
        except Exception:
            pass

    # ── Secondary metric insights ──────────────────────────────────────────────
    for sec_metric in profile.get("secondary_metrics", [])[:2]:
        if sec_metric in df.columns:
            try:
                sec_total = float(df[sec_metric].sum())
                sec_label = str(sec_metric).replace("_", " ").title()
                findings.append(f"Total {sec_label}: {_fmt(sec_total)} across {len(df):,} records.")
            except Exception:
                pass

    # ── Concentration risk ─────────────────────────────────────────────────────
    for dim in dims[:2]:
        try:
            grouped = df.groupby(dim)[main_metric].sum().sort_values(ascending=False)
            top_pct = float(grouped.iloc[0]) / float(grouped.sum()) * 100
            dim_label = str(dim).replace("_", " ").title()
            if top_pct > 60:
                recommendations.append(
                    f"[MEDIUM] One {dim_label} ('{grouped.index[0]}') accounts for {top_pct:.0f}% of "
                    f"{metric_label}. This concentration is a risk — a strategy to diversify would improve resilience."
                )
        except Exception:
            continue

    # ── Default recommendations if none generated ──────────────────────────────
    if not recommendations:
        recommendations = [
            f"[MEDIUM] Set up regular monthly tracking of {metric_label} to monitor performance trends.",
            f"[LOW] Compare these results against external benchmarks or historical targets to assess performance.",
        ]

    # ── Detected columns summary ───────────────────────────────────────────────
    detected = []
    if main_metric:
        detected.append(f"Main Metric: {main_metric}")
    for sec in profile.get("secondary_metrics", [])[:2]:
        detected.append(f"Secondary Metric: {sec}")
    if date_col:
        detected.append(f"Time Column: {date_col}")
    for dim in dims[:5]:
        detected.append(f"Dimension: {dim}")
    if target_col:
        detected.append(f"Target Column: {target_col}")

    return {
        "headline": headline,
        "findings": findings,
        "recommendations": recommendations,
        "detected_columns": detected,
        "roles": profile,  # Keep for compatibility with chat engine
    }
