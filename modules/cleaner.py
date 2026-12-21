"""
cleaner.py — Deep data cleaning after ingestion
Handles: duplicates, outliers flagging, type correction, imputation, standardisation
Returns cleaned DataFrame + a cleaning report (what was done and why)
"""

import pandas as pd
import numpy as np
from scipy import stats
from datetime import datetime


def clean(df: pd.DataFrame) -> dict:
    """
    Full cleaning pipeline.
    Returns:
        {
            "df": pd.DataFrame (cleaned),
            "report": [str]  (list of human-readable cleaning actions taken)
        }
    """
    report = []
    df = df.copy()
    original_rows = len(df)
    original_cols = len(df.columns)

    # ── 1. Remove exact duplicate rows ────────────────────────────────────────
    dupes = df.duplicated().sum()
    if dupes > 0:
        df.drop_duplicates(inplace=True)
        df.reset_index(drop=True, inplace=True)
        report.append(f"Removed {dupes} duplicate row{'s' if dupes > 1 else ''}.")

    # ── 2. Identify column types ───────────────────────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    date_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()

    # ── 3. Handle missing values ───────────────────────────────────────────────
    for col in numeric_cols:
        null_count = df[col].isnull().sum()
        if null_count == 0:
            continue
        null_pct = null_count / len(df)

        if null_pct > 0.5:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            report.append(
                f"Column '{col}': {null_count} missing values ({null_pct:.0%}). Filled with median ({median_val:.2f})."
            )
        elif null_pct > 0.05:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            report.append(
                f"Column '{col}': {null_count} missing values. Imputed with median ({median_val:.2f})."
            )
        else:
            mean_val = df[col].mean()
            df[col] = df[col].fillna(mean_val)
            report.append(
                f"Column '{col}': {null_count} missing values. Imputed with mean ({mean_val:.2f})."
            )

    for col in categorical_cols:
        null_count = df[col].isnull().sum()
        if null_count == 0:
            continue
        mode_val = df[col].mode()
        fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
        df[col] = df[col].fillna(fill_val)
        report.append(
            f"Column '{col}': {null_count} missing text values. Filled with most common value ('{fill_val}')."
        )

    for col in date_cols:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            df[col] = df[col].ffill().bfill()
            report.append(
                f"Column '{col}': {null_count} missing dates. Forward/backward filled."
            )

    # ── 4. Outlier detection (flag, do NOT remove — user needs to know) ────────
    outlier_summary = {}
    for col in numeric_cols:
        if df[col].nunique() < 3:
            continue
        z_scores = np.abs(stats.zscore(df[col].dropna()))
        outlier_count = (z_scores > 3).sum()
        if outlier_count > 0:
            outlier_summary[col] = outlier_count
            # Add flag column so analysis engine can use it
            col_flag = f"_outlier_{col}"
            z_full = np.abs(stats.zscore(df[col].fillna(df[col].median())))
            df[col_flag] = z_full > 3

    if outlier_summary:
        for col, count in outlier_summary.items():
            report.append(
                f"Column '{col}': {count} statistical outlier{'s' if count > 1 else ''} detected "
                f"(values more than 3 standard deviations from mean). These are flagged for analysis."
            )

    # ── 5. Standardise categorical text ───────────────────────────────────────
    for col in categorical_cols:
        if df[col].nunique() > 200:
            continue  # Skip high-cardinality text like IDs or names
        # Check for case inconsistency (e.g., "Yes" / "yes" / "YES")
        unique_vals = df[col].dropna().unique()
        lower_map = {}
        for v in unique_vals:
            key = str(v).lower().strip()
            if key not in lower_map:
                lower_map[key] = v
        # If lower-casing reduces unique count, standardise
        lower_uniques = set(str(v).lower().strip() for v in unique_vals)
        if len(lower_uniques) < len(unique_vals):
            df[col] = df[col].apply(
                lambda x: lower_map.get(str(x).lower().strip(), x) if pd.notna(x) else x
            )
            report.append(
                f"Column '{col}': Standardised inconsistent capitalisation "
                f"({len(unique_vals)} → {len(lower_uniques)} unique values)."
            )

    # ── 6. Detect and report constant columns (zero variance) ─────────────────
    for col in df.columns:
        if col.startswith("_"):
            continue
        if df[col].nunique(dropna=True) <= 1:
            report.append(
                f"Column '{col}': Contains only one unique value — adds no analytical value."
            )

    # ── 7. Detect likely ID columns (should not be analysed as numeric) ────────
    id_cols_detected = []
    for col in numeric_cols:
        if col.startswith("_"):
            continue
        if df[col].nunique() == len(df) and df[col].is_monotonic_increasing:
            id_cols_detected.append(col)
            # Convert to string so analysis engine skips it for stats
            df[col] = df[col].astype(str)
    if id_cols_detected:
        report.append(
            f"Columns likely to be ID/index fields (converted to text, excluded from stats): "
            f"{', '.join(id_cols_detected)}"
        )

    if not report:
        report.append("Data is clean — no issues found.")

    return {
        "df": df,
        "report": report,
        "outlier_columns": list(outlier_summary.keys()),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "date_cols": date_cols,
        "rows_after": len(df),
        "rows_removed": original_rows - len(df),
    }
