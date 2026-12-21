"""
reshaper.py — Detects wide-format datasets (where time periods are columns)
and converts them to long format for proper analysis.
Examples: monthly columns like '01-2024', 'Jan-24', 'Apr_2025', 'Q1 2024'
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings("ignore")


MONTH_PATTERNS = [
    r'^\d{2}-\d{4}$',           # 01-2024
    r'^\d{4}-\d{2}$',           # 2024-01
    r'^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[-_\s]?\d{2,4}$',  # Jan-24, Jan 2024
    r'^Q[1-4][-_\s]?\d{2,4}$',  # Q1 2024, Q1-24
    r'^\d{4}[-_]Q[1-4]$',       # 2024-Q1
    r'^(January|February|March|April|May|June|July|August|September|October|November|December)[-_\s]?\d{4}$',
    r'^\d{4}$',                  # 2024 (year columns)
]


def _is_period_column(col_name) -> bool:
    col_str = str(col_name).strip()
    # Reject pure integers (like 100000) — not period columns
    if col_str.isdigit() and len(col_str) != 4:
        return False
    for pattern in MONTH_PATTERNS:
        if re.match(pattern, col_str, re.IGNORECASE):
            return True
    return False


def _parse_period(col_name: str) -> pd.Timestamp:
    """Convert a period column name to a timestamp."""
    col_str = str(col_name).strip()
    try:
        # 01-2024 or 2024-01
        if re.match(r'^\d{2}-\d{4}$', col_str):
            return pd.to_datetime(col_str, format='%m-%Y')
        if re.match(r'^\d{4}-\d{2}$', col_str):
            return pd.to_datetime(col_str, format='%Y-%m')
        # Jan-24 or Jan-2024
        m = re.match(r'^([A-Za-z]+)[-_\s]?(\d{2,4})$', col_str)
        if m:
            mon, yr = m.group(1), m.group(2)
            if len(yr) == 2:
                yr = '20' + yr
            return pd.to_datetime(f"{mon} {yr}", format='%b %Y')
        # Q1-2024
        m = re.match(r'^Q([1-4])[-_\s]?(\d{2,4})$', col_str, re.IGNORECASE)
        if m:
            q, yr = int(m.group(1)), m.group(2)
            if len(yr) == 2:
                yr = '20' + yr
            month = (q - 1) * 3 + 1
            return pd.to_datetime(f"{month:02d}-{yr}", format='%m-%Y')
        return pd.to_datetime(col_str)
    except Exception:
        return None


def detect_and_reshape(df: pd.DataFrame) -> tuple:
    """
    Detects if the dataframe is wide-format (periods as columns).
    If yes, melts it to long format.
    Returns (reshaped_df, was_reshaped, period_col_name, value_col_name)
    """
    # Identify period columns
    all_cols = [c for c in df.columns if not str(c).startswith('_')]
    period_cols = [c for c in all_cols if _is_period_column(c)]

    # Need at least 3 period columns to be confident
    if len(period_cols) < 3:
        return df, False, None, None

    # Identify dimension columns (non-period, non-numeric categorical)
    dim_cols = []
    for col in all_cols:
        if col in period_cols:
            continue
        # Check if it's a usable dimension: string/category, low-ish cardinality relative to dataset
        if df[col].dtype == object or str(df[col].dtype) == 'string':
            # Exclude obvious junk
            if df[col].nunique() <= max(50, len(df) * 0.01):
                dim_cols.append(col)
            elif df[col].nunique() <= 500:  # Keep high-cardinality dims like retailer names
                dim_cols.append(col)

    if not dim_cols and not period_cols:
        return df, False, None, None

    # Verify period columns are actually numeric (sales values)
    numeric_period_cols = []
    for col in period_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_period_cols.append(col)

    if len(numeric_period_cols) < 3:
        return df, False, None, None

    # Sort period columns chronologically
    period_with_dates = []
    for col in numeric_period_cols:
        ts = _parse_period(col)
        if ts is not None:
            period_with_dates.append((col, ts))
    period_with_dates.sort(key=lambda x: x[1])
    sorted_period_cols = [c for c, _ in period_with_dates]

    if not sorted_period_cols:
        sorted_period_cols = numeric_period_cols

    # Melt to long format — keep ALL non-period columns as dimensions
    # Keep only string column names that are not period columns and not internal
    non_period_cols = [c for c in all_cols
                       if c not in sorted_period_cols
                       and not str(c).startswith('_')
                       and not str(c).startswith('Unnamed')
                       and isinstance(c, str)]  # exclude integer column names
    melt_cols = non_period_cols

    df_long = df[melt_cols + sorted_period_cols].melt(
        id_vars=melt_cols,
        value_vars=sorted_period_cols,
        var_name='Period',
        value_name='Sales',
    )

    # Remove zero and null sales rows
    df_long = df_long.dropna(subset=['Sales'])
    df_long = df_long[df_long['Sales'] != 0]

    # Remove grand total rows if present
    for col in melt_cols:
        df_long = df_long[~df_long[col].astype(str).str.lower().str.contains('grand total|total', na=False)]

    # Parse period column to datetime
    df_long['Period'] = df_long['Period'].apply(_parse_period)
    df_long = df_long.dropna(subset=['Period'])
    df_long = df_long.sort_values('Period').reset_index(drop=True)

    return df_long, True, 'Period', 'Sales'
