"""
profiler.py — Data-driven column profiler.
Understands what each column IS by looking at the data itself,
not just the column name. Works for any dataset in any domain.
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings("ignore")


def _is_string_col(series: pd.Series) -> bool:
    dtype_str = str(series.dtype).lower()
    return dtype_str in ('object', 'string') or 'str' in dtype_str


def _cardinality_ratio(series: pd.Series) -> float:
    """Unique values as a fraction of total non-null rows."""
    n = series.dropna().shape[0]
    if n == 0:
        return 0
    return series.nunique() / n


def _looks_like_id(col: str, series: pd.Series) -> bool:
    """True if this column is likely a row identifier — should not be summed or averaged."""
    col_l = str(col).lower()
    # Name-based: common ID column name patterns
    id_name_match = any(w in col_l for w in ['id', 'code', 'no.', 'num', 'number', 'ref', 'key', 'index', 'serial'])
    cardinality = _cardinality_ratio(series)

    # High-cardinality numeric columns with ID-like names
    if id_name_match and cardinality > 0.1:
        return True
    # Perfect unique ratio for numeric = row ID
    if cardinality >= 0.95 and pd.api.types.is_numeric_dtype(series):
        return True
    # Very large numeric values that look like codes (> 1 billion average)
    if pd.api.types.is_numeric_dtype(series):
        try:
            if series.dropna().mean() > 1_000_000_000:
                return True
        except Exception:
            pass
    return False


def _looks_like_date(col: str, series: pd.Series) -> bool:
    col_l = str(col).lower()
    if any(w in col_l for w in ['date', 'time', 'month', 'year', 'quarter', 'week', 'period', 'day']):
        return True
    if hasattr(series, 'dt'):
        return True
    if _is_string_col(series):
        sample = series.dropna().head(10).astype(str)
        date_hits = sum(1 for v in sample if re.search(
            r'\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4}|'
            r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)',
            v, re.IGNORECASE))
        if date_hits >= 5:
            return True
    return False


def _is_good_dimension(col: str, series: pd.Series, n_rows: int) -> bool:
    """A dimension is a categorical column suitable for grouping."""
    if not _is_string_col(series):
        return False
    n_unique = series.nunique()
    if n_unique < 2:
        return False
    if n_unique > min(500, n_rows * 0.5):
        return False  # Too many unique values to be a useful grouper
    return True


def _numeric_role(col: str, series: pd.Series) -> str:
    """
    Assign a business role to a numeric column purely from data characteristics.
    Returns: 'metric', 'quantity', 'ratio', 'id', 'ignore'
    """
    col_l = str(col).lower()

    # Obvious ID — skip
    if _looks_like_id(col, series):
        return 'id'

    vals = series.dropna()
    if len(vals) == 0:
        return 'ignore'

    total = vals.sum()
    mean = vals.mean()
    std = vals.std()
    n_neg = (vals < 0).sum()
    n_zero = (vals == 0).sum()

    # Ratio / percentage columns (0-100 or 0-1 range)
    if vals.max() <= 1.01 and vals.min() >= -0.01:
        return 'ratio'
    if vals.max() <= 100.01 and vals.min() >= 0 and '%' in str(col):
        return 'ratio'

    # Quantity: whole numbers, non-negative, moderate size
    if vals.dtype in [np.int32, np.int64] or (vals == vals.round()).all():
        if vals.min() >= 0 and mean < 100000:
            return 'quantity'

    # Main metric: large values, can be negative (returns/refunds)
    if abs(total) > 0 and mean > 0:
        return 'metric'

    return 'metric'  # default


def profile_dataframe(df: pd.DataFrame) -> dict:
    """
    Analyses every column and returns a structured profile.
    Result:
    {
      "main_metric": str or None,     # the primary numeric column to analyse
      "secondary_metrics": [str],     # other important numeric columns
      "quantities": [str],            # count/unit columns
      "dimensions": [str],            # categorical columns good for grouping
      "date_col": str or None,        # the time column
      "id_cols": [str],               # identifier columns (skip for analysis)
      "ignore_cols": [str],           # useless columns
      "col_roles": {col: role},       # role for every column
      "domain_hint": str,             # guessed domain: sales/hr/finance/generic
    }
    """
    profile = {
        "main_metric": None,
        "secondary_metrics": [],
        "quantities": [],
        "dimensions": [],
        "date_col": None,
        "id_cols": [],
        "ignore_cols": [],
        "col_roles": {},
        "domain_hint": "generic",
    }

    n_rows = len(df)
    real_cols = [c for c in df.columns if not str(c).startswith('_')]

    metric_candidates = []  # (col, total, mean)
    date_candidates = []

    for col in real_cols:
        series = df[col].dropna()
        col_str = str(col)
        col_l = col_str.lower()

        # Date columns
        if _looks_like_date(col_str, df[col]):
            date_candidates.append(col)
            profile["col_roles"][col] = "date"
            continue

        # Numeric columns
        if pd.api.types.is_numeric_dtype(df[col]):
            role = _numeric_role(col_str, series)
            profile["col_roles"][col] = role
            if role == 'metric':
                total = float(series.sum())
                mean = float(series.mean())
                metric_candidates.append((col, total, mean))
            elif role == 'quantity':
                profile["quantities"].append(col)
            elif role == 'id':
                profile["id_cols"].append(col)
            elif role == 'ignore':
                profile["ignore_cols"].append(col)
            continue

        # String columns (handle both object and Arrow string dtypes)
        if _is_string_col(df[col]):
            if _looks_like_id(col_str, series):
                profile["col_roles"][col] = "id"
                profile["id_cols"].append(col)
            elif _is_good_dimension(col_str, series, n_rows):
                profile["col_roles"][col] = "dimension"
                profile["dimensions"].append(col)
            elif series.nunique() >= 2:
                # Even high-cardinality text columns (like retailer names) are useful dimensions
                profile["col_roles"][col] = "dimension"
                profile["dimensions"].append(col)
            else:
                profile["col_roles"][col] = "ignore"
                profile["ignore_cols"].append(col)

    # Pick the best date column
    if date_candidates:
        # Prefer the one with most distinct values (most granular)
        profile["date_col"] = max(date_candidates, key=lambda c: df[c].nunique())

    # Pick the main metric: highest absolute total among metric candidates
    if metric_candidates:
        metric_candidates.sort(key=lambda x: abs(x[1]), reverse=True)
        profile["main_metric"] = metric_candidates[0][0]
        profile["secondary_metrics"] = [c for c, _, _ in metric_candidates[1:5]]

    # Guess domain from column names
    all_col_text = " ".join(str(c).lower() for c in real_cols)
    if any(w in all_col_text for w in ['revenue', 'sales', 'invoice', 'order', 'product', 'customer', 'retailer', 'bde', 'channel']):
        profile["domain_hint"] = "sales"
    elif any(w in all_col_text for w in ['employee', 'salary', 'department', 'hire', 'leave', 'attendance']):
        profile["domain_hint"] = "hr"
    elif any(w in all_col_text for w in ['asset', 'liability', 'equity', 'balance', 'ledger', 'debit', 'credit']):
        profile["domain_hint"] = "finance"
    elif any(w in all_col_text for w in ['patient', 'diagnosis', 'treatment', 'doctor', 'hospital', 'medicine']):
        profile["domain_hint"] = "medical"
    elif any(w in all_col_text for w in ['shipment', 'delivery', 'warehouse', 'inventory', 'stock', 'dispatch']):
        profile["domain_hint"] = "logistics"
    elif any(w in all_col_text for w in ['student', 'grade', 'score', 'marks', 'course', 'subject']):
        profile["domain_hint"] = "education"

    return profile


def build_data_context(df: pd.DataFrame, profile: dict, max_rows_sample: int = 50000) -> str:
    """
    Build a compact, accurate text description of the dataset
    for the AI to reason against. Uses actual computed numbers.
    """
    lines = []
    n = len(df)
    domain = profile.get("domain_hint", "generic")
    lines.append(f"DATASET: {n:,} records | Domain: {domain}")

    main_metric = profile.get("main_metric")
    dims = profile.get("dimensions", [])
    date_col = profile.get("date_col")

    # Sample if too large
    df_sample = df if n <= max_rows_sample else df.sample(max_rows_sample, random_state=42)

    # Main metric summary
    if main_metric and main_metric in df.columns:
        s = df[main_metric].dropna()
        lines.append(f"\nMAIN METRIC: {main_metric}")
        lines.append(f"  Total: {s.sum():,.2f} | Avg: {s.mean():,.2f} | Min: {s.min():,.2f} | Max: {s.max():,.2f}")

    # Secondary metrics
    for col in profile.get("secondary_metrics", [])[:3]:
        if col in df.columns:
            s = df[col].dropna()
            lines.append(f"\n{col}: total={s.sum():,.2f} | avg={s.mean():,.2f}")

    # Dimension breakdowns against main metric
    if main_metric:
        lines.append(f"\nBREAKDOWNS BY DIMENSION (sorted by {main_metric} total):")
        for dim in dims[:6]:
            if dim not in df.columns or df[dim].nunique() > 200:
                continue
            grouped = df.groupby(dim)[main_metric].sum().sort_values(ascending=False)
            total = grouped.sum()
            top5 = grouped.head(5)
            breakdown = " | ".join(
                f"{k}: {v:,.0f} ({v/total*100:.1f}%)" for k, v in top5.items()
            )
            lines.append(f"  {dim}: {breakdown}")
            if len(grouped) > 5:
                lines.append(f"    ... and {len(grouped)-5} more {dim} values")

    # Time trend
    if date_col and date_col in df.columns and main_metric:
        try:
            df_t = df[[date_col, main_metric]].copy()
            df_t[date_col] = pd.to_datetime(df_t[date_col], errors="coerce")
            df_t = df_t.dropna()
            df_t["_p"] = df_t[date_col].dt.to_period("M").astype(str)
            monthly = df_t.groupby("_p")[main_metric].sum().sort_index()
            if len(monthly) >= 2:
                trend = " | ".join(f"{p}: {v:,.0f}" for p, v in monthly.tail(6).items())
                lines.append(f"\nMONTHLY {main_metric} (last 6 periods): {trend}")
                first, last = monthly.iloc[0], monthly.iloc[-1]
                chg = (last - first) / abs(first) * 100 if first != 0 else 0
                lines.append(f"  Trend: {'UP' if chg >= 0 else 'DOWN'} {abs(chg):.1f}% overall")
        except Exception:
            pass

    # All dimensions listed for reference
    lines.append(f"\nALL DIMENSIONS: {', '.join(dims[:10])}")
    lines.append(f"COLUMNS IN DATASET: {', '.join(str(c) for c in df.columns if not str(c).startswith('_'))}")

    return "\n".join(lines)
