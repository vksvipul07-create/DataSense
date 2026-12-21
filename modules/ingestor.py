"""
ingestor.py — Reads every file type and returns a clean DataFrame + metadata
Supports: CSV, Excel (.xlsx/.xls), JSON, PDF (tables), Images (OCR), TSV, plain text tables
Handles: wrong encodings, malformed headers, mixed data, extra whitespace, merged cells
"""

import pandas as pd
import numpy as np
import chardet
import json
import io
import os
import re
from pathlib import Path


def detect_encoding(file_bytes: bytes) -> str:
    result = chardet.detect(file_bytes)
    encoding = result.get("encoding") or "utf-8"
    # Normalise common aliases
    if encoding.lower() in ("ascii", "iso-8859-1", "windows-1252"):
        return encoding
    return "utf-8"


def clean_header(col) -> str:
    """Normalise a column name to a usable string."""
    col = str(col).strip()
    col = re.sub(r"\s+", " ", col)          # collapse whitespace
    col = re.sub(r"[^\w\s\-\(\)\/\%\#\$]", "", col)  # keep printable chars
    return col if col else "Unnamed"


def fix_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Post-load cleanup applied to every DataFrame regardless of source:
    - Strip whitespace from string columns
    - Rename blank/duplicate headers
    - Drop rows that are entirely NaN
    - Drop columns that are entirely NaN
    - Try to coerce numeric-looking strings to numbers
    - Try to parse date-looking strings
    """
    # Rename columns
    new_cols = []
    seen = {}
    for col in df.columns:
        name = clean_header(col)
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        new_cols.append(name)
    df.columns = new_cols

    # Drop fully empty rows and columns
    df.dropna(how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Strip whitespace from object columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({"nan": np.nan, "None": np.nan, "": np.nan, "N/A": np.nan, "n/a": np.nan, "NA": np.nan, "-": np.nan})

    # Coerce numeric strings
    for col in df.select_dtypes(include="object").columns:
        # Remove currency symbols and commas for numeric detection
        sample = df[col].dropna().head(50)
        cleaned = sample.str.replace(r"[\$,₹€£¥]", "", regex=True).str.strip()
        numeric_ratio = pd.to_numeric(cleaned, errors="coerce").notna().mean()
        if numeric_ratio >= 0.7:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(r"[\$,₹€£¥]", "", regex=True).str.strip(),
                errors="coerce"
            )

    # Coerce date strings
    for col in df.select_dtypes(include="object").columns:
        sample = df[col].dropna().head(50)
        try:
            parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().mean() >= 0.7:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        except Exception:
            pass

    return df


# ─── Loaders ──────────────────────────────────────────────────────────────────

def load_csv(file_bytes: bytes, filename: str) -> pd.DataFrame:
    encoding = detect_encoding(file_bytes)
    text = file_bytes.decode(encoding, errors="replace")

    # Detect delimiter: tab, semicolon, pipe, or comma
    for sep in ["\t", ";", "|", ","]:
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, engine="python",
                             skip_blank_lines=True, on_bad_lines="skip")
            if df.shape[1] > 1:
                return fix_dataframe(df)
        except Exception:
            continue

    # Fallback: single-column CSV
    df = pd.read_csv(io.StringIO(text), engine="python", on_bad_lines="skip")
    return fix_dataframe(df)


def load_excel(file_bytes: bytes, filename: str) -> pd.DataFrame:
    xl = pd.ExcelFile(io.BytesIO(file_bytes))
    sheets = xl.sheet_names

    # If only one sheet, load it directly
    if len(sheets) == 1:
        df = xl.parse(sheets[0], header=0)
        return fix_dataframe(df)

    # Multiple sheets: pick the most informative one
    frames = {}
    for sheet in sheets:
        try:
            df = xl.parse(sheet, header=0)
            df = fix_dataframe(df)
            if not df.empty:
                frames[sheet] = df
        except Exception:
            continue

    if not frames:
        raise ValueError("No readable sheets found in Excel file.")

    # Score each sheet: prefer sheets with more unique values in key columns
    # (more unique = more data diversity = more useful for analysis)
    def sheet_score(df):
        score = len(df)  # row count
        cat_cols = df.select_dtypes(include=['object']).columns
        for col in cat_cols:
            score += df[col].nunique() * 10  # bonus for diversity
        return score

    best_sheet = max(frames.keys(), key=lambda s: sheet_score(frames[s]))
    return frames[best_sheet]


def load_json(file_bytes: bytes, filename: str) -> pd.DataFrame:
    text = file_bytes.decode(detect_encoding(file_bytes), errors="replace")
    data = json.loads(text)

    # Handle list of dicts, nested dict, or flat dict
    if isinstance(data, list):
        df = pd.json_normalize(data)
    elif isinstance(data, dict):
        # Try records key first
        for key in ["data", "records", "results", "rows", "items"]:
            if key in data and isinstance(data[key], list):
                df = pd.json_normalize(data[key])
                break
        else:
            df = pd.json_normalize([data])
    else:
        raise ValueError("Unsupported JSON structure.")

    return fix_dataframe(df)


def load_pdf(file_bytes: bytes, filename: str) -> pd.DataFrame:
    import pdfplumber
    all_rows = []
    headers = None

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                if not table:
                    continue
                if headers is None and table:
                    headers = [clean_header(c) for c in table[0]]
                    all_rows.extend(table[1:])
                else:
                    all_rows.extend(table)

    if not all_rows or headers is None:
        # Fallback: extract raw text and try to parse as CSV
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            text = "\n".join(p.extract_text() or "" for p in pdf.pages)
        return load_csv(text.encode(), filename)

    df = pd.DataFrame(all_rows, columns=headers)
    return fix_dataframe(df)


def load_image(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Extract tabular data from an image using OCR."""
    try:
        import pytesseract
        from PIL import Image

        img = Image.open(io.BytesIO(file_bytes))
        # Upscale for better OCR accuracy
        w, h = img.size
        if w < 1000:
            img = img.resize((w * 2, h * 2), Image.LANCZOS)

        text = pytesseract.image_to_string(img)
        lines = [l.strip() for l in text.splitlines() if l.strip()]

        # Try to detect table structure
        if lines:
            return load_csv("\n".join(lines).encode(), filename)

        raise ValueError("No readable text found in image.")
    except ImportError:
        raise RuntimeError(
            "pytesseract or Tesseract is not installed. "
            "Please install Tesseract OCR from https://github.com/UB-Mannheim/tesseract/wiki"
        )


def load_tsv(file_bytes: bytes, filename: str) -> pd.DataFrame:
    encoding = detect_encoding(file_bytes)
    text = file_bytes.decode(encoding, errors="replace")
    df = pd.read_csv(io.StringIO(text), sep="\t", engine="python",
                     skip_blank_lines=True, on_bad_lines="skip")
    return fix_dataframe(df)


def load_txt(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Try to parse a plain text file as a table (space/comma/pipe delimited)."""
    return load_csv(file_bytes, filename)


# ─── Main entry point ─────────────────────────────────────────────────────────

LOADERS = {
    ".csv":  load_csv,
    ".tsv":  load_tsv,
    ".txt":  load_txt,
    ".xlsx": load_excel,
    ".xls":  load_excel,
    ".xlsm": load_excel,
    ".json": load_json,
    ".pdf":  load_pdf,
    ".png":  load_image,
    ".jpg":  load_image,
    ".jpeg": load_image,
    ".bmp":  load_image,
    ".tiff": load_image,
    ".tif":  load_image,
    ".webp": load_image,
}


def ingest(file_bytes: bytes, filename: str) -> dict:
    """
    Main function called by the app.
    Returns:
        {
            "df": pd.DataFrame,
            "filename": str,
            "extension": str,
            "original_shape": (rows, cols),
            "warnings": [str]
        }
    """
    ext = Path(filename).suffix.lower()
    warnings = []

    if ext not in LOADERS:
        raise ValueError(f"Unsupported file type: '{ext}'. Supported: {', '.join(LOADERS.keys())}")

    loader = LOADERS[ext]

    try:
        df = loader(file_bytes, filename)
    except Exception as e:
        raise RuntimeError(f"Could not read '{filename}': {e}")

    if df.empty:
        raise ValueError(f"The file '{filename}' appears to be empty or unreadable.")

    original_shape = df.shape

    # Warn about large files
    if df.shape[0] > 100_000:
        warnings.append(f"Large dataset ({df.shape[0]:,} rows). Analysis may take longer.")

    # Warn about high null rates
    null_rate = df.isnull().mean().mean()
    if null_rate > 0.3:
        warnings.append(f"Dataset has {null_rate:.0%} missing values across all cells.")

    return {
        "df": df,
        "filename": filename,
        "extension": ext,
        "original_shape": original_shape,
        "warnings": warnings,
    }
