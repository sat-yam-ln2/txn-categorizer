#!/usr/bin/env python3
"""
clean_bank.py

Cleans a raw bank CSV file (bank.csv) according to the following rules:
 - Normalize header to canonical names:
     account_no,date,transaction_details,chq_no,val_date,withdrawal_amt,deposit_amt,balance_amt
 - Trim whitespace and remove quotes/apostrophes
 - Ensure account_no is text (strip trailing apostrophes, stray dots)
 - Parse dates (prefer val_date; convert to ISO YYYY-MM-DD)
 - Clean numeric amount columns (remove commas, quotes, parentheses) and convert to float
 - Create unified `amount` column: withdrawal -> negative, deposit -> positive
 - Remove rows that are obvious separators (single dot "." rows)
 - Save clean CSV as UTF-8

Usage:
    python clean_bank.py --in bank.csv --out bank_clean.csv
"""
import argparse
import pandas as pd
import numpy as np
import re
from pathlib import Path

CANONICAL_HEADERS = [
    "account_no", "date", "transaction_details", "chq_no",
    "val_date", "withdrawal_amt", "deposit_amt", "balance_amt"
]

# Common variants mapping to canonical names (extend if needed)
HEADER_MAP = {
    "account no": "account_no",
    "account_no": "account_no",
    "accountno": "account_no",
    "acct_no": "account_no",

    "date": "date",
    "transaction details": "transaction_details",
    "transaction_details": "transaction_details",
    "transactiondetails": "transaction_details",

    "chq.no.": "chq_no",
    "chq_no.": "chq_no",
    "chq_no": "chq_no",
    "cheque_no": "chq_no",

    "value date": "val_date",
    "value_date": "val_date",
    "val_date": "val_date",

    "withdrawal amt": "withdrawal_amt",
    "with_drawal_amt": "withdrawal_amt",
    "withdrawal_amt": "withdrawal_amt",

    "deposit amt": "deposit_amt",
    "deposit_amt": "deposit_amt",

    "balance amt": "balance_amt",
    "balance_amt": "balance_amt",
}

def normalize_column_name(c: str) -> str:
    """Lower, strip and map a column name to canonical if possible."""
    if not isinstance(c, str):
        return c
    key = c.strip().lower().replace("-", " ").replace(".", " ").replace("__", "_")
    key = re.sub(r"\s+", " ", key)  # collapse spaces
    return HEADER_MAP.get(key, key.replace(" ", "_"))

def trim_and_strip_quotes(s):
    """Trim whitespace and remove surrounding quotes/apostrophes; keep None/NaN as-is."""
    if pd.isna(s):
        return s
    # treat numbers that are read as floats: convert to string first
    s = str(s)
    # remove non-breaking spaces
    s = s.replace("\u00A0", " ")
    # remove surrounding double/single quotes and trim
    s = s.strip()
    # remove all double quotes and leading/trailing single quotes, but keep internal apostrophes if any meaningful
    s = s.strip('"').strip("'").strip()
    return s

def clean_account_no(s: str) -> str:
    """Clean account numbers: remove stray quotes, trailing dots, and surrounding whitespace.
       Keep alphanumeric characters and common separators, but remove stray punctuation like trailing ' ."""
    if pd.isna(s):
        return s
    s = str(s).strip()
    # remove surrounding quotes/apostrophes and stray leading/trailing dots
    s = s.strip('"').strip("'").strip()
    s = s.strip(".")
    # remove non-printable chars
    s = re.sub(r"[\x00-\x1F\x7F]", "", s)
    # optionally remove spaces within account numbers
    s = s.replace(" ", "")
    return s

def parse_preferred_date(row):
    """Prefer val_date, then date. Try robust parsing with appropriate dayfirst flags.
       Returns a pandas.Timestamp or pd.NaT."""
    val = row.get("val_date", "")
    dt = None
    # Try val_date first (likely '29-Jun-17' -> dayfirst True)
    if isinstance(val, str) and val.strip() != "":
        try:
            dt = pd.to_datetime(val, dayfirst=True, errors="coerce")
            if not pd.isna(dt):
                return dt
        except Exception:
            pass
    # Next try the 'date' column
    d = row.get("date", "")
    if isinstance(d, str) and d.strip() != "":
        # Many CSVs with mm/dd/yyyy -> dayfirst=False; try that first
        dt = pd.to_datetime(d, dayfirst=False, errors="coerce")
        if not pd.isna(dt):
            return dt
        # fallback: try dayfirst True
        dt = pd.to_datetime(d, dayfirst=True, errors="coerce")
        if not pd.isna(dt):
            return dt
        # final attempt: let pandas infer
        dt = pd.to_datetime(d, infer_datetime_format=True, errors="coerce")
        if not pd.isna(dt):
            return dt
    return pd.NaT

def clean_amount_string(s: str):
    """Clean an amount string: remove commas, currency symbols, quotes and convert parentheses to negative."""
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    if s == "":
        return np.nan
    # common patterns: " 1,000,000.00 " or "(1,000.00)" or "1,000"
    # detect negative in parentheses
    negative = False
    if "(" in s and ")" in s:
        negative = True
    # remove quotes and spaces
    s = s.replace('"', "").replace("'", "").strip()
    # remove currency symbols if any (₹, $, etc.)
    s = re.sub(r"[^\d\.\-,()]", "", s)
    # remove commas
    s = s.replace(",", "")
    # remove stray spaces
    s = s.strip()
    # handle empty
    if s in ["", "-", "nan", "NaN"]:
        return np.nan
    # parentheses already noted; also handle leading minus
    try:
        if negative:
            numeric = float(s.replace("(", "").replace(")", ""))
            return -abs(numeric)
        # sometimes there may be stray plus/minus characters; float handles them
        numeric = float(s)
        return numeric
    except Exception:
        # last resort: use regex to extract numeric portion
        m = re.search(r"-?\d+(\.\d+)?", s)
        if m:
            try:
                return float(m.group(0))
            except Exception:
                return np.nan
        return np.nan

def main(infile: str, outfile: str):
    p_in = Path(infile)
    if not p_in.exists():
        raise SystemExit(f"Input file not found: {infile}")

    # Read CSV as strings to avoid pandas auto-conversions
    # keep_default_na=False so empty cells are empty strings (we'll treat them)
    df_raw = pd.read_csv(infile, dtype=str, keep_default_na=False)
    
    # Normalize column names
    df_raw.columns = [normalize_column_name(c) for c in df_raw.columns]

    # Rename columns to canonical names where possible
    rename_map = {}
    for col in df_raw.columns:
        if col in HEADER_MAP:
            rename_map[col] = HEADER_MAP[col]
    df_raw.rename(columns=rename_map, inplace=True)
    
    # Handle duplicate columns by merging their data (keep first non-empty value)
    duplicate_cols = df_raw.columns[df_raw.columns.duplicated()].tolist()
    if duplicate_cols:
        print(f"Found duplicate columns: {set(duplicate_cols)}")
        for dup_col in set(duplicate_cols):
            # Get all columns with this name
            dup_indices = [i for i, col in enumerate(df_raw.columns) if col == dup_col]
            if len(dup_indices) > 1:
                # Merge the duplicate columns by taking the first non-empty value
                merged_series = df_raw.iloc[:, dup_indices[0]].copy()
                for idx in dup_indices[1:]:
                    mask = (merged_series == "") | (merged_series.isna())
                    merged_series.loc[mask] = df_raw.iloc[:, idx].loc[mask]
                
                # Drop all duplicate columns and add the merged one
                df_raw = df_raw.drop(df_raw.columns[dup_indices], axis=1)
                df_raw[dup_col] = merged_series
        print(f"Merged duplicate columns. Remaining columns: {df_raw.columns.tolist()}")

    # Add missing canonical columns so downstream code can reference them (fill with empty strings)
    for canonical in CANONICAL_HEADERS:
        if canonical not in df_raw.columns:
            df_raw[canonical] = ""

    # Trim and remove surrounding quotes/apostrophes for all cells (string-based)
    for c in df_raw.columns:
        df_raw[c] = df_raw[c].astype(str).map(trim_and_strip_quotes)

    # Remove obvious separator rows: any row where all visible columns are just '.' or empty
    def is_separator_row(r):
        # If any column is a single dot or empty across all "important" columns -> separator
        important = ["account_no", "date", "transaction_details", "chq_no", "val_date",
                     "withdrawal_amt", "deposit_amt", "balance_amt"]
        values = [str(r.get(col, "")).strip() for col in important if col in df_raw.columns]
        # If all empty -> drop
        if all(v == "" for v in values):
            return True
        # If all are '.' or some columns '.' and rest empty -> drop
        if all(v in ["", "."] for v in values):
            return True
        return False

    mask_sep = df_raw.apply(is_separator_row, axis=1)
    if mask_sep.any():
        print(f"Removing {mask_sep.sum()} separator rows.")
        df_raw = df_raw.loc[~mask_sep].reset_index(drop=True)

    # Clean account_no
    df_raw["account_no"] = df_raw["account_no"].map(clean_account_no)

    # Parse dates and write ISO string to new 'date_iso' column (will overwrite 'date' later)
    parsed_dates = df_raw.apply(parse_preferred_date, axis=1)
    df_raw["date_iso"] = parsed_dates.dt.strftime("%Y-%m-%d")
    # If parsing failed, date_iso will be NaN strings -> keep them as empty strings
    df_raw["date_iso"] = df_raw["date_iso"].replace({pd.NaT: "", "NaT": ""}).fillna("")

    # Clean amount-related columns
    for col in ["withdrawal_amt", "deposit_amt", "balance_amt"]:
        if col in df_raw.columns:
            df_raw[col] = df_raw[col].replace({"": np.nan}).map(clean_amount_string)

    # Compute unified amount column: withdrawals negative, deposits positive
    def compute_amount(row):
        w = row.get("withdrawal_amt")
        d = row.get("deposit_amt")
        try:
            if pd.notna(w) and w != 0:
                return -abs(float(w))
            if pd.notna(d):
                return abs(float(d))
        except Exception:
            pass
        return np.nan

    df_raw["amount"] = df_raw.apply(compute_amount, axis=1)

    # Reorder columns into canonical output; prefer date_iso as 'date'
    output_cols = []
    # account_no
    if "account_no" in df_raw.columns:
        output_cols.append("account_no")
    # date_iso -> rename to date in output
    df_raw.rename(columns={"date_iso": "date"}, inplace=True)
    if "date" not in output_cols:  # Avoid duplicate if account_no was actually date_iso
        output_cols.append("date")
    # transaction details etc
    for c in ["transaction_details", "chq_no", "val_date", "withdrawal_amt", "deposit_amt", "amount", "balance_amt"]:
        if c in df_raw.columns and c not in output_cols:
            output_cols.append(c)

    # Ensure no duplicate columns in output_cols
    output_cols = list(dict.fromkeys(output_cols))  # Preserves order while removing duplicates
    
    # Final dataframe - only select existing columns
    available_cols = [col for col in output_cols if col in df_raw.columns]
    df_out = df_raw.loc[:, available_cols].copy()

    # Final cleanup: convert numeric columns to floats and format with 2 decimals in CSV
    numeric_cols = [c for c in ["withdrawal_amt", "deposit_amt", "amount", "balance_amt"] if c in df_out.columns]
    for c in numeric_cols:
        df_out[c] = pd.to_numeric(df_out[c], errors="coerce")

    # Final check: ensure no duplicate columns in output
    if df_out.columns.duplicated().any():
        print("Warning: Duplicate columns detected in final output, removing duplicates...")
        df_out = df_out.loc[:, ~df_out.columns.duplicated()]

    # Print summary of parsing issues
    n_total = len(df_out)
    n_bad_dates = df_out["date"].isna().sum() if "date" in df_out.columns else 0
    print(f"Total rows processed: {n_total}")
    print(f"Rows with unparsed/blank date: {n_bad_dates}")
    for c in numeric_cols:
        if c in df_out.columns:  # Check if column still exists after deduplication
            print(f"Numeric column '{c}': NaN count = {df_out[c].isna().sum()}")

    # Write CSV (UTF-8, numeric columns without thousands separators)
    # Use float_format only for numeric columns; pandas will apply to all floats
    df_out.to_csv(outfile, index=False, encoding="utf-8", float_format="%.2f")
    print(f"Clean CSV written to: {outfile}")
    print("Header columns in output:", df_out.columns.tolist())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean bank CSV and normalize fields.")
    parser.add_argument("--in", dest="infile", default="bank.csv", help="Input CSV filename (default: bank.csv)")
    parser.add_argument("--out", dest="outfile", default="transactions.csv", help="Output cleaned CSV filename")
    args = parser.parse_args()
    main(args.infile, args.outfile)
