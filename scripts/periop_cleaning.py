"""
Perioperative patient flow data cleaning + data quality report.

This script:
1) Loads the provided CSV.
2) Parses timestamp columns.
3) Creates *_clean and *_flag fields (does NOT overwrite raw columns).
4) Implements pragmatic rules for common EMR extract errors:
   - Impute missing Pacu On Hold Off when a hold starts, using Pacu Time In.
   - Cap Pacu On Hold Off to Pacu Time In if it occurs after PACU entry.
   - Censor impossible/implausible derived durations (set to NA) and flag.
5) Writes:
   - Cleaned CSV (with added columns)
   - Data quality summary CSV
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd


TIMESTAMP_COLS = [
    "Pat In Room",
    "Pat Out Of Room",
    "Pacu Bay Assign",
    "Pacu On Hold Staff",
    "Pacu On Hold Bed",
    "Pacu On Hold Off",
    "Preop On Hold",
    "Preop On Hold Off",
    "Pacu Time In",
    "Anes Finish Time",
    "Pacu Time Out",
]


@dataclass(frozen=True)
class Thresholds:
    # Hard bounds for derived durations; values outside are set to NA (and flagged).
    # Chosen to be clinically plausible and robust to EMR documentation oddities.
    or_duration_max_min: float = 24 * 60  # 24 hours
    pacu_los_max_min: float = 24 * 60  # 24 hours
    transfer_or_to_pacu_max_min: float = 12 * 60  # 12 hours
    anesthesia_handoff_max_min: float = 60.0  # teacher expectation: almost always < 60 minutes
    # Tolerance for allowing small documentation offsets
    hold_off_after_pacu_in_tolerance_min: float = 5.0


def _present_cols(df: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def _to_datetime_inplace(df: pd.DataFrame, cols: Iterable[str]) -> None:
    for c in cols:
        df[c] = pd.to_datetime(df[c], errors="coerce")


def _minutes(delta: pd.Series) -> pd.Series:
    return delta.dt.total_seconds() / 60.0


def _censor_duration(
    x_min: pd.Series,
    *,
    min_allowed: float | None = 0.0,
    max_allowed: float | None = None,
) -> Tuple[pd.Series, pd.Series]:
    """
    Return (x_clean, flag_series).
    Flag values:
      - ok
      - missing
      - negative
      - above_max
      - below_min
    """
    flag = pd.Series(np.full(len(x_min), "ok", dtype=object), index=x_min.index)
    flag = flag.where(~x_min.isna(), "missing")

    if min_allowed is not None:
        below = x_min.notna() & (x_min < min_allowed)
        flag = flag.where(~below, "below_min")

    if min_allowed == 0.0:
        neg = x_min.notna() & (x_min < 0)
        flag = flag.where(~neg, "negative")

    if max_allowed is not None:
        above = x_min.notna() & (x_min > max_allowed)
        flag = flag.where(~above, "above_max")

    x_clean = x_min.copy()
    invalid = flag.isin(["negative", "below_min", "above_max"])
    x_clean.loc[invalid] = np.nan
    return x_clean, flag


def clean_periop_dataframe(
    df_raw: pd.DataFrame,
    *,
    thresholds: Thresholds | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      df_clean: original columns + added cleaned/derived columns + flags
      quality: data quality summary table (one row per metric)
    """
    thr = thresholds or Thresholds()

    df = df_raw.copy()

    # Parse timestamps (only those that exist).
    ts_cols = _present_cols(df, TIMESTAMP_COLS)
    _to_datetime_inplace(df, ts_cols)
    if "Surgery Date" in df.columns:
        df["Surgery Date"] = pd.to_datetime(df["Surgery Date"], errors="coerce")

    # --- PACU hold cleaning ---
    # Define a per-case hold "start time" as earliest of staff/bed hold start.
    hold_start = pd.concat(
        [df.get("Pacu On Hold Staff"), df.get("Pacu On Hold Bed")], axis=1
    ).min(axis=1)
    df["pacu_hold_start_time"] = hold_start

    df["pacu_hold_end_time_raw"] = df.get("Pacu On Hold Off")
    df["pacu_hold_end_time_clean"] = df["pacu_hold_end_time_raw"]
    df["pacu_hold_end_flag"] = pd.Series(
        np.full(len(df), "ok", dtype=object), index=df.index
    )

    has_hold_start = df["pacu_hold_start_time"].notna()
    pacu_in = df.get("Pacu Time In")

    # Rule 1: If hold starts but hold-off missing, impute with Pacu Time In.
    to_impute = has_hold_start & df["pacu_hold_end_time_clean"].isna() & pacu_in.notna()
    df.loc[to_impute, "pacu_hold_end_time_clean"] = pacu_in.loc[to_impute]
    df.loc[to_impute, "pacu_hold_end_flag"] = "imputed_to_pacu_in"

    # Rule 2: If hold-off exists but is AFTER PACU entry (beyond small tolerance),
    # cap it at Pacu Time In (most defensible per-patient definition of hold end).
    tol = pd.Timedelta(minutes=thr.hold_off_after_pacu_in_tolerance_min)
    cap_after_pacu = (
        has_hold_start
        & df["pacu_hold_end_time_clean"].notna()
        & pacu_in.notna()
        & (df["pacu_hold_end_time_clean"] > (pacu_in + tol))
    )
    df.loc[cap_after_pacu, "pacu_hold_end_time_clean"] = pacu_in.loc[cap_after_pacu]
    df.loc[cap_after_pacu, "pacu_hold_end_flag"] = "capped_to_pacu_in"

    # Rule 3: If hold-off is before hold-start, invalidate (set to NA) and flag.
    off_before_start = (
        has_hold_start
        & df["pacu_hold_end_time_clean"].notna()
        & (df["pacu_hold_end_time_clean"] < df["pacu_hold_start_time"])
    )
    df.loc[off_before_start, "pacu_hold_end_time_clean"] = pd.NaT
    df.loc[off_before_start, "pacu_hold_end_flag"] = "invalid_off_before_start"

    df["pacu_hold_duration_min_raw"] = _minutes(
        df["pacu_hold_end_time_raw"] - df["pacu_hold_start_time"]
    )
    df["pacu_hold_duration_min_clean"] = _minutes(
        df["pacu_hold_end_time_clean"] - df["pacu_hold_start_time"]
    )
    # Censor negative hold durations (shouldn't happen, but safe).
    df["pacu_hold_duration_min_clean"], df["pacu_hold_duration_flag"] = _censor_duration(
        df["pacu_hold_duration_min_clean"], min_allowed=0.0, max_allowed=None
    )

    # --- Core derived durations for downstream flow analysis ---
    # OR / room occupancy
    if {"Pat In Room", "Pat Out Of Room"}.issubset(df.columns):
        df["or_duration_min_raw"] = _minutes(df["Pat Out Of Room"] - df["Pat In Room"])
        df["or_duration_min_clean"], df["or_duration_flag"] = _censor_duration(
            df["or_duration_min_raw"], min_allowed=0.0, max_allowed=thr.or_duration_max_min
        )
    else:
        df["or_duration_min_raw"] = np.nan
        df["or_duration_min_clean"] = np.nan
        df["or_duration_flag"] = "missing_inputs"

    # PACU length of stay (occupancy proxy)
    df["pacu_los_min_raw"] = _minutes(df["Pacu Time Out"] - df["Pacu Time In"])
    df["pacu_los_min_clean"], df["pacu_los_flag"] = _censor_duration(
        df["pacu_los_min_raw"], min_allowed=0.0, max_allowed=thr.pacu_los_max_min
    )

    # Transfer from procedure area to PACU (queue/wait proxy)
    if "Pat Out Of Room" in df.columns:
        df["transfer_or_to_pacu_min_raw"] = _minutes(df["Pacu Time In"] - df["Pat Out Of Room"])
        df["transfer_or_to_pacu_min_clean"], df["transfer_or_to_pacu_flag"] = _censor_duration(
            df["transfer_or_to_pacu_min_raw"],
            min_allowed=0.0,
            max_allowed=thr.transfer_or_to_pacu_max_min,
        )
    else:
        df["transfer_or_to_pacu_min_raw"] = np.nan
        df["transfer_or_to_pacu_min_clean"] = np.nan
        df["transfer_or_to_pacu_flag"] = "missing_inputs"

    # "Anesthesia handoff" proxy (teacher expectation: mostly <30, almost always <60)
    # We use: Anes Finish Time - Pat Out Of Room.
    if {"Anes Finish Time", "Pat Out Of Room"}.issubset(df.columns):
        df["anes_handoff_min_raw"] = _minutes(df["Anes Finish Time"] - df["Pat Out Of Room"])
        df["anes_handoff_min_clean"], df["anes_handoff_flag"] = _censor_duration(
            df["anes_handoff_min_raw"], min_allowed=0.0, max_allowed=thr.anesthesia_handoff_max_min
        )
    else:
        df["anes_handoff_min_raw"] = np.nan
        df["anes_handoff_min_clean"] = np.nan
        df["anes_handoff_flag"] = "missing_inputs"

    # Optional diagnostic: Pacu Time In - Anes Finish Time (often negative in this extract)
    if {"Pacu Time In", "Anes Finish Time"}.issubset(df.columns):
        df["anes_finish_to_pacu_in_min_raw"] = _minutes(df["Pacu Time In"] - df["Anes Finish Time"])
        # We do not censor this one by default because its sign suggests definitional mismatch;
        # keep raw + a flag so you can report the issue.
        df["anes_finish_to_pacu_in_flag"] = np.where(
            df["anes_finish_to_pacu_in_min_raw"].isna(),
            "missing",
            np.where(df["anes_finish_to_pacu_in_min_raw"] < 0, "negative", "ok"),
        )

    # --- Data quality summary table ---
    rows = []

    def add_ts_quality(col: str) -> None:
        s = df[col]
        rows.append(
            {
                "metric": col,
                "type": "timestamp",
                "n_total": len(df),
                "n_nonnull": int(s.notna().sum()),
                "pct_nonnull": float(s.notna().mean()),
                "min": s.min(),
                "max": s.max(),
                "notes": "",
            }
        )

    for c in ["Surgery Date"] + ts_cols:
        if c in df.columns:
            add_ts_quality(c)

    def add_duration_quality(name_raw: str, name_clean: str, flag_col: str, max_allowed: float | None) -> None:
        raw = df[name_raw]
        clean = df[name_clean]
        flag = df[flag_col].astype(str)

        rows.append(
            {
                "metric": name_clean,
                "type": "duration_min",
                "n_total": len(df),
                "n_nonnull_raw": int(raw.notna().sum()),
                "n_nonnull_clean": int(clean.notna().sum()),
                "pct_nonnull_clean": float(clean.notna().mean()),
                "neg_raw": int((raw.notna() & (raw < 0)).sum()),
                "above_max_raw": int((raw.notna() & (raw > max_allowed)).sum()) if max_allowed is not None else "",
                "p50_clean": float(np.nanpercentile(clean, 50)) if clean.notna().any() else np.nan,
                "p95_clean": float(np.nanpercentile(clean, 95)) if clean.notna().any() else np.nan,
                "p99_clean": float(np.nanpercentile(clean, 99)) if clean.notna().any() else np.nan,
                "max_clean": float(np.nanmax(clean)) if clean.notna().any() else np.nan,
                "flag_counts": flag.value_counts(dropna=False).to_dict(),
            }
        )

    add_duration_quality(
        "or_duration_min_raw",
        "or_duration_min_clean",
        "or_duration_flag",
        thr.or_duration_max_min,
    )
    add_duration_quality(
        "pacu_los_min_raw",
        "pacu_los_min_clean",
        "pacu_los_flag",
        thr.pacu_los_max_min,
    )
    add_duration_quality(
        "transfer_or_to_pacu_min_raw",
        "transfer_or_to_pacu_min_clean",
        "transfer_or_to_pacu_flag",
        thr.transfer_or_to_pacu_max_min,
    )
    add_duration_quality(
        "anes_handoff_min_raw",
        "anes_handoff_min_clean",
        "anes_handoff_flag",
        thr.anesthesia_handoff_max_min,
    )

    # Hold-specific quality
    rows.append(
        {
            "metric": "pacu_hold_end_time_clean",
            "type": "cleaning_event",
            "n_total": len(df),
            "holds_started": int(has_hold_start.sum()),
            "hold_off_missing_raw_among_holds": int((has_hold_start & df["pacu_hold_end_time_raw"].isna()).sum()),
            "hold_off_imputed_to_pacu_in": int((df["pacu_hold_end_flag"] == "imputed_to_pacu_in").sum()),
            "hold_off_capped_to_pacu_in": int((df["pacu_hold_end_flag"] == "capped_to_pacu_in").sum()),
            "hold_off_invalid_before_start": int((df["pacu_hold_end_flag"] == "invalid_off_before_start").sum()),
        }
    )

    quality = pd.DataFrame(rows)

    return df, quality


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean perioperative flow CSV and generate a data quality table.")
    parser.add_argument(
        "--input",
        default="SMCH Patient Flow Case Study Synthetic Data.csv",
        help="Path to input CSV.",
    )
    parser.add_argument(
        "--clean_outdir",
        default="data/processed",
        help="Output directory for cleaned CSV.",
    )
    parser.add_argument(
        "--quality_outdir",
        default="outputs/tables",
        help="Output directory for data quality summary CSV.",
    )
    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    clean_outdir = Path(args.clean_outdir).expanduser().resolve()
    clean_outdir.mkdir(parents=True, exist_ok=True)
    quality_outdir = Path(args.quality_outdir).expanduser().resolve()
    quality_outdir.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(in_path)
    df_clean, quality = clean_periop_dataframe(df_raw)

    cleaned_path = clean_outdir / "periop_cleaned.csv"
    quality_path = quality_outdir / "periop_data_quality_summary.csv"

    df_clean.to_csv(cleaned_path, index=False)
    quality.to_csv(quality_path, index=False)

    print(f"Wrote cleaned data to: {cleaned_path}")
    print(f"Wrote data quality summary to: {quality_path}")


if __name__ == "__main__":
    main()

