"""
Plot what times of day PACU holds happen most often.

Outputs:
  - outputs/pacu_hold_time_of_day.png

What it does:
  1) Loads cleaned CSV (preferred) or raw CSV.
  2) Defines PACU hold start time per case:
       pacu_hold_start_time = min(Pacu On Hold Staff, Pacu On Hold Bed)
     (Uses precomputed 'pacu_hold_start_time' if present.)
  3) Plots:
     - Hold START counts by hour-of-day (0–23)
     - Hold START rate by hour-of-day, normalized by # cases leaving the room that hour
       (proxy exposure = Pat Out Of Room hour; if Pat Out missing, falls back to Pacu Time In hour)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _to_dt(df: pd.DataFrame, col: str) -> None:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")


def _hour(s: pd.Series) -> pd.Series:
    return s.dt.hour


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot PACU hold frequency by time-of-day.")
    parser.add_argument(
        "--input",
        default="data/processed/periop_cleaned.csv",
        help="Input CSV (cleaned preferred).",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/figures",
        help="Output directory for figure.",
    )
    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)

    # Parse timestamps needed
    for c in [
        "pacu_hold_start_time",
        "Pacu On Hold Staff",
        "Pacu On Hold Bed",
        "Pat Out Of Room",
        "Pacu Time In",
    ]:
        _to_dt(df, c)

    # Hold start time definition
    if "pacu_hold_start_time" in df.columns and df["pacu_hold_start_time"].notna().any():
        hold_start = df["pacu_hold_start_time"]
    else:
        hold_start = pd.concat(
            [df.get("Pacu On Hold Staff"), df.get("Pacu On Hold Bed")], axis=1
        ).min(axis=1)

    has_hold = hold_start.notna()

    # Exposure definition (what population could generate a hold at that hour?)
    # Primary proxy: cases that leave the room (OR/procedure) at that hour.
    # Fallback when Pat Out missing: use PACU arrival hour.
    exposure_time = df.get("Pat Out Of Room")
    if exposure_time is None or exposure_time.notna().sum() == 0:
        exposure_time = df.get("Pacu Time In")
    else:
        # fill missing OR-out with PACU-in for exposure, to keep denominator stable
        exposure_time = exposure_time.fillna(df.get("Pacu Time In"))

    # Compute hourly counts
    hours = np.arange(24)
    hold_counts = _hour(hold_start[has_hold]).value_counts().reindex(hours, fill_value=0).sort_index()
    exposure_counts = _hour(exposure_time[exposure_time.notna()]).value_counts().reindex(hours, fill_value=0).sort_index()

    # Avoid divide-by-zero
    rate = (hold_counts / exposure_counts.replace(0, np.nan)).fillna(0.0)

    # Simple smoothing (optional): 3-hour rolling mean for readability
    rate_smooth = rate.rolling(window=3, center=True, min_periods=1).mean()

    # Print peak hours to console for quick interpretation
    top = hold_counts.sort_values(ascending=False).head(5)
    print("Top hold-start hours (count):")
    for h, c in top.items():
        print(f"  hour {int(h):02d}: {int(c)} holds")

    # Plot: two-panel
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    ax1.bar(hours, hold_counts.values, color="#D62728", alpha=0.75)
    ax1.set_ylabel("Hold starts (count)")
    ax1.set_title("PACU hold start time-of-day profile")
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.plot(hours, rate.values, color="#1F77B4", linewidth=2, label="Hold-start rate (per case)")
    ax2.plot(hours, rate_smooth.values, color="#FF7F0E", linewidth=2, label="3-hr smoothed rate")
    ax2.set_ylabel("Hold-start rate")
    ax2.set_xlabel("Hour of day (0–23)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="upper left", frameon=False)

    ax2.set_xticks(hours)
    ax2.set_xlim(-0.5, 23.5)

    fig.tight_layout()
    outpath = outdir / "pacu_hold_time_of_day.png"
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

    print(f"Wrote: {outpath}")


if __name__ == "__main__":
    main()

