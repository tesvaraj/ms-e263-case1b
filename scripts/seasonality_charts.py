"""
Seasonality charts for SMCH perioperative patient flow.

Produces (by default) two figures:
1) Monthly procedure volume + PACU census over time
   - Bars: procedures per month
   - Line(s): mean daily PACU average census and mean daily PACU peak census (per month)
2) Service seasonality heatmap (top N services)
   - Each service normalized to its own average month volume (=1.0 baseline)

Inputs:
  - Uses outputs/periop_cleaned.csv if present (recommended).
  - Falls back to the raw CSV if you point --input at it.

Outputs:
  - PNGs saved to the --outdir folder.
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


def _month_start(s: pd.Series) -> pd.Series:
    # Convert to month start timestamps (e.g., 2071-06-01 00:00:00)
    return s.dt.to_period("M").dt.to_timestamp()


def compute_daily_pacu_census(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes daily PACU census metrics from PACU stay intervals.

    Uses cleaned LOS if present (recommended):
      - pacu_los_min_clean must be non-missing
    Otherwise uses raw Pacu Time In/Out and filters negatives and very long stays (>24h).

    Returns dataframe indexed by date with:
      - bed_minutes
      - avg_census (bed_minutes / 1440)
      - peak_census (max concurrent patients that day)
      - n_cases_touching_day (number of stays that overlap the day)
    """
    if "Pacu Time In" not in df.columns or "Pacu Time Out" not in df.columns:
        raise ValueError("Missing Pacu Time In / Pacu Time Out columns.")

    start = df["Pacu Time In"]
    end = df["Pacu Time Out"]

    # Prefer cleaned LOS if available to remove obvious outliers.
    if "pacu_los_min_clean" in df.columns:
        ok = df["pacu_los_min_clean"].notna()
    else:
        los_min = (end - start).dt.total_seconds() / 60.0
        ok = los_min.notna() & (los_min >= 0) & (los_min <= 24 * 60)

    s = start[ok].copy()
    e = end[ok].copy()
    # Drop rows still missing start/end
    ok2 = s.notna() & e.notna()
    s = s[ok2]
    e = e[ok2]

    # Segment intervals into day-bounded segments.
    s_date = s.dt.floor("D")
    e_date = e.dt.floor("D")

    same_day = s_date == e_date

    # Segment 1: same-day stays
    seg_days = []
    seg_starts = []
    seg_ends = []

    seg_days.append(s_date[same_day])
    seg_starts.append(s[same_day])
    seg_ends.append(e[same_day])

    # Segment 2: cross-midnight stays (bounded by <=24h, so at most 2 days)
    cross = ~same_day
    if cross.any():
        s_cross = s[cross]
        e_cross = e[cross]
        d0 = s_cross.dt.floor("D")
        d1 = e_cross.dt.floor("D")

        # Part A: start -> end of start day
        end_of_start_day = d0 + pd.Timedelta(days=1)
        seg_days.append(d0)
        seg_starts.append(s_cross)
        seg_ends.append(end_of_start_day)

        # Part B: start of end day -> end
        start_of_end_day = d1
        seg_days.append(d1)
        seg_starts.append(start_of_end_day)
        seg_ends.append(e_cross)

    seg_day = pd.concat(seg_days)
    seg_start = pd.concat(seg_starts)
    seg_end = pd.concat(seg_ends)

    seg_minutes = (seg_end - seg_start).dt.total_seconds() / 60.0
    seg_minutes = seg_minutes.clip(lower=0)  # just in case

    # Daily bed-minutes (area under occupancy curve)
    daily_bed_minutes = seg_minutes.groupby(seg_day.dt.date).sum()
    daily_cases_touching = seg_minutes.groupby(seg_day.dt.date).size()

    # Daily peak census: event sweep per day
    # Build per-day event lists (+1 at seg_start, -1 at seg_end)
    events = pd.concat(
        [
            pd.DataFrame({"day": seg_day.dt.date.values, "t": seg_start.values, "delta": 1}),
            pd.DataFrame({"day": seg_day.dt.date.values, "t": seg_end.values, "delta": -1}),
        ],
        ignore_index=True,
    )
    # For peak, ordering matters when equal times: process ends before starts (or vice versa).
    # Using delta -1 before +1 prevents momentary overcount at boundaries.
    events["delta_order"] = np.where(events["delta"] < 0, 0, 1)
    events = events.sort_values(["day", "t", "delta_order"])

    peak_by_day = {}
    current_day = None
    cur = 0
    peak = 0
    for day, t, delta in zip(events["day"].values, events["t"].values, events["delta"].values):
        if current_day is None or day != current_day:
            if current_day is not None:
                peak_by_day[current_day] = peak
            current_day = day
            cur = 0
            peak = 0
        cur += int(delta)
        if cur > peak:
            peak = cur
    if current_day is not None:
        peak_by_day[current_day] = peak

    peak_series = pd.Series(peak_by_day, name="peak_census")

    daily = pd.DataFrame(
        {
            "bed_minutes": daily_bed_minutes,
            "avg_census": daily_bed_minutes / 1440.0,
            "n_cases_touching_day": daily_cases_touching,
        }
    )
    daily.index.name = "date"
    daily = daily.join(peak_series, how="left")
    daily["peak_census"] = daily["peak_census"].fillna(0).astype(int)

    return daily.sort_index()


def plot_volume_and_pacu_census(df: pd.DataFrame, *, outpath: Path) -> None:
    # Monthly procedure volume
    if "Surgery Date" not in df.columns:
        raise ValueError("Missing Surgery Date column.")

    sd = pd.to_datetime(df["Surgery Date"], errors="coerce")
    vol = (
        df.loc[sd.notna()]
        .assign(month=_month_start(sd[sd.notna()]))
        .groupby("month")
        .size()
        .rename("procedures")
        .to_frame()
        .sort_index()
    )

    # Daily PACU census -> monthly summary
    daily = compute_daily_pacu_census(df)
    daily_idx = pd.to_datetime(daily.index)
    daily_month = pd.Series(
        daily_idx.to_period("M").to_timestamp(),
        index=daily.index,
        name="month",
    )
    monthly_census = (
        daily.assign(month=daily_month)
        .groupby("month")
        .agg(
            avg_daily_census=("avg_census", "mean"),
            avg_daily_peak=("peak_census", "mean"),
        )
        .sort_index()
    )

    merged = vol.join(monthly_census, how="inner")

    fig, ax1 = plt.subplots(figsize=(12, 5))

    # Bars: procedure volume
    ax1.bar(merged.index, merged["procedures"], width=20, alpha=0.6, color="#4C78A8", label="Procedures per month")
    ax1.set_ylabel("Procedures per month")
    ax1.set_xlabel("Month")

    # Line(s): PACU census
    ax2 = ax1.twinx()
    ax2.plot(merged.index, merged["avg_daily_census"], color="#F58518", linewidth=2, label="Mean daily PACU census")
    ax2.plot(merged.index, merged["avg_daily_peak"], color="#54A24B", linewidth=2, label="Mean daily PACU peak")
    ax2.set_ylabel("PACU census (patients)")

    ax1.set_title("Seasonality: monthly procedure volume and PACU census")
    ax1.grid(True, axis="y", alpha=0.3)

    # Combined legend
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left", frameon=False)

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_service_seasonality_heatmap(
    df: pd.DataFrame, *, outpath: Path, top_n_services: int = 12
) -> None:
    if "Surgery Date" not in df.columns or "Service" not in df.columns:
        raise ValueError("Missing Surgery Date or Service.")

    sd = pd.to_datetime(df["Surgery Date"], errors="coerce")
    d = df.loc[sd.notna()].copy()
    d["month_of_year"] = sd[sd.notna()].dt.month

    # Pick top services by volume (excluding blanks)
    svc_counts = d["Service"].fillna("").replace("", np.nan).value_counts().head(top_n_services)
    top_svcs = svc_counts.index.tolist()
    d = d[d["Service"].isin(top_svcs)]

    # Average volume per month-of-year across years, by service
    pivot = (
        d.groupby(["Service", "month_of_year"])
        .size()
        .rename("count")
        .reset_index()
        .pivot(index="Service", columns="month_of_year", values="count")
        .fillna(0)
    )

    # Normalize each service to its average month (=1 baseline) to highlight seasonal pattern
    row_mean = pivot.mean(axis=1).replace(0, np.nan)
    norm = pivot.div(row_mean, axis=0)

    # Plot heatmap with matplotlib (no seaborn dependency)
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(norm.values, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=1.5)

    ax.set_yticks(np.arange(len(norm.index)))
    ax.set_yticklabels(norm.index)
    ax.set_xticks(np.arange(12))
    ax.set_xticklabels([str(i) for i in range(1, 13)])
    ax.set_xlabel("Month of year (1=Jan, …, 12=Dec)")
    ax.set_title(f"Service seasonality (top {top_n_services} services): relative volume vs service average (1.0)")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Relative volume (service-month / service average month)")

    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create seasonality charts for periop volume and PACU census.")
    parser.add_argument(
        "--input",
        default="data/processed/periop_cleaned.csv",
        help="Input CSV (cleaned preferred).",
    )
    parser.add_argument(
        "--outdir",
        default="outputs/figures",
        help="Directory to write figures.",
    )
    parser.add_argument(
        "--top_n_services",
        type=int,
        default=12,
        help="Number of top services to show in the service seasonality heatmap.",
    )
    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)
    _to_dt(df, "Surgery Date")
    _to_dt(df, "Pacu Time In")
    _to_dt(df, "Pacu Time Out")

    fig1 = outdir / "seasonality_volume_and_pacu_census.png"
    fig2 = outdir / "seasonality_service_heatmap.png"

    plot_volume_and_pacu_census(df, outpath=fig1)
    plot_service_seasonality_heatmap(df, outpath=fig2, top_n_services=args.top_n_services)

    print(f"Wrote: {fig1}")
    print(f"Wrote: {fig2}")


if __name__ == "__main__":
    main()

