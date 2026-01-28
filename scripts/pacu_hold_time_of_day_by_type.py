"""
PACU hold time-of-day patterns by "type of operation".

Default "type" = Service (clinical specialty), but you can choose:
  --group_col Service
  --group_col Room
  --group_col Encounter Patient Class

What it plots:
1) Heatmap: hold-start rate by hour-of-day for each group (top N groups by volume)
   - Rate = (# hold starts in that group+hour) / (# cases in that group with exposure at that hour)
   - Exposure hour defaults to Pat Out Of Room hour (fallback to Pacu Time In if missing)
2) Small multiples (optional): line plots of hold-start rate by hour for top K groups

Outputs (in --outdir):
  - pacu_hold_time_of_day_heatmap_<group_col>.png
  - pacu_hold_time_of_day_lines_<group_col>.png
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
    parser = argparse.ArgumentParser(description="Plot PACU hold time-of-day by operation type (group).")
    parser.add_argument("--input", default="data/processed/periop_cleaned.csv", help="Input CSV (cleaned preferred).")
    parser.add_argument("--outdir", default="outputs/figures", help="Output directory for figures.")
    parser.add_argument(
        "--group_col",
        default="Service",
        help="Column to group by (e.g., Service, Room, Encounter Patient Class).",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=12,
        help="Number of groups to show in heatmap (top by total case volume).",
    )
    parser.add_argument(
        "--top_k_lines",
        type=int,
        default=6,
        help="Number of groups to show as line plots (top by hold count).",
    )
    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)

    # Parse needed timestamps
    for c in [
        "pacu_hold_start_time",
        "Pacu On Hold Staff",
        "Pacu On Hold Bed",
        "Pat Out Of Room",
        "Pacu Time In",
    ]:
        _to_dt(df, c)

    if args.group_col not in df.columns:
        raise ValueError(f"Group column not found: {args.group_col}")

    group = df[args.group_col].fillna("").replace("", np.nan)

    # Hold start time definition
    if "pacu_hold_start_time" in df.columns and df["pacu_hold_start_time"].notna().any():
        hold_start = df["pacu_hold_start_time"]
    else:
        hold_start = pd.concat([df.get("Pacu On Hold Staff"), df.get("Pacu On Hold Bed")], axis=1).min(axis=1)

    has_hold = hold_start.notna()

    # Exposure time (proxy for “cases finishing procedures” that could trigger a hold)
    exposure_time = df.get("Pat Out Of Room")
    if exposure_time is None or exposure_time.notna().sum() == 0:
        exposure_time = df.get("Pacu Time In")
    else:
        exposure_time = exposure_time.fillna(df.get("Pacu Time In"))

    base = pd.DataFrame(
        {
            "group": group,
            "hold_start": hold_start,
            "has_hold": has_hold,
            "exposure_time": exposure_time,
        }
    ).dropna(subset=["group"])

    # Choose top N groups by total volume
    top_groups = base["group"].value_counts().head(args.top_n).index.tolist()
    base = base[base["group"].isin(top_groups)]

    hours = np.arange(24)

    # Hold counts by group/hour
    hold_counts = (
        base.loc[base["has_hold"] & base["hold_start"].notna()]
        .assign(hour=_hour(base.loc[base["has_hold"], "hold_start"]))
        .groupby(["group", "hour"])
        .size()
        .rename("hold_count")
        .reset_index()
    )

    # Exposure counts by group/hour (denominator)
    exp_counts = (
        base.loc[base["exposure_time"].notna()]
        .assign(hour=_hour(base.loc[base["exposure_time"].notna(), "exposure_time"]))
        .groupby(["group", "hour"])
        .size()
        .rename("exposure_count")
        .reset_index()
    )

    merged = pd.merge(exp_counts, hold_counts, on=["group", "hour"], how="left").fillna({"hold_count": 0})
    merged["rate"] = merged["hold_count"] / merged["exposure_count"].replace(0, np.nan)

    # Full grid to include missing hours as 0 rate (but keep NaN where no exposure)
    grid = pd.MultiIndex.from_product([top_groups, hours], names=["group", "hour"]).to_frame(index=False)
    merged = pd.merge(grid, merged, on=["group", "hour"], how="left")
    merged["hold_count"] = merged["hold_count"].fillna(0).astype(int)
    merged["exposure_count"] = merged["exposure_count"].fillna(0).astype(int)
    merged["rate"] = merged["rate"].fillna(0.0)

    rate_mat = merged.pivot(index="group", columns="hour", values="rate").reindex(top_groups)

    # --- Heatmap ---
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(top_groups) + 2))
    im = ax.imshow(rate_mat.values, aspect="auto", cmap="Reds", vmin=0, vmax=np.nanpercentile(rate_mat.values, 95) if np.isfinite(rate_mat.values).any() else 0.1)
    ax.set_yticks(np.arange(len(top_groups)))
    ax.set_yticklabels(top_groups)
    ax.set_xticks(np.arange(24))
    ax.set_xticklabels([str(h) for h in hours])
    ax.set_xlabel("Hour of day (0–23)")
    ax.set_title(f"PACU hold-start rate by time-of-day, grouped by {args.group_col} (top {args.top_n} groups)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Hold-start rate (holds / exposure cases)")
    ax.grid(False)
    fig.tight_layout()
    heat_out = outdir / f"pacu_hold_time_of_day_heatmap_{args.group_col.replace(' ', '_')}.png"
    fig.savefig(heat_out, dpi=200)
    plt.close(fig)

    # --- Line plots for top K groups by total hold count ---
    hold_by_group = merged.groupby("group")["hold_count"].sum().sort_values(ascending=False)
    line_groups = hold_by_group.head(args.top_k_lines).index.tolist()

    fig, ax = plt.subplots(figsize=(12, 5))
    for g in line_groups:
        y = rate_mat.loc[g].rolling(window=3, center=True, min_periods=1).mean()
        ax.plot(hours, y.values, linewidth=2, label=f"{g} (holds={int(hold_by_group[g])})")
    ax.set_title(f"PACU hold-start rate by hour (3-hr smoothed), top {len(line_groups)} groups by hold count")
    ax.set_xlabel("Hour of day (0–23)")
    ax.set_ylabel("Hold-start rate")
    ax.set_xticks(hours)
    ax.set_xlim(-0.5, 23.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    fig.tight_layout()
    line_out = outdir / f"pacu_hold_time_of_day_lines_{args.group_col.replace(' ', '_')}.png"
    fig.savefig(line_out, dpi=200)
    plt.close(fig)

    print(f"Wrote: {heat_out}")
    print(f"Wrote: {line_out}")


if __name__ == "__main__":
    main()

