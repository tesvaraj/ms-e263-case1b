"""
Which services most often have patients delayed due to PACU holds (and why)?

Operational definitions (pragmatic, based on available timestamps):
  - "PACU hold case": a case with a hold start timestamp:
        Pacu On Hold Staff OR Pacu On Hold Bed (or pacu_hold_start_time if precomputed)
  - "Hold delay minutes": pacu_hold_duration_min_clean (from periop_cleaning.py) if present.
        Otherwise approximated as Pacu Time In - hold_start_time (censored at >=0).
  - "Downstream delay proxy": transfer_or_to_pacu_min_clean (Pacu Time In - Pat Out Of Room)
        if present; otherwise computed raw and censored at >=0.

"Why" is summarized from the free-text Delay Reason field by extracting tokens and mapping
to broad categories (bed, staffing, previous case delay, anesthesia, surgeon, patient, paperwork, other).

Outputs:
  - outputs/service_pacu_hold_summary.csv
  - outputs/service_pacu_hold_top_services.png
  - outputs/service_pacu_hold_reason_categories.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


REASON_SPLIT_RE = re.compile(r"(?:Reason\\d+:)|(?:;)|(?:\\|)|(?:,)")


def _to_dt(df: pd.DataFrame, col: str) -> None:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")


def _minutes(delta: pd.Series) -> pd.Series:
    return delta.dt.total_seconds() / 60.0


def _clean_reason_text(x: str) -> str:
    # Basic cleanup for common artifacts
    x = x.strip()
    x = x.replace("&amp;", "&")
    x = re.sub(r"\\s+", " ", x)
    return x.strip(" ,")


def extract_reason_tokens(reason: str) -> list[str]:
    """
    Split Delay Reason into tokens (very approximate; EMR text is messy).
    Removes obvious non-informative items.
    """
    if reason is None:
        return []
    s = str(reason).strip()
    if s == "" or s.lower() == "nan":
        return []
    parts = [p for p in REASON_SPLIT_RE.split(s) if p and p.strip()]
    tokens = []
    for p in parts:
        t = _clean_reason_text(p)
        if t == "" or t.lower() in {"none", "nan"}:
            continue
        tokens.append(t)
    return tokens


def categorize_reason(token: str) -> str:
    """
    Map a reason token to a broad category.
    This is intentionally simple and explainable for a case writeup.
    """
    t = token.lower()

    # Downstream bed / placement constraints (often leads to PACU backup)
    if "no general care bed" in t or "postop bed" in t or ("facility" in t and "bed" in t):
        return "Downstream bed capacity"

    # Staffing / nursing constraints (PACU staffing is explicitly called out in case text)
    if "staff" in t or "nursing" in t or "nurse" in t:
        return "Staffing availability"

    # Previous case delay / system flow
    if "previous case delay" in t or "prior case" in t:
        return "Upstream delay (previous case)"

    # Anesthesia constraints
    if "anesthesia" in t:
        return "Anesthesia-related"

    # Surgeon constraints
    if "surgeon" in t:
        return "Surgeon-related"

    # Patient readiness constraints
    if "not npo" in t or "late" in t or "anxious" in t or "not medically cleared" in t or "patient" in t:
        return "Patient readiness"

    # Paperwork/admin/consent/H&P
    if "consent" in t or "h&p" in t or "history" in t or "physical" in t or "paper" in t:
        return "Documentation/admin"

    # Discharge criteria / delayed awakening / pain, etc. (often extends PACU stay)
    if "dc criteria" in t or "pain" in t or "delayed awakening" in t:
        return "Recovery/discharge criteria"

    return "Other/unclear"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze PACU hold impact by service.")
    parser.add_argument(
        "--input",
        default="data/processed/periop_cleaned.csv",
        help="Input CSV (cleaned preferred).",
    )
    parser.add_argument(
        "--fig_outdir",
        default="outputs/figures",
        help="Output directory for figures.",
    )
    parser.add_argument(
        "--table_outdir",
        default="outputs/tables",
        help="Output directory for CSV tables.",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=10,
        help="Top N services to show in plots.",
    )
    parser.add_argument(
        "--long_transfer_min",
        type=float,
        default=10.0,
        help="Threshold (minutes) to flag long OR->PACU transfer delays.",
    )
    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    fig_outdir = Path(args.fig_outdir).expanduser().resolve()
    fig_outdir.mkdir(parents=True, exist_ok=True)
    table_outdir = Path(args.table_outdir).expanduser().resolve()
    table_outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)

    # Parse timestamps we might need
    for c in ["Pacu On Hold Staff", "Pacu On Hold Bed", "Pacu Time In", "Pat Out Of Room"]:
        _to_dt(df, c)
    if "pacu_hold_start_time" in df.columns:
        _to_dt(df, "pacu_hold_start_time")

    # Hold start time
    if "pacu_hold_start_time" in df.columns and df["pacu_hold_start_time"].notna().any():
        hold_start = df["pacu_hold_start_time"]
    else:
        hold_start = pd.concat([df.get("Pacu On Hold Staff"), df.get("Pacu On Hold Bed")], axis=1).min(axis=1)

    has_hold = hold_start.notna()

    # Hold duration (clean preferred)
    if "pacu_hold_duration_min_clean" in df.columns:
        hold_min = df["pacu_hold_duration_min_clean"]
    else:
        # Approximate: PACU entry - hold start (censored at >=0)
        hold_min = _minutes(df["Pacu Time In"] - hold_start)
        hold_min = hold_min.where(hold_min >= 0)

    # Transfer delay proxy (clean preferred)
    if "transfer_or_to_pacu_min_clean" in df.columns:
        transfer_min = df["transfer_or_to_pacu_min_clean"]
    else:
        transfer_min = _minutes(df["Pacu Time In"] - df["Pat Out Of Room"])
        transfer_min = transfer_min.where(transfer_min >= 0)

    # Basic fields
    if "Service" not in df.columns:
        raise ValueError("Missing Service column.")
    svc = df["Service"].fillna("").replace("", np.nan)

    base = pd.DataFrame(
        {
            "Service": svc,
            "has_hold": has_hold,
            "hold_min": hold_min,
            "transfer_min": transfer_min,
            "Delay Reason": df.get("Delay Reason"),
        }
    ).dropna(subset=["Service"])

    # Summary by service
    g = base.groupby("Service", dropna=False)
    summary = g.agg(
        total_cases=("has_hold", "size"),
        hold_cases=("has_hold", "sum"),
        hold_rate=("has_hold", "mean"),
        total_hold_hours=("hold_min", lambda x: float(np.nansum(x)) / 60.0),
        mean_hold_min=("hold_min", lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else np.nan),
        p90_hold_min=("hold_min", lambda x: float(np.nanpercentile(x.dropna(), 90)) if x.dropna().shape[0] else np.nan),
        mean_transfer_min=("transfer_min", lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else np.nan),
    ).reset_index()

    summary["long_transfer_cases"] = g["transfer_min"].apply(lambda x: int((x > args.long_transfer_min).sum())).values
    summary["long_transfer_rate"] = summary["long_transfer_cases"] / summary["total_cases"]

    # Rank metrics to answer "most often"
    summary = summary.sort_values(["hold_rate", "hold_cases"], ascending=False)

    out_csv = table_outdir / "service_pacu_hold_summary.csv"
    summary.to_csv(out_csv, index=False)

    # --- Why: categorize delay reasons among HOLD cases by service ---
    hold_reasons = base.loc[base["has_hold"] & base["Delay Reason"].notna(), ["Service", "Delay Reason"]].copy()
    hold_reasons["tokens"] = hold_reasons["Delay Reason"].map(extract_reason_tokens)
    exploded = hold_reasons.explode("tokens").dropna(subset=["tokens"])
    exploded["category"] = exploded["tokens"].map(categorize_reason)

    # Category mix by service (top N services by hold cases)
    top_services = summary.head(args.top_n)["Service"].tolist()
    cat = (
        exploded[exploded["Service"].isin(top_services)]
        .groupby(["Service", "category"])
        .size()
        .rename("count")
        .reset_index()
    )
    if not cat.empty:
        # Convert to within-service proportions
        cat["pct_within_service"] = cat["count"] / cat.groupby("Service")["count"].transform("sum")

    # --- Plots ---
    # 1) Top services by hold rate (and annotate hold count)
    top_plot = summary.head(args.top_n).copy()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.barh(top_plot["Service"][::-1], top_plot["hold_rate"][::-1], color="#D62728", alpha=0.8)
    ax.set_xlabel("PACU hold rate (share of cases with a hold start)")
    ax.set_title(f"Top {args.top_n} services by PACU-hold rate")
    ax.grid(True, axis="x", alpha=0.3)
    # annotate hold counts
    for i, row in enumerate(top_plot.iloc[::-1].itertuples(index=False)):
        ax.text(row.hold_rate + 0.002, i, f"n={int(row.hold_cases)}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_outdir / "service_pacu_hold_top_services.png", dpi=200)
    plt.close(fig)

    # 2) Reason category mix (stacked bars) for the same top services
    if not cat.empty:
        pivot = (
            cat.pivot(index="Service", columns="category", values="pct_within_service")
            .fillna(0)
            .reindex(top_services)
        )
        # Plot stacked
        fig, ax = plt.subplots(figsize=(12, 6))
        bottom = np.zeros(len(pivot))
        colors = {
            "Downstream bed capacity": "#4C78A8",
            "Staffing availability": "#F58518",
            "Upstream delay (previous case)": "#54A24B",
            "Recovery/discharge criteria": "#B279A2",
            "Anesthesia-related": "#E45756",
            "Patient readiness": "#72B7B2",
            "Documentation/admin": "#9D755D",
            "Surgeon-related": "#BAB0AC",
            "Other/unclear": "#888888",
        }
        for col in pivot.columns:
            ax.bar(pivot.index, pivot[col].values, bottom=bottom, label=col, color=colors.get(col, None))
            bottom += pivot[col].values
        ax.set_ylabel("Share of delay-reason tokens (within hold cases)")
        ax.set_title(
            f"Why holds happen (proxy): Delay Reason categories within hold cases (top {args.top_n} services)"
        )
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
        ax.set_ylim(0, 1.0)
        ax.grid(True, axis="y", alpha=0.3)
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(fig_outdir / "service_pacu_hold_reason_categories.png", dpi=200)
        plt.close(fig)

    print(f"Wrote summary table: {out_csv}")
    print(f"Wrote plot: {fig_outdir / 'service_pacu_hold_top_services.png'}")
    if not cat.empty:
        print(f"Wrote plot: {fig_outdir / 'service_pacu_hold_reason_categories.png'}")
    else:
        print("No Delay Reason tokens available among hold cases for plotting categories.")


if __name__ == "__main__":
    main()

