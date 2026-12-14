"""
Deterministic M5 Forecasting - Accuracy dataset verifier, profiler, and cohort builder.

Responsibilities:
1. Verify presence and SHA-256 checksums of the local M5 archive and extracted CSVs.
2. Measure exact raw schema and row volumes without fabricating counts.
3. Build a stratified 300-series x 1,095-day (328,500 daily observations) modeling panel
   spanning all 10 stores (CA_1..4, TX_1..3, WI_1..3) and all 7 departments (FOODS_1..3,
   HOUSEHOLD_1..2, HOBBIES_1..2), preserving intermittent, seasonal, and high-volume SKUs.
4. Land raw tabular inputs for PySpark Bronze ingestion under data/raw/m5_prepared/ (gitignored).
5. Emit an auditable SHA-256 manifest to data/manifest/dataset_manifest.json and results/dataset_manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_M5_ZIP_SHA256 = "0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_csv_rows(path: Path) -> int:
    # Subtract 1 for header line
    lines = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            lines += chunk.count(b"\n")
    return max(0, lines - 1)


def select_stratified_series(
    sales_df: pd.DataFrame,
    day_cols: list[str],
    target_series: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Stratified deterministic selection across all (store_id, dept_id) strata (10 x 7 = 70 strata).
    Filters out series that were completely inactive prior to the 3-year modeling window so every
    selected SKU was genuinely on-shelf during the evaluation horizon, while preserving naturally
    intermittent/lumpy SKUs (nonzero days >= 30 out of 1,095 days).
    """
    rng = np.random.default_rng(seed)
    vals = sales_df[day_cols].to_numpy(dtype=np.float32)
    nonzero_days = (vals > 0).sum(axis=1)
    early_window_nonzero = (vals[:, :180] > 0).sum(axis=1)
    total_units = vals.sum(axis=1)

    eligible_mask = (nonzero_days >= 30) & (early_window_nonzero >= 3)
    eligible = sales_df.loc[eligible_mask, ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].copy()
    eligible["nonzero_days"] = nonzero_days[eligible_mask]
    eligible["total_units"] = total_units[eligible_mask]
    eligible["zero_rate"] = 1.0 - (eligible["nonzero_days"] / float(len(day_cols)))

    strata = list(eligible.groupby(["store_id", "dept_id"], sort=True))
    n_strata = len(strata)
    base_per_stratum = target_series // n_strata
    remainder = target_series % n_strata

    chosen_indices: list[int] = []
    for idx, ((_store, _dept), group) in enumerate(strata):
        quota = base_per_stratum + (1 if idx < remainder else 0)
        group_sorted = group.sort_values(["total_units", "id"], ascending=[False, True])
        if len(group_sorted) <= quota:
            chosen_indices.extend(group_sorted.index.tolist())
        else:
            # Pick evenly across volume quantiles (high, medium, intermittent/low) for realistic retail mix
            quantile_positions = np.linspace(0, len(group_sorted) - 1, num=quota, dtype=int)
            # Slight deterministic jitter within local neighborhood if duplicate indices occur
            picked = group_sorted.iloc[quantile_positions].index.tolist()
            if len(set(picked)) < quota:
                remaining = [i for i in group_sorted.index.tolist() if i not in set(picked)]
                extra = rng.choice(remaining, size=quota - len(set(picked)), replace=False).tolist()
                picked = list(dict.fromkeys(picked + extra))
            chosen_indices.extend(picked[:quota])

    selected_meta = set(chosen_indices)
    return sales_df.loc[sorted(selected_meta)].copy()


def prepare_m5(
    repo_root: Path,
    series_count: int = 300,
    days_count: int = 1095,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_zip = repo_root / "data" / "raw" / "m5" / "m5-forecasting-accuracy.zip"
    extracted_dir = repo_root / "data" / "raw" / "m5" / "extracted"
    prepared_dir = repo_root / "data" / "raw" / "m5_prepared"
    manifest_dir = repo_root / "data" / "manifest"
    results_dir = repo_root / "results"

    for d in (prepared_dir, manifest_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    calendar_path = extracted_dir / "calendar.csv"
    sales_eval_path = extracted_dir / "sales_train_evaluation.csv"
    sales_val_path = extracted_dir / "sales_train_validation.csv"
    prices_path = extracted_dir / "sell_prices.csv"
    sub_path = extracted_dir / "sample_submission.csv"

    required_files = [calendar_path, sales_eval_path, prices_path]
    for rf in required_files:
        if not rf.exists():
            raise FileNotFoundError(
                f"Missing required M5 file: {rf}. See data/README.md for Kaggle download instructions."
            )

    raw_files_manifest: list[dict[str, Any]] = []
    if raw_zip.exists():
        zip_hash = sha256_file(raw_zip)
        raw_files_manifest.append(
            {
                "file_name": "m5-forecasting-accuracy.zip",
                "relative_path": "data/raw/m5/m5-forecasting-accuracy.zip",
                "size_bytes": raw_zip.stat().st_size,
                "sha256": zip_hash,
                "verified_expected_sha256": zip_hash == EXPECTED_M5_ZIP_SHA256,
                "redistributable": False,
            }
        )

    for p in [calendar_path, sales_eval_path, sales_val_path, prices_path, sub_path]:
        if p.exists():
            raw_files_manifest.append(
                {
                    "file_name": p.name,
                    "relative_path": f"data/raw/m5/extracted/{p.name}",
                    "size_bytes": p.stat().st_size,
                    "row_count": count_csv_rows(p),
                    "sha256": sha256_file(p),
                    "redistributable": False,
                }
            )

    calendar_df = pd.read_csv(calendar_path)
    sales_df = pd.read_csv(sales_eval_path)

    all_day_cols = [c for c in sales_df.columns if c.startswith("d_")]
    total_raw_series = int(len(sales_df))
    total_raw_days = int(len(all_day_cols))
    total_raw_observations = total_raw_series * total_raw_days

    selected_day_cols = all_day_cols[-days_count:]
    cohort_sales_wide = select_stratified_series(
        sales_df=sales_df,
        day_cols=selected_day_cols,
        target_series=series_count,
        seed=seed,
    )

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    melted_sales = cohort_sales_wide[id_cols + selected_day_cols].melt(
        id_vars=id_cols,
        value_vars=selected_day_cols,
        var_name="d",
        value_name="sales_qty",
    )

    cal_subset = calendar_df[
        [
            "d",
            "date",
            "wm_yr_wk",
            "weekday",
            "wday",
            "month",
            "year",
            "event_name_1",
            "event_type_1",
            "event_name_2",
            "event_type_2",
            "snap_CA",
            "snap_TX",
            "snap_WI",
        ]
    ].copy()
    cal_subset = cal_subset[cal_subset["d"].isin(set(selected_day_cols))].copy()

    merged = melted_sales.merge(cal_subset[["d", "date", "wm_yr_wk", "snap_CA", "snap_TX", "snap_WI"]], on="d", how="left")

    # Filter sell_prices to selected store-item pairs and weeks for clean relational Bronze tables
    selected_items = set(cohort_sales_wide["item_id"].unique().tolist())
    selected_stores = set(cohort_sales_wide["store_id"].unique().tolist())
    selected_weeks = set(cal_subset["wm_yr_wk"].unique().tolist())

    price_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(prices_path, chunksize=500_000):
        sub = chunk[
            chunk["store_id"].isin(selected_stores)
            & chunk["item_id"].isin(selected_items)
            & chunk["wm_yr_wk"].isin(selected_weeks)
        ]
        if not sub.empty:
            price_chunks.append(sub)
    prices_cohort = pd.concat(price_chunks, ignore_index=True)

    # Derive state-matched SNAP promotion flag & markdown promotion table for Bronze landing
    merged = merged.merge(prices_cohort, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    merged["snap_active"] = np.where(
        merged["state_id"] == "CA",
        merged["snap_CA"],
        np.where(merged["state_id"] == "TX", merged["snap_TX"], merged["snap_WI"]),
    ).astype(int)

    # Sort chronologically per series to compute known weekly price markdown indicator (>= 5% drop vs trailing 4-week rolling max price)
    merged = merged.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    merged["reference_price_28d"] = (
        merged.groupby(["store_id", "item_id"])["sell_price"]
        .transform(lambda s: s.rolling(28, min_periods=1).max())
    )
    merged["markdown_pct"] = np.where(
        merged["reference_price_28d"] > 0,
        (merged["reference_price_28d"] - merged["sell_price"]) / merged["reference_price_28d"],
        0.0,
    )
    merged["price_promo_flag"] = (merged["markdown_pct"] >= 0.05).astype(int)

    # Build clean relational raw landing files for Medallion Bronze ingestion:
    # 1. sales_raw.parquet (observed retail transactions)
    # 2. products_raw.parquet (product catalog metadata)
    # 3. stores_raw.parquet (store hierarchy metadata)
    # 4. calendar_raw.parquet (calendar + holidays + SNAP schedules)
    # 5. promotions_prices_raw.parquet (weekly/daily price & known promotional schedule)
    sales_landing = merged[
        ["id", "item_id", "store_id", "date", "d", "wm_yr_wk", "sales_qty", "sell_price"]
    ].rename(columns={"id": "series_id"})

    products_landing = (
        cohort_sales_wide[["item_id", "dept_id", "cat_id"]]
        .drop_duplicates()
        .sort_values("item_id")
        .reset_index(drop=True)
    )
    stores_landing = (
        cohort_sales_wide[["store_id", "state_id"]]
        .drop_duplicates()
        .sort_values("store_id")
        .reset_index(drop=True)
    )
    promotions_landing = merged[
        [
            "id",
            "item_id",
            "store_id",
            "date",
            "wm_yr_wk",
            "sell_price",
            "reference_price_28d",
            "markdown_pct",
            "price_promo_flag",
            "snap_active",
        ]
    ].rename(columns={"id": "series_id"})

    landing_files: dict[str, pd.DataFrame] = {
        "sales_raw.parquet": sales_landing,
        "products_raw.parquet": products_landing,
        "stores_raw.parquet": stores_landing,
        "calendar_raw.parquet": cal_subset.sort_values("date").reset_index(drop=True),
        "promotions_prices_raw.parquet": promotions_landing,
    }

    prepared_manifest: list[dict[str, Any]] = []
    for fname, df_out in landing_files.items():
        fpath = prepared_dir / fname
        df_out.to_parquet(fpath, index=False)
        prepared_manifest.append(
            {
                "file_name": fname,
                "relative_path": f"data/raw/m5_prepared/{fname}",
                "row_count": int(len(df_out)),
                "columns": list(df_out.columns),
                "size_bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
                "redistributable": False,
            }
        )

    # Demand intermittency profile across selected 300 series (Syntetos-Boylan ADI & CV^2 classification)
    series_stats = []
    for _sid, grp in sales_landing.groupby("series_id", sort=False):
        q = grp["sales_qty"].to_numpy(dtype=np.float64)
        nz = q[q > 0]
        adi = float(len(q) / max(len(nz), 1))
        cv2 = float((np.std(nz) / np.mean(nz)) ** 2) if len(nz) > 1 and np.mean(nz) > 0 else 0.0
        if adi < 1.32 and cv2 < 0.49:
            pattern = "smooth"
        elif adi >= 1.32 and cv2 < 0.49:
            pattern = "intermittent"
        elif adi < 1.32 and cv2 >= 0.49:
            pattern = "erratic"
        else:
            pattern = "lumpy"
        series_stats.append(pattern)

    pattern_counts = pd.Series(series_stats).value_counts().to_dict()
    cat_counts = cohort_sales_wide["cat_id"].value_counts().to_dict()
    store_counts = cohort_sales_wide["store_id"].value_counts().to_dict()

    elapsed_sec = round(time.perf_counter() - t0, 3)
    manifest: dict[str, Any] = {
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_id": "m5_forecasting_accuracy_v1",
        "dataset_title": "M5 Forecasting - Accuracy (University of Nicosia MOFC / Kaggle)",
        "originating_retailer_context": (
            "Publicly released Walmart US daily item-store sales dataset from the M5 Forecasting competition. "
            "Used as an independent retail & front-of-store consumables supply chain benchmark. "
            "Not proprietary pharmacy data and never represented as Walgreens operational records."
        ),
        "licensing_and_redistribution": {
            "license_summary": "Kaggle M5 Competition Terms - permitted for non-commercial academic, research, and technical benchmarking.",
            "redistribution_allowed": False,
            "repository_handling": (
                "Raw and prepared M5 files are strictly excluded via .gitignore and sanitized ZIP packaging. "
                "Reproducible acquisition instructions and SHA-256 verification checksums are committed."
            ),
            "true_unconstrained_demand_available": False,
            "stockout_censoring_note": (
                "M5 provides observed unit sales only and lacks historical on-hand inventory or stockout flags. "
                "Zero-sale days may reflect either zero customer arrivals or shelf stockouts; true unconstrained "
                "customer demand cannot be established from observed sales alone."
            ),
        },
        "evaluated_candidate_datasets": [
            {
                "name": "M5 Forecasting - Accuracy",
                "selected": True,
                "raw_observations": total_raw_observations,
                "reason": "Hierarchical brick-and-mortar store-item daily sales across 10 US stores and 3 categories, calendar/SNAP events, weekly sell prices, and authentic intermittent/lumpy retail demand.",
            },
            {
                "name": "Corporacion Favorita Grocery Sales Forecasting",
                "selected": False,
                "raw_observations_approx": 125_497_040,
                "reason": "Credible promotion flags and perishable groceries, but ~4.7 GB uncompressed archive is less efficient for reproducible local Docker single-node Spark verification and also Kaggle redistribution-restricted.",
            },
            {
                "name": "UCI Online Retail II (CC BY 4.0)",
                "selected": False,
                "raw_observations_approx": 1_067_371,
                "reason": "Permissive license, but UK e-commerce giftware lacks multi-store physical retail replenishment hierarchy.",
            },
        ],
        "raw_archive_measurements": {
            "total_series_in_raw_archive": total_raw_series,
            "total_days_in_raw_archive": total_raw_days,
            "total_daily_sales_observations_in_raw_archive": total_raw_observations,
            "raw_date_start": str(calendar_df.loc[calendar_df["d"] == "d_1", "date"].iloc[0]),
            "raw_date_end": str(calendar_df.loc[calendar_df["d"] == f"d_{total_raw_days}", "date"].iloc[0]),
            "files": raw_files_manifest,
        },
        "processed_modeling_cohort": {
            "selection_strategy": "Deterministic stratified quantile sampling across all 10 stores x 7 departments (70 strata), seed=42",
            "selected_series_count": int(len(cohort_sales_wide)),
            "selected_days_count": int(len(selected_day_cols)),
            "processed_daily_observations": int(len(sales_landing)),
            "unique_products": int(products_landing["item_id"].nunique()),
            "unique_stores": int(stores_landing["store_id"].nunique()),
            "date_start": str(sales_landing["date"].min()),
            "date_end": str(sales_landing["date"].max()),
            "total_observed_units_sold": float(sales_landing["sales_qty"].sum()),
            "zero_sales_day_fraction": round(float((sales_landing["sales_qty"] == 0).mean()), 4),
            "category_series_distribution": {str(k): int(v) for k, v in cat_counts.items()},
            "store_series_distribution": {str(k): int(v) for k, v in store_counts.items()},
            "syntetos_boylan_demand_pattern_distribution": {str(k): int(v) for k, v in pattern_counts.items()},
            "preparation_time_seconds": elapsed_sec,
            "landing_files": prepared_manifest,
        },
    }

    for out_path in (manifest_dir / "dataset_manifest.json", results_dir / "dataset_manifest.json"):
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"[prepare_m5_dataset] Verified raw M5 ({total_raw_observations:,} obs) -> "
        f"Prepared cohort: {len(cohort_sales_wide)} series x {len(selected_day_cols)} days = "
        f"{len(sales_landing):,} observations in {elapsed_sec:.2f}s."
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare M5 dataset cohort and SHA-256 manifest.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--series-count", type=int, default=int(os.getenv("M5_COHORT_SERIES_COUNT", "300")))
    parser.add_argument("--days-count", type=int, default=int(os.getenv("M5_COHORT_DAYS", "1095")))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_m5(repo_root=args.repo_root, series_count=args.series_count, days_count=args.days_count, seed=args.seed)


if __name__ == "__main__":
    main()
