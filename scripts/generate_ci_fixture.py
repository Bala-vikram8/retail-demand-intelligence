"""
Deterministic open-licensed (MIT/CC0) CI retail demand fixture generator.

Used ONLY for:
1. Fast deterministic GitHub Actions CI workflows (where restricted Kaggle M5 credentials are absent).
2. Controlled failure-injection unit/integration tests.

Never represented as real retailer measurements; tagged explicitly with dataset_id='ci_deterministic_fixture_v1'.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_ci_fixture(repo_root: Path, n_days: int = 420, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    out_dir = repo_root / "data" / "fixtures" / "ci_retail"
    out_dir.mkdir(parents=True, exist_ok=True)

    stores = [
        ("CA_1", "CA"),
        ("CA_2", "CA"),
        ("TX_1", "TX"),
        ("WI_1", "WI"),
    ]
    products = [
        ("HOUSEHOLD_1_101", "HOUSEHOLD_1", "HOUSEHOLD", 11.49, 14.0, "smooth"),
        ("HOUSEHOLD_2_204", "HOUSEHOLD_2", "HOUSEHOLD", 7.99, 6.5, "seasonal"),
        ("FOODS_1_305", "FOODS_1", "FOODS", 3.49, 22.0, "smooth"),
        ("FOODS_3_412", "FOODS_3", "FOODS", 4.99, 9.0, "erratic"),
        ("HOBBIES_1_501", "HOBBIES_1", "HOBBIES", 16.99, 1.4, "intermittent"),
        ("HOBBIES_2_608", "HOBBIES_2", "HOBBIES", 5.29, 0.9, "lumpy"),
    ]

    dates = pd.date_range("2015-03-30", periods=n_days, freq="D")
    cal_rows = []
    for idx, dt in enumerate(dates, start=1):
        iso_year, iso_wk, _ = dt.isocalendar()
        wm_yr_wk = int(f"1{str(iso_year)[-2:]}{int(iso_wk):02d}")
        is_holiday = int((dt.month == 7 and dt.day == 4) or (dt.month == 11 and dt.day in (26, 27)) or (dt.month == 12 and dt.day in (24, 25)) or (dt.month == 1 and dt.day == 1))
        cal_rows.append(
            {
                "d": f"d_{idx}",
                "date": dt.strftime("%Y-%m-%d"),
                "wm_yr_wk": wm_yr_wk,
                "weekday": dt.day_name(),
                "wday": int(dt.dayofweek + 1),
                "month": int(dt.month),
                "year": int(dt.year),
                "event_name_1": "HolidayEvent" if is_holiday else None,
                "event_type_1": "National" if is_holiday else None,
                "event_name_2": None,
                "event_type_2": None,
                "snap_CA": int(dt.day <= 10),
                "snap_TX": int(dt.day in (1, 3, 5, 6, 7, 9, 11, 12, 13, 15)),
                "snap_WI": int(dt.day in (2, 3, 5, 6, 8, 9, 11, 12, 14, 15)),
            }
        )
    calendar_df = pd.DataFrame(cal_rows)

    sales_rows = []
    promo_rows = []
    dow_effect = np.array([0.92, 0.88, 0.90, 0.95, 1.08, 1.28, 1.18])

    for store_id, state_id in stores:
        store_scale = {"CA_1": 1.20, "CA_2": 0.95, "TX_1": 1.05, "WI_1": 0.90}[store_id]
        for item_id, _dept_id, cat_id, base_price, base_rate, pattern in products:
            series_id = f"{item_id}_{store_id}_fixture"
            for idx, cal in enumerate(cal_rows):
                dt = dates[idx]
                seasonal = 1.0 + 0.22 * np.sin(2.0 * np.pi * dt.dayofyear / 365.25)
                snap_active = cal[f"snap_{state_id}"]
                is_promo_week = int((idx // 7) % 6 == 2)
                markdown_pct = 0.15 if is_promo_week else 0.0
                sell_price = round(base_price * (1.0 - markdown_pct), 2)
                promo_lift = 1.38 if is_promo_week else 1.0
                snap_lift = 1.12 if (snap_active and cat_id == "FOODS") else 1.0
                holiday_lift = 1.25 if cal["event_name_1"] else 1.0

                lam = base_rate * store_scale * dow_effect[dt.dayofweek] * seasonal * promo_lift * snap_lift * holiday_lift
                if pattern in ("intermittent", "lumpy"):
                    active = rng.random() < (0.34 if pattern == "intermittent" else 0.24)
                    qty = int(rng.poisson(max(lam * 2.4, 0.5))) if active else 0
                elif pattern == "erratic":
                    qty = int(rng.negative_binomial(n=2, p=2.0 / (2.0 + max(lam, 0.2))))
                else:
                    qty = int(rng.poisson(max(lam, 0.1)))

                sales_rows.append(
                    {
                        "series_id": series_id,
                        "item_id": item_id,
                        "store_id": store_id,
                        "date": cal["date"],
                        "d": cal["d"],
                        "wm_yr_wk": cal["wm_yr_wk"],
                        "sales_qty": qty,
                        "sell_price": sell_price,
                    }
                )
                promo_rows.append(
                    {
                        "series_id": series_id,
                        "item_id": item_id,
                        "store_id": store_id,
                        "date": cal["date"],
                        "wm_yr_wk": cal["wm_yr_wk"],
                        "sell_price": sell_price,
                        "reference_price_28d": base_price,
                        "markdown_pct": markdown_pct,
                        "price_promo_flag": is_promo_week,
                        "snap_active": snap_active,
                    }
                )

    products_df = pd.DataFrame(
        [{"item_id": p[0], "dept_id": p[1], "cat_id": p[2]} for p in products]
    )
    stores_df = pd.DataFrame([{"store_id": s[0], "state_id": s[1]} for s in stores])
    sales_df = pd.DataFrame(sales_rows)
    promos_df = pd.DataFrame(promo_rows)

    tables = {
        "sales_raw.parquet": sales_df,
        "products_raw.parquet": products_df,
        "stores_raw.parquet": stores_df,
        "calendar_raw.parquet": calendar_df,
        "promotions_prices_raw.parquet": promos_df,
    }
    meta_files = []
    for fname, df in tables.items():
        p = out_dir / fname
        df.to_parquet(p, index=False)
        meta_files.append(
            {
                "file_name": fname,
                "row_count": int(len(df)),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    fixture_manifest = {
        "dataset_id": "ci_deterministic_fixture_v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "license": "MIT / CC0 Synthetic Deterministic CI Fixture",
        "is_synthetic_ci_fixture": True,
        "series_count": len(stores) * len(products),
        "days_count": n_days,
        "total_observations": int(len(sales_df)),
        "files": meta_files,
    }
    (out_dir / "fixture_manifest.json").write_text(json.dumps(fixture_manifest, indent=2), encoding="utf-8")
    print(f"[generate_ci_fixture] Generated {len(sales_df):,} CI observations across {len(stores)*len(products)} series.")
    return fixture_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    generate_ci_fixture(args.repo_root)


if __name__ == "__main__":
    main()
