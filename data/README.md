# Data Acquisition, Licensing & Manifest Guide

## 1. Selected Primary Dataset: M5 Forecasting - Accuracy

This platform uses the **M5 Forecasting - Accuracy** public retail benchmark dataset (University of Nicosia MOFC / Kaggle, originating from Walmart US brick-and-mortar retail stores across California, Texas, and Wisconsin).

### Why M5 Was Selected Over Alternatives
| Candidate Dataset | Raw Volume | License / Redistribution | Evaluation Outcome |
|---|---:|---|---|
| **M5 Forecasting - Accuracy** | `59,181,090` daily sales observations (`30,490` SKU-store series × `1,941` days) + `6,841,121` weekly price rows + `1,969` calendar days | Free for academic, research & benchmarking use under Kaggle M5 rules; **redistribution prohibited** | **SELECTED** — Physical multi-store retail hierarchy (`state` → `store` → `category` → `department` → `item`), realistic intermittent/lumpy demand, calendar/holiday/SNAP schedules, and weekly store-item pricing. |
| **Corporación Favorita Grocery Sales** | `~125,497,040` rows | Kaggle competition terms; **redistribution prohibited** | Not selected — ~4.7 GB uncompressed archive reduces single-node local Spark reproducibility without adding capability beyond M5. |
| **UCI Online Retail II** | `1,067,371` invoice lines | CC BY 4.0 (redistributable) | Not selected — UK non-store e-commerce giftware lacks physical store replenishment hierarchy. |

---

## 2. Redistribution Compliance & Reproducible Local Preparation

In compliance with M5 competition redistribution terms, **raw M5 CSV/ZIP files are excluded from Git tracking and sanitized repository archives** (`.gitignore` excludes `data/raw/` and `data/lakehouse/`).

Instead, this repository commits:
1. [`data/manifest/dataset_manifest.json`](manifest/dataset_manifest.json) — exact byte sizes, row counts, and **SHA-256 cryptographic hashes** of the verified raw M5 archive and prepared Bronze landing tables.
2. [`scripts/prepare_m5_dataset.py`](../scripts/prepare_m5_dataset.py) — deterministic preparation script (`seed=42`) that extracts a stratified **300 series × 1,095 days = 328,500 daily observation** panel across all 10 stores and all 7 departments.
3. `data/fixtures/ci_retail/` (generated via [`scripts/generate_ci_fixture.py`](../scripts/generate_ci_fixture.py)) — an open-licensed (MIT/CC0) deterministic `10,080`-row synthetic retail fixture exclusively for fast GitHub Actions CI (`DATASET_MODE=ci_fixture`).

### Reproducing the Full M5 Run from a Clean Machine
1. Accept the competition rules at `https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules`.
2. Download the official archive via the Kaggle CLI:
   ```bash
   mkdir -p data/raw/m5/extracted
   kaggle competitions download -c m5-forecasting-accuracy -p data/raw/m5
   unzip data/raw/m5/m5-forecasting-accuracy.zip -d data/raw/m5/extracted
   ```
3. Verify the archive SHA-256 hash matches `0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5` and run preparation:
   ```bash
   docker compose run --rm backend python scripts/prepare_m5_dataset.py
   ```

---

## 3. Critical Data Semantic Distinctions

- **Observed Sales vs. True Unconstrained Demand**: M5 records *observed unit sales* (`sales_qty`). Because M5 does not include historical shelf inventory or out-of-stock indicators, zero-sale days cannot distinguish zero customer arrivals from shelf stockouts. True unconstrained customer demand is therefore unobservable.
- **Known-Future Promotions vs. Realized Markdowns**: Calendar holidays and state SNAP schedules (`snap_CA`, `snap_TX`, `snap_WI`) are known deterministically ahead of time. Price markdown indicators (`price_promo_flag`, defined as ≥5% markdown below trailing 28-day store-item reference price) are only supplied to future forecast horizons when explicitly marked as pre-scheduled at the forecast origin.
- **Observed Data vs. Simulated Inventory**: All starting inventory levels, supplier lead times, reorder points, safety stocks, holding costs, and shortage costs exist exclusively in `inventory_simulation/` and are prominently flagged as **SIMULATED** across API payloads and dashboard screens.
