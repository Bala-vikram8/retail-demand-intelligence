# Data Governance, Lineage & Semantic Contract (`docs/DATA_GOVERNANCE.md`)

## 1. Source Provenance & Licensing
- **Primary Empirical Dataset**: **M5 Forecasting - Accuracy** (Makridakis, Spiliotis, & Assimakopoulos, University of Nicosia MOFC / Kaggle).
  - **Source Retailer**: Publicly released aggregated item-store daily unit sales from 10 Walmart US stores across California (`CA_1..4`), Texas (`TX_1..3`), and Wisconsin (`WI_1..3`).
  - **Redistribution Restriction**: Under Kaggle M5 competition rules, raw data files cannot be redistributed in public code repositories or downloadable code archives.
  - **Compliance Controls**:
    1. `.gitignore` blocks `data/raw/`, `data/lakehouse/`, `data/bronze/`, `data/silver/`, `data/gold/`, and `data/quarantine/`.
    2. Packaging script `scripts/create_sanitized_zip.py` enforces an allowlist check verifying zero raw M5 files or `.env` secrets enter the deliverable archive.
    3. Cryptographic provenance is preserved in `data/manifest/dataset_manifest.json` using verified SHA-256 digests (`m5-forecasting-accuracy.zip`: `0349ba38a2efd30d0f5acc6394c1110e140e1a990c650d7b5ca44c5b25dd12f5`).
- **Fast CI Synthetic Fixture**: `data/fixtures/ci_retail/` is generated deterministically via `scripts/generate_ci_fixture.py` under MIT/CC0 terms (`10,080` rows across 24 synthetic SKU-store series) strictly for fast automated CI testing.

---

## 2. Explicit Domain & Entity Definitions

| Concept | Field / Table Scope | Exact Operational Definition | Constraint / Boundary |
|---|---|---|---|
| **Observed Retail Sales** | `sales_qty` (`bronze_sales`, `silver_sales`, `gold_demand_features`) | Completed daily point-of-sale unit quantity sold for `(item_id, store_id, date)`. | Right-censored by shelf stock availability (`sales_qty = min(customer_demand, available_stock)`). |
| **Actual Customer Demand** | *Latent / Unobserved in M5* | True unconstrained customer purchase intent at current shelf price. | **Cannot be established from M5** because M5 omits historical shelf inventory and out-of-stock flags. |
| **Product Availability** | *Unavailable in M5* (`in_stock_assumed` in Silver QA) | Indicator of whether shelf inventory was > 0 throughout store operating hours. | Long consecutive zero-sale runs (`>= 21` days) on normally active SKUs are flagged as `potential_stockout_or_delist_flag` for diagnostic visibility, not imputed as synthetic sales. |
| **Promotional Activity** | `snap_active`, `is_holiday_event`, `known_price_promo_flag` | Statutory holidays, state SNAP benefit disbursement schedules, and pre-committed weekly price markdowns (`>= 5%` below trailing 28-day reference price). | Future `known_price_promo_flag` may be used for `t > t_0` **only** when scheduled at forecast origin `t_0`. Unannounced future price drops are masked out at inference time. |
| **Simulated Inventory Levels** | `inventory_simulation` / `inventory_simulation_runs` | Synthetic on-hand, on-order, backorder/lost-sales state simulated under `(R, s, S)` replenishment policies. | **Strictly isolated** from observed Medallion tables; never joined back into training data; always labeled `SIMULATED`. |
| **Supplier Lead Times & Costs** | `lead_time_days`, `unit_holding_cost`, `unit_shortage_cost`, `fixed_order_cost` | Explicitly parameterized synthetic supply chain assumptions (`L in {2, 5, 9}` days; configurable holding & stockout penalty rates). | Evaluated across sensitivity grids rather than claimed as proprietary retailer contract terms. |

---

## 3. Medallion Data Quality & Quarantine Policy

```mermaid
flowchart LR
    RAW["Landing Parquet/CSV + SHA256 Manifest"] --> BRZ["Bronze Delta Tables (Append/Versioned + Provenance)"]
    BRZ --> VAL["Silver PySpark Schema & DQ Rules"]
    VAL -->|Valid & Deduped| SLV["Silver Delta Tables (Clean Normalized Panel)"]
    VAL -->|Rejected Rows| QRN["Silver Quarantine Delta Table (Reason + Batch ID + Payload)"]
    SLV --> GLD["Gold Delta Feature Store (Origin-Shifted Lags & Covariates)"]
```

### Silver Quarantine Rules (`silver_quarantine`)
Records failing any of the following rules are **never silently dropped**; they are written atomically to `silver_quarantine` with `rejection_reason`, `batch_id`, `dataset_version`, and `quarantined_at_utc`:
1. `NULL_PRIMARY_KEY`: Missing `item_id`, `store_id`, or `date`.
2. `MALFORMED_DATE`: Unparseable ISO calendar date.
3. `NEGATIVE_SALES_QTY`: `sales_qty < 0` (unreconciled return anomaly / corrupt feed).
4. `INVALID_SELL_PRICE`: `sell_price <= 0` when price record is populated.
5. `DUPLICATE_SERIES_DATE`: Duplicate `(series_id, date)` transaction entries — deterministic latest `_ingestion_ts` winner retained in Silver, excess duplicates logged to `silver_quarantine` for auditability.
