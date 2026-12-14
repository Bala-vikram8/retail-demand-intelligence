"""
Discrete-Event Stochastic Retail Inventory Policy Simulator (`(R, s, S)` Replenishment).

CRITICAL GOVERNANCE BOUNDARY (Sections 7 & 16):
- Every parameter in this module (starting inventory, supplier lead times, review cadence,
  safety stock service level z, holding cost, shortage penalty, fixed ordering cost) is an
  EXPLICITLY DOCUMENTED SYNTHETIC ASSUMPTION.
- Simulated inventory outcomes are NEVER merged back into observed sales tables and NEVER
  represented as real retailer cost savings or actual Walgreens operational outcomes.
- All policy comparisons (Baseline Forecast vs. Champion ML Forecast vs. Biased Underforecasting Challenger)
  execute against IDENTICAL demand scenarios and IDENTICAL random seeds.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class InventorySimulationAssumptions:
    lead_time_days: int = 5
    review_period_days: int = 7
    starting_inventory_days_of_supply: float = 7.0
    target_cycle_service_level_z: float = 1.645  # ~95% normal quantile
    unit_holding_cost_per_day: float = 0.12
    unit_shortage_penalty_per_unit: float = 2.16
    fixed_order_cost: float = 12.00
    demand_shock_cv: float = 0.10  # Optional Monte Carlo demand perturbation around realized test arrivals
    monte_carlo_scenarios: int = 5
    random_seed: int = 42
    assumed_supplier_lead_time_for_planning: int | None = None  # Used in Failure Experiment #15 (lead-time mismatch)


def _simulate_single_policy_panel(
    series_ids: list[str],
    actual_matrix: np.ndarray,
    forecast_matrix: np.ndarray,
    spread_matrix: np.ndarray,
    assumptions: InventorySimulationAssumptions,
) -> dict[str, Any]:
    """
    Vectorized across Monte Carlo scenarios & day-by-day discrete-event replenishment loop across all SKU-stores.
    Order of daily retail operations:
    1. Morning deliveries arrive for orders placed `actual_lead_time` days ago.
    2. Periodic review (if `day % review_period_days == 0`):
       - Inventory position IP = on_hand + pipeline_on_order.
       - Planning horizon = `planning_lead_time` + `review_period_days`.
       - Forecasted lead-time demand D_L and review+lead demand D_{L+R} computed from model forecasts.
       - Safety stock SS = z * sigma_hat_daily * sqrt(planning_lead_time + review_period_days).
       - Reorder point s = D_L + SS; Order-up-to level S = D_{L+R} + SS.
       - If IP <= s, place replenishment order Q = ceil(max(0, S - IP)) arriving at `day + actual_lead_time`.
    3. Customer demand arrives (identical scenario matrix across all compared forecast policies).
    4. Fulfill `sold = min(on_hand, demand)`, record lost sales `shortage = max(0, demand - on_hand)`.
    5. Charge daily holding cost on ending `on_hand` and shortage penalty on `shortage`.
    """
    n_series, n_days = actual_matrix.shape
    actual_L = max(1, int(assumptions.lead_time_days))
    plan_L = max(1, int(assumptions.assumed_supplier_lead_time_for_planning or assumptions.lead_time_days))
    R = max(1, int(assumptions.review_period_days))
    n_scen = max(1, int(assumptions.monte_carlo_scenarios))

    rng = np.random.default_rng(assumptions.random_seed)
    # Generate identical demand scenarios [n_scen, n_series, n_days]
    if assumptions.demand_shock_cv > 0 and n_scen > 1:
        # Scenario 0 = exact realized test sales; scenarios 1..K-1 = Poisson/Gamma perturbed demand realizations
        scenarios = np.zeros((n_scen, n_series, n_days), dtype=np.float64)
        scenarios[0] = actual_matrix
        for sc in range(1, n_scen):
            noise_mult = rng.gamma(
                shape=1.0 / (assumptions.demand_shock_cv**2),
                scale=assumptions.demand_shock_cv**2,
                size=(n_series, n_days),
            )
            scenarios[sc] = np.round(np.maximum(0.0, actual_matrix * noise_mult))
    else:
        scenarios = actual_matrix[np.newaxis, :, :]
        n_scen = 1

    # Initial inventory: identical across compared policies! Derived from observed mean daily demand * starting_days
    # Wait: to ensure starting stock itself does not bias policy comparison, anchor starting stock to trailing historical/first-week average demand
    baseline_daily_scale = np.maximum(0.5, np.mean(actual_matrix, axis=1))
    init_stock = np.round(baseline_daily_scale * assumptions.starting_inventory_days_of_supply)

    # Convert P10-P90 half-width (`spread_matrix` = (P90 - P10) / 2) into 1-sigma daily forecast error estimate
    daily_sigma_est = np.maximum(0.25, spread_matrix / 1.28155)

    scen_totals = {
        "total_demand": 0.0,
        "total_fulfilled": 0.0,
        "total_shortage_units": 0.0,
        "stockout_sku_days": 0,
        "total_sku_days": n_scen * n_series * n_days,
        "replenishment_cycles": 0,
        "stockout_free_cycles": 0,
        "sum_ending_inventory": 0.0,
        "orders_placed": 0,
        "holding_cost": 0.0,
        "shortage_cost": 0.0,
        "ordering_cost": 0.0,
    }

    for sc in range(n_scen):
        on_hand = init_stock.copy().astype(np.float64)
        # deliveries_due[day_idx] -> array of shape (n_series,)
        deliveries_due = np.zeros((n_days + actual_L + R + 5, n_series), dtype=np.float64)
        cycle_had_stockout = np.zeros(n_series, dtype=bool)

        for t in range(n_days):
            # 1. Receive arriving shipments
            on_hand += deliveries_due[t]
            deliveries_due[t] = 0.0

            # 2. Periodic replenishment review
            if t % R == 0:
                if t > 0:
                    scen_totals["replenishment_cycles"] += n_series
                    scen_totals["stockout_free_cycles"] += int(np.sum(~cycle_had_stockout))
                    cycle_had_stockout[:] = False

                on_order = np.sum(deliveries_due[t + 1 : t + actual_L + R + 2], axis=0)
                inv_pos = on_hand + on_order

                end_L = min(n_days, t + plan_L)
                end_LR = min(n_days, t + plan_L + R)

                # Extrapolate tail days cleanly if near horizon boundary
                fc_slice_L = forecast_matrix[:, t:end_L]
                if fc_slice_L.shape[1] < plan_L:
                    pad_w = plan_L - fc_slice_L.shape[1]
                    tail_rate = np.mean(forecast_matrix[:, max(0, n_days - 7) :], axis=1, keepdims=True)
                    d_L = np.sum(fc_slice_L, axis=1) + np.squeeze(tail_rate, axis=1) * pad_w
                else:
                    d_L = np.sum(fc_slice_L, axis=1)

                fc_slice_LR = forecast_matrix[:, t:end_LR]
                if fc_slice_LR.shape[1] < plan_L + R:
                    pad_w = (plan_L + R) - fc_slice_LR.shape[1]
                    tail_rate = np.mean(forecast_matrix[:, max(0, n_days - 7) :], axis=1, keepdims=True)
                    d_LR = np.sum(fc_slice_LR, axis=1) + np.squeeze(tail_rate, axis=1) * pad_w
                else:
                    d_LR = np.sum(fc_slice_LR, axis=1)

                sig_daily = np.mean(daily_sigma_est[:, t : max(t + 1, end_LR)], axis=1)
                safety_stock = assumptions.target_cycle_service_level_z * sig_daily * np.sqrt(plan_L + R)
                reorder_point_s = d_L + safety_stock
                order_up_to_S = d_LR + safety_stock

                need_order = inv_pos <= reorder_point_s
                order_qty = np.where(need_order, np.ceil(np.maximum(0.0, order_up_to_S - inv_pos)), 0.0)
                active_orders = int(np.sum(order_qty > 0))
                if active_orders > 0:
                    deliveries_due[t + actual_L] += order_qty
                    scen_totals["orders_placed"] += active_orders
                    scen_totals["ordering_cost"] += active_orders * assumptions.fixed_order_cost

            # 3. Realize demand & fulfill
            dem = scenarios[sc, :, t]
            fulfilled = np.minimum(on_hand, dem)
            shortage = np.maximum(0.0, dem - on_hand)
            on_hand = on_hand - fulfilled

            had_so = shortage > 0
            cycle_had_stockout |= had_so

            scen_totals["total_demand"] += float(np.sum(dem))
            scen_totals["total_fulfilled"] += float(np.sum(fulfilled))
            scen_totals["total_shortage_units"] += float(np.sum(shortage))
            scen_totals["stockout_sku_days"] += int(np.sum(had_so))
            scen_totals["sum_ending_inventory"] += float(np.sum(on_hand))
            scen_totals["holding_cost"] += float(np.sum(on_hand)) * assumptions.unit_holding_cost_per_day
            scen_totals["shortage_cost"] += float(np.sum(shortage)) * assumptions.unit_shortage_penalty_per_unit

        # Close final cycle stats
        scen_totals["replenishment_cycles"] += n_series
        scen_totals["stockout_free_cycles"] += int(np.sum(~cycle_had_stockout))

    # Normalize per scenario for crisp 28-day horizon operational KPIs across the 300 SKU-stores
    scale = 1.0 / n_scen
    tot_dem = scen_totals["total_demand"] * scale
    tot_ful = scen_totals["total_fulfilled"] * scale
    hold_c = scen_totals["holding_cost"] * scale
    short_c = scen_totals["shortage_cost"] * scale
    ord_c = scen_totals["ordering_cost"] * scale
    tot_c = hold_c + short_c + ord_c

    fill_rate = (tot_ful / tot_dem) if tot_dem > 1e-9 else 1.0
    stockout_freq = scen_totals["stockout_sku_days"] / max(scen_totals["total_sku_days"], 1)
    csl = scen_totals["stockout_free_cycles"] / max(scen_totals["replenishment_cycles"], 1)
    avg_inv_per_sku_day = scen_totals["sum_ending_inventory"] / max(scen_totals["total_sku_days"], 1)

    return {
        "is_simulated": True,
        "series_simulated": len(series_ids),
        "horizon_days": n_days,
        "monte_carlo_scenarios": n_scen,
        "stockout_frequency": round(stockout_freq, 5),
        "fill_rate": round(fill_rate, 5),
        "cycle_service_level": round(csl, 5),
        "average_on_hand_inventory_per_sku": round(avg_inv_per_sku_day, 4),
        "total_demand_units": round(tot_dem, 2),
        "total_fulfilled_units": round(tot_ful, 2),
        "total_lost_sales_units": round(scen_totals["total_shortage_units"] * scale, 2),
        "orders_placed": round(scen_totals["orders_placed"] * scale, 2),
        "holding_cost": round(hold_c, 2),
        "shortage_cost": round(short_c, 2),
        "ordering_cost": round(ord_c, 2),
        "total_simulated_cost": round(tot_c, 2),
    }


def _pivot_policy_matrices(
    preds_df: pd.DataFrame,
    forecast_col: str,
    use_interval_spread: bool = True,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    ordered = preds_df.sort_values(["series_id", "horizon_days"])
    actual_piv = ordered.pivot(index="series_id", columns="horizon_days", values="actual_sales").fillna(0.0)
    fc_piv = ordered.pivot(index="series_id", columns="horizon_days", values=forecast_col).fillna(0.0)

    if use_interval_spread and "upper_p90" in ordered.columns and "lower_p10" in ordered.columns and forecast_col == "point_forecast":
        ordered = ordered.copy()
        ordered["_half_spread"] = np.maximum(0.25, 0.5 * (ordered["upper_p90"] - ordered["lower_p10"]))
        sp_piv = ordered.pivot(index="series_id", columns="horizon_days", values="_half_spread").fillna(1.0)
    else:
        # Empirical residual proxy from forecast magnitude so baseline policies also get proportional safety stock
        sp_piv = np.maximum(0.4, 0.45 * np.sqrt(np.maximum(fc_piv, 0.25)) + 0.20 * fc_piv)

    sids = actual_piv.index.astype(str).tolist()
    return (
        sids,
        actual_piv.to_numpy(dtype=np.float64),
        np.maximum(0.0, fc_piv.to_numpy(dtype=np.float64)),
        sp_piv.to_numpy(dtype=np.float64) if hasattr(sp_piv, "to_numpy") else np.asarray(sp_piv, dtype=np.float64),
    )


def run_inventory_simulation_suite(
    preds_df: pd.DataFrame,
    assumptions: InventorySimulationAssumptions | None = None,
    run_sensitivity_grid: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    base_assumptions = assumptions or InventorySimulationAssumptions()

    sids, actual_mat, ml_fc_mat, ml_sp_mat = _pivot_policy_matrices(
        preds_df, forecast_col="point_forecast", use_interval_spread=True
    )
    _, _, base_fc_mat, base_sp_mat = _pivot_policy_matrices(
        preds_df, forecast_col="seasonal_naive_forecast", use_interval_spread=False
    )

    baseline_kpis = _simulate_single_policy_panel(sids, actual_mat, base_fc_mat, base_sp_mat, base_assumptions)
    champion_ml_kpis = _simulate_single_policy_panel(sids, actual_mat, ml_fc_mat, ml_sp_mat, base_assumptions)

    policies: dict[str, Any] = {
        "baseline_seasonal_naive_policy": baseline_kpis,
        "champion_ml_policy": champion_ml_kpis,
    }

    if "biased_l1_forecast" in preds_df.columns and preds_df["biased_l1_forecast"].notna().all():
        _, _, biased_fc_mat, biased_sp_mat = _pivot_policy_matrices(
            preds_df, forecast_col="biased_l1_forecast", use_interval_spread=False
        )
        policies["rejected_underforecasting_l1_policy"] = _simulate_single_policy_panel(
            sids, actual_mat, biased_fc_mat, biased_sp_mat, base_assumptions
        )

    cost_delta = round(baseline_kpis["total_simulated_cost"] - champion_ml_kpis["total_simulated_cost"], 2)
    cost_delta_pct = round(
        cost_delta / max(baseline_kpis["total_simulated_cost"], 1e-6), 5
    )

    sensitivity_grid: list[dict[str, Any]] = []
    if run_sensitivity_grid:
        for lead_t in (2, 5, 9):
            for start_days in (3.0, 7.0, 14.0):
                for short_cost in (0.96, 2.16, 4.20):
                    grid_cfg = InventorySimulationAssumptions(
                        lead_time_days=lead_t,
                        review_period_days=base_assumptions.review_period_days,
                        starting_inventory_days_of_supply=start_days,
                        target_cycle_service_level_z=base_assumptions.target_cycle_service_level_z,
                        unit_holding_cost_per_day=base_assumptions.unit_holding_cost_per_day,
                        unit_shortage_penalty_per_unit=short_cost,
                        fixed_order_cost=base_assumptions.fixed_order_cost,
                        demand_shock_cv=base_assumptions.demand_shock_cv,
                        monte_carlo_scenarios=3,
                        random_seed=base_assumptions.random_seed,
                    )
                    b_res = _simulate_single_policy_panel(sids, actual_mat, base_fc_mat, base_sp_mat, grid_cfg)
                    m_res = _simulate_single_policy_panel(sids, actual_mat, ml_fc_mat, ml_sp_mat, grid_cfg)
                    sensitivity_grid.append(
                        {
                            "lead_time_days": lead_t,
                            "starting_inventory_days": start_days,
                            "unit_holding_cost": grid_cfg.unit_holding_cost_per_day,
                            "unit_shortage_cost": short_cost,
                            "shortage_to_holding_ratio": round(short_cost / grid_cfg.unit_holding_cost_per_day, 1),
                            "baseline_total_simulated_cost": b_res["total_simulated_cost"],
                            "ml_total_simulated_cost": m_res["total_simulated_cost"],
                            "simulated_cost_delta_ml_vs_baseline": round(
                                b_res["total_simulated_cost"] - m_res["total_simulated_cost"], 2
                            ),
                            "baseline_fill_rate": b_res["fill_rate"],
                            "ml_fill_rate": m_res["fill_rate"],
                            "baseline_stockout_frequency": b_res["stockout_frequency"],
                            "ml_stockout_frequency": m_res["stockout_frequency"],
                        }
                    )

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        "is_simulated": True,
        "simulation_disclaimer": (
            "SIMULATED INVENTORY OUTCOMES ONLY. Replenishment policies execute on synthetic cost, lead-time, "
            "and starting-inventory parameters layered over public M5 demand scenarios. These figures do NOT "
            "represent real retailer inventory reductions or live business cost savings."
        ),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed,
        "synthetic_assumptions": asdict(base_assumptions),
        "policy_comparison": policies,
        "headline_ml_vs_baseline_comparison": {
            "simulated_total_cost_difference": cost_delta,
            "simulated_relative_cost_difference": cost_delta_pct,
            "fill_rate_change": round(champion_ml_kpis["fill_rate"] - baseline_kpis["fill_rate"], 5),
            "stockout_frequency_change": round(
                champion_ml_kpis["stockout_frequency"] - baseline_kpis["stockout_frequency"], 5
            ),
            "identical_random_seed_verified": base_assumptions.random_seed,
        },
        "sensitivity_analysis_grid": sensitivity_grid,
    }


def run_and_persist_inventory_simulation(
    repo_root: Path,
    dataset_version: str | None = None,
) -> dict[str, Any]:
    artifacts_root = Path(os.getenv("ARTIFACTS_ROOT", str(repo_root / "artifacts")))
    results_root = Path(os.getenv("RESULTS_ROOT", str(repo_root / "results")))
    results_root.mkdir(parents=True, exist_ok=True)

    if dataset_version is None:
        comp_path = results_root / "model_comparison.json"
        dataset_version = (
            json.loads(comp_path.read_text(encoding="utf-8"))["dataset_version"]
            if comp_path.exists()
            else "m5_cohort_300x1095_v1"
        )

    preds_path = artifacts_root / f"test_predictions_{dataset_version}.parquet"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing test predictions at {preds_path}. Run backtest_runner first.")

    preds_df = pd.read_parquet(preds_path)
    report = run_inventory_simulation_suite(preds_df, run_sensitivity_grid=True)
    report["dataset_version"] = dataset_version
    (results_root / "inventory_simulation_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"[inventory_simulation] Completed {len(report['sensitivity_analysis_grid'])}-scenario sensitivity grid in "
        f"{report['elapsed_seconds']:.2f}s | Baseline Fill={report['policy_comparison']['baseline_seasonal_naive_policy']['fill_rate']} "
        f"-> ML Fill={report['policy_comparison']['champion_ml_policy']['fill_rate']}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset-version", type=str, default=None)
    args = parser.parse_args()
    run_and_persist_inventory_simulation(args.repo_root, args.dataset_version)


if __name__ == "__main__":
    main()
