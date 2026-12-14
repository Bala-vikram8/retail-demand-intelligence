"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Boxes,
  CheckCircle2,
  Clock,
  Database,
  GitBranch,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Store,
  Tag,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import { ApiError, apiFetch, UserRole } from "@/lib/api";
import { ForecastPoint, ForecastRibbonChart, MetricBarComparison } from "@/components/Charts";

type TabId =
  | "overview"
  | "catalog"
  | "historical"
  | "workbench"
  | "actual_vs_pred"
  | "accuracy"
  | "bias"
  | "promotions"
  | "comparison"
  | "inventory"
  | "registry"
  | "jobs"
  | "data_quality"
  | "monitoring";

const TABS: { id: TabId; label: string; group: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "overview", label: "Executive Overview", group: "Operations", icon: Layers },
  { id: "catalog", label: "Product & Store Selection", group: "Operations", icon: Store },
  { id: "historical", label: "Historical Sales", group: "Operations", icon: Clock },
  { id: "workbench", label: "Forecasting Workbench", group: "Forecasting", icon: Sliders },
  { id: "actual_vs_pred", label: "Actual vs. Predicted", group: "Forecasting", icon: TrendingUp },
  { id: "accuracy", label: "Forecast Accuracy", group: "Evaluation", icon: BarChart3 },
  { id: "bias", label: "Forecast Bias", group: "Evaluation", icon: TrendingDown },
  { id: "promotions", label: "Promotion Analysis", group: "Evaluation", icon: Tag },
  { id: "comparison", label: "Model Comparison", group: "Evaluation", icon: Sparkles },
  { id: "inventory", label: "Inventory Simulation", group: "Planning", icon: Boxes },
  { id: "registry", label: "Model Registry", group: "MLOps", icon: GitBranch },
  { id: "jobs", label: "Training & Batch Jobs", group: "MLOps", icon: Play },
  { id: "data_quality", label: "Data Quality", group: "Governance", icon: Database },
  { id: "monitoring", label: "Monitoring & Alerts", group: "Governance", icon: Activity },
];

function pct(v: number | null | undefined, digits = 2): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "N/A";
  return `${(v * 100).toFixed(digits)}%`;
}

function num(v: number | null | undefined, digits = 3): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "N/A";
  return v.toFixed(digits);
}

export default function RetailDemandConsole() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [role, setRole] = useState<UserRole>("administrator");
  const [loading, setLoading] = useState<boolean>(true);
  const [actionBusy, setActionBusy] = useState<boolean>(false);
  const [bannerError, setBannerError] = useState<string | null>(null);
  const [bannerSuccess, setBannerSuccess] = useState<string | null>(null);

  // Core data payloads
  const [overview, setOverview] = useState<any>(null);
  const [catalog, setCatalog] = useState<any>(null);
  const [selectedStore, setSelectedStore] = useState<string>("CA_1");
  const [selectedCategory, setSelectedCategory] = useState<string>("ALL");
  const [selectedSeriesId, setSelectedSeriesId] = useState<string>("");

  const [historicalData, setHistoricalData] = useState<any>(null);
  const [forecastsData, setForecastsData] = useState<any>(null);
  const [comparisonData, setComparisonData] = useState<any>(null);
  const [experimentsData, setExperimentsData] = useState<any>(null);
  const [inventoryData, setInventoryData] = useState<any>(null);
  const [registryData, setRegistryData] = useState<any>(null);
  const [jobsData, setJobsData] = useState<any>(null);
  const [dqData, setDqData] = useState<any>(null);
  const [monitoringData, setMonitoringData] = useState<any>(null);
  const [systemMetrics, setSystemMetrics] = useState<any>(null);
  const [unarrivedActualsMode, setUnarrivedActualsMode] = useState<boolean>(false);

  // Interactive workbench & simulation form states
  const [wbHorizon, setWbHorizon] = useState<number>(28);
  const [wbPromoKnown, setWbPromoKnown] = useState<boolean>(true);
  const [wbIncludeActuals, setWbIncludeActuals] = useState<boolean>(true);

  const [simLeadTime, setSimLeadTime] = useState<number>(5);
  const [simReviewDays, setSimReviewDays] = useState<number>(7);
  const [simStartDays, setSimStartDays] = useState<number>(7);
  const [simHoldingCost, setSimHoldingCost] = useState<number>(0.12);
  const [simShortageCost, setSimShortageCost] = useState<number>(2.16);
  const [simOrderCost, setSimOrderCost] = useState<number>(12.0);
  const [promoteReason, setPromoteReason] = useState<string>(
    "Validated WAPE improvement and acceptable directional signed bias within [-8%, +8%] gate."
  );

  const loadAllPlatformData = useCallback(
    async (currentRole: UserRole, unarrivedFlag: boolean) => {
      setLoading(true);
      setBannerError(null);
      try {
        const [ov, cat, comp, exp, inv, reg, jobs, dq, mon, sys] = await Promise.all([
          apiFetch<any>("/api/v1/executive/overview", currentRole),
          apiFetch<any>("/api/v1/catalog/series", currentRole),
          apiFetch<any>("/api/v1/models/comparison", currentRole),
          apiFetch<any>("/api/v1/experiments/history", currentRole),
          apiFetch<any>("/api/v1/inventory/simulations/latest", currentRole),
          apiFetch<any>("/api/v1/models/registry", currentRole),
          apiFetch<any>("/api/v1/training/jobs?limit=25", currentRole),
          apiFetch<any>("/api/v1/data-quality/report", currentRole),
          apiFetch<any>(
            `/api/v1/monitoring/summary?simulate_unarrived_actuals=${unarrivedFlag}`,
            currentRole
          ),
          apiFetch<any>("/api/v1/system/metrics", currentRole),
        ]);

        setOverview(ov);
        setCatalog(cat);
        setComparisonData(comp);
        setExperimentsData(exp);
        setInventoryData(inv);
        setRegistryData(reg);
        setJobsData(jobs);
        setDqData(dq);
        setMonitoringData(mon);
        setSystemMetrics(sys);

        if (cat?.series?.length > 0 && !selectedSeriesId) {
          const defaultS =
            cat.series.find((s: any) => s.store_id === "CA_1" && s.cat_id === "FOODS") || cat.series[0];
          setSelectedStore(defaultS.store_id);
          setSelectedSeriesId(defaultS.series_id);
        }
      } catch (err: any) {
        const msg = err instanceof ApiError ? `${err.errorCode}: ${err.message}` : String(err);
        setBannerError(msg);
      } finally {
        setLoading(false);
      }
    },
    [selectedSeriesId]
  );

  const loadSeriesSpecificData = useCallback(
    async (seriesId: string, currentRole: UserRole) => {
      if (!seriesId) return;
      try {
        const [hist, fc] = await Promise.all([
          apiFetch<any>(
            `/api/v1/catalog/historical-sales?series_id=${encodeURIComponent(seriesId)}&trailing_days=120`,
            currentRole
          ),
          apiFetch<any>(
            `/api/v1/forecasts?series_id=${encodeURIComponent(seriesId)}&limit=60`,
            currentRole
          ),
        ]);
        setHistoricalData(hist);
        setForecastsData(fc);
      } catch (err: any) {
        const msg = err instanceof ApiError ? `${err.errorCode}: ${err.message}` : String(err);
        setBannerError(msg);
      }
    },
    []
  );

  useEffect(() => {
    loadAllPlatformData(role, unarrivedActualsMode);
  }, [role, unarrivedActualsMode, loadAllPlatformData]);

  useEffect(() => {
    if (selectedSeriesId) {
      loadSeriesSpecificData(selectedSeriesId, role);
    }
  }, [selectedSeriesId, role, loadSeriesSpecificData]);

  const filteredCatalogSeries = useMemo(() => {
    const all = catalog?.series || [];
    return all.filter((s: any) => {
      const storeOk = !selectedStore || selectedStore === "ALL" || s.store_id === selectedStore;
      const catOk = !selectedCategory || selectedCategory === "ALL" || s.cat_id === selectedCategory;
      return storeOk && catOk;
    });
  }, [catalog, selectedStore, selectedCategory]);

  const championModelName: string =
    overview?.active_champion?.model_name ||
    comparisonData?.comparison?.selected_champion_model ||
    "LightGBM_Global";

  const allModels: any[] = comparisonData?.comparison?.models || [];
  const championSegmented =
    comparisonData?.segmented_diagnostics?.segmented_by_model?.[championModelName] || {};

  // Chart data transformations
  const historicalChartPoints: ForecastPoint[] = useMemo(() => {
    const obs = historicalData?.observations || [];
    return obs.map((o: any) => ({
      label: o.date.slice(5),
      actual: o.observed_sales_qty,
      rollingMean: o.rolling_mean_28,
      promoFlag: o.known_promo_flag || o.snap_active || o.is_holiday_event ? 1 : 0,
    }));
  }, [historicalData]);

  const actualVsPredPoints: ForecastPoint[] = useMemo(() => {
    const preds = forecastsData?.predictions || [];
    return preds.map((p: any) => ({
      label: `h${p.horizon_days} (${p.target_date.slice(5)})`,
      actual: p.actual_sales,
      predicted: p.point_forecast,
      lower: p.lower_p10,
      upper: p.upper_p90,
    }));
  }, [forecastsData]);

  // Interactive mutations
  const handleRunBatchForecast = async () => {
    setActionBusy(true);
    setBannerError(null);
    setBannerSuccess(null);
    try {
      const resp = await apiFetch<any>("/api/v1/forecasts/generate", role, {
        method: "POST",
        body: JSON.stringify({
          horizon_days: wbHorizon,
          store_id: selectedStore !== "ALL" ? selectedStore : null,
          future_promo_known_at_origin: wbPromoKnown,
          include_realized_actuals: wbIncludeActuals,
        }),
      });
      setBannerSuccess(`Queued batch forecast job ${resp.job_id.slice(0, 8)} (${resp.status}).`);
      setTimeout(() => {
        loadAllPlatformData(role, unarrivedActualsMode);
        if (selectedSeriesId) loadSeriesSpecificData(selectedSeriesId, role);
      }, 2500);
    } catch (err: any) {
      setBannerError(err instanceof ApiError ? `${err.errorCode}: ${err.message}` : String(err));
    } finally {
      setActionBusy(false);
    }
  };

  const handleRunSimulation = async () => {
    setActionBusy(true);
    setBannerError(null);
    setBannerSuccess(null);
    try {
      const resp = await apiFetch<any>("/api/v1/inventory/simulate", role, {
        method: "POST",
        body: JSON.stringify({
          lead_time_days: simLeadTime,
          review_period_days: simReviewDays,
          starting_inventory_days_of_supply: simStartDays,
          unit_holding_cost_per_day: simHoldingCost,
          unit_shortage_penalty_per_unit: simShortageCost,
          fixed_order_cost: simOrderCost,
          monte_carlo_scenarios: 5,
          random_seed: 42,
          run_sensitivity_grid: true,
        }),
      });
      setInventoryData(resp);
      setBannerSuccess(
        `Completed stochastic (R=${simReviewDays}d, L=${simLeadTime}d) simulation across ${resp.policy_comparison?.champion_ml_policy?.series_simulated || 300} SKU-store series (SIMULATED).`
      );
    } catch (err: any) {
      setBannerError(err instanceof ApiError ? `${err.errorCode}: ${err.message}` : String(err));
    } finally {
      setActionBusy(false);
    }
  };

  const handlePromoteModel = async (modelVersionId: string, tag: string) => {
    setActionBusy(true);
    setBannerError(null);
    setBannerSuccess(null);
    try {
      const resp = await apiFetch<any>("/api/v1/models/promote", role, {
        method: "POST",
        body: JSON.stringify({ model_version_id: modelVersionId, reason: promoteReason }),
      });
      setBannerSuccess(`Promoted ${resp.new_champion_version_tag || tag} to production CHAMPION.`);
      await loadAllPlatformData(role, unarrivedActualsMode);
    } catch (err: any) {
      setBannerError(err instanceof ApiError ? `${err.errorCode}: ${err.message}` : String(err));
    } finally {
      setActionBusy(false);
    }
  };

  const handleRollbackModel = async () => {
    setActionBusy(true);
    setBannerError(null);
    setBannerSuccess(null);
    try {
      const resp = await apiFetch<any>("/api/v1/models/rollback", role, {
        method: "POST",
        body: JSON.stringify({
          reason: "Operational rollback verification to previous quality-gate-approved champion.",
        }),
      });
      setBannerSuccess(`Rolled back production default to ${resp.restored_champion_version_tag}.`);
      await loadAllPlatformData(role, unarrivedActualsMode);
    } catch (err: any) {
      setBannerError(err instanceof ApiError ? `${err.errorCode}: ${err.message}` : String(err));
    } finally {
      setActionBusy(false);
    }
  };

  const handleQueuePipelineJob = async (endpoint: string, body: Record<string, any>, label: string) => {
    setActionBusy(true);
    setBannerError(null);
    setBannerSuccess(null);
    try {
      const resp = await apiFetch<any>(endpoint, role, {
        method: "POST",
        body: JSON.stringify(body),
      });
      setBannerSuccess(`${label} accepted asynchronously (Job ID: ${resp.job_id.slice(0, 8)}).`);
      setTimeout(() => loadAllPlatformData(role, unarrivedActualsMode), 2000);
    } catch (err: any) {
      setBannerError(err instanceof ApiError ? `${err.errorCode}: ${err.message}` : String(err));
    } finally {
      setActionBusy(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col bg-slate-50">
      {/* Top Enterprise Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-slate-900 text-white shadow">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-600 font-bold text-white shadow-inner">
              RDI
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight">
                  Enterprise Retail Demand Intelligence
                </h1>
                <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-[11px] font-semibold text-emerald-300 ring-1 ring-emerald-400/30">
                  M5 Verified Cohort • PySpark + Delta + MLflow
                </span>
              </div>
              <p className="text-xs text-slate-300">
                Independent Retail & Consumables Supply Chain Forecasting, Bias Governance & Stochastic Replenishment Platform
              </p>
            </div>
          </div>

          {/* Global SKU-Store Selector & RBAC Switcher */}
          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <div className="flex items-center gap-1.5 rounded-lg bg-slate-800 px-2.5 py-1.5 ring-1 ring-slate-700">
              <Store className="h-3.5 w-3.5 text-blue-400" />
              <span className="text-slate-400">Store:</span>
              <select
                aria-label="Store selector"
                value={selectedStore}
                onChange={(e) => {
                  const st = e.target.value;
                  setSelectedStore(st);
                  const match = (catalog?.series || []).find(
                    (s: any) =>
                      (st === "ALL" || s.store_id === st) &&
                      (selectedCategory === "ALL" || s.cat_id === selectedCategory)
                  );
                  if (match) setSelectedSeriesId(match.series_id);
                }}
                className="bg-slate-800 font-semibold text-white focus:outline-none"
              >
                <option value="ALL">All Stores (10)</option>
                {(catalog?.stores || []).map((st: string) => (
                  <option key={st} value={st}>
                    {st}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-1.5 rounded-lg bg-slate-800 px-2.5 py-1.5 ring-1 ring-slate-700">
              <span className="text-slate-400">SKU Series:</span>
              <select
                aria-label="SKU series selector"
                value={selectedSeriesId}
                onChange={(e) => setSelectedSeriesId(e.target.value)}
                className="max-w-[210px] truncate bg-slate-800 font-mono text-[11px] font-semibold text-white focus:outline-none"
              >
                {filteredCatalogSeries.slice(0, 120).map((s: any) => (
                  <option key={s.series_id} value={s.series_id}>
                    {s.store_id} • {s.item_id} ({s.cat_id})
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-1.5 rounded-lg bg-indigo-950 px-2.5 py-1.5 ring-1 ring-indigo-500/40">
              <ShieldCheck className="h-3.5 w-3.5 text-indigo-300" />
              <span className="text-indigo-200">RBAC Persona:</span>
              <select
                aria-label="RBAC Role Persona"
                value={role}
                onChange={(e) => setRole(e.target.value as UserRole)}
                className="bg-indigo-950 font-semibold text-white focus:outline-none"
              >
                <option value="viewer">viewer (Read-Only)</option>
                <option value="analyst">analyst (Forecast & Sim)</option>
                <option value="model_reviewer">model_reviewer (Promote/Rollback)</option>
                <option value="administrator">administrator (Full Control)</option>
              </select>
            </div>

            <button
              onClick={() => loadAllPlatformData(role, unarrivedActualsMode)}
              className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1.5 font-medium text-slate-200 hover:bg-slate-700"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>
      </header>

      {/* Main Workspace Split: Left 14-View Sidebar + Main Analytical Stage */}
      <div className="mx-auto flex w-full max-w-[1600px] flex-1 gap-5 px-4 py-5">
        {/* Sidebar Navigation */}
        <aside className="w-60 shrink-0">
          <nav className="sticky top-20 space-y-1 rounded-xl border border-slate-200 bg-white p-2.5 shadow-sm">
            {TABS.map((t) => {
              const Icon = t.icon;
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  onClick={() => setActiveTab(t.id)}
                  className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-xs font-medium transition ${
                    active
                      ? "bg-blue-600 text-white shadow-sm"
                      : "text-slate-700 hover:bg-slate-100"
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    <Icon className={`h-4 w-4 ${active ? "text-white" : "text-slate-400"}`} />
                    <span>{t.label}</span>
                  </span>
                  {t.id === "inventory" && (
                    <span
                      className={`rounded px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                        active ? "bg-amber-300 text-slate-900" : "bg-amber-100 text-amber-800"
                      }`}
                    >
                      SIM
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </aside>

        {/* Analytical Content Area */}
        <main className="min-w-0 flex-1 space-y-4">
          {bannerError && (
            <div className="flex items-center justify-between rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-xs text-rose-900">
              <div className="flex items-center gap-2 font-medium">
                <AlertTriangle className="h-4 w-4 text-rose-600" />
                <span>{bannerError}</span>
              </div>
              <button onClick={() => setBannerError(null)} className="font-semibold underline">
                Dismiss
              </button>
            </div>
          )}

          {bannerSuccess && (
            <div className="flex items-center justify-between rounded-xl border border-emerald-300 bg-emerald-50 px-4 py-3 text-xs text-emerald-900">
              <div className="flex items-center gap-2 font-medium">
                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                <span>{bannerSuccess}</span>
              </div>
              <button onClick={() => setBannerSuccess(null)} className="font-semibold underline">
                Dismiss
              </button>
            </div>
          )}

          {loading && !overview ? (
            <div className="rounded-xl border border-slate-200 bg-white p-12 text-center text-sm text-slate-500 shadow-sm">
              Loading verified Medallion Lakehouse, MLflow registry, and forecast evaluation state...
            </div>
          ) : (
            <>
              {/* 1. EXECUTIVE OVERVIEW */}
              {activeTab === "overview" && (
                <div className="space-y-4">
                  <div className="rounded-xl border border-blue-200 bg-blue-50/70 px-4 py-3 text-xs text-blue-950">
                    <strong>Governance & Provenance Disclosure:</strong>{" "}
                    {overview?.project_identity?.independence_disclaimer}
                  </div>

                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs font-medium text-slate-500">Processed M5 Modeling Cohort</p>
                      <p className="mt-1 text-2xl font-bold text-slate-900">
                        {(overview?.dataset_summary?.processed_daily_observations || 0).toLocaleString()}
                      </p>
                      <p className="mt-1 text-xs text-slate-600">
                        {overview?.dataset_summary?.selected_series_count || 0} SKU-stores ×{" "}
                        {overview?.dataset_summary?.selected_days_count || 0} days (10 stores, 3 categories)
                      </p>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs font-medium text-slate-500">
                        Production Champion ({overview?.active_champion?.model_name || "N/A"})
                      </p>
                      <p className="mt-1 text-2xl font-bold text-emerald-700">
                        WAPE {pct(overview?.active_champion?.untouched_test_metrics?.wape)}
                      </p>
                      <p className="mt-1 text-xs text-slate-600">
                        MAE {num(overview?.active_champion?.untouched_test_metrics?.mae, 3)} • RMSSE{" "}
                        {num(overview?.active_champion?.untouched_test_metrics?.rmsse, 3)} • MASE{" "}
                        {num(overview?.active_champion?.untouched_test_metrics?.mase, 3)}
                      </p>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs font-medium text-slate-500">Directional Signed Forecast Bias</p>
                      <p className="mt-1 text-2xl font-bold text-blue-700">
                        {pct(overview?.active_champion?.untouched_test_metrics?.signed_bias)}
                      </p>
                      <p className="mt-1 text-xs text-slate-600">
                        Gate Corridor: [-8.00%, +8.00%] • Val Bias:{" "}
                        {pct(overview?.active_champion?.validation_metrics?.signed_bias)}
                      </p>
                    </div>

                    <div className="rounded-xl border border-amber-300 bg-amber-50/40 p-4 shadow-sm">
                      <div className="flex items-center justify-between">
                        <p className="text-xs font-medium text-amber-900">Replenishment Fill Rate</p>
                        <span className="rounded bg-amber-200 px-1.5 py-0.5 text-[10px] font-bold text-amber-950">
                          SIMULATED
                        </span>
                      </div>
                      <p className="mt-1 text-2xl font-bold text-slate-900">
                        {pct(
                          overview?.latest_inventory_simulation?.summary?.policy_comparison
                            ?.champion_ml_policy?.fill_rate
                        )}
                      </p>
                      <p className="mt-1 text-xs text-slate-700">
                        vs Baseline{" "}
                        {pct(
                          overview?.latest_inventory_simulation?.summary?.policy_comparison
                            ?.baseline_seasonal_naive_policy?.fill_rate
                        )}{" "}
                        (Identical seed=42)
                      </p>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <MetricBarComparison
                      title="Untouched Frozen Test WAPE Across Baselines & ML Models (Lower is Better)"
                      unit="%"
                      highlightName={championModelName}
                      items={allModels.map((m: any) => ({
                        name: m.model_name,
                        value: (m.untouched_test_fixed_origin_metrics?.wape || 0) * 100,
                        badge: m.lifecycle_role,
                        tone:
                          m.lifecycle_role === "CHAMPION"
                            ? "emerald"
                            : m.lifecycle_role === "REJECTED_CHALLENGER"
                            ? "rose"
                            : m.model_family === "statistical_baseline"
                            ? "slate"
                            : "blue",
                      }))}
                    />

                    <ForecastRibbonChart
                      title={`Selected SKU Snapshot: ${selectedSeriesId || "Active SKU"}`}
                      subtitle="28-day Fixed-Origin Untouched Test Forecast (Point + P10–P90 Interval vs Realized Sales)"
                      data={actualVsPredPoints}
                    />
                  </div>

                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Medallion Lakehouse (Local PySpark + Delta)
                      </h3>
                      <dl className="mt-3 space-y-2 text-xs">
                        <div className="flex justify-between">
                          <dt className="text-slate-500">Runtime Engine</dt>
                          <dd className="font-mono font-semibold text-slate-800">PySpark 3.5.3 + Delta 3.2.1</dd>
                        </div>
                        <div className="flex justify-between">
                          <dt className="text-slate-500">Silver Validated Rows</dt>
                          <dd className="font-mono font-semibold">
                            {(overview?.medallion_summary?.silver_valid_rows || 0).toLocaleString()}
                          </dd>
                        </div>
                        <div className="flex justify-between">
                          <dt className="text-slate-500">Gold Shifted Feature Rows</dt>
                          <dd className="font-mono font-semibold">
                            {(overview?.medallion_summary?.gold_feature_rows || 0).toLocaleString()}
                          </dd>
                        </div>
                        <div className="flex justify-between">
                          <dt className="text-slate-500">Silver Completeness Ratio</dt>
                          <dd className="font-mono font-semibold text-emerald-700">
                            {pct(overview?.medallion_summary?.completeness_ratio)}
                          </dd>
                        </div>
                      </dl>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Batch Persistence & Drift Health
                      </h3>
                      <dl className="mt-3 space-y-2 text-xs">
                        <div className="flex justify-between">
                          <dt className="text-slate-500">Persisted DB Forecast Rows</dt>
                          <dd className="font-mono font-semibold">
                            {(overview?.persisted_forecast_count || 0).toLocaleString()}
                          </dd>
                        </div>
                        <div className="flex justify-between">
                          <dt className="text-slate-500">Feature Drift (PSI/KS)</dt>
                          <dd className="font-semibold text-slate-800">
                            {monitoringData?.feature_drift?.overall_status || "STABLE"}
                          </dd>
                        </div>
                        <div className="flex justify-between">
                          <dt className="text-slate-500">Demand Shift Status</dt>
                          <dd className="font-semibold text-slate-800">
                            {monitoringData?.demand_drift?.status || "STABLE"}
                          </dd>
                        </div>
                        <div className="flex justify-between">
                          <dt className="text-slate-500">Retraining Policy</dt>
                          <dd className="font-semibold text-blue-700">
                            {monitoringData?.retraining_policy?.policy_status || "NO_RETRAIN_REQUIRED"}
                          </dd>
                        </div>
                      </dl>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Syntetos-Boylan Demand Intermittency Mix
                      </h3>
                      <dl className="mt-3 space-y-2 text-xs">
                        {Object.entries(
                          overview?.dataset_summary?.syntetos_boylan_demand_pattern_distribution || {}
                        ).map(([pattern, cnt]: [string, any]) => (
                          <div key={pattern} className="flex justify-between">
                            <dt className="capitalize text-slate-600">{pattern} Series</dt>
                            <dd className="font-mono font-semibold text-slate-900">{cnt} SKUs</dd>
                          </div>
                        ))}
                      </dl>
                    </div>
                  </div>
                </div>
              )}

              {/* 2. PRODUCT & STORE SELECTION */}
              {activeTab === "catalog" && (
                <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h2 className="text-base font-bold text-slate-900">
                        Product & Store Cohort Explorer ({filteredCatalogSeries.length} Active Series)
                      </h2>
                      <p className="text-xs text-slate-500">
                        Select any store, category, and SKU to inspect historical sales, forecasts, prediction intervals, and bias.
                      </p>
                    </div>
                    <div className="flex items-center gap-2 text-xs">
                      <select
                        value={selectedStore}
                        onChange={(e) => setSelectedStore(e.target.value)}
                        className="rounded-lg border border-slate-300 px-3 py-1.5 font-medium"
                      >
                        <option value="ALL">All Stores (10)</option>
                        {(catalog?.stores || []).map((s: string) => (
                          <option key={s} value={s}>
                            Store {s}
                          </option>
                        ))}
                      </select>
                      <select
                        value={selectedCategory}
                        onChange={(e) => setSelectedCategory(e.target.value)}
                        className="rounded-lg border border-slate-300 px-3 py-1.5 font-medium"
                      >
                        <option value="ALL">All Categories (3)</option>
                        {(catalog?.categories || []).map((c: string) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="max-h-[520px] overflow-auto rounded-lg border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="sticky top-0 bg-slate-100 text-slate-600">
                        <tr>
                          <th className="px-3 py-2.5">Store</th>
                          <th className="px-3 py-2.5">Category</th>
                          <th className="px-3 py-2.5">Item ID</th>
                          <th className="px-3 py-2.5">Series Identifier</th>
                          <th className="px-3 py-2.5 text-right">Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {filteredCatalogSeries.slice(0, 150).map((s: any) => (
                          <tr
                            key={s.series_id}
                            className={
                              s.series_id === selectedSeriesId ? "bg-blue-50/70 font-medium" : "hover:bg-slate-50"
                            }
                          >
                            <td className="px-3 py-2 font-mono">{s.store_id}</td>
                            <td className="px-3 py-2">{s.cat_id}</td>
                            <td className="px-3 py-2 font-mono">{s.item_id}</td>
                            <td className="px-3 py-2 font-mono text-slate-600">{s.series_id}</td>
                            <td className="px-3 py-2 text-right">
                              <button
                                onClick={() => {
                                  setSelectedSeriesId(s.series_id);
                                  setActiveTab("actual_vs_pred");
                                }}
                                className="rounded bg-blue-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-blue-700"
                              >
                                Inspect Forecasts
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* 3. HISTORICAL SALES */}
              {activeTab === "historical" && (
                <div className="space-y-4">
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">Selected SKU-Store</p>
                      <p className="mt-1 font-mono text-sm font-bold text-slate-900">
                        {historicalData?.store_id} • {historicalData?.item_id}
                      </p>
                      <p className="mt-1 text-xs text-slate-500">
                        {historicalData?.cat_id} / {historicalData?.dept_id}
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">Mean Observed Daily Sales</p>
                      <p className="mt-1 text-xl font-bold text-slate-900">
                        {num(historicalData?.summary_stats?.mean_daily_sales, 2)} units/day
                      </p>
                      <p className="mt-1 text-xs text-slate-500">
                        Peak: {historicalData?.summary_stats?.max_daily_sales ?? 0} units
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">Zero-Sales Day Rate</p>
                      <p className="mt-1 text-xl font-bold text-slate-900">
                        {pct(historicalData?.summary_stats?.zero_sales_day_rate)}
                      </p>
                      <p className="mt-1 text-xs text-slate-500">
                        Regime: {historicalData?.is_intermittent_series ? "Intermittent (ADI ≥ 1.32)" : "Smooth / Regular"}
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">Price Markdown Promo Days</p>
                      <p className="mt-1 text-xl font-bold text-amber-600">
                        {historicalData?.summary_stats?.promo_day_count ?? 0} days
                      </p>
                      <p className="mt-1 text-xs text-slate-500">Trailing 120-day window</p>
                    </div>
                  </div>

                  <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-950">
                    <strong>Observed Sales vs. Unconstrained Demand Note:</strong> {historicalData?.censoring_note}
                  </div>

                  <ForecastRibbonChart
                    title={`Trailing 120-Day Observed Retail Sales & Shifted 28d Rolling Mean (${historicalData?.series_id || ""})`}
                    subtitle="Amber markers denote active price markdown, statutory holiday, or state SNAP benefit disbursement days."
                    data={historicalChartPoints}
                    height={300}
                  />
                </div>
              )}

              {/* 4. FORECASTING WORKBENCH */}
              {activeTab === "workbench" && (
                <div className="space-y-4">
                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h2 className="text-base font-bold text-slate-900">
                      Interactive Batch & Store Forecasting Workbench
                    </h2>
                    <p className="mt-1 text-xs text-slate-500">
                      Enqueue an idempotent asynchronous batch forecast job via the background worker (`requires analyst+ role`).
                    </p>

                    <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-4">
                      <div>
                        <label className="block text-xs font-semibold text-slate-700">Forecast Horizon (Days)</label>
                        <select
                          value={wbHorizon}
                          onChange={(e) => setWbHorizon(Number(e.target.value))}
                          className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
                        >
                          <option value={1}>1 Day Ahead (h=1)</option>
                          <option value={7}>7 Days Ahead (h=1..7)</option>
                          <option value={14}>14 Days Ahead (h=1..14)</option>
                          <option value={28}>28 Days Ahead (h=1..28)</option>
                        </select>
                      </div>

                      <div>
                        <label className="block text-xs font-semibold text-slate-700">Store Scope</label>
                        <input
                          type="text"
                          readOnly
                          value={selectedStore === "ALL" ? "All 10 Stores (300 Series)" : `Store ${selectedStore}`}
                          className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium"
                        />
                      </div>

                      <div>
                        <label className="block text-xs font-semibold text-slate-700">
                          Future Promo Schedule at Origin
                        </label>
                        <select
                          value={wbPromoKnown ? "known" : "masked"}
                          onChange={(e) => setWbPromoKnown(e.target.value === "known")}
                          className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
                        >
                          <option value="known">Pre-Committed Promo Calendar Known</option>
                          <option value="masked">Promo Unavailable at Origin (Mask to 0)</option>
                        </select>
                      </div>

                      <div className="flex items-end">
                        <button
                          disabled={actionBusy}
                          onClick={handleRunBatchForecast}
                          className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-blue-700 disabled:opacity-50"
                        >
                          <Play className="h-3.5 w-3.5" />
                          {actionBusy ? "Submitting..." : "Generate Idempotent Batch Forecast"}
                        </button>
                      </div>
                    </div>
                  </div>

                  <ForecastRibbonChart
                    title={`Active Persisted Forecast Horizon (${selectedSeriesId})`}
                    subtitle={`Model: ${forecastsData?.predictions?.[0]?.model_name || championModelName} • Origin: ${
                      forecastsData?.predictions?.[0]?.forecast_origin || "Frozen Test Origin"
                    }`}
                    data={actualVsPredPoints}
                    height={280}
                  />
                </div>
              )}

              {/* 5. ACTUAL VS PREDICTED ANALYSIS */}
              {activeTab === "actual_vs_pred" && (
                <div className="space-y-4">
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">SKU Slice WAPE</p>
                      <p className="mt-1 text-xl font-bold text-slate-900">
                        {pct(forecastsData?.summary?.slice_wape)}
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">SKU Slice MAE</p>
                      <p className="mt-1 text-xl font-bold text-slate-900">
                        {num(forecastsData?.summary?.slice_mae, 3)} units
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">SKU Slice Signed Bias</p>
                      <p className="mt-1 text-xl font-bold text-blue-700">
                        {pct(forecastsData?.summary?.slice_signed_bias)}
                      </p>
                    </div>
                  </div>

                  <ForecastRibbonChart
                    title={`Actual vs. Predicted Daily Units — ${selectedSeriesId}`}
                    subtitle="Fixed-origin 28-day horizon with zero future actuals leakage inside the prediction window"
                    data={actualVsPredPoints}
                    height={290}
                  />

                  <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                    <h3 className="mb-3 text-sm font-semibold text-slate-900">
                      Horizon-by-Horizon Forecast Ledger (`h = 1..28`)
                    </h3>
                    <div className="max-h-80 overflow-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="sticky top-0 bg-slate-100 text-slate-600">
                          <tr>
                            <th className="px-3 py-2">Horizon</th>
                            <th className="px-3 py-2">Target Date</th>
                            <th className="px-3 py-2">Actual Sales</th>
                            <th className="px-3 py-2">Point Forecast</th>
                            <th className="px-3 py-2">P10 – P90 Interval</th>
                            <th className="px-3 py-2">Signed Error</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono">
                          {(forecastsData?.predictions || []).map((p: any) => (
                            <tr key={`${p.series_id}-${p.horizon_days}`}>
                              <td className="px-3 py-1.5">h+{p.horizon_days}d</td>
                              <td className="px-3 py-1.5">{p.target_date}</td>
                              <td className="px-3 py-1.5">{p.actual_sales ?? "Pending"}</td>
                              <td className="px-3 py-1.5 font-semibold text-blue-700">
                                {num(p.point_forecast, 2)}
                              </td>
                              <td className="px-3 py-1.5 text-slate-500">
                                [{num(p.lower_p10, 2)}, {num(p.upper_p90, 2)}]
                              </td>
                              <td
                                className={`px-3 py-1.5 ${
                                  (p.signed_error || 0) < 0 ? "text-rose-600" : "text-emerald-700"
                                }`}
                              >
                                {p.signed_error !== null ? num(p.signed_error, 2) : "N/A"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {/* 6. FORECAST ACCURACY */}
              {activeTab === "accuracy" && (
                <div className="space-y-4">
                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h2 className="text-base font-bold text-slate-900">
                      Segmented Forecast Accuracy & Moving-Block Bootstrap Uncertainty ({championModelName})
                    </h2>
                    <p className="mt-1 text-xs text-slate-500">
                      WAPE is computed strictly as sum(|y - y_hat|) / sum(|y|), never an unweighted average of SKU percentages.
                    </p>

                    <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
                      <MetricBarComparison
                        title="Accuracy (WAPE %) by Milestone Forecast Horizon (h = 1, 7, 14, 28)"
                        unit="%"
                        items={Object.entries(championSegmented?.by_milestone_horizon || {}).map(
                          ([h, m]: [string, any]) => ({
                            name: `Horizon ${h.replace("h_", "")} Day(s)`,
                            value: (m.wape || 0) * 100,
                            badge: `MAE ${num(m.mae, 2)}`,
                            tone: "blue",
                          })
                        )}
                      />

                      <MetricBarComparison
                        title="Accuracy (WAPE %) by Product Category"
                        unit="%"
                        items={Object.entries(championSegmented?.by_category || {}).map(
                          ([cat, m]: [string, any]) => ({
                            name: cat,
                            value: (m.wape || 0) * 100,
                            badge: `RMSSE ${num(m.rmsse, 3)}`,
                            tone: "emerald",
                          })
                        )}
                      />
                    </div>

                    <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
                      <MetricBarComparison
                        title="Accuracy (WAPE %) by Store Identifier"
                        unit="%"
                        items={Object.entries(championSegmented?.by_store || {}).map(
                          ([st, m]: [string, any]) => ({
                            name: `Store ${st}`,
                            value: (m.wape || 0) * 100,
                            badge: `Bias ${pct(m.signed_bias, 1)}`,
                            tone: "blue",
                          })
                        )}
                      />

                      <MetricBarComparison
                        title="Accuracy by Demand Volume Quartile & Intermittency Regime"
                        unit="%"
                        items={[
                          ...Object.entries(championSegmented?.by_demand_volume_tier || {}).map(
                            ([tier, m]: [string, any]) => ({
                              name: tier,
                              value: (m.wape || 0) * 100,
                              badge: `MAE ${num(m.mae, 2)}`,
                              tone: "slate" as const,
                            })
                          ),
                          ...Object.entries(championSegmented?.by_intermittency_regime || {}).map(
                            ([reg, m]: [string, any]) => ({
                              name: reg,
                              value: (m.wape || 0) * 100,
                              badge: `MASE ${num(m.mase, 3)}`,
                              tone: "amber" as const,
                            })
                          ),
                        ]}
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* 7. FORECAST BIAS */}
              {activeTab === "bias" && (
                <div className="space-y-4">
                  <div className="rounded-xl border border-indigo-200 bg-indigo-50/70 p-4 text-xs text-indigo-950">
                    <strong>Directional Bias Governance Rule (Section 15 Reference Context):</strong> A prior synthetic
                    experiment (`21,900` obs, `60` series) reduced WAPE from `25.04%` to `14.95%`, but deteriorated signed
                    bias from `-3.41%` to `-11.11%`. On this platform, any candidate model breaching `-8.00%` systematic
                    underforecasting (such as `LightGBM_L1_MedianBiased`) is automatically <strong>REJECTED</strong> by the
                    Model Quality Gate regardless of point error.
                  </div>

                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <h3 className="mb-3 text-sm font-semibold text-slate-900">
                        Signed Forecast Bias Across Models (Validation & Frozen Test)
                      </h3>
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-100 text-slate-600">
                          <tr>
                            <th className="px-3 py-2">Model</th>
                            <th className="px-3 py-2">Validation Bias</th>
                            <th className="px-3 py-2">Frozen Test Bias</th>
                            <th className="px-3 py-2">Bias Gate Verdict</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {allModels.map((m: any) => {
                            const vb = m.validation_rolling_origin_multiday_metrics?.signed_bias || 0;
                            const tb = m.untouched_test_fixed_origin_metrics?.signed_bias || 0;
                            const ok = Math.abs(vb) <= 0.08 && vb >= -0.08;
                            return (
                              <tr key={m.model_name}>
                                <td className="px-3 py-2 font-medium">{m.model_name}</td>
                                <td
                                  className={`px-3 py-2 font-mono font-semibold ${
                                    vb < -0.08 ? "text-rose-600" : "text-slate-800"
                                  }`}
                                >
                                  {pct(vb)}
                                </td>
                                <td
                                  className={`px-3 py-2 font-mono font-semibold ${
                                    tb < -0.08 ? "text-rose-600" : "text-slate-800"
                                  }`}
                                >
                                  {pct(tb)}
                                </td>
                                <td className="px-3 py-2">
                                  <span
                                    className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                                      ok ? "bg-emerald-100 text-emerald-800" : "bg-rose-100 text-rose-800"
                                    }`}
                                  >
                                    {ok ? "WITHIN [-8%, +8%]" : "BIAS GATE REJECTED"}
                                  </span>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <h3 className="mb-3 text-sm font-semibold text-slate-900">
                        Champion Signed Bias by Store & Category
                      </h3>
                      <div className="space-y-2 text-xs">
                        {Object.entries(championSegmented?.by_store || {}).map(([st, m]: [string, any]) => (
                          <div key={st} className="flex items-center justify-between border-b border-slate-100 py-1.5">
                            <span className="font-medium text-slate-700">Store {st}</span>
                            <span className="font-mono font-semibold text-slate-900">
                              {pct(m.signed_bias)} (WAPE {pct(m.wape)})
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* 8. PROMOTION ANALYSIS */}
              {activeTab === "promotions" && (
                <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h2 className="text-base font-bold text-slate-900">
                    Promotional, Statutory Holiday & State SNAP Forecast Performance
                  </h2>
                  <p className="text-xs text-slate-500">
                    Promotional indicators (`known_promo_flag`, `snap_active`, `is_holiday_event`) are supplied for future
                    predictions strictly when scheduled at the forecast origin (`t_0`). Unannounced future markdowns are
                    never leaked across the forecast boundary.
                  </p>

                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    {Object.entries(championSegmented?.by_promotion_activity || {}).map(
                      ([segName, m]: [string, any]) => (
                        <div key={segName} className="rounded-xl border border-slate-200 bg-slate-50 p-4">
                          <h3 className="text-sm font-bold capitalize text-slate-900">
                            {segName.replaceAll("_", " ")}
                          </h3>
                          <dl className="mt-3 grid grid-cols-2 gap-2.5 text-xs">
                            <div>
                              <dt className="text-slate-500">Observation Count</dt>
                              <dd className="font-mono font-semibold">{(m.count || 0).toLocaleString()}</dd>
                            </div>
                            <div>
                              <dt className="text-slate-500">Total Realized Units</dt>
                              <dd className="font-mono font-semibold">
                                {(m.total_actual_units || 0).toLocaleString()}
                              </dd>
                            </div>
                            <div>
                              <dt className="text-slate-500">Segment WAPE</dt>
                              <dd className="font-mono font-bold text-blue-700">{pct(m.wape)}</dd>
                            </div>
                            <div>
                              <dt className="text-slate-500">Segment Signed Bias</dt>
                              <dd className="font-mono font-bold text-slate-900">{pct(m.signed_bias)}</dd>
                            </div>
                            <div>
                              <dt className="text-slate-500">MAE / RMSE</dt>
                              <dd className="font-mono">
                                {num(m.mae, 3)} / {num(m.rmse, 3)}
                              </dd>
                            </div>
                            <div>
                              <dt className="text-slate-500">P10–P90 Coverage</dt>
                              <dd className="font-mono">{pct(m.picp_80)}</dd>
                            </div>
                          </dl>
                        </div>
                      )
                    )}
                  </div>
                </div>
              )}

              {/* 9. MODEL COMPARISON */}
              {activeTab === "comparison" && (
                <div className="space-y-4">
                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h2 className="text-base font-bold text-slate-900">
                          Statistical Baselines vs. Global & Local Machine Learning Models
                        </h2>
                        <p className="text-xs text-slate-500">
                          Identical chronological origins, frozen test SHA-256:{" "}
                          <span className="font-mono text-slate-700">
                            {(comparisonData?.comparison?.chronological_split_plan?.frozen_test_sha256 || "").slice(
                              0,
                              24
                            )}
                            ...
                          </span>
                        </p>
                      </div>
                      <span className="rounded-lg bg-emerald-100 px-3 py-1 text-xs font-bold text-emerald-900">
                        Selected Champion: {championModelName}
                      </span>
                    </div>

                    <div className="mt-4 overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-100 text-slate-600">
                          <tr>
                            <th className="px-3 py-2.5">Model</th>
                            <th className="px-3 py-2.5">Role</th>
                            <th className="px-3 py-2.5">Rolling Val WAPE (28d Fixed)</th>
                            <th className="px-3 py-2.5">Rolling 1d-Ahead WAPE</th>
                            <th className="px-3 py-2.5">Frozen Test WAPE [95% CI]</th>
                            <th className="px-3 py-2.5">Test MAE / RMSE</th>
                            <th className="px-3 py-2.5">Test MASE / RMSSE</th>
                            <th className="px-3 py-2.5">Test Bias</th>
                            <th className="px-3 py-2.5">Fit (s)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {allModels.map((m: any) => {
                            const vm = m.validation_rolling_origin_multiday_metrics || {};
                            const r1 = m.validation_rolling_1d_ahead_metrics || {};
                            const tm = m.untouched_test_fixed_origin_metrics || {};
                            const ci = m.untouched_test_bootstrap_ci95?.wape_ci95 || {};
                            return (
                              <tr
                                key={m.model_name}
                                className={m.lifecycle_role === "CHAMPION" ? "bg-emerald-50/60" : ""}
                              >
                                <td className="px-3 py-2.5 font-semibold text-slate-900">{m.model_name}</td>
                                <td className="px-3 py-2.5">
                                  <span
                                    className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                                      m.lifecycle_role === "CHAMPION"
                                        ? "bg-emerald-200 text-emerald-950"
                                        : m.lifecycle_role === "REJECTED_CHALLENGER"
                                        ? "bg-rose-100 text-rose-800"
                                        : "bg-slate-200 text-slate-800"
                                    }`}
                                  >
                                    {m.lifecycle_role}
                                  </span>
                                </td>
                                <td className="px-3 py-2.5 font-mono">{pct(vm.wape)}</td>
                                <td className="px-3 py-2.5 font-mono text-slate-600">{pct(r1.wape)}</td>
                                <td className="px-3 py-2.5 font-mono font-semibold text-blue-700">
                                  {pct(tm.wape)}{" "}
                                  <span className="text-[10px] font-normal text-slate-500">
                                    [{pct(ci.p025, 1)}, {pct(ci.p975, 1)}]
                                  </span>
                                </td>
                                <td className="px-3 py-2.5 font-mono">
                                  {num(tm.mae, 3)} / {num(tm.rmse, 3)}
                                </td>
                                <td className="px-3 py-2.5 font-mono">
                                  {num(tm.mase, 3)} / {num(tm.rmsse, 3)}
                                </td>
                                <td
                                  className={`px-3 py-2.5 font-mono font-semibold ${
                                    (tm.signed_bias || 0) < -0.08 ? "text-rose-600" : "text-slate-800"
                                  }`}
                                >
                                  {pct(tm.signed_bias)}
                                </td>
                                <td className="px-3 py-2.5 font-mono">{num(m.training_seconds, 2)}s</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* Global vs Local Per-Series Diagnostic */}
                  {comparisonData?.comparison?.global_vs_local_series_comparison?.evaluated_series_count > 0 && (
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <h3 className="text-sm font-bold text-slate-900">
                        Global Cross-Series vs. Local Per-Series LightGBM Benchmark (
                        {comparisonData.comparison.global_vs_local_series_comparison.evaluated_series_count} Stratified
                        SKUs)
                      </h3>
                      <p className="mt-1 text-xs text-slate-600">
                        {comparisonData.comparison.global_vs_local_series_comparison.finding}
                      </p>
                      <div className="mt-3 flex flex-wrap gap-6 text-xs font-mono">
                        <span>
                          Global Cross-Series WAPE:{" "}
                          <strong className="text-emerald-700">
                            {pct(
                              comparisonData.comparison.global_vs_local_series_comparison
                                .global_cross_series_lightgbm_on_same_subset?.wape
                            )}
                          </strong>
                        </span>
                        <span>
                          Local Per-Series WAPE:{" "}
                          <strong className="text-slate-800">
                            {pct(
                              comparisonData.comparison.global_vs_local_series_comparison
                                .local_per_series_lightgbm?.wape
                            )}
                          </strong>
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* 10. INVENTORY SIMULATION */}
              {activeTab === "inventory" && (
                <div className="space-y-4">
                  <div className="flex items-center justify-between rounded-xl border-2 border-amber-400 bg-amber-50 px-4 py-3 text-xs text-amber-950 shadow-sm">
                    <div>
                      <span className="mr-2 rounded bg-amber-400 px-2 py-0.5 font-bold uppercase text-slate-950">
                        SIMULATED OUTCOMES
                      </span>
                      <strong>Synthetic Replenishment Policy Disclosure:</strong> All inventory levels, supplier lead
                      times, reorder points, safety stocks, holding costs, and shortage penalties below are simulated
                      under identical demand scenarios (`seed=42`). Never represent simulated outcomes as actual retailer
                      cost savings.
                    </div>
                  </div>

                  {/* Interactive Simulation Controls */}
                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h2 className="text-base font-bold text-slate-900">
                      Interactive `(R, s, S)` Stochastic Replenishment Policy Simulator
                    </h2>
                    <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-6">
                      <div>
                        <label className="block text-[11px] font-semibold text-slate-600">Lead Time (Days)</label>
                        <input
                          type="number"
                          min={1}
                          max={21}
                          value={simLeadTime}
                          onChange={(e) => setSimLeadTime(Number(e.target.value))}
                          className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono"
                        />
                      </div>
                      <div>
                        <label className="block text-[11px] font-semibold text-slate-600">Review Period (Days)</label>
                        <input
                          type="number"
                          min={1}
                          max={14}
                          value={simReviewDays}
                          onChange={(e) => setSimReviewDays(Number(e.target.value))}
                          className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono"
                        />
                      </div>
                      <div>
                        <label className="block text-[11px] font-semibold text-slate-600">Start Stock (Days)</label>
                        <input
                          type="number"
                          min={0}
                          max={30}
                          step={1}
                          value={simStartDays}
                          onChange={(e) => setSimStartDays(Number(e.target.value))}
                          className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono"
                        />
                      </div>
                      <div>
                        <label className="block text-[11px] font-semibold text-slate-600">Hold Cost ($/u/day)</label>
                        <input
                          type="number"
                          step={0.02}
                          min={0.01}
                          value={simHoldingCost}
                          onChange={(e) => setSimHoldingCost(Number(e.target.value))}
                          className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono"
                        />
                      </div>
                      <div>
                        <label className="block text-[11px] font-semibold text-slate-600">Shortage Cost ($/u)</label>
                        <input
                          type="number"
                          step={0.1}
                          min={0.1}
                          value={simShortageCost}
                          onChange={(e) => setSimShortageCost(Number(e.target.value))}
                          className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono"
                        />
                      </div>
                      <div className="flex items-end">
                        <button
                          disabled={actionBusy}
                          onClick={handleRunSimulation}
                          className="w-full rounded-lg bg-amber-600 px-3 py-2 text-xs font-bold text-white hover:bg-amber-700 disabled:opacity-50"
                        >
                          {actionBusy ? "Simulating..." : "Run Simulation"}
                        </button>
                      </div>
                    </div>

                    {/* Policy Comparison Table */}
                    <div className="mt-5 overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-100 text-slate-600">
                          <tr>
                            <th className="px-3 py-2.5">Simulated Policy Driver</th>
                            <th className="px-3 py-2.5">Fill Rate</th>
                            <th className="px-3 py-2.5">Cycle Service Level</th>
                            <th className="px-3 py-2.5">Stockout Frequency</th>
                            <th className="px-3 py-2.5">Avg On-Hand / SKU</th>
                            <th className="px-3 py-2.5">Holding Cost (Sim $)</th>
                            <th className="px-3 py-2.5">Shortage Cost (Sim $)</th>
                            <th className="px-3 py-2.5">Total Simulated Cost</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono">
                          {Object.entries(inventoryData?.policy_comparison || {}).map(
                            ([pName, kpi]: [string, any]) => (
                              <tr
                                key={pName}
                                className={pName === "champion_ml_policy" ? "bg-emerald-50/70 font-semibold" : ""}
                              >
                                <td className="px-3 py-2.5 font-sans font-semibold text-slate-900">
                                  {pName.replaceAll("_", " ")}
                                </td>
                                <td className="px-3 py-2.5 text-emerald-700">{pct(kpi.fill_rate)}</td>
                                <td className="px-3 py-2.5">{pct(kpi.cycle_service_level)}</td>
                                <td className="px-3 py-2.5 text-rose-600">{pct(kpi.stockout_frequency)}</td>
                                <td className="px-3 py-2.5">{num(kpi.average_on_hand_inventory_per_sku, 2)} u</td>
                                <td className="px-3 py-2.5">${(kpi.holding_cost || 0).toLocaleString()}</td>
                                <td className="px-3 py-2.5">${(kpi.shortage_cost || 0).toLocaleString()}</td>
                                <td className="px-3 py-2.5 font-bold text-slate-900">
                                  ${(kpi.total_simulated_cost || 0).toLocaleString()}
                                </td>
                              </tr>
                            )
                          )}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* Sensitivity Grid */}
                  {(inventoryData?.sensitivity_analysis_grid?.length || 0) > 0 && (
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <h3 className="mb-3 text-sm font-bold text-slate-900">
                        Multi-Parameter Sensitivity Analysis (Lead Time × Starting Stock × Shortage-to-Holding Cost Ratio)
                      </h3>
                      <div className="max-h-72 overflow-auto">
                        <table className="w-full text-left text-xs">
                          <thead className="sticky top-0 bg-slate-100 text-slate-600">
                            <tr>
                              <th className="px-3 py-2">Lead Time</th>
                              <th className="px-3 py-2">Start Stock</th>
                              <th className="px-3 py-2">Short/Hold Ratio</th>
                              <th className="px-3 py-2">Baseline Sim Cost</th>
                              <th className="px-3 py-2">ML Sim Cost</th>
                              <th className="px-3 py-2">Sim Cost Delta</th>
                              <th className="px-3 py-2">Baseline → ML Fill Rate</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 font-mono">
                            {inventoryData.sensitivity_analysis_grid.map((row: any, i: number) => (
                              <tr key={i}>
                                <td className="px-3 py-1.5">{row.lead_time_days}d</td>
                                <td className="px-3 py-1.5">{row.starting_inventory_days}d</td>
                                <td className="px-3 py-1.5">{row.shortage_to_holding_ratio}x</td>
                                <td className="px-3 py-1.5">${row.baseline_total_simulated_cost.toLocaleString()}</td>
                                <td className="px-3 py-1.5">${row.ml_total_simulated_cost.toLocaleString()}</td>
                                <td
                                  className={`px-3 py-1.5 font-semibold ${
                                    row.simulated_cost_delta_ml_vs_baseline >= 0
                                      ? "text-emerald-700"
                                      : "text-rose-600"
                                  }`}
                                >
                                  ${row.simulated_cost_delta_ml_vs_baseline.toLocaleString()}
                                </td>
                                <td className="px-3 py-1.5">
                                  {pct(row.baseline_fill_rate, 1)} → {pct(row.ml_fill_rate, 1)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* 11. MODEL REGISTRY */}
              {activeTab === "registry" && (
                <div className="space-y-4">
                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div>
                        <h2 className="text-base font-bold text-slate-900">
                          MLflow Model Lifecycle Registry, Quality Gates & Rollback Control
                        </h2>
                        <p className="text-xs text-slate-500">
                          Promotion and rollback require `model_reviewer` or `administrator` role. Rejected models cannot
                          be promoted via API.
                        </p>
                      </div>
                      <button
                        disabled={actionBusy}
                        onClick={handleRollbackModel}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                        Rollback Active Champion
                      </button>
                    </div>

                    <div className="mt-3">
                      <label className="block text-[11px] font-semibold text-slate-600">
                        Audit Reason for Promotion / Governance Action
                      </label>
                      <input
                        type="text"
                        value={promoteReason}
                        onChange={(e) => setPromoteReason(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
                      />
                    </div>

                    <div className="mt-4 overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-100 text-slate-600">
                          <tr>
                            <th className="px-3 py-2">Version Tag</th>
                            <th className="px-3 py-2">Stage</th>
                            <th className="px-3 py-2">Quality Gate</th>
                            <th className="px-3 py-2">Val WAPE / Bias</th>
                            <th className="px-3 py-2">MLflow Run & SHA-256</th>
                            <th className="px-3 py-2 text-right">Governance Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {(registryData?.models || []).map((m: any) => (
                            <tr key={m.id} className={m.is_production_default ? "bg-emerald-50/70" : ""}>
                              <td className="px-3 py-2.5 font-mono font-semibold">{m.version_tag}</td>
                              <td className="px-3 py-2.5">
                                <span
                                  className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                                    m.stage === "CHAMPION"
                                      ? "bg-emerald-200 text-emerald-950"
                                      : m.stage === "REJECTED"
                                      ? "bg-rose-100 text-rose-800"
                                      : "bg-slate-200 text-slate-800"
                                  }`}
                                >
                                  {m.stage}
                                </span>
                              </td>
                              <td className="px-3 py-2.5">
                                {m.quality_gate_passed ? (
                                  <span className="font-semibold text-emerald-700">PASSED ALL GATES</span>
                                ) : (
                                  <span className="text-rose-700">
                                    {(m.quality_gate?.failed_checks || []).join(", ") || "Baseline Ref"}
                                  </span>
                                )}
                              </td>
                              <td className="px-3 py-2.5 font-mono">
                                {pct(m.validation_metrics?.wape)} / {pct(m.validation_metrics?.signed_bias)}
                              </td>
                              <td className="px-3 py-2.5 font-mono text-[11px] text-slate-500">
                                run:{(m.mlflow_run_id || "").slice(0, 10)} • sha:
                                {(m.artifact_sha256 || "stat").slice(0, 10)}
                              </td>
                              <td className="px-3 py-2.5 text-right">
                                {!m.is_production_default && (
                                  <button
                                    disabled={actionBusy}
                                    onClick={() => handlePromoteModel(m.id, m.version_tag)}
                                    className={`rounded px-2.5 py-1 text-[11px] font-semibold text-white ${
                                      m.quality_gate_passed
                                        ? "bg-blue-600 hover:bg-blue-700"
                                        : "bg-slate-600 hover:bg-slate-700"
                                    }`}
                                  >
                                    {m.quality_gate_passed ? "Promote to Champion" : "Test Gate Block"}
                                  </button>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* Immutable Promotion History */}
                  <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                    <h3 className="mb-3 text-sm font-bold text-slate-900">
                      Auditable Promotion, Rejection & Rollback History
                    </h3>
                    <div className="max-h-60 overflow-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-100 text-slate-600">
                          <tr>
                            <th className="px-3 py-2">Timestamp (UTC)</th>
                            <th className="px-3 py-2">Action</th>
                            <th className="px-3 py-2">Target Model</th>
                            <th className="px-3 py-2">Actor (Role)</th>
                            <th className="px-3 py-2">Reason</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {(registryData?.promotion_history || []).map((h: any) => (
                            <tr key={h.id}>
                              <td className="px-3 py-1.5 font-mono text-[11px]">{h.created_at.slice(0, 19)}</td>
                              <td className="px-3 py-1.5 font-bold">{h.action}</td>
                              <td className="px-3 py-1.5 font-mono">{h.new_version_tag}</td>
                              <td className="px-3 py-1.5">
                                {h.actor} ({h.actor_role})
                              </td>
                              <td className="px-3 py-1.5 text-slate-600">{h.reason}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {/* 12. TRAINING & BATCH JOBS */}
              {activeTab === "jobs" && (
                <div className="space-y-4">
                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h2 className="text-base font-bold text-slate-900">
                      Asynchronous Worker Queue (`INGESTION`, `FEATURE_GENERATION`, `TRAINING`, `BATCH_INFERENCE`)
                    </h2>
                    <p className="mt-1 text-xs text-slate-500">
                      All heavy compute jobs execute asynchronously on the worker container (`HTTP 202 Accepted`).
                      Batch inference explicitly separates pure model execution latency from total batch I/O + persistence time.
                    </p>

                    <div className="mt-4 flex flex-wrap gap-2.5">
                      <button
                        disabled={actionBusy}
                        onClick={() =>
                          handleQueuePipelineJob(
                            "/api/v1/datasets/ingest",
                            { dataset_mode: "m5_local" },
                            "Medallion Bronze/Silver/Gold Ingestion"
                          )
                        }
                        className="rounded-lg bg-slate-800 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-900"
                      >
                        Queue Medallion Ingestion (Admin)
                      </button>
                      <button
                        disabled={actionBusy}
                        onClick={() =>
                          handleQueuePipelineJob(
                            "/api/v1/features/generate",
                            { dataset_mode: "m5_local" },
                            "Gold Delta Feature Generation"
                          )
                        }
                        className="rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                      >
                        Queue Gold Feature Build (Admin)
                      </button>
                      <button
                        disabled={actionBusy}
                        onClick={() =>
                          handleQueuePipelineJob(
                            "/api/v1/training/jobs",
                            { fast_mode: true },
                            "Rolling Backtest & MLflow Training"
                          )
                        }
                        className="rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
                      >
                        Queue Model Training Job (Admin)
                      </button>
                      <button
                        disabled={actionBusy}
                        onClick={handleRunBatchForecast}
                        className="rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-700"
                      >
                        Queue Idempotent Batch Inference (Analyst+)
                      </button>
                    </div>

                    <div className="mt-5 overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-100 text-slate-600">
                          <tr>
                            <th className="px-3 py-2">Job ID</th>
                            <th className="px-3 py-2">Type</th>
                            <th className="px-3 py-2">Status</th>
                            <th className="px-3 py-2">Requested By</th>
                            <th className="px-3 py-2">Model Exec (ms)</th>
                            <th className="px-3 py-2">Total Batch/Job (ms)</th>
                            <th className="px-3 py-2">Created (UTC)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono">
                          {(jobsData?.jobs || []).length === 0 ? (
                            <tr>
                              <td colSpan={7} className="px-3 py-6 text-center font-sans text-slate-500">
                                No asynchronous worker jobs queued yet in this session; initial bootstrap batch completed{" "}
                                {num(
                                  systemMetrics?.database_and_worker_state?.latest_batch_inference
                                    ?.model_execution_ms,
                                  1
                                )}
                                ms model exec /{" "}
                                {num(
                                  systemMetrics?.database_and_worker_state?.latest_batch_inference
                                    ?.total_batch_processing_ms,
                                  1
                                )}
                                ms total batch.
                              </td>
                            </tr>
                          ) : (
                            (jobsData?.jobs || []).map((j: any) => (
                              <tr key={j.id}>
                                <td className="px-3 py-2">{j.id.slice(0, 10)}</td>
                                <td className="px-3 py-2 font-bold">{j.job_type}</td>
                                <td className="px-3 py-2">{j.status}</td>
                                <td className="px-3 py-2 font-sans">
                                  {j.requested_by} ({j.requested_role})
                                </td>
                                <td className="px-3 py-2">
                                  {j.model_execution_ms != null ? `${num(j.model_execution_ms, 2)} ms` : "—"}
                                </td>
                                <td className="px-3 py-2">
                                  {j.total_execution_ms != null ? `${num(j.total_execution_ms, 2)} ms` : "Running"}
                                </td>
                                <td className="px-3 py-2 text-[11px]">{j.created_at.slice(0, 19)}</td>
                              </tr>
                            ))
                          )}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* Preserved Unsuccessful Experiments */}
                  <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                    <h3 className="mb-2 text-sm font-bold text-slate-900">
                      Preserved Unsuccessful & Quality-Gate-Rejected Experiments
                    </h3>
                    <div className="space-y-2 text-xs">
                      {(experimentsData?.preserved_unsuccessful_experiments || []).map((u: any, idx: number) => (
                        <div key={idx} className="rounded-lg border border-rose-200 bg-rose-50/50 p-3">
                          <div className="font-bold text-rose-950">{u.model_name}</div>
                          <div className="mt-0.5 text-rose-900">{u.reason_preserved}</div>
                          <div className="mt-1 font-mono text-[11px] text-slate-700">
                            Failed Checks: {(u.failed_checks || []).join(", ") || "Local vs Global WAPE Deficit"} • Val
                            WAPE: {pct(u.validation_wape ?? u.local_subset_wape)} • Val Bias:{" "}
                            {pct(u.validation_signed_bias ?? u.local_subset_bias)}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}

              {/* 13. DATA QUALITY */}
              {activeTab === "data_quality" && (
                <div className="space-y-4">
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">Bronze Sales Rows</p>
                      <p className="mt-1 font-mono text-xl font-bold">
                        {(dqData?.data_quality?.bronze_sales_input_rows || 0).toLocaleString()}
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">Silver Validated Rows</p>
                      <p className="mt-1 font-mono text-xl font-bold text-emerald-700">
                        {(dqData?.data_quality?.silver_valid_rows || 0).toLocaleString()}
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">Quarantined Corrupt/Dup Rows</p>
                      <p className="mt-1 font-mono text-xl font-bold text-amber-600">
                        {(dqData?.data_quality?.quarantined_rows_total || 0).toLocaleString()}
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">Gold Feature Throughput</p>
                      <p className="mt-1 font-mono text-xl font-bold text-blue-700">
                        {(
                          dqData?.medallion_pipeline_metrics?.gold?.throughput_rows_per_sec || 0
                        ).toLocaleString()}{" "}
                        r/s
                      </p>
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <h3 className="text-sm font-bold text-slate-900">
                      Verified SHA-256 M5 Dataset Manifest & Redistribution Compliance
                    </h3>
                    <p className="mt-1 text-xs text-slate-600">
                      {dqData?.dataset_manifest?.licensing_and_redistribution?.stockout_censoring_note}
                    </p>
                    <div className="mt-3 overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-100 text-slate-600">
                          <tr>
                            <th className="px-3 py-2">Raw Archive File</th>
                            <th className="px-3 py-2">Size (Bytes)</th>
                            <th className="px-3 py-2">Row Count</th>
                            <th className="px-3 py-2">Verified SHA-256 Digest</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono">
                          {(dqData?.dataset_manifest?.raw_archive_measurements?.files || []).map((f: any) => (
                            <tr key={f.file_name}>
                              <td className="px-3 py-1.5 font-semibold">{f.file_name}</td>
                              <td className="px-3 py-1.5">{(f.size_bytes || 0).toLocaleString()}</td>
                              <td className="px-3 py-1.5">
                                {f.row_count != null ? f.row_count.toLocaleString() : "Archive"}
                              </td>
                              <td className="px-3 py-1.5 text-[11px] text-slate-600">{f.sha256}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {/* 14. MONITORING & ALERTS */}
              {activeTab === "monitoring" && (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                    <div>
                      <h2 className="text-base font-bold text-slate-900">
                        Feature Drift (PSI/KS), Demand Shift & Realized Forecast Performance Monitor
                      </h2>
                      <p className="text-xs text-slate-500">
                        Differentiates covariate drift from target demand shift and explicitly reports AWAITING_ACTUALS
                        prior to POS outcome arrival.
                      </p>
                    </div>
                    <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-semibold">
                      <input
                        type="checkbox"
                        checked={unarrivedActualsMode}
                        onChange={(e) => setUnarrivedActualsMode(e.target.checked)}
                      />
                      Simulate Future Window (Unarrived Actuals Mode)
                    </label>
                  </div>

                  <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">1. Covariate Feature Drift</p>
                      <p className="mt-1 text-lg font-bold text-slate-900">
                        {monitoringData?.feature_drift?.overall_status}
                      </p>
                      <p className="mt-1 font-mono text-xs text-slate-600">
                        Max PSI: {num(monitoringData?.feature_drift?.max_feature_psi, 4)}
                      </p>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">2. Demand Distribution Drift</p>
                      <p className="mt-1 text-lg font-bold text-slate-900">
                        {monitoringData?.demand_drift?.status}
                      </p>
                      <p className="mt-1 text-xs text-slate-600">
                        {monitoringData?.demand_drift?.message ||
                          `Demand PSI: ${num(monitoringData?.demand_drift?.demand_psi, 4)}`}
                      </p>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs text-slate-500">3. Realized Forecast Accuracy</p>
                      <p className="mt-1 text-lg font-bold text-blue-700">
                        {monitoringData?.performance_monitoring?.status}
                      </p>
                      <p className="mt-1 text-xs text-slate-600">
                        {monitoringData?.performance_monitoring?.measurable
                          ? `Realized WAPE ${pct(
                              monitoringData.performance_monitoring.realized_metrics?.wape
                            )} • Bias ${pct(
                              monitoringData.performance_monitoring.realized_metrics?.signed_bias
                            )}`
                          : monitoringData?.performance_monitoring?.message}
                      </p>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <h3 className="mb-3 text-sm font-bold text-slate-900">
                        Feature-Level Population Stability Index (PSI) & KS Two-Sample Diagnostics
                      </h3>
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-100 text-slate-600">
                          <tr>
                            <th className="px-3 py-2">Feature</th>
                            <th className="px-3 py-2">PSI</th>
                            <th className="px-3 py-2">KS Stat</th>
                            <th className="px-3 py-2">Ref → Cur Mean</th>
                            <th className="px-3 py-2">Status</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono">
                          {Object.entries(monitoringData?.feature_drift?.features || {}).map(
                            ([fName, fObj]: [string, any]) => (
                              <tr key={fName}>
                                <td className="px-3 py-1.5 font-semibold">{fName}</td>
                                <td className="px-3 py-1.5">{num(fObj.psi, 4)}</td>
                                <td className="px-3 py-1.5">{num(fObj.ks_statistic, 4)}</td>
                                <td className="px-3 py-1.5">
                                  {num(fObj.ref_mean, 2)} → {num(fObj.cur_mean, 2)}
                                </td>
                                <td className="px-3 py-1.5">{fObj.status}</td>
                              </tr>
                            )
                          )}
                        </tbody>
                      </table>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <h3 className="mb-2 text-sm font-bold text-slate-900">
                        Reviewable Retraining Policy & Security Audit Trail
                      </h3>
                      <div className="rounded-lg border border-blue-200 bg-blue-50 p-3 text-xs text-blue-950">
                        <div>
                          <strong>Policy Status:</strong> {monitoringData?.retraining_policy?.policy_status} •{" "}
                          <strong>Auto-Promote Allowed:</strong>{" "}
                          {String(monitoringData?.retraining_policy?.auto_promote_allowed)}
                        </div>
                        <div className="mt-1">{monitoringData?.retraining_policy?.governance_rule}</div>
                      </div>

                      <div className="mt-3 max-h-52 overflow-auto">
                        <table className="w-full text-left text-xs">
                          <thead className="bg-slate-100 text-slate-600">
                            <tr>
                              <th className="px-2 py-1.5">Actor (Role)</th>
                              <th className="px-2 py-1.5">Action</th>
                              <th className="px-2 py-1.5">Outcome</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {(systemMetrics?.recent_audit_events || []).slice(0, 12).map((a: any) => (
                              <tr key={a.id}>
                                <td className="px-2 py-1.5 font-mono text-[11px]">
                                  {a.actor} ({a.actor_role})
                                </td>
                                <td className="px-2 py-1.5 font-mono text-[11px]">{a.action}</td>
                                <td
                                  className={`px-2 py-1.5 font-bold ${
                                    a.outcome === "DENIED" ? "text-rose-600" : "text-emerald-700"
                                  }`}
                                >
                                  {a.outcome}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
