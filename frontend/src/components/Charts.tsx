"use client";

import React from "react";

export interface ForecastPoint {
  label: string;
  actual?: number | null;
  predicted?: number | null;
  lower?: number | null;
  upper?: number | null;
  rollingMean?: number | null;
  promoFlag?: number;
}

export function ForecastRibbonChart({
  data,
  title,
  subtitle,
  height = 260,
}: {
  data: ForecastPoint[];
  title: string;
  subtitle?: string;
  height?: number;
}) {
  if (!data || data.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-center text-sm text-slate-500">
        No time-series points available for current filter.
      </div>
    );
  }

  const width = 860;
  const padL = 52;
  const padR = 20;
  const padT = 22;
  const padB = 38;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const allVals: number[] = [];
  for (const d of data) {
    if (typeof d.actual === "number") allVals.push(d.actual);
    if (typeof d.predicted === "number") allVals.push(d.predicted);
    if (typeof d.upper === "number") allVals.push(d.upper);
    if (typeof d.lower === "number") allVals.push(d.lower);
    if (typeof d.rollingMean === "number") allVals.push(d.rollingMean);
  }
  const maxY = Math.max(1, ...(allVals.length ? allVals : [10])) * 1.1;
  const minY = 0;

  const xAt = (i: number) =>
    padL + (data.length <= 1 ? plotW / 2 : (i / (data.length - 1)) * plotW);
  const yAt = (v: number) =>
    padT + plotH - ((Math.max(minY, v) - minY) / (maxY - minY || 1)) * plotH;

  const buildPath = (getter: (d: ForecastPoint) => number | null | undefined) => {
    const segs: string[] = [];
    data.forEach((d, idx) => {
      const v = getter(d);
      if (typeof v === "number" && Number.isFinite(v)) {
        segs.push(`${segs.length === 0 ? "M" : "L"} ${xAt(idx).toFixed(1)} ${yAt(v).toFixed(1)}`);
      }
    });
    return segs.join(" ");
  };

  // Confidence band polygon (P10 - P90)
  const bandIndices = data
    .map((d, i) => (typeof d.lower === "number" && typeof d.upper === "number" ? i : -1))
    .filter((i) => i >= 0);

  let bandPolygon = "";
  if (bandIndices.length > 1) {
    const topPts = bandIndices.map((i) => `${xAt(i).toFixed(1)},${yAt(data[i].upper as number).toFixed(1)}`);
    const botPts = [...bandIndices]
      .reverse()
      .map((i) => `${xAt(i).toFixed(1)},${yAt(data[i].lower as number).toFixed(1)}`);
    bandPolygon = [...topPts, ...botPts].join(" ");
  }

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + t * (maxY - minY));
  const xStep = Math.max(1, Math.floor(data.length / 6));

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
          {subtitle && <p className="text-xs text-slate-500">{subtitle}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
          {data.some((d) => typeof d.actual === "number") && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-slate-800" /> Observed Sales
            </span>
          )}
          {data.some((d) => typeof d.predicted === "number") && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-blue-600" /> Point Forecast
            </span>
          )}
          {bandPolygon && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-4 rounded bg-blue-200" /> P10–P90 Interval
            </span>
          )}
          {data.some((d) => typeof d.rollingMean === "number") && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-4 bg-emerald-600" /> 28d Shifted Mean
            </span>
          )}
          {data.some((d) => d.promoFlag === 1) && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-amber-500" /> Promo Active
            </span>
          )}
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full overflow-visible">
        {yTicks.map((tv, idx) => (
          <g key={idx}>
            <line
              x1={padL}
              x2={width - padR}
              y1={yAt(tv)}
              y2={yAt(tv)}
              stroke="#e2e8f0"
              strokeDasharray="3 3"
            />
            <text x={padL - 8} y={yAt(tv) + 4} textAnchor="end" className="fill-slate-500 text-[10px]">
              {tv.toFixed(1)}
            </text>
          </g>
        ))}

        {bandPolygon && <polygon points={bandPolygon} fill="rgba(59, 130, 246, 0.16)" />}

        {data.map((d, idx) =>
          d.promoFlag === 1 ? (
            <circle
              key={`promo-${idx}`}
              cx={xAt(idx)}
              cy={padT + 6}
              r={3.2}
              fill="#f59e0b"
            />
          ) : null
        )}

        {data.some((d) => typeof d.rollingMean === "number") && (
          <path
            d={buildPath((d) => d.rollingMean)}
            fill="none"
            stroke="#059669"
            strokeWidth={1.8}
            strokeDasharray="4 3"
          />
        )}

        {data.some((d) => typeof d.actual === "number") && (
          <path d={buildPath((d) => d.actual)} fill="none" stroke="#1e293b" strokeWidth={2} />
        )}

        {data.some((d) => typeof d.predicted === "number") && (
          <path d={buildPath((d) => d.predicted)} fill="none" stroke="#2563eb" strokeWidth={2.3} />
        )}

        {data.map((d, idx) =>
          idx % xStep === 0 || idx === data.length - 1 ? (
            <text
              key={`x-${idx}`}
              x={xAt(idx)}
              y={height - 10}
              textAnchor="middle"
              className="fill-slate-500 text-[10px]"
            >
              {d.label}
            </text>
          ) : null
        )}
      </svg>
    </div>
  );
}

export function MetricBarComparison({
  items,
  title,
  unit = "",
  highlightName,
}: {
  items: { name: string; value: number; badge?: string; tone?: "blue" | "emerald" | "amber" | "rose" | "slate" }[];
  title: string;
  unit?: string;
  highlightName?: string;
}) {
  const maxAbs = Math.max(0.0001, ...items.map((i) => Math.abs(i.value)));

  const colorMap = {
    blue: "bg-blue-600",
    emerald: "bg-emerald-600",
    amber: "bg-amber-500",
    rose: "bg-rose-600",
    slate: "bg-slate-500",
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <h3 className="mb-3 text-sm font-semibold text-slate-900">{title}</h3>
      <div className="space-y-2.5">
        {items.map((item) => {
          const pct = Math.min(100, (Math.abs(item.value) / maxAbs) * 100);
          const isChamp = highlightName && item.name === highlightName;
          const barClass = colorMap[item.tone || (isChamp ? "emerald" : "blue")];
          return (
            <div key={item.name} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <div className="flex items-center gap-2 font-medium text-slate-800">
                  <span>{item.name}</span>
                  {item.badge && (
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-slate-700">
                      {item.badge}
                    </span>
                  )}
                </div>
                <span className="font-mono font-semibold text-slate-900">
                  {item.value.toFixed(2)}
                  {unit}
                </span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                <div className={`h-full rounded-full ${barClass}`} style={{ width: `${Math.max(2, pct)}%` }} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
