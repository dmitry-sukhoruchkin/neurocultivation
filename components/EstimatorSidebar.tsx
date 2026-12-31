'use client';

import React from 'react';
import { WM_DIMENSION_META } from '@/lib/wm-estimator';
import { ContextFactors, WMDimensionKey, WMState } from '@/lib/wm-types';

interface EstimatorSidebarProps {
  wmState: WMState;
  neuralFusedActive: boolean;
  onChangeContext: (next: ContextFactors) => void;
}

const AXIS_KEYS: WMDimensionKey[] = [
  'maintenanceStability',
  'updatingControl',
  'relationalBinding',
  'interferenceResistance',
  'sequenceContinuity',
  'prospectiveHorizon',
  'alternativeMaintenance',
];

function polarToCartesian(
  cx: number,
  cy: number,
  radius: number,
  angleRad: number
) {
  return {
    x: cx + radius * Math.cos(angleRad),
    y: cy + radius * Math.sin(angleRad),
  };
}

export default function EstimatorSidebar({
  wmState,
  neuralFusedActive,
  onChangeContext,
}: EstimatorSidebarProps) {
  const cx = 160;
  const cy = 132;
  const maxR = 76;
  const ringLevels = [0.25, 0.5, 0.75, 1.0];

  const angles = AXIS_KEYS.map(
    (_, idx) => -Math.PI / 2 + (idx * 2 * Math.PI) / AXIS_KEYS.length
  );

  const meanPoints = AXIS_KEYS.map((key, idx) => {
    const val = wmState.dimensions[key].mean;
    const pt = polarToCartesian(cx, cy, val * maxR, angles[idx]);
    return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
  }).join(' ');

  const upperPoints = AXIS_KEYS.map((key, idx) => {
    const d = wmState.dimensions[key];
    const val = Math.min(1, d.mean + 1.28 * d.sd);
    const pt = polarToCartesian(cx, cy, val * maxR, angles[idx]);
    return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
  }).join(' ');

  const lowerPoints = AXIS_KEYS.map((key, idx) => {
    const d = wmState.dimensions[key];
    const val = Math.max(0.05, d.mean - 1.28 * d.sd);
    const pt = polarToCartesian(cx, cy, val * maxR, angles[idx]);
    return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
  }).join(' ');

  const avgSd =
    AXIS_KEYS.reduce((acc, k) => acc + wmState.dimensions[k].sd, 0) /
    AXIS_KEYS.length;

  return (
    <aside
      aria-label="Оценка состояния рабочей памяти"
      className="w-full lg:w-[348px] shrink-0 bg-white border border-slate-200 rounded-lg p-5 flex flex-col gap-5"
    >
      {/* Header & Epistemic Layer Notice */}
      <div className="flex flex-col gap-1.5 border-b border-slate-100 pb-4">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Оценка состояния WM
          </h2>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            N = {wmState.totalTrials}
          </span>
        </div>
        <p className="text-xs text-slate-500 leading-relaxed">
          {neuralFusedActive
            ? 'Слой: вероятностная оценка модели (поведение + FreeEEG16 PRT).'
            : 'Слой: поведенческая оценка модели (не прямое измерение мозга).'}
        </p>
      </div>

      {/* Key Rational Inattention Readouts */}
      <div className="grid grid-cols-2 gap-3">
        <div className="bg-slate-50 border border-slate-200/80 rounded-md p-3">
          <div className="text-[11px] font-medium text-slate-500">
            Оценка ёмкости R
          </div>
          <div className="mt-1 flex items-baseline">
            <span
              data-testid="metric-capacity-r"
              className="text-2xl font-mono font-semibold tabular-nums text-slate-900"
            >
              {wmState.effectiveCapacityR.toFixed(2)}
            </span>
            <span className="text-[11px] font-mono text-slate-400 ml-1.5">
              бит/ш
            </span>
          </div>
          <div className="mt-1 text-[11px] font-mono tabular-nums text-slate-500">
            C = {wmState.environmentComplexityC.toFixed(2)} · ±{(avgSd * 4.2).toFixed(2)}
          </div>
        </div>

        <div className="bg-slate-50 border border-slate-200/80 rounded-md p-3">
          <div className="text-[11px] font-medium text-slate-500">
            Искажение ε
          </div>
          <div className="mt-1 flex items-baseline">
            <span
              data-testid="metric-distortion-eps"
              className={`text-2xl font-mono font-semibold tabular-nums ${
                wmState.distortionEps > 0.25
                  ? 'text-amber-700'
                  : 'text-slate-900'
              }`}
            >
              {(wmState.distortionEps * 100).toFixed(1)}
            </span>
            <span className="text-[11px] font-mono text-slate-400 ml-1">
              %
            </span>
          </div>
          <div className="mt-1 text-[11px] font-mono tabular-nums text-slate-500">
            Горизонт τ = {wmState.prospectiveTau.toFixed(2)}
          </div>
        </div>
      </div>

      {/* 7-Axis Radar Calibration Chart */}
      <div className="border-t border-slate-100 pt-4">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-medium text-slate-700">
            Профиль операций (среднее и ±80% CI)
          </span>
          <span className="text-[11px] font-mono tabular-nums text-slate-500">
            HRS {wmState.hierarchyIndexHRS >= 0 ? '+' : ''}
            {wmState.hierarchyIndexHRS.toFixed(2)}
          </span>
        </div>

        <div className="w-full flex justify-center">
          <svg
            viewBox="0 0 320 264"
            className="w-full max-w-[320px] h-auto"
            role="img"
            aria-label="Радарная диаграмма 7 оцениваемых параметров рабочей памяти с полосой неопределённости"
          >
            {/* Concentric polygon rings */}
            {ringLevels.map((lvl) => {
              const pts = angles
                .map((a) => {
                  const p = polarToCartesian(cx, cy, lvl * maxR, a);
                  return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
                })
                .join(' ');
              return (
                <polygon
                  key={lvl}
                  points={pts}
                  fill="none"
                  stroke="#E2E8F0"
                  strokeWidth="1"
                />
              );
            })}

            {/* Radial spokes */}
            {angles.map((a, idx) => {
              const end = polarToCartesian(cx, cy, maxR, a);
              const cosA = Math.cos(a);
              const lbl = polarToCartesian(cx, cy, maxR + 14, a);
              const anchor =
                Math.abs(cosA) < 0.25
                  ? 'middle'
                  : cosA > 0
                    ? 'start'
                    : 'end';
              const key = AXIS_KEYS[idx];
              return (
                <g key={key}>
                  <line
                    x1={cx}
                    y1={cy}
                    x2={end.x}
                    y2={end.y}
                    stroke="#E2E8F0"
                    strokeWidth="1"
                  />
                  <text
                    x={lbl.x}
                    y={lbl.y}
                    textAnchor={anchor}
                    dominantBaseline="middle"
                    className="fill-slate-600 text-[9.5px] font-mono"
                  >
                    {WM_DIMENSION_META[key].shortRu}
                  </text>
                </g>
              );
            })}

            {/* Upper & Lower Credible Interval Bounds */}
            <polygon
              points={upperPoints}
              fill="rgba(37, 99, 235, 0.08)"
              stroke="rgba(37, 99, 235, 0.35)"
              strokeWidth="1"
              strokeDasharray="3 2"
            />
            <polygon
              points={lowerPoints}
              fill="#FFFFFF"
              fillOpacity="0.45"
              stroke="rgba(37, 99, 235, 0.25)"
              strokeWidth="1"
              strokeDasharray="2 2"
            />

            {/* Posterior Mean Polygon */}
            <polygon
              points={meanPoints}
              fill="rgba(37, 99, 235, 0.16)"
              stroke="#2563EB"
              strokeWidth="2"
            />

            {/* Vertex nodes */}
            {AXIS_KEYS.map((key, idx) => {
              const val = wmState.dimensions[key].mean;
              const p = polarToCartesian(cx, cy, val * maxR, angles[idx]);
              return (
                <circle
                  key={key}
                  cx={p.x}
                  cy={p.y}
                  r="3"
                  fill="#2563EB"
                />
              );
            })}
          </svg>
        </div>

        {/* Tabular Posterior Readout */}
        <div className="mt-2 flex flex-col gap-1.5">
          {AXIS_KEYS.map((key) => {
            const d = wmState.dimensions[key];
            const pct = Math.round(d.mean * 100);
            const ciPct = Math.round(d.sd * 128);
            return (
              <div
                key={key}
                className="flex items-center justify-between text-xs py-0.5"
              >
                <span className="text-slate-600 truncate pr-2">
                  {WM_DIMENSION_META[key].shortRu}
                </span>
                <div className="flex items-center gap-2 shrink-0 font-mono tabular-nums">
                  <span className="text-slate-900 font-medium">{pct}%</span>
                  <span className="text-slate-400 text-[11px]">
                    ±{ciPct}%
                  </span>
                  <span className="text-slate-400 text-[11px] w-7 text-right">
                    n={d.nObs}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Gating Proxies */}
      <div className="border-t border-slate-100 pt-4 flex flex-col gap-2 text-xs">
        <div className="flex items-center justify-between">
          <span className="text-slate-600">Вентиль записи (write_gate)</span>
          <span className="font-mono tabular-nums text-slate-900">
            {(wmState.writeGateReliability * 100).toFixed(0)}%
          </span>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-slate-600">Точность стирания (erase_gate)</span>
          <span className="font-mono tabular-nums text-slate-900">
            {(wmState.eraseGateSpecificity * 100).toFixed(0)}%
          </span>
        </div>
      </div>

      {/* Context Confound Controls (Section 4.1 & 4.5) */}
      <div className="border-t border-slate-100 pt-4 flex flex-col gap-3">
        <div>
          <h3 className="text-xs font-semibold text-slate-800">
            Контекст замера (контроль шума)
          </h3>
          <p className="text-[11px] text-slate-500 mt-0.5">
            Высокое отвлечение расширяет дисперсию наблюдения, чтобы шум среды не искажал оценку ёмкости.
          </p>
        </div>

        <label className="flex flex-col gap-1 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-700">Бодрость (Arousal)</span>
            <span className="font-mono tabular-nums text-slate-900">
              {wmState.context.arousal} / 5
            </span>
          </div>
          <input
            type="range"
            min={1}
            max={5}
            step={1}
            value={wmState.context.arousal}
            onChange={(e) =>
              onChangeContext({
                ...wmState.context,
                arousal: Number(e.target.value),
              })
            }
            className="w-full accent-blue-600 cursor-pointer"
          />
        </label>

        <label className="flex flex-col gap-1 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-700">Отвлечение (Distraction)</span>
            <span className="font-mono tabular-nums text-slate-900">
              {wmState.context.distraction} / 5
            </span>
          </div>
          <input
            type="range"
            min={1}
            max={5}
            step={1}
            value={wmState.context.distraction}
            onChange={(e) =>
              onChangeContext({
                ...wmState.context,
                distraction: Number(e.target.value),
              })
            }
            className="w-full accent-blue-600 cursor-pointer"
          />
        </label>
      </div>
    </aside>
  );
}
