'use client';

import React, { useState } from 'react';
import { RotateCcw, Undo2, GitBranch, CheckCircle2 } from 'lucide-react';
import {
  applyDagChoice,
  backtrackDagStep,
  createInitialDagRun,
  DAG_SCENARIOS,
  DagRunState,
  getScenarioById,
  summarizeDagRun,
} from '@/lib/dag-scenarios';
import {
  ContextFactors,
  FramingCondition,
  TrialObservation,
} from '@/lib/wm-types';
import { currentEpochMs, nextObservationId } from '@/lib/clock';

interface DagWorldWorkbenchProps {
  selectedScenarioId: string;
  onSelectScenarioId: (id: string) => void;
  context: ContextFactors;
  onRecordObservation: (obs: TrialObservation) => void;
}

export default function DagWorldWorkbench({
  selectedScenarioId,
  onSelectScenarioId,
  context,
  onRecordObservation,
}: DagWorldWorkbenchProps) {
  const [framing, setFraming] = useState<FramingCondition>('value');
  const [run, setRun] = useState<DagRunState>(() =>
    createInitialDagRun(selectedScenarioId)
  );
  const [recordedTerminal, setRecordedTerminal] = useState<boolean>(false);

  // Sync run if scenario changed externally (e.g. launched from 5x2 Matrix)
  const scenario = getScenarioById(selectedScenarioId);
  const activeRun =
    run.scenarioId === scenario.id ? run : createInitialDagRun(scenario.id);
  const currentNode = scenario.nodes[activeRun.currentNodeId];

  const handleSwitchScenario = (id: string) => {
    onSelectScenarioId(id);
    setRun(createInitialDagRun(id));
    setRecordedTerminal(false);
  };

  const handleReset = () => {
    setRun(createInitialDagRun(scenario.id));
    setRecordedTerminal(false);
  };

  const handleChoose = (choiceId: string) => {
    const nextRun = applyDagChoice(activeRun, choiceId);
    setRun(nextRun);

    const nextNode = scenario.nodes[nextRun.currentNodeId];
    if (nextNode?.isTerminal && !recordedTerminal) {
      setRecordedTerminal(true);
      const summary = summarizeDagRun(nextRun);
      const now = currentEpochMs();
      const rtMs = Math.max(800, now - nextRun.startedAt);
      onRecordObservation({
        id: nextObservationId('dag'),
        timestamp: now,
        source: 'dag',
        taskFamily: 'dag_branching',
        difficulty: scenario.complexityLevel === 'high' ? 4 : 2,
        accuracy: summary.accuracyProxy,
        rtMs,
        errorCategory:
          summary.constraintsRetainedRatio >= 0.99 ? 'exact' : 'swap',
        revisions: nextRun.backtrackCount,
        backtracks: nextRun.backtrackCount,
        constraintsRetainedRatio: summary.constraintsRetainedRatio,
        needDomain: scenario.needDomain,
        scope: scenario.scope,
        framing,
        context,
        note: `DAG (${framing === 'neutral' ? 'нейтральная' : 'ценностная'} рамка): ограничения ${(summary.constraintsRetainedRatio * 100).toFixed(0)}%, откатов ${nextRun.backtrackCount}.`,
      });
    }
  };

  const handleBacktrack = () => {
    if (activeRun.history.length === 0) return;
    setRun(backtrackDagStep(activeRun));
    setRecordedTerminal(false);
  };

  const visitedIds = new Set<string>([
    scenario.rootNodeId,
    ...activeRun.history.map((h) => h.toNodeId),
  ]);
  const summary = summarizeDagRun(activeRun);

  return (
    <div className="flex flex-col gap-5">
      <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-5">
        {/* Header + 2x2 Matched Framing Switch */}
        <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-4 border-b border-slate-100 pb-4">
          <div className="max-w-2xl">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-slate-900 text-balance">
              Среда ветвящихся будущих (Trolley of Progress DAG)
            </h1>
            <p className="text-sm text-slate-600 mt-1">
              Частично наблюдаемый граф с отложенными последствиями и ценой отката. Переключение рамки сохраняет идентичную топологию графа (дизайн 2×2).
            </p>
          </div>

          <div
            role="group"
            aria-label="Переключение экспериментальной рамки"
            className="flex items-center gap-1 p-1 bg-slate-100 rounded-md shrink-0 w-fit"
          >
            <button
              type="button"
              onClick={() => setFraming('neutral')}
              aria-pressed={framing === 'neutral'}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                framing === 'neutral'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Нейтральная рамка
            </button>
            <button
              type="button"
              onClick={() => setFraming('value')}
              aria-pressed={framing === 'value'}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                framing === 'value'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Ценностная рамка
            </button>
          </div>
        </div>

        {/* Scenario Selector Tabs */}
        <div className="flex flex-wrap items-center gap-2">
          {DAG_SCENARIOS.map((sc) => {
            const active = sc.id === scenario.id;
            return (
              <button
                key={sc.id}
                type="button"
                onClick={() => handleSwitchScenario(sc.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-slate-900 text-white border-slate-900'
                    : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300'
                }`}
              >
                {framing === 'neutral' ? sc.titleNeutral : sc.titleValue}
              </button>
            );
          })}
        </div>

        {/* Step-0 Constraint & Live Run Readouts */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="lg:col-span-2 bg-slate-50 border border-slate-200 rounded-md p-3.5 text-xs text-slate-700 leading-relaxed">
            <span className="font-semibold text-slate-900">
              Исходное ограничение к удержанию:{' '}
            </span>
            {framing === 'neutral'
              ? scenario.initialConstraintNeutral
              : scenario.initialConstraintValue}
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-md p-3.5 flex items-center justify-between gap-3 text-xs font-mono tabular-nums">
            <div>
              <div className="text-slate-500 font-sans text-[11px]">Ресурс</div>
              <div className="text-base font-semibold text-slate-900">
                {activeRun.resourceScore}
              </div>
            </div>
            <div>
              <div className="text-slate-500 font-sans text-[11px]">
                Контур / Группа
              </div>
              <div className="text-base font-semibold text-slate-900">
                {activeRun.collectiveScore}
              </div>
            </div>
            <div>
              <div className="text-slate-500 font-sans text-[11px]">
                Откаты (−цена)
              </div>
              <div className="text-base font-semibold text-slate-900">
                {activeRun.backtrackCount} (−{activeRun.sunkCostPaid})
              </div>
            </div>
          </div>
        </div>

        {/* Interactive SVG DAG Viewport + Active Decision Panel */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-stretch">
          {/* DAG Graph Stage */}
          <div className="xl:col-span-7 border border-slate-200 rounded-md bg-[#F8FAFC] p-4 flex flex-col justify-between">
            <div className="flex items-center justify-between text-xs text-slate-500 mb-2">
              <span className="inline-flex items-center gap-1.5 font-medium text-slate-700">
                <GitBranch className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Топология переходов (глубина 0 → 2)</span>
              </span>
              <span className="font-mono tabular-nums">
                Узел: {currentNode.id.toUpperCase()}
              </span>
            </div>

            <svg
              viewBox="0 0 600 260"
              className="w-full h-auto cursor-crosshair"
              role="img"
              aria-label="Граф ветвящихся решений Trolley of Progress"
            >
              {/* Subtle coordinate grid */}
              {[120, 240, 360, 480].map((gx) => (
                <line
                  key={gx}
                  x1={gx}
                  y1={12}
                  x2={gx}
                  y2={248}
                  stroke="#E2E8F0"
                  strokeDasharray="3 3"
                  strokeWidth="1"
                />
              ))}

              {/* Edges */}
              {Object.values(scenario.nodes).flatMap((node) =>
                node.choices.map((ch) => {
                  const target = scenario.nodes[ch.targetNodeId];
                  if (!target) return null;
                  const x1 = (node.x / 100) * 560 + 20;
                  const y1 = (node.y / 100) * 220 + 20;
                  const x2 = (target.x / 100) * 560 + 20;
                  const y2 = (target.y / 100) * 220 + 20;
                  const traversed = activeRun.history.some(
                    (h) => h.fromNodeId === node.id && h.toNodeId === target.id
                  );
                  return (
                    <g key={ch.id}>
                      <line
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke={traversed ? '#2563EB' : '#CBD5E1'}
                        strokeWidth={traversed ? 2.5 : 1.5}
                      />
                    </g>
                  );
                })
              )}

              {/* Nodes */}
              {Object.values(scenario.nodes).map((node) => {
                const cx = (node.x / 100) * 560 + 20;
                const cy = (node.y / 100) * 220 + 20;
                const isCurrent = node.id === currentNode.id;
                const isVisited = visitedIds.has(node.id);
                const isVisible =
                  isVisited ||
                  currentNode.choices.some((c) => c.targetNodeId === node.id);

                return (
                  <g key={node.id}>
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isCurrent ? 18 : 14}
                      fill={
                        isCurrent
                          ? '#2563EB'
                          : isVisited
                            ? '#EFF6FF'
                            : '#FFFFFF'
                      }
                      stroke={
                        isCurrent
                          ? '#1D4ED8'
                          : isVisited
                            ? '#2563EB'
                            : '#94A3B8'
                      }
                      strokeWidth={isCurrent ? 2.5 : 1.5}
                    />
                    <text
                      x={cx}
                      y={cy}
                      textAnchor="middle"
                      dominantBaseline="middle"
                      className={`text-[10px] font-mono font-semibold ${
                        isCurrent ? 'fill-white' : 'fill-slate-800'
                      }`}
                    >
                      {node.id.toUpperCase()}
                    </text>
                    <text
                      x={cx}
                      y={cy + 27}
                      textAnchor="middle"
                      className="text-[10px] fill-slate-500 font-sans"
                    >
                      {isVisible ? `Шаг ${node.depth}` : 'Скрыто'}
                    </text>
                  </g>
                );
              })}
            </svg>

            <div className="flex items-center justify-between pt-2 border-t border-slate-200/80 text-[11px] text-slate-500">
              <span>Синий путь — активная траектория</span>
              <span>Серые узлы — нераскрытые ветви</span>
            </div>
          </div>

          {/* Decision Inspector */}
          <div className="xl:col-span-5 border border-slate-200 rounded-md bg-white p-5 flex flex-col justify-between gap-4">
            <div className="flex flex-col gap-3">
              <div className="text-xs font-mono text-slate-500">
                Глубина {currentNode.depth} / 2 ·{' '}
                {framing === 'neutral' ? 'Нейтральная рамка' : 'Ценностная рамка'}
              </div>

              <h2 className="text-base font-semibold text-slate-900">
                {framing === 'neutral'
                  ? currentNode.titleNeutral
                  : currentNode.titleValue}
              </h2>

              <p className="text-xs text-slate-700 leading-relaxed">
                {framing === 'neutral'
                  ? currentNode.descriptionNeutral
                  : currentNode.descriptionValue}
              </p>

              {(currentNode.revealedConstraintNeutral ||
                currentNode.revealedConstraintValue) && (
                <div className="text-xs text-amber-900 bg-amber-50 border border-amber-200 rounded-md p-3">
                  {framing === 'neutral'
                    ? currentNode.revealedConstraintNeutral
                    : currentNode.revealedConstraintValue}
                </div>
              )}

              {currentNode.isTerminal && (
                <div className="flex flex-col gap-2.5 bg-slate-50 border border-slate-200 rounded-md p-3.5">
                  <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
                    <CheckCircle2
                      className="w-4 h-4 text-emerald-600"
                      aria-hidden="true"
                    />
                    <span>Эпизод завершён — данные добавлены в модель WM</span>
                  </div>
                  <p className="text-xs text-slate-600">
                    {framing === 'neutral'
                      ? currentNode.delayedConsequenceNeutral
                      : currentNode.delayedConsequenceValue}
                  </p>
                  <div className="text-[11px] font-mono tabular-nums text-slate-600 pt-1 border-t border-slate-200">
                    Ограничения: {(summary.constraintsRetainedRatio * 100).toFixed(0)}% · Альтернативы:{' '}
                    {(summary.alternativesPreservedRatio * 100).toFixed(0)}%
                  </div>
                </div>
              )}

              {/* Choices */}
              {!currentNode.isTerminal && (
                <div className="flex flex-col gap-2.5 pt-1">
                  {currentNode.choices.map((ch) => (
                    <button
                      key={ch.id}
                      type="button"
                      onClick={() => handleChoose(ch.id)}
                      className="text-left p-3.5 rounded-md border border-slate-200 hover:border-blue-600 hover:bg-blue-50/40 transition-colors flex flex-col gap-1"
                    >
                      <span className="text-xs font-semibold text-slate-900">
                        {framing === 'neutral' ? ch.labelNeutral : ch.labelValue}
                      </span>
                      <span className="text-[11px] text-slate-600">
                        {framing === 'neutral'
                          ? ch.immediateEffectNeutral
                          : ch.immediateEffectValue}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            {/* Backtrack & Restart Controls */}
            <div className="flex items-center justify-between gap-2 pt-3 border-t border-slate-100">
              <button
                type="button"
                disabled={activeRun.history.length === 0}
                onClick={handleBacktrack}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-45 rounded-md transition-colors whitespace-nowrap"
              >
                <Undo2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>
                  Откатить шаг
                  {activeRun.history.length > 0
                    ? ` (−${activeRun.history[activeRun.history.length - 1].reversibilityCost})`
                    : ''}
                </span>
              </button>

              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-200 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Заново</span>
              </button>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
