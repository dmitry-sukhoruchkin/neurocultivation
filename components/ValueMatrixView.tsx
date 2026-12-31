'use client';

import React, { useState } from 'react';
import { ArrowRight } from 'lucide-react';
import {
  FALSIFIABLE_MODELS,
  VALUE_MATRIX_CELLS,
} from '@/lib/dag-scenarios';
import { NeedDomain, TrialObservation } from '@/lib/wm-types';

interface ValueMatrixViewProps {
  observations: TrialObservation[];
  onLaunchScenario: (scenarioId: string) => void;
}

const NEED_DOMAINS: Array<{ id: NeedDomain; labelRu: string }> = [
  { id: 'survival', labelRu: 'Выживание' },
  { id: 'safety', labelRu: 'Безопасность' },
  { id: 'socialization', labelRu: 'Социализация' },
  { id: 'esteem', labelRu: 'Самоуважение' },
  { id: 'self_actualization', labelRu: 'Самореализация' },
];

export default function ValueMatrixView({
  observations,
  onLaunchScenario,
}: ValueMatrixViewProps) {
  const [selectedCellId, setSelectedCellId] = useState<string>(
    'self_actualization_individual'
  );

  const selectedCell =
    VALUE_MATRIX_CELLS.find((c) => c.id === selectedCellId) ??
    VALUE_MATRIX_CELLS[0];

  const dagObs = observations.filter((o) => o.source === 'dag');
  const neutralDag = dagObs.filter((o) => o.framing === 'neutral');
  const valueDag = dagObs.filter((o) => o.framing === 'value');

  const meanAcc = (arr: TrialObservation[]) =>
    arr.length > 0
      ? (arr.reduce((s, x) => s + x.accuracy, 0) / arr.length) * 100
      : null;

  const neutralMean = meanAcc(neutralDag);
  const valueMean = meanAcc(valueDag);

  return (
    <div className="flex flex-col gap-5">
      <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-5">
        <div className="border-b border-slate-100 pb-4">
          <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-slate-900 text-balance">
            Исследовательская матрица 5 × 2 (эволюция ценностей)
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-3xl leading-relaxed">
            Фальсифицируемая факторная сетка «5 доменов потребностей × Индивидуальное / Коллективное». Это не обязательная лестница развития и не моральная иерархия — любая ячейка подлежит проверке и опровержению измерением.
          </p>
        </div>

        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          {/* 5 x 2 Interactive Matrix Table */}
          <div className="xl:col-span-7 overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2.5 pr-3 font-medium">Домен потребности</th>
                  <th className="py-2.5 px-2 font-medium">Индивидуальная форма</th>
                  <th className="py-2.5 pl-2 font-medium">Коллективная форма</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {NEED_DOMAINS.map((domain) => {
                  const indCell = VALUE_MATRIX_CELLS.find(
                    (c) =>
                      c.needDomain === domain.id && c.scope === 'individual'
                  )!;
                  const colCell = VALUE_MATRIX_CELLS.find(
                    (c) =>
                      c.needDomain === domain.id && c.scope === 'collective'
                  )!;

                  return (
                    <tr key={domain.id}>
                      <td className="py-2.5 pr-3 font-medium text-slate-800 whitespace-nowrap">
                        {domain.labelRu}
                      </td>
                      {[indCell, colCell].map((cell) => {
                        const isSelected = cell.id === selectedCell.id;
                        const count = dagObs.filter(
                          (o) =>
                            o.needDomain === cell.needDomain &&
                            o.scope === cell.scope
                        ).length;
                        return (
                          <td key={cell.id} className="py-2 px-1.5">
                            <button
                              type="button"
                              onClick={() => setSelectedCellId(cell.id)}
                              aria-pressed={isSelected}
                              className={`w-full text-left p-2.5 rounded-md border transition-colors ${
                                isSelected
                                  ? 'bg-blue-50 border-blue-600 text-slate-900'
                                  : 'bg-slate-50/70 border-slate-200 text-slate-700 hover:border-slate-300 hover:bg-white'
                              }`}
                            >
                              <div className="font-semibold text-xs leading-snug">
                                {cell.workingExampleRu}
                              </div>
                              <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                                {cell.workingExampleEn} · n={count}
                              </div>
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Operational Indicator Inspector */}
          <div className="xl:col-span-5 border border-slate-200 rounded-md bg-[#F8FAFC] p-5 flex flex-col justify-between gap-4">
            <div className="flex flex-col gap-3.5">
              <div>
                <div className="text-xs font-mono text-slate-500">
                  {selectedCell.needLabelRu} · {selectedCell.scopeLabelRu}
                </div>
                <h2 className="text-base font-semibold text-slate-900 mt-1">
                  {selectedCell.workingExampleRu}
                </h2>
                <p className="text-[11px] text-slate-500 mt-0.5">
                  Рабочий пример (гипотеза, требует операционализации в 3 каналах).
                </p>
              </div>

              <div className="flex flex-col gap-3 text-xs border-t border-slate-200 pt-3">
                <div>
                  <div className="font-semibold text-slate-800">
                    1. Индивидуальное поведение
                  </div>
                  <p className="text-slate-600 mt-0.5 leading-relaxed">
                    {selectedCell.behaviouralIndicatorRu}
                  </p>
                </div>

                <div>
                  <div className="font-semibold text-slate-800">
                    2. Социальная организация (требует групповых данных)
                  </div>
                  <p className="text-slate-600 mt-0.5 leading-relaxed">
                    {selectedCell.socialIndicatorRu}
                  </p>
                </div>

                <div>
                  <div className="font-semibold text-slate-800">
                    3. Когнитивная проба рабочей памяти
                  </div>
                  <p className="text-slate-600 mt-0.5 leading-relaxed">
                    {selectedCell.cognitiveTaskProbeRu}
                  </p>
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={() => onLaunchScenario(selectedCell.matchedScenarioId)}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors whitespace-nowrap"
            >
              <span>Открыть парный сценарий в среде DAG</span>
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      </section>

      {/* Competing Falsifiable Models (Models A-E, Section 8.4) */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Конкурирующие гипотезы для фальсификации (Раздел 8.4)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Сопоставление 10-ячеечной структуры с более простыми моделями и нулевой гипотезой H₀.
            </p>
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-600">
            DAG-проб: нейтр. {neutralDag.length}
            {neutralMean !== null ? ` (${neutralMean.toFixed(0)}%)` : ''} · ценн.{' '}
            {valueDag.length}
            {valueMean !== null ? ` (${valueMean.toFixed(0)}%)` : ''}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-3">
          {FALSIFIABLE_MODELS.map((m) => (
            <div
              key={m.id}
              className="bg-slate-50 border border-slate-200 rounded-md p-3.5 flex flex-col gap-1.5"
            >
              <div className="text-[11px] font-mono font-semibold text-blue-700">
                {m.code}
              </div>
              <div className="text-xs font-semibold text-slate-900 leading-snug">
                {m.title}
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed">
                {m.hypothesis}
              </p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
