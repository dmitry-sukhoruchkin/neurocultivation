'use client';

import React, { useEffect } from 'react';
import { Download, RotateCcw, X } from 'lucide-react';
import {
  buildObservationsCsvExport,
  buildSessionJsonExport,
  triggerTextDownload,
} from '@/lib/export-utils';
import { TrialObservation, WMState } from '@/lib/wm-types';

interface ExportModalProps {
  open: boolean;
  onClose: () => void;
  wmState: WMState;
  observations: TrialObservation[];
  onResetSession: () => void;
}

export default function ExportModal({
  open,
  onClose,
  wmState,
  observations,
  onResetSession,
}: ExportModalProps) {
  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleDownloadJson = () => {
    const json = buildSessionJsonExport(wmState, observations);
    triggerTextDownload(
      json,
      `neurocultivation-session-${new Date().toISOString().slice(0, 10)}.json`,
      'application/json'
    );
  };

  const handleDownloadCsv = () => {
    const csv = buildObservationsCsvExport(observations);
    triggerTextDownload(
      csv,
      `neurocultivation-trials-${new Date().toISOString().slice(0, 10)}.csv`,
      'text/csv;charset=utf-8'
    );
  };

  const avgAccuracy =
    observations.length > 0
      ? (observations.reduce((s, o) => s + o.accuracy, 0) /
          observations.length) *
        100
      : 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="export-modal-title"
    >
      <div className="w-full max-w-lg bg-white border border-slate-200 rounded-lg p-6 flex flex-col gap-5">
        <div className="flex items-start justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <h2
              id="export-modal-title"
              className="text-base font-semibold text-slate-900"
            >
              Экспорт протокола и управление данными
            </h2>
            <p className="text-xs text-slate-500 mt-1">
              Все наблюдения хранятся локально в вашем браузере (минимизация данных). Передача во внешние сервисы отключена.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Закрыть окно экспорта"
            className="p-1.5 text-slate-500 hover:text-slate-900 rounded-md hover:bg-slate-100 transition-colors"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        <div className="grid grid-cols-3 gap-3 text-xs">
          <div className="bg-slate-50 border border-slate-200 rounded-md p-3">
            <div className="text-slate-500">Наблюдений</div>
            <div className="mt-1 text-xl font-mono font-semibold tabular-nums text-slate-900">
              {observations.length}
            </div>
          </div>
          <div className="bg-slate-50 border border-slate-200 rounded-md p-3">
            <div className="text-slate-500">Средняя точность</div>
            <div className="mt-1 text-xl font-mono font-semibold tabular-nums text-slate-900">
              {avgAccuracy.toFixed(1)}%
            </div>
          </div>
          <div className="bg-slate-50 border border-slate-200 rounded-md p-3">
            <div className="text-slate-500">Оценка R_WM</div>
            <div className="mt-1 text-xl font-mono font-semibold tabular-nums text-slate-900">
              {wmState.effectiveCapacityR.toFixed(2)}
            </div>
          </div>
        </div>

        <div className="text-xs text-slate-600 leading-relaxed bg-slate-50 border border-slate-200 rounded-md p-3.5">
          Экспорт разделяет сырые наблюдения (точность, RT, класс ошибки, контекст, выборы в DAG) и апостериорные оценки модели (±sd) для независимого статистического анализа и проверки на фальсифицируемость.
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-100">
          <button
            type="button"
            onClick={() => {
              onResetSession();
              onClose();
            }}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 rounded-md transition-colors whitespace-nowrap"
          >
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Сбросить сессию</span>
          </button>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={handleDownloadCsv}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Скачать CSV</span>
            </button>
            <button
              type="button"
              onClick={handleDownloadJson}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Скачать JSON</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
