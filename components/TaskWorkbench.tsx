'use client';

import React, { useEffect, useRef, useState } from 'react';
import { Play, RotateCcw, ArrowRight, CheckCircle2, AlertTriangle } from 'lucide-react';
import {
  ActiveTaskTrial,
  Binding2DTrial,
  evaluateBinding2DResponse,
  evaluateInterferenceResponse,
  evaluateMaintenanceResponse,
  evaluateUpdatingResponse,
  generateTaskTrial,
  InterferenceTrial,
  MaintenanceTrial,
  SLOT_LABELS,
  TaskEvaluationResult,
  UpdatingTrial,
} from '@/lib/task-engine';
import { computeAdaptiveTarget } from '@/lib/wm-estimator';
import { currentEpochMs, currentPerfMs, nextObservationId } from '@/lib/clock';
import {
  ContextFactors,
  TaskFamily,
  TrialObservation,
  WMState,
} from '@/lib/wm-types';

interface TaskWorkbenchProps {
  wmState: WMState;
  observations: TrialObservation[];
  context: ContextFactors;
  onRecordObservation: (obs: TrialObservation) => void;
}

const TASK_TABS: Array<{
  id: TaskFamily;
  label: string;
  subtitle: string;
}> = [
  {
    id: 'updating',
    label: 'Обновление',
    subtitle: 'Селективная перезапись 1 слота без стирания остальных (Miller / DeltaNet-2).',
  },
  {
    id: 'binding2d',
    label: '2D-Связывание',
    subtitle: 'Факторизация «чанк × ранг» и диагностика ошибок HE vs CE (Fan et al.).',
  },
  {
    id: 'maintenance',
    label: 'Удержание',
    subtitle: 'Точное пространственное удержание набора целевых ячеек через задержку.',
  },
  {
    id: 'interference',
    label: 'Интерференция',
    subtitle: 'Защита последовательности символов при прохождении задачи-дистрактора.',
  },
];

type Phase = 'idle' | 'encode' | 'middle' | 'respond' | 'result';

export default function TaskWorkbench({
  wmState,
  observations,
  context,
  onRecordObservation,
}: TaskWorkbenchProps) {
  const [family, setFamily] = useState<TaskFamily>('updating');
  const [difficulty, setDifficulty] = useState<number>(2);
  const [phase, setPhase] = useState<Phase>('idle');
  const [trial, setTrial] = useState<ActiveTaskTrial | null>(null);
  const [trialCounter, setTrialCounter] = useState<number>(1);

  // Task-specific response state
  const [selectedCells, setSelectedCells] = useState<number[]>([]);
  const [distractorCorrect, setDistractorCorrect] = useState<boolean>(true);
  const [lastResult, setLastResult] = useState<{
    evalRes: TaskEvaluationResult;
    rtMs: number;
  } | null>(null);

  const responseStartRef = useRef<number>(0);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const adaptive = computeAdaptiveTarget(wmState, family, difficulty);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, []);

  const clearTimer = () => {
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  };

  const handleSelectFamily = (nextFamily: TaskFamily) => {
    clearTimer();
    setFamily(nextFamily);
    setPhase('idle');
    setTrial(null);
    setLastResult(null);
    setSelectedCells([]);
  };

  const startTrial = (overrideDiff?: number) => {
    clearTimer();
    const useDiff = overrideDiff ?? difficulty;
    const seed = 1000 + trialCounter * 7919 + useDiff * 31;
    const nextTrial = generateTaskTrial(family, useDiff, seed);
    setTrialCounter((c) => c + 1);
    setTrial(nextTrial);
    setSelectedCells([]);
    setLastResult(null);
    setDistractorCorrect(true);
    setPhase('encode');

    const encodeDuration =
      nextTrial.family === 'maintenance' ? nextTrial.encodeMs : 2200;

    timerRef.current = setTimeout(() => {
      advanceFromEncode(nextTrial);
    }, encodeDuration);
  };

  const advanceFromEncode = (activeTrial: ActiveTaskTrial) => {
    clearTimer();
    if (activeTrial.family === 'maintenance') {
      setPhase('middle');
      timerRef.current = setTimeout(() => {
        setPhase('respond');
        responseStartRef.current = currentPerfMs();
      }, activeTrial.delayMs);
      return;
    }
    if (activeTrial.family === 'updating') {
      setPhase('middle');
      timerRef.current = setTimeout(() => {
        setPhase('respond');
        responseStartRef.current = currentPerfMs();
      }, 2400);
      return;
    }
    if (activeTrial.family === 'interference') {
      setPhase('middle');
      return;
    }
    // binding2d transitions directly after brief mask
    setPhase('respond');
    responseStartRef.current = currentPerfMs();
  };

  const advanceFromMiddle = () => {
    clearTimer();
    setPhase('respond');
    responseStartRef.current = currentPerfMs();
  };

  const finalizeTrial = (
    activeTrial: ActiveTaskTrial,
    evalRes: TaskEvaluationResult
  ) => {
    const rtMs = Math.max(
      120,
      Math.round(currentPerfMs() - responseStartRef.current)
    );
    setLastResult({ evalRes, rtMs });
    setPhase('result');

    onRecordObservation({
      id: nextObservationId('obs'),
      timestamp: currentEpochMs(),
      source: 'task',
      taskFamily: activeTrial.family,
      difficulty: activeTrial.difficulty,
      accuracy: evalRes.accuracy,
      rtMs,
      errorCategory: evalRes.errorCategory,
      hierarchicalError: evalRes.hierarchicalError,
      continuousError: evalRes.continuousError,
      revisions: 0,
      backtracks: 0,
      context,
      note: evalRes.note,
    });
  };

  const handleToggleMaintenanceCell = (idx: number) => {
    if (!trial || trial.family !== 'maintenance' || phase !== 'respond') return;
    setSelectedCells((prev) => {
      const exists = prev.includes(idx);
      if (exists) return prev.filter((x) => x !== idx);
      if (prev.length >= trial.targets.length) return prev;
      return [...prev, idx];
    });
  };

  const handleSubmitMaintenance = () => {
    if (!trial || trial.family !== 'maintenance') return;
    const res = evaluateMaintenanceResponse(trial, selectedCells);
    finalizeTrial(trial, res);
  };

  const handleSelectSymbolAnswer = (symbol: string) => {
    if (!trial || phase !== 'respond') return;
    if (trial.family === 'updating') {
      finalizeTrial(trial, evaluateUpdatingResponse(trial, symbol));
    } else if (trial.family === 'binding2d') {
      finalizeTrial(trial, evaluateBinding2DResponse(trial, symbol));
    } else if (trial.family === 'interference') {
      finalizeTrial(
        trial,
        evaluateInterferenceResponse(trial, distractorCorrect, symbol)
      );
    }
  };

  const handleDistractorChoice = (val: number) => {
    if (!trial || trial.family !== 'interference') return;
    setDistractorCorrect(val === trial.distractorAnswer);
    setPhase('respond');
    responseStartRef.current = currentPerfMs();
  };

  const currentTabMeta = TASK_TABS.find((t) => t.id === family)!;
  const recentTrials = observations.slice(0, 6);

  return (
    <div className="flex flex-col gap-5">
      {/* Main Interactive Experiment Stage */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-5">
        <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4 border-b border-slate-100 pb-4">
          <div className="max-w-2xl">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-slate-900 text-balance">
              Адаптивные пробы рабочей памяти
            </h1>
            <p className="text-sm text-slate-600 mt-1">
              {currentTabMeta.subtitle}
            </p>
          </div>

          {/* Difficulty Stepper */}
          <div className="flex items-center gap-3 shrink-0">
            <span className="text-xs text-slate-500 whitespace-nowrap">
              Сложность C
            </span>
            <div className="inline-flex items-center border border-slate-200 rounded-md bg-slate-50">
              {[1, 2, 3, 4, 5].map((lvl) => (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => setDifficulty(lvl)}
                  aria-label={`Уровень сложности ${lvl}`}
                  aria-pressed={difficulty === lvl}
                  className={`w-8 h-8 text-xs font-mono tabular-nums transition-colors first:rounded-l-md last:rounded-r-md ${
                    difficulty === lvl
                      ? 'bg-blue-600 text-white font-semibold'
                      : 'text-slate-700 hover:bg-slate-200/70'
                  }`}
                >
                  {lvl}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Task Family Segmented Controls */}
        <div
          role="tablist"
          aria-label="Семейство когнитивных задач"
          className="flex flex-wrap items-center gap-1.5 p-1 bg-slate-100 rounded-md w-fit"
        >
          {TASK_TABS.map((t) => {
            const active = family === t.id;
            return (
              <button
                key={t.id}
                role="tab"
                type="button"
                aria-selected={active}
                onClick={() => handleSelectFamily(t.id)}
                className={`px-3.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {t.label}
              </button>
            );
          })}
        </div>

        {/* Uncertainty-Aware Controller Line (Clean Unboxed Metadata) */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600 bg-slate-50 border border-slate-200/80 rounded-md px-3.5 py-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-medium text-slate-800">
              Контроллер нагрузки:
            </span>
            <span>{adaptive.reason}</span>
          </div>
          {adaptive.recommendedDifficulty !== difficulty && (
            <button
              type="button"
              onClick={() => setDifficulty(adaptive.recommendedDifficulty)}
              className="text-blue-700 hover:text-blue-800 font-medium underline underline-offset-2 whitespace-nowrap shrink-0"
            >
              Применить уровень {adaptive.recommendedDifficulty}
            </button>
          )}
        </div>

        {/* Interactive Stimulus / Response Canvas */}
        <div
          data-testid="task-stage"
          data-phase={phase}
          className="min-h-[300px] border border-slate-200 rounded-md bg-[#F8FAFC] p-5 sm:p-8 flex flex-col items-center justify-center gap-5"
        >
          {phase === 'idle' && (
            <div className="max-w-md text-center flex flex-col items-center gap-4">
              <div className="text-xs font-mono text-slate-500">
                Режим: программная оценка без ЭЭГ · Уровень {difficulty}/5
              </div>
              <p className="text-sm text-slate-700 leading-relaxed">
                {family === 'updating' &&
                  'Запомните символы в слотах. Затем один или несколько слотов обновятся. Ваша задача — точно назвать текущее содержимое запрошенного слота.'}
                {family === 'binding2d' &&
                  'Запомните матрицу из двух чанков (Чанк A и Чанк B) с позициями-рангами. В ответе укажите символ по координатам «чанк × ранг».'}
                {family === 'maintenance' &&
                  'Запомните подсвеченные ячейки на поле 4×4, удержите конфигурацию во время короткой паузы и воспроизведите её кликами.'}
                {family === 'interference' &&
                  'Запомните последовательность символов, решите короткий пример-дистрактор и назовите символ с запрошенной позиции.'}
              </p>
              <button
                type="button"
                onClick={() => startTrial()}
                className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors whitespace-nowrap"
              >
                <Play className="w-4 h-4" aria-hidden="true" />
                <span>Начать пробу</span>
              </button>
            </div>
          )}

          {/* ENCODE PHASE */}
          {phase === 'encode' && trial && (
            <div className="w-full max-w-lg flex flex-col items-center gap-5">
              <div className="text-xs font-mono text-blue-700 font-medium">
                Фаза 1 / Кодирование — запомните конфигурацию
              </div>

              {trial.family === 'updating' && (
                <div className="grid grid-cols-3 sm:grid-cols-4 gap-3 w-full">
                  {(trial as UpdatingTrial).initialSlots.map((sym, idx) => (
                    <div
                      key={idx}
                      className="bg-white border border-slate-300 rounded-md p-4 flex flex-col items-center gap-1.5"
                    >
                      <span className="text-[11px] font-mono text-slate-500">
                        {SLOT_LABELS[idx]}
                      </span>
                      <span className="text-2xl font-mono font-semibold text-slate-900">
                        {sym}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              {trial.family === 'binding2d' && (
                <div className="flex flex-col gap-3 w-full">
                  {[0, 1].map((chunk) => (
                    <div
                      key={chunk}
                      className="flex items-center gap-3 bg-white border border-slate-200 rounded-md p-3"
                    >
                      <span className="text-xs font-mono font-semibold text-slate-700 w-20 shrink-0">
                        Чанк {chunk === 0 ? 'A' : 'B'}
                      </span>
                      <div className="grid grid-cols-3 gap-2.5 flex-1">
                        {(trial as Binding2DTrial).cells
                          .filter((c) => c.chunk === chunk)
                          .map((cell) => (
                            <div
                              key={`${cell.chunk}_${cell.rank}`}
                              className="bg-slate-50 border border-slate-200 rounded py-2.5 text-center"
                            >
                              <div className="text-[10px] font-mono text-slate-400">
                                Ранг {cell.rank + 1}
                              </div>
                              <div className="text-xl font-mono font-semibold text-slate-900 mt-0.5">
                                {cell.symbol}
                              </div>
                            </div>
                          ))}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {trial.family === 'maintenance' && (
                <div className="grid grid-cols-4 gap-2 w-56">
                  {Array.from({ length: 16 }, (_, idx) => {
                    const isTarget = (trial as MaintenanceTrial).targets.includes(
                      idx
                    );
                    return (
                      <div
                        key={idx}
                        className={`aspect-square rounded border transition-colors ${
                          isTarget
                            ? 'bg-blue-600 border-blue-700'
                            : 'bg-white border-slate-200'
                        }`}
                      />
                    );
                  })}
                </div>
              )}

              {trial.family === 'interference' && (
                <div className="flex items-center justify-center gap-3">
                  {(trial as InterferenceTrial).memoryTargets.map((sym, i) => (
                    <div
                      key={i}
                      className="w-14 h-16 bg-white border border-slate-300 rounded-md flex flex-col items-center justify-center"
                    >
                      <span className="text-[10px] font-mono text-slate-400">
                        #{i + 1}
                      </span>
                      <span className="text-2xl font-mono font-semibold text-slate-900">
                        {sym}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              <button
                type="button"
                onClick={() => advanceFromEncode(trial)}
                className="text-xs font-medium text-slate-600 hover:text-slate-900 inline-flex items-center gap-1 underline underline-offset-2"
              >
                <span>Запомнил, далее</span>
                <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
          )}

          {/* MIDDLE PHASE (DELAY / SELECTIVE UPDATE / DISTRACTOR) */}
          {phase === 'middle' && trial && (
            <div className="w-full max-w-lg flex flex-col items-center gap-5">
              {trial.family === 'maintenance' && (
                <>
                  <div className="text-xs font-mono text-slate-600">
                    Фаза 2 / Задержка удержания…
                  </div>
                  <div className="text-2xl font-mono text-slate-400">+</div>
                  <button
                    type="button"
                    onClick={advanceFromMiddle}
                    className="text-xs text-slate-500 hover:text-slate-900 underline underline-offset-2"
                  >
                    Перейти к ответу
                  </button>
                </>
              )}

              {trial.family === 'updating' && (
                <>
                  <div className="text-xs font-mono text-amber-700 font-medium">
                    Фаза 2 / Селективное обновление слота (остальные не меняются)
                  </div>
                  <div className="flex flex-col gap-2.5 w-full max-w-sm">
                    {(trial as UpdatingTrial).updates.map((upd, idx) => (
                      <div
                        key={idx}
                        className="bg-white border border-amber-300 rounded-md px-4 py-3 flex items-center justify-between"
                      >
                        <span className="text-xs font-mono text-slate-600">
                          {SLOT_LABELS[upd.slotIndex]}
                        </span>
                        <span className="text-sm font-mono font-semibold text-slate-900">
                          Записать → {upd.newSymbol}
                        </span>
                      </div>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={advanceFromMiddle}
                    className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors"
                  >
                    <span>Перейти к проверке</span>
                    <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </>
              )}

              {trial.family === 'interference' && (
                <>
                  <div className="text-xs font-mono text-amber-700 font-medium">
                    Фаза 2 / Задача-интерференция — выберите ответ
                  </div>
                  <div className="text-2xl font-mono font-semibold text-slate-900">
                    {(trial as InterferenceTrial).distractorPrompt}
                  </div>
                  <div className="flex items-center gap-3">
                    {(trial as InterferenceTrial).distractorOptions.map(
                      (opt) => (
                        <button
                          key={opt}
                          type="button"
                          onClick={() => handleDistractorChoice(opt)}
                          className="w-16 h-12 bg-white border border-slate-300 hover:border-blue-600 hover:text-blue-700 rounded-md font-mono text-lg font-semibold text-slate-900 transition-colors"
                        >
                          {opt}
                        </button>
                      )
                    )}
                  </div>
                </>
              )}
            </div>
          )}

          {/* RESPOND PHASE */}
          {phase === 'respond' && trial && (
            <div className="w-full max-w-lg flex flex-col items-center gap-5">
              {trial.family === 'updating' && (
                <>
                  <div className="text-sm font-medium text-slate-900 text-center">
                    Какой символ сейчас хранится в{' '}
                    <span className="font-mono text-blue-700">
                      {SLOT_LABELS[(trial as UpdatingTrial).probeSlotIndex]}
                    </span>
                    ?
                  </div>
                  <div className="grid grid-cols-3 sm:grid-cols-6 gap-2.5 w-full max-w-md">
                    {(trial as UpdatingTrial).options.map((sym) => (
                      <button
                        key={sym}
                        type="button"
                        onClick={() => handleSelectSymbolAnswer(sym)}
                        aria-label={`Выбрать символ ${sym}`}
                        className="h-12 bg-white border border-slate-300 hover:border-blue-600 hover:bg-blue-50 rounded-md font-mono text-lg font-semibold text-slate-900 transition-colors"
                      >
                        {sym}
                      </button>
                    ))}
                  </div>
                </>
              )}

              {trial.family === 'binding2d' && (
                <>
                  <div className="text-sm font-medium text-slate-900 text-center">
                    Укажите символ для координат:{' '}
                    <span className="font-mono text-blue-700">
                      Чанк {(trial as Binding2DTrial).probeChunk === 0 ? 'A' : 'B'} · Ранг{' '}
                      {(trial as Binding2DTrial).probeRank + 1}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 sm:grid-cols-6 gap-2.5 w-full max-w-md">
                    {(trial as Binding2DTrial).options.map((sym) => (
                      <button
                        key={sym}
                        type="button"
                        onClick={() => handleSelectSymbolAnswer(sym)}
                        aria-label={`Выбрать символ ${sym}`}
                        className="h-12 bg-white border border-slate-300 hover:border-blue-600 hover:bg-blue-50 rounded-md font-mono text-lg font-semibold text-slate-900 transition-colors"
                      >
                        {sym}
                      </button>
                    ))}
                  </div>
                </>
              )}

              {trial.family === 'interference' && (
                <>
                  <div className="text-sm font-medium text-slate-900 text-center">
                    Какой символ стоял на позиции{' '}
                    <span className="font-mono text-blue-700">
                      #{(trial as InterferenceTrial).probeIndex + 1}
                    </span>{' '}
                    до примера?
                  </div>
                  <div className="grid grid-cols-3 sm:grid-cols-6 gap-2.5 w-full max-w-md">
                    {(trial as InterferenceTrial).recallOptions.map((sym) => (
                      <button
                        key={sym}
                        type="button"
                        onClick={() => handleSelectSymbolAnswer(sym)}
                        aria-label={`Выбрать символ ${sym}`}
                        className="h-12 bg-white border border-slate-300 hover:border-blue-600 hover:bg-blue-50 rounded-md font-mono text-lg font-semibold text-slate-900 transition-colors"
                      >
                        {sym}
                      </button>
                    ))}
                  </div>
                </>
              )}

              {trial.family === 'maintenance' && (
                <>
                  <div className="text-sm font-medium text-slate-900">
                    Отметьте {(trial as MaintenanceTrial).targets.length} целевые ячейки (выбрано{' '}
                    <span className="font-mono tabular-nums">
                      {selectedCells.length}
                    </span>
                    )
                  </div>
                  <div className="grid grid-cols-4 gap-2 w-56">
                    {Array.from({ length: 16 }, (_, idx) => {
                      const active = selectedCells.includes(idx);
                      return (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => handleToggleMaintenanceCell(idx)}
                          aria-label={`Ячейка ${idx + 1}`}
                          aria-pressed={active}
                          className={`aspect-square rounded border transition-colors ${
                            active
                              ? 'bg-blue-600 border-blue-700'
                              : 'bg-white border-slate-300 hover:border-blue-400'
                          }`}
                        />
                      );
                    })}
                  </div>
                  <button
                    type="button"
                    disabled={selectedCells.length === 0}
                    onClick={handleSubmitMaintenance}
                    className="px-5 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 rounded-md transition-colors"
                  >
                    Подтвердить выбор
                  </button>
                </>
              )}
            </div>
          )}

          {/* RESULT PHASE */}
          {phase === 'result' && lastResult && trial && (
            <div className="w-full max-w-lg flex flex-col items-center gap-4 text-center">
              <div className="flex items-center gap-2">
                {lastResult.evalRes.accuracy >= 0.99 ? (
                  <CheckCircle2
                    className="w-5 h-5 text-emerald-600"
                    aria-hidden="true"
                  />
                ) : (
                  <AlertTriangle
                    className="w-5 h-5 text-amber-600"
                    aria-hidden="true"
                  />
                )}
                <span className="text-base font-semibold text-slate-900">
                  {lastResult.evalRes.accuracy >= 0.99
                    ? 'Точное выполнение'
                    : `Зафиксирована ошибка (${lastResult.evalRes.errorCategory})`}
                </span>
              </div>

              <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-600">
                <span>
                  Точность: {(lastResult.evalRes.accuracy * 100).toFixed(0)}%
                </span>
                <span aria-hidden="true">·</span>
                <span>RT: {lastResult.rtMs} мс</span>
                <span aria-hidden="true">·</span>
                <span>Класс: {lastResult.evalRes.errorCategory}</span>
              </div>

              <p className="text-xs text-slate-700 bg-white border border-slate-200 rounded-md px-4 py-3 max-w-md leading-relaxed">
                {lastResult.evalRes.note}
              </p>

              <div className="flex items-center gap-3 mt-1">
                <button
                  type="button"
                  onClick={() => startTrial()}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors whitespace-nowrap"
                >
                  <Play className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Следующая проба</span>
                </button>
                <button
                  type="button"
                  onClick={() => setPhase('idle')}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
                >
                  <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>К описанию</span>
                </button>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Bottom Observed Trial Log Ribbon */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex items-center justify-between gap-2 mb-3">
          <h2 className="text-sm font-semibold text-slate-900">
            Журнал наблюдений (сырой слой данных)
          </h2>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            Всего записей: {observations.length}
          </span>
        </div>

        {recentTrials.length === 0 ? (
          <p className="text-xs text-slate-500 py-4 text-center border border-dashed border-slate-200 rounded-md">
            Наблюдений пока нет. Выполните первую пробу выше — модель обновит апостериорные оценки и сузит доверительный интервал.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 font-medium">
                  <th className="py-2 pr-4">Задача</th>
                  <th className="py-2 pr-4">Ур.</th>
                  <th className="py-2 pr-4">Точность</th>
                  <th className="py-2 pr-4">RT (мс)</th>
                  <th className="py-2 pr-4">Класс ошибки</th>
                  <th className="py-2">Комментарий</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {recentTrials.map((o) => (
                  <tr key={o.id} className="text-slate-700">
                    <td className="py-2 pr-4 font-medium whitespace-nowrap">
                      {o.taskFamily}
                    </td>
                    <td className="py-2 pr-4 font-mono tabular-nums">
                      {o.difficulty}
                    </td>
                    <td className="py-2 pr-4 font-mono tabular-nums">
                      {(o.accuracy * 100).toFixed(0)}%
                    </td>
                    <td className="py-2 pr-4 font-mono tabular-nums">
                      {o.rtMs}
                    </td>
                    <td className="py-2 pr-4 font-mono">{o.errorCategory}</td>
                    <td className="py-2 text-slate-500 truncate max-w-xs">
                      {o.note}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
