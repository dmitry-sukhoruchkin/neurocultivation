'use client';

import React, { useMemo, useState } from 'react';
import { ArrowRight, Check, Code2, Copy } from 'lucide-react';
import {
  AGENT_REGISTRY,
  ALL_WM_OPERATIONS,
  BENCHMARK_LCCS_PRESETS,
  CoupledSystemValidity,
  CUSTOMER_JOINT_USE_CASES,
  DEADLINE_PROFILES,
  DeadlineProfileId,
  EMBEDDING_BRIDGE_PATTERNS,
  ENVIRONMENT_REGISTRY,
  evaluateLccs,
  EvidenceTriState,
  FALSIFICATION_HYPOTHESES,
  GENERAL_FM_REGISTRY,
  HUMAN_CONTROL_CONDITIONS,
  HumanControlCondition,
  NEURAL_FM_REGISTRY,
  runLccsStressTest,
  STRESS_TEST_SCENARIOS,
  StressScenarioId,
} from '@/lib/model-hub';
import { WMState } from '@/lib/wm-types';
import { AutostartPreferences } from '@/lib/autostart-prefs';
import { LabTab } from './TopBar';
import SandboxBridgePanel from './SandboxBridgePanel';
import ArchitectureSelfModelView from './ArchitectureSelfModelView';

interface ModelHubViewProps {
  wmState: WMState;
  onNavigateTab: (tab: LabTab) => void;
  sandboxUrl?: string;
  onChangeSandboxUrl?: (url: string) => void;
  sandboxBearerToken?: string;
  onChangeSandboxBearerToken?: (token: string) => void;
  autostartPrefs?: AutostartPreferences;
  onChangeAutostartPrefs?: (next: AutostartPreferences) => void;
}

function validityVisual(status: CoupledSystemValidity): {
  glyph: string;
  textClass: string;
  borderClass: string;
} {
  if (status === '1') {
    return {
      glyph: '●',
      textClass: 'text-emerald-700',
      borderClass: 'border-emerald-200',
    };
  }
  if (status === 'UNMEASURABLE') {
    return {
      glyph: '▲',
      textClass: 'text-amber-700',
      borderClass: 'border-amber-200',
    };
  }
  return {
    glyph: '✖',
    textClass: 'text-rose-700',
    borderClass: 'border-rose-200',
  };
}

function triStateVisual(value: EvidenceTriState | 'UNKNOWN'): {
  label: string;
  textClass: string;
} {
  if (value === '1') return { label: '● 1', textClass: 'text-emerald-700' };
  if (value === '0') return { label: '✖ 0', textClass: 'text-rose-700' };
  if (value === 'UNMEASURABLE') {
    return { label: '▲ UNMEASURABLE', textClass: 'text-amber-700' };
  }
  return { label: '? UNKNOWN', textClass: 'text-slate-600' };
}

export default function ModelHubView({
  wmState,
  onNavigateTab,
  sandboxUrl,
  onChangeSandboxUrl,
  sandboxBearerToken,
  onChangeSandboxBearerToken,
  autostartPrefs,
  onChangeAutostartPrefs,
}: ModelHubViewProps) {
  const [hubSubView, setHubSubView] = useState<'lccs' | 'self_model'>('lccs');
  const [neuralFmId, setNeuralFmId] = useState<string>('prt_wm_core');
  const [generalFmId, setGeneralFmId] = useState<string>('qwen25_3b_embeds');
  const [agentId, setAgentId] = useState<string>('tool_browser_agent');
  const [environmentId, setEnvironmentId] = useState<string>('freeeeg_live_loop');
  const [wmCoreEnabled, setWmCoreEnabled] = useState<boolean>(true);
  const [deadlineProfileId, setDeadlineProfileId] =
    useState<DeadlineProfileId>('COGNITIVE_INTERACTION');
  const [controlCondition, setControlCondition] =
    useState<HumanControlCondition>('live_human');
  const [activeUseCaseId, setActiveUseCaseId] = useState<string | null>(
    'cognitive_flow_copilot'
  );

  const [benchmarkFilter, setBenchmarkFilter] = useState<
    'all' | 'valid' | 'zero'
  >('all');
  const [scenarioId, setScenarioId] =
    useState<StressScenarioId>('overload_inattention');
  const [showYaml, setShowYaml] = useState<boolean>(false);
  const [copiedYaml, setCopiedYaml] = useState<boolean>(false);

  const activeLccs = useMemo(
    () =>
      evaluateLccs(
        {
          neuralFmId,
          generalFmId,
          agentId,
          environmentId,
          wmCoreEnabled,
          deadlineProfileId,
          controlCondition,
        },
        wmState
      ),
    [
      neuralFmId,
      generalFmId,
      agentId,
      environmentId,
      wmCoreEnabled,
      deadlineProfileId,
      controlCondition,
      wmState,
    ]
  );

  // Matched A/B ablation comparator: exact same stack, opposite WM Core state (Section 9.2)
  const matchedAblationLccs = useMemo(
    () =>
      evaluateLccs(
        {
          neuralFmId,
          generalFmId,
          agentId,
          environmentId,
          wmCoreEnabled: !wmCoreEnabled,
          deadlineProfileId,
          controlCondition,
        },
        wmState
      ),
    [
      neuralFmId,
      generalFmId,
      agentId,
      environmentId,
      wmCoreEnabled,
      deadlineProfileId,
      controlCondition,
      wmState,
    ]
  );

  const benchmarkRows = useMemo(() => {
    const all = BENCHMARK_LCCS_PRESETS.map((preset) => ({
      ...preset,
      evaluation: evaluateLccs(
        {
          ...preset.config,
          deadlineProfileId,
        },
        wmState
      ),
    }));
    if (benchmarkFilter === 'valid') {
      return all.filter((r) => r.evaluation.coupledSystemValid === '1');
    }
    if (benchmarkFilter === 'zero') {
      return all.filter((r) => r.evaluation.coupledSystemValid !== '1');
    }
    return all;
  }, [deadlineProfileId, benchmarkFilter, wmState]);

  const activeScenario =
    STRESS_TEST_SCENARIOS.find((s) => s.id === scenarioId) ??
    STRESS_TEST_SCENARIOS[0];

  const activeStress = useMemo(
    () => runLccsStressTest(scenarioId, activeLccs, wmState),
    [scenarioId, activeLccs, wmState]
  );

  const ablationStress = useMemo(
    () => runLccsStressTest(scenarioId, matchedAblationLccs, wmState),
    [scenarioId, matchedAblationLccs, wmState]
  );

  const validityStyle = validityVisual(activeLccs.coupledSystemValid);

  const handleCopyYaml = async () => {
    try {
      await navigator.clipboard.writeText(activeLccs.yamlManifest);
      setCopiedYaml(true);
      window.setTimeout(() => setCopiedYaml(false), 1800);
    } catch {
      // clipboard unavailable in restricted context
    }
  };

  const evidenceRows: Array<{
    key: string;
    labelRu: string;
    value: EvidenceTriState | 'UNKNOWN';
    detailRu: string;
  }> = [
    {
      key: 'HUMAN_ANCHOR',
      labelRu: 'Живой человек',
      value: activeLccs.evidenceVector.HUMAN_ANCHOR,
      detailRu: activeLccs.controlSpec.isHumanLive
        ? 'Подтверждённый участник в сессии'
        : 'Подмена агентом или playback',
    },
    {
      key: 'NEURAL_PROVENANCE',
      labelRu: 'Происхождение нейроданных',
      value: activeLccs.evidenceVector.NEURAL_PROVENANCE,
      detailRu: activeLccs.neuralFm.modality,
    },
    {
      key: 'NEURAL_SIGNAL_VALIDITY',
      labelRu: 'Валидность нейросигнала',
      value: activeLccs.evidenceVector.NEURAL_SIGNAL_VALIDITY,
      detailRu: activeLccs.controlSpec.shortLabelRu,
    },
    {
      key: 'CAUSAL_NEURAL_EFFECT',
      labelRu: 'Причинный вклад нейропотока',
      value: activeLccs.evidenceVector.CAUSAL_NEURAL_EFFECT,
      detailRu:
        activeLccs.evidenceVector.CAUSAL_NEURAL_EFFECT === '1'
          ? 'Влияет на состояние до дедлайна'
          : 'Не подтверждён относительно контролей',
    },
    {
      key: 'LIVE_LOOP_VALIDITY',
      labelRu: 'Живой временной контур',
      value: activeLccs.evidenceVector.LIVE_LOOP_VALIDITY,
      detailRu: `p95 ${activeLccs.latency.p95Ms} мс / цель ${activeLccs.deadlineProfile.targetMs} мс`,
    },
    {
      key: 'RECIPROCAL_COUPLING',
      labelRu: 'Взаимная обратная связь',
      value: activeLccs.evidenceVector.RECIPROCAL_COUPLING,
      detailRu:
        activeLccs.evidenceVector.RECIPROCAL_COUPLING === '1'
          ? 'Двусторонний контур человек ⇄ ИИ активен'
          : activeLccs.evidenceVector.RECIPROCAL_COUPLING === 'UNMEASURABLE'
            ? 'Неизмеримо при потере потока'
            : 'Нет живой двусторонней связи с человеком',
    },
    {
      key: 'WM_FUNCTIONS',
      labelRu: `Операции WM (${activeLccs.evidenceVector.WM_FUNCTIONS.count}/${activeLccs.evidenceVector.WM_FUNCTIONS.total})`,
      value: activeLccs.evidenceVector.WM_FUNCTIONS.status,
      detailRu: wmCoreEnabled
        ? 'Активный WM Core (11 операций)'
        : 'Только контекстное окно (без WM Core)',
    },
    {
      key: 'SELF_MODEL_VALIDITY',
      labelRu: 'Валидность Self-Model',
      value: activeLccs.evidenceVector.SELF_MODEL_VALIDITY,
      detailRu:
        activeLccs.evidenceVector.SELF_MODEL_VALIDITY === '1'
          ? 'Отслеживает входы, ошибки и ±CI'
          : 'Нет проверяемой модели собственных ошибок',
    },
    {
      key: 'AI_PHENOMENAL_CONSCIOUSNESS',
      labelRu: 'Феноменальное сознание ИИ',
      value: 'UNKNOWN',
      detailRu: 'Не выводится автоматически из функций',
    },
  ];

  return (
    <div className="flex flex-col gap-5">
      {/* Sub-view Switcher: LCCS Coupling Composer vs Live Architectural Self-Model */}
      <div
        role="tablist"
        aria-label="Режимы хаба стыковки"
        className="inline-flex items-center gap-1 p-1 bg-white border border-slate-200 rounded-md w-fit"
      >
        <button
          type="button"
          role="tab"
          data-testid="hub-subtab-lccs"
          aria-selected={hubSubView === 'lccs'}
          onClick={() => setHubSubView('lccs')}
          className={`px-3.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
            hubSubView === 'lccs'
              ? 'bg-blue-600 text-white shadow-xs'
              : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          Конструктор LCCS и сэндбокс
        </button>
        <button
          type="button"
          role="tab"
          data-testid="hub-subtab-self-model"
          aria-selected={hubSubView === 'self_model'}
          onClick={() => setHubSubView('self_model')}
          className={`px-3.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
            hubSubView === 'self_model'
              ? 'bg-slate-900 text-white shadow-xs'
              : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          Самомодель архитектуры (Self-Model)
        </button>
      </div>

      {hubSubView === 'self_model' ? (
        <ArchitectureSelfModelView />
      ) : (
        <>
          {/* Section 1: CACF Live Coupled Cognitive System (LCCS) Composer */}
          <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-5">
        <div className="border-b border-slate-100 pb-4 flex flex-col sm:flex-row sm:items-start sm:justify-between gap-3">
          <div>
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-slate-900 text-balance">
              Consciousness–AI Coupling Framework (CACF)
            </h1>
            <p className="text-sm text-slate-600 mt-1 max-w-3xl leading-relaxed">
              Единица эксперимента — живая сопряжённая когнитивная система{' '}
              <strong className="font-semibold text-slate-800">
                LCCS = Человек + Neural FM + General FM + Агент + WM Core + Среда
              </strong>
              . Отдельные модели и агенты не оцениваются в отрыве от замкнутого контура; вместо единого «балла сознания» публикуется вектор доказательств и правило нуля.
            </p>
          </div>
          <div className="text-xs font-mono text-slate-500 whitespace-nowrap shrink-0">
            Дизайн-док v1.0 · Радикальное сомнение
          </div>
        </div>

        {/* Experimental Controls Strip: Deadline Profile + 7-Condition Human-Substitution Control + WM Core Ablation */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
          <div className="xl:col-span-5 bg-slate-50 border border-slate-200/80 rounded-md p-3.5 flex flex-col gap-2">
            <label
              htmlFor="select-deadline-profile"
              className="text-xs font-semibold text-slate-900"
            >
              Профиль дедлайна (задаётся до опыта, не константа)
            </label>
            <select
              id="select-deadline-profile"
              value={deadlineProfileId}
              onChange={(e) =>
                setDeadlineProfileId(e.target.value as DeadlineProfileId)
              }
              className="w-full px-3 py-2 text-xs font-mono text-slate-900 bg-white border border-slate-300 rounded-md focus-visible:outline-2 focus-visible:outline-blue-600"
            >
              {DEADLINE_PROFILES.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.labelRu} — {p.loopScopeRu}
                </option>
              ))}
            </select>
            <div className="text-[11px] text-slate-600">
              {activeLccs.deadlineProfile.noteRu}
            </div>
          </div>

          <div className="xl:col-span-4 bg-slate-50 border border-slate-200/80 rounded-md p-3.5 flex flex-col gap-2">
            <label
              htmlFor="select-control-condition"
              className="text-xs font-semibold text-slate-900"
            >
              Контроль субъекта и нейропотока (7.4)
            </label>
            <select
              id="select-control-condition"
              value={controlCondition}
              onChange={(e) =>
                setControlCondition(e.target.value as HumanControlCondition)
              }
              className="w-full px-3 py-2 text-xs font-medium text-slate-900 bg-white border border-slate-300 rounded-md focus-visible:outline-2 focus-visible:outline-blue-600"
            >
              {HUMAN_CONTROL_CONDITIONS.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.shortLabelRu}
                </option>
              ))}
            </select>
            <div className="text-[11px] text-slate-600">
              {activeLccs.controlSpec.descriptionRu}
            </div>
          </div>

          <div className="xl:col-span-3 bg-slate-50 border border-slate-200/80 rounded-md p-3.5 flex flex-col justify-between gap-2">
            <div>
              <div className="text-xs font-semibold text-slate-900">
                Working Memory Core (Абляция A vs B)
              </div>
              <p className="text-[11px] text-slate-600 mt-0.5">
                Проверяемый механизм (11 операций) на том же агенте.
              </p>
            </div>
            <div
              role="group"
              aria-label="Переключатель Working Memory Core"
              className="flex items-center gap-1 p-1 bg-white border border-slate-200 rounded-md w-fit"
            >
              <button
                type="button"
                aria-pressed={wmCoreEnabled}
                onClick={() => setWmCoreEnabled(true)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                  wmCoreEnabled
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-700 hover:bg-slate-100'
                }`}
              >
                WM Core: ВКЛ
              </button>
              <button
                type="button"
                aria-pressed={!wmCoreEnabled}
                onClick={() => setWmCoreEnabled(false)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                  !wmCoreEnabled
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-700 hover:bg-slate-100'
                }`}
              >
                ВЫКЛ (A)
              </button>
            </div>
          </div>
        </div>

        {/* 4 Registries Grid (Section 5.1) */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {/* 1. NeuralFMRegistry */}
          <div className="border border-slate-200 rounded-md p-3.5 bg-white flex flex-col gap-2">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="select-neural-fm"
                className="text-xs font-semibold text-slate-900"
              >
                1. NeuralFMRegistry ({NEURAL_FM_REGISTRY.length} моделей)
              </label>
              <span className="text-[11px] font-mono text-blue-700 whitespace-nowrap">
                {activeLccs.neuralFm.embeddingDim > 0
                  ? `Z ∈ ℝ^${activeLccs.neuralFm.embeddingDim}`
                  : 'Без нейровектора'}{' '}
                · {activeLccs.neuralFm.compatibility}
              </span>
            </div>
            <select
              id="select-neural-fm"
              value={neuralFmId}
              onChange={(e) => {
                setNeuralFmId(e.target.value);
                setActiveUseCaseId(null);
              }}
              className="w-full px-3 py-2 text-xs font-medium text-slate-900 bg-slate-50 border border-slate-300 rounded-md focus-visible:outline-2 focus-visible:outline-blue-600"
            >
              {NEURAL_FM_REGISTRY.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} — {item.embeddingDim > 0 ? `${item.embeddingDim}-D · ` : ''}
                  {item.windowLatencyMs} мс ({item.origin})
                </option>
              ))}
            </select>
            <div className="text-[11px] text-slate-600 leading-relaxed">
              {activeLccs.neuralFm.summaryRu}
              {activeLccs.neuralFm.hfRepo && (
                <span className="block font-mono text-[10px] text-slate-500 mt-1">
                  Репозиторий / адаптер: {activeLccs.neuralFm.hfRepo} · {activeLccs.neuralFm.protocol}
                </span>
              )}
            </div>
          </div>

          {/* 2. GeneralFMRegistry */}
          <div className="border border-slate-200 rounded-md p-3.5 bg-white flex flex-col gap-2">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="select-general-fm"
                className="text-xs font-semibold text-slate-900"
              >
                2. GeneralFMRegistry (только inputs_embeds)
              </label>
              <span
                className={`text-[11px] font-mono whitespace-nowrap ${
                  activeLccs.generalFm.embeddingCoupling === 'TEXT_ONLY_FORBIDDEN'
                    ? 'text-rose-700 font-semibold'
                    : activeLccs.generalFm.embeddingCoupling ===
                        'CONDITION_COMPLETE_BRIDGE'
                      ? 'text-amber-700 font-semibold'
                      : 'text-emerald-700'
                }`}
              >
                {activeLccs.generalFm.embeddingCoupling === 'TEXT_ONLY_FORBIDDEN'
                  ? '✖ TEXT-ONLY ЗАПРЕЩЕНО'
                  : activeLccs.generalFm.embeddingCoupling ===
                      'CONDITION_COMPLETE_BRIDGE'
                    ? `▲ API-мост (НЕ норма) · D=${activeLccs.generalFm.hiddenDim}`
                    : activeLccs.generalFm.hiddenDim > 0
                      ? `D_llm = ${activeLccs.generalFm.hiddenDim}`
                      : 'Latent-Only'}
              </span>
            </div>
            <select
              id="select-general-fm"
              value={generalFmId}
              onChange={(e) => {
                setGeneralFmId(e.target.value);
                setActiveUseCaseId(null);
              }}
              className="w-full px-3 py-2 text-xs font-medium text-slate-900 bg-slate-50 border border-slate-300 rounded-md focus-visible:outline-2 focus-visible:outline-blue-600"
            >
              {GENERAL_FM_REGISTRY.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} — {item.vramGb > 0 ? `${item.vramGb} ГБ · ` : ''}
                  {item.inferenceLatencyMs} мс ({item.version})
                </option>
              ))}
            </select>
            <div className="text-[11px] text-slate-600 leading-relaxed">
              {activeLccs.generalFm.capabilitiesRu}.{' '}
              {activeLccs.generalFm.embeddingCoupling === 'TEXT_ONLY_FORBIDDEN'
                ? 'Заблокировано политикой стыковки эмбеддингов (COUPLED_SYSTEM_VALID = 0).'
                : activeLccs.generalFm.embeddingCoupling ===
                    'CONDITION_COMPLETE_BRIDGE'
                  ? 'Ограниченный токенный мост (НЕ норма): пакует полное многообразие условий высказывания с замером Δ_упрощения и Read-Only Debug Membrane.'
                  : activeLccs.latency.slowLoopMs
                    ? `Вынесена в асинхронный контур (${activeLccs.latency.slowLoopMs} мс) без блокировки быстрого цикла.`
                    : activeLccs.generalFm.inferenceLatencyMs > 0
                      ? 'Выполняется синхронно в общем цикле (добавляет задержку к p50/p95).'
                      : 'Генеративный LLM отключён (чистый 140-D латентный контур).'}
              {activeLccs.generalFm.hfRepo && (
                <span className="block font-mono text-[10px] text-slate-500 mt-1">
                  HuggingFace: {activeLccs.generalFm.hfRepo} · {activeLccs.generalFm.protocol}
                </span>
              )}
            </div>
          </div>

          {/* 3. AgentRegistry */}
          <div className="border border-slate-200 rounded-md p-3.5 bg-white flex flex-col gap-2">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="select-agent"
                className="text-xs font-semibold text-slate-900"
              >
                3. AgentRegistry (исполнительный runtime)
              </label>
              <span className="text-[11px] font-mono text-slate-500 whitespace-nowrap">
                {activeLccs.agent.protocol}
              </span>
            </div>
            <select
              id="select-agent"
              value={agentId}
              onChange={(e) => setAgentId(e.target.value)}
              className="w-full px-3 py-2 text-xs font-medium text-slate-900 bg-slate-50 border border-slate-300 rounded-md focus-visible:outline-2 focus-visible:outline-blue-600"
            >
              {AGENT_REGISTRY.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} ({item.categoryRu})
                </option>
              ))}
            </select>
            <div className="text-[11px] text-slate-600 leading-relaxed">
              {activeLccs.agent.strengthRu}
            </div>
          </div>

          {/* 4. EnvironmentRegistry */}
          <div className="border border-slate-200 rounded-md p-3.5 bg-white flex flex-col gap-2">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="select-environment"
                className="text-xs font-semibold text-slate-900"
              >
                4. EnvironmentRegistry (интерактивная среда)
              </label>
              <button
                type="button"
                onClick={() => onNavigateTab(activeLccs.environment.verifyTab)}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-blue-700 hover:text-blue-800 underline underline-offset-2 whitespace-nowrap"
              >
                <span>Открыть среду</span>
                <ArrowRight className="w-3 h-3" aria-hidden="true" />
              </button>
            </div>
            <select
              id="select-environment"
              value={environmentId}
              onChange={(e) => setEnvironmentId(e.target.value)}
              className="w-full px-3 py-2 text-xs font-medium text-slate-900 bg-slate-50 border border-slate-300 rounded-md focus-visible:outline-2 focus-visible:outline-blue-600"
            >
              {ENVIRONMENT_REGISTRY.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} (v{item.version})
                </option>
              ))}
            </select>
            <div className="text-[11px] text-slate-600 leading-relaxed">
              {activeLccs.environment.summaryRu}
            </div>
          </div>
        </div>

        {/* Live Evidence Vector & Rule of Zero Diagnostic Panel (Section 7.2 & 7.3) */}
        <div
          data-testid="lccs-evidence-panel"
          className={`border rounded-md bg-[#F8FAFC] p-4 sm:p-5 flex flex-col gap-4 ${validityStyle.borderClass}`}
        >
          {/* Header Row: COUPLED_SYSTEM_VALID + Latency Distribution */}
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 border-b border-slate-200/80 pb-3.5">
            <div className="flex flex-col gap-1">
              <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5 text-xs">
                <span className="font-mono font-semibold text-slate-900">
                  COUPLED_SYSTEM_VALID:
                </span>
                <span
                  data-testid="coupled-system-valid"
                  className={`font-mono text-sm font-semibold whitespace-nowrap ${validityStyle.textClass}`}
                >
                  {validityStyle.glyph} {activeLccs.coupledSystemValid}
                </span>
                <span
                  data-testid="coupling-validity-label"
                  className={`font-medium ${validityStyle.textClass}`}
                >
                  — {activeLccs.validityLabelRu}
                </span>
              </div>
              <div className="text-[11px] text-slate-600">
                {activeLccs.bridgeLabelRu}
              </div>
            </div>

            {/* Honest Latency Distribution (Section 8.2: never claim real-time by mean alone) */}
            <div
              data-testid="latency-distribution"
              className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs font-mono tabular-nums text-slate-700 bg-white border border-slate-200 rounded px-3 py-2 shrink-0"
            >
              <span>
                p50 <strong className="text-slate-900">{activeLccs.latency.p50Ms}</strong> мс
              </span>
              <span aria-hidden="true" className="text-slate-300">·</span>
              <span>
                p95 <strong className="text-slate-900">{activeLccs.latency.p95Ms}</strong> мс
              </span>
              <span aria-hidden="true" className="text-slate-300">·</span>
              <span>
                p99 <strong className="text-slate-900">{activeLccs.latency.p99Ms}</strong> мс
              </span>
              <span aria-hidden="true" className="text-slate-300">·</span>
              <span>
                jitter <strong className="text-slate-900">±{activeLccs.latency.jitterMs}</strong> мс
              </span>
              <span aria-hidden="true" className="text-slate-300">·</span>
              <span>
                drop <strong className="text-slate-900">{activeLccs.latency.droppedFramesPct}%</strong>
              </span>
            </div>
          </div>

          {/* 9-Field Evidence Vector Grid (CACF Section 7.2 — NO composite consciousness percentage) */}
          <div className="flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-900">
                Вектор доказательств (Evidence Vector · Раздел 7.2)
              </span>
              <span className="text-[11px] text-slate-500">
                Нет единого «счёта сознания» — каждый критерий проверяется раздельно
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
              {evidenceRows.map((row) => {
                const tv = triStateVisual(row.value);
                return (
                  <div
                    key={row.key}
                    data-testid={`ev-${row.key}`}
                    className="bg-white border border-slate-200 rounded p-2.5 flex flex-col gap-1"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] font-semibold text-slate-800 truncate">
                        {row.key}
                      </span>
                      <span
                        className={`font-mono text-[11px] font-semibold whitespace-nowrap shrink-0 ${tv.textClass}`}
                      >
                        {tv.label}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-600 leading-snug">
                      {row.labelRu} — {row.detailRu}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Active WM Core Operations Strip (11 operations from Section 6.2) */}
          <div className="bg-white border border-slate-200 rounded p-3 flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-900">
                Операции WM Core ({activeLccs.evidenceVector.WM_FUNCTIONS.count} / {ALL_WM_OPERATIONS.length})
              </span>
              <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                Практическая мощь задач: {activeLccs.taskCapabilityScore}%
              </span>
            </div>
            <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] font-mono">
              {ALL_WM_OPERATIONS.map((op) => {
                const active =
                  activeLccs.evidenceVector.WM_FUNCTIONS.activeOps.includes(
                    op.id
                  );
                return (
                  <span
                    key={op.id}
                    title={op.labelRu}
                    className={
                      active ? 'text-blue-700 font-semibold' : 'text-slate-400 line-through'
                    }
                  >
                    {active ? '●' : '○'} {op.id}
                  </span>
                );
              })}
            </div>
          </div>

          {activeLccs.behaviouralMimicryRisk && (
            <div className="text-xs text-amber-900 bg-amber-50 border border-amber-200 rounded-md px-3.5 py-2.5 leading-relaxed">
              <strong className="font-semibold">
                Ограничение режима 11.1 (Behavioural-Only):{' '}
              </strong>
              по одному поведению нельзя установить нейронное состояние или отличить живого человека от другого агента. Режим не получает статус нейронно-заякоренного сопряжения (NEURAL_PROVENANCE = 0, COUPLED_SYSTEM_VALID = 0).
            </div>
          )}

          {/* Diagnosis + Reproducible YAML Config Toggle */}
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3 pt-1">
            <p className="text-xs text-slate-700 leading-relaxed max-w-3xl">
              <span className="font-semibold text-slate-900">Диагноз LCCS: </span>
              {activeLccs.diagnosisRu}
            </p>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setShowYaml((v) => !v)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
              >
                <Code2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>{showYaml ? 'Скрыть YAML' : 'YAML конфиг (5.2)'}</span>
              </button>
              <button
                type="button"
                onClick={handleCopyYaml}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
              >
                {copiedYaml ? (
                  <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                ) : (
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>{copiedYaml ? 'Скопировано' : 'Копировать YAML'}</span>
              </button>
            </div>
          </div>

          {showYaml && (
            <pre
              data-testid="lccs-yaml-manifest"
              className="bg-slate-900 text-slate-100 text-[11px] font-mono leading-relaxed rounded-md p-3.5 overflow-x-auto"
            >
              {activeLccs.yamlManifest}
            </pre>
          )}
        </div>
      </section>

      {/* Section 1B: Frontend-Primary Sandboxed Backend Bridge */}
      <SandboxBridgePanel
        activeLccs={activeLccs}
        sandboxUrl={sandboxUrl}
        onChangeSandboxUrl={onChangeSandboxUrl}
        bearerToken={sandboxBearerToken}
        onChangeBearerToken={onChangeSandboxBearerToken}
        autostartPrefs={autostartPrefs}
        onChangeAutostartPrefs={onChangeAutostartPrefs}
      />

      {/* Section 1C: Embedding-Coupling Architectures & Commercial Customer Use-Cases */}
      <section
        data-testid="embedding-bridges-and-usecases"
        className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-5"
      >
        <div className="border-b border-slate-100 pb-4 flex flex-col sm:flex-row sm:items-start sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Как стыкуются Neural Foundation Models с агентами (Embedding Bridges)
            </h2>
            <p className="text-xs text-slate-600 mt-0.5 max-w-3xl leading-relaxed">
              В отличие от text-only обёрток (Ollama / закрытых чат-API), ЭЭГ-векторы из <strong>PRT-WM, REVE, NeuroLM, LaBraM, CBraMod, EEGPT</strong> подаются напрямую в пространство эмбеддингов агента (<span className="font-mono">inputs_embeds</span>) без текстовой сериализации.
            </p>
          </div>
          <span className="text-[11px] font-mono font-semibold text-emerald-700 whitespace-nowrap shrink-0">
            ● TEXT-ONLY ЗАПРЕЩЕНО
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {EMBEDDING_BRIDGE_PATTERNS.map((bridge) => (
            <div
              key={bridge.id}
              className="border border-slate-200 rounded-md p-3.5 bg-[#F8FAFC] flex flex-col justify-between gap-2"
            >
              <div className="flex flex-col gap-1.5">
                <div className="flex items-start justify-between gap-2">
                  <h3 className="text-xs font-semibold text-slate-900">
                    {bridge.titleRu}
                  </h3>
                  <span
                    className={`text-[10px] font-mono whitespace-nowrap shrink-0 ${
                      bridge.sandboxSupported
                        ? 'text-emerald-700 font-semibold'
                        : 'text-slate-500'
                    }`}
                  >
                    {bridge.sandboxSupported ? '● В сэндбоксе v1.6' : '○ Архитектура'}
                  </span>
                </div>
                <div className="font-mono text-[10px] text-blue-800 bg-white border border-slate-200 rounded px-2 py-1.5 overflow-x-auto">
                  {bridge.tensorFlow}
                </div>
                <p className="text-[11px] text-slate-600 leading-relaxed">
                  {bridge.bestForRu}
                </p>
              </div>
              <div className="text-[10px] font-mono text-slate-500">
                База: {bridge.referencePapers}
              </div>
            </div>
          ))}
        </div>

        {/* 4 Commercial Customer Joint Use-Cases */}
        <div className="border-t border-slate-100 pt-4 flex flex-col gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Супер-юзкейсы для демонстрации заказчику (FreeEEG16 + Neural FM + Агент)
            </h2>
            <p className="text-xs text-slate-600 mt-0.5">
              Нажмите «Применить стек», чтобы сразу собрать нужную пару Neural FM + PyTorch General FM + Агент, или откройте живой стенд FreeEEG16.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {CUSTOMER_JOINT_USE_CASES.map((uc) => {
              const isSelected = activeUseCaseId === uc.id;
              return (
                <div
                  key={uc.id}
                  data-testid={`usecase-${uc.id}`}
                  className={`border rounded-md p-4 flex flex-col justify-between gap-3 transition-colors ${
                    isSelected
                      ? 'border-blue-400 bg-blue-50/30'
                      : 'border-slate-200 bg-white'
                  }`}
                >
                  <div className="flex flex-col gap-2">
                    <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                      <span className="text-blue-700 font-semibold truncate">
                        {uc.segmentRu}
                      </span>
                      <span className="text-slate-500 uppercase whitespace-nowrap shrink-0">
                        {uc.projectorType === 'qformer' ? 'Q-Former' : 'MLP'} Bridge
                      </span>
                    </div>
                    <h3 className="text-sm font-semibold text-slate-900 leading-snug">
                      {uc.titleRu}
                    </h3>
                    <p className="text-xs text-slate-700 leading-relaxed">
                      {uc.buyerValueRu}
                    </p>
                    <p className="text-[11px] text-slate-600 bg-slate-50 border border-slate-200/80 rounded px-2.5 py-2 leading-relaxed">
                      <strong className="text-slate-800">Почему именно эмбеддинги: </strong>
                      {uc.whyEmbeddingsMatterRu}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-100">
                    <span className="font-mono text-[10px] text-slate-500">
                      {uc.recommendedNeuralFmId} → {uc.recommendedGeneralFmId}
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          setNeuralFmId(uc.recommendedNeuralFmId);
                          setGeneralFmId(uc.recommendedGeneralFmId);
                          setAgentId(uc.recommendedAgentId);
                          setEnvironmentId(uc.recommendedEnvId);
                          setWmCoreEnabled(true);
                          setControlCondition('live_human');
                          setActiveUseCaseId(uc.id);
                        }}
                        className={`px-2.5 py-1.5 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap ${
                          isSelected
                            ? 'bg-blue-600 text-white'
                            : 'bg-slate-900 hover:bg-slate-800 text-white'
                        }`}
                      >
                        {isSelected ? '● Стек применён' : 'Применить стек'}
                      </button>
                      <button
                        type="button"
                        data-testid={`usecase-open-${uc.id}`}
                        onClick={() => {
                          setNeuralFmId(uc.recommendedNeuralFmId);
                          setGeneralFmId(uc.recommendedGeneralFmId);
                          setAgentId(uc.recommendedAgentId);
                          setEnvironmentId(uc.recommendedEnvId);
                          setWmCoreEnabled(true);
                          setControlCondition('live_human');
                          setActiveUseCaseId(uc.id);
                          onNavigateTab(
                            uc.id === 'neuro_choreo_swarm' ? 'arena' : 'eeg'
                          );
                        }}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 text-[11px] font-medium text-blue-700 bg-white border border-blue-200 hover:bg-blue-50 rounded-md transition-colors whitespace-nowrap"
                      >
                        <span>
                          {uc.id === 'neuro_choreo_swarm'
                            ? 'Арена агентов'
                            : 'Стенд ЭЭГ'}
                        </span>
                        <ArrowRight className="w-3 h-3" aria-hidden="true" />
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Section 2: Benchmark of Control Configurations A–F (Section 9.2) */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Бенчмарк контрольных конфигураций LCCS (A–F · Раздел 9.2)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Нажмите любую строку, чтобы загрузить конфигурацию в конструктор выше. Сравниваются только сопряжённые системы и обязательные контроли абляции.
            </p>
          </div>

          <div
            role="group"
            aria-label="Фильтр конфигураций LCCS"
            className="flex items-center gap-1 p-1 bg-slate-100 rounded-md w-fit shrink-0"
          >
            {(
              [
                { id: 'all', label: `Все (${BENCHMARK_LCCS_PRESETS.length})` },
                { id: 'valid', label: 'VALID = 1' },
                { id: 'zero', label: 'Нули и контроли (0)' },
              ] as const
            ).map((f) => (
              <button
                key={f.id}
                type="button"
                aria-pressed={benchmarkFilter === f.id}
                onClick={() => setBenchmarkFilter(f.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                  benchmarkFilter === f.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 font-medium">
                <th className="py-2.5 pr-3">Конфигурация LCCS</th>
                <th className="py-2.5 px-2 whitespace-nowrap">WM Core</th>
                <th className="py-2.5 px-2 whitespace-nowrap">p50 / p95</th>
                <th className="py-2.5 px-2 whitespace-nowrap">WM ops</th>
                <th className="py-2.5 px-2 whitespace-nowrap">COUPLED_VALID</th>
                <th className="py-2.5 pl-2 whitespace-nowrap">Мощь задач</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {benchmarkRows.map((row) => {
                const ev = row.evaluation;
                const vs = validityVisual(ev.coupledSystemValid);
                const isSelected =
                  row.config.neuralFmId === neuralFmId &&
                  row.config.generalFmId === generalFmId &&
                  row.config.agentId === agentId &&
                  row.config.wmCoreEnabled === wmCoreEnabled &&
                  row.config.controlCondition === controlCondition;

                return (
                  <tr
                    key={row.code}
                    className={`transition-colors ${
                      isSelected ? 'bg-blue-50/75' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-2.5 pr-3">
                      <button
                        type="button"
                        onClick={() => {
                          setNeuralFmId(row.config.neuralFmId);
                          setGeneralFmId(row.config.generalFmId);
                          setAgentId(row.config.agentId);
                          setEnvironmentId(row.config.environmentId);
                          setWmCoreEnabled(row.config.wmCoreEnabled);
                          setControlCondition(row.config.controlCondition);
                        }}
                        aria-pressed={isSelected}
                        className="text-left w-full focus-visible:outline-2 focus-visible:outline-blue-600 rounded-sm"
                      >
                        <div className="font-semibold text-slate-900">
                          <span className="font-mono text-blue-700 mr-1.5">
                            [{row.code}]
                          </span>{' '}
                          {row.titleRu}
                        </div>
                        <div className="text-[11px] text-slate-500">
                          {row.roleRu}
                        </div>
                      </button>
                    </td>
                    <td className="py-2.5 px-2 font-mono text-[11px] text-slate-700 whitespace-nowrap">
                      {row.config.wmCoreEnabled ? 'ВКЛ' : 'ВЫКЛ'}
                    </td>
                    <td className="py-2.5 px-2 font-mono tabular-nums text-slate-800 whitespace-nowrap">
                      {ev.latency.p50Ms} / {ev.latency.p95Ms} мс
                    </td>
                    <td className="py-2.5 px-2 font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {ev.evidenceVector.WM_FUNCTIONS.count}/11
                    </td>
                    <td
                      className={`py-2.5 px-2 font-mono font-semibold whitespace-nowrap ${vs.textClass}`}
                    >
                      {vs.glyph} {ev.coupledSystemValid}
                    </td>
                    <td className="py-2.5 pl-2 font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {ev.taskCapabilityScore}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Section 3: Matched A vs B Stress-Test (Same Stack With vs Without WM Core) */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Парное сравнение A vs B на вашем профиле WM (тот же стек: WM Core ВКЛ vs ВЫКЛ)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Правило 9.2: вывод о пользе WM Core допустим только при сравнении той же Neural FM, General FM и агента без WM Core (R = {wmState.effectiveCapacityR.toFixed(2)}, τ = {wmState.prospectiveTau.toFixed(2)}, отвлечение {wmState.context.distraction}/5).
            </p>
          </div>

          <button
            type="button"
            onClick={() => onNavigateTab(activeScenario.verifyTab)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 hover:text-blue-800 underline underline-offset-2 whitespace-nowrap shrink-0"
          >
            <span>{activeScenario.verifyCtaRu}</span>
            <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>

        <div
          role="tablist"
          aria-label="Сценарии стресс-теста LCCS"
          className="flex flex-wrap items-center gap-1.5 p-1 bg-slate-100 rounded-md w-fit"
        >
          {STRESS_TEST_SCENARIOS.map((sc) => {
            const active = sc.id === scenarioId;
            return (
              <button
                key={sc.id}
                role="tab"
                type="button"
                aria-selected={active}
                onClick={() => setScenarioId(sc.id)}
                className={`px-3.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {sc.shortLabelRu}
              </button>
            );
          })}
        </div>

        <p className="text-xs text-slate-700 bg-slate-50 border border-slate-200/80 rounded-md px-3.5 py-2.5 leading-relaxed">
          <span className="font-semibold text-slate-900">
            {activeScenario.titleRu}:{' '}
          </span>
          {activeScenario.problemRu}
        </p>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-stretch">
          {/* Active LCCS */}
          <div className="border border-blue-200 rounded-md bg-blue-50/20 p-4 flex flex-col justify-between gap-3">
            <div className="flex flex-col gap-3">
              <div className="flex items-center justify-between gap-2 border-b border-blue-100 pb-2">
                <h3 className="text-xs font-semibold text-slate-900">
                  Текущая сборка: WM Core {wmCoreEnabled ? 'ВКЛ (B)' : 'ВЫКЛ (A)'}
                </h3>
                <span className="text-[11px] font-mono text-blue-700 whitespace-nowrap">
                  VALID = {activeStress.coupledSystemValid}
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2 text-xs font-mono tabular-nums">
                <div className="bg-white border border-slate-200 rounded p-2.5">
                  <div className="font-sans text-[10px] text-slate-500">
                    Сохранность
                  </div>
                  <div className="text-lg font-semibold text-slate-900 mt-0.5">
                    {activeStress.retentionPct}%
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded p-2.5">
                  <div className="font-sans text-[10px] text-slate-500">
                    Искажение ε
                  </div>
                  <div className="text-lg font-semibold text-amber-700 mt-0.5">
                    {activeStress.distortionPct}%
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded p-2.5">
                  <div className="font-sans text-[10px] text-slate-500">
                    p95 петли
                  </div>
                  <div className="text-lg font-semibold text-slate-900 mt-0.5">
                    {activeStress.p95Ms} мс
                  </div>
                </div>
              </div>

              <p className="text-xs text-slate-700 leading-relaxed">
                {activeStress.summaryRu}
              </p>
            </div>
          </div>

          {/* Matched Ablation Comparator */}
          <div className="border border-slate-200 rounded-md bg-white p-4 flex flex-col justify-between gap-3">
            <div className="flex flex-col gap-3">
              <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2">
                <h3 className="text-xs font-semibold text-slate-900">
                  Контрольная абляция: тот же стек, WM Core{' '}
                  {!wmCoreEnabled ? 'ВКЛ (B)' : 'ВЫКЛ (A)'}
                </h3>
                <span className="text-[11px] font-mono text-slate-500 whitespace-nowrap">
                  VALID = {ablationStress.coupledSystemValid}
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2 text-xs font-mono tabular-nums">
                <div className="bg-slate-50 border border-slate-200/80 rounded p-2.5">
                  <div className="font-sans text-[10px] text-slate-500">
                    Сохранность
                  </div>
                  <div className="text-lg font-semibold text-slate-900 mt-0.5">
                    {ablationStress.retentionPct}%
                  </div>
                </div>
                <div className="bg-slate-50 border border-slate-200/80 rounded p-2.5">
                  <div className="font-sans text-[10px] text-slate-500">
                    Искажение ε
                  </div>
                  <div className="text-lg font-semibold text-amber-700 mt-0.5">
                    {ablationStress.distortionPct}%
                  </div>
                </div>
                <div className="bg-slate-50 border border-slate-200/80 rounded p-2.5">
                  <div className="font-sans text-[10px] text-slate-500">
                    p95 петли
                  </div>
                  <div className="text-lg font-semibold text-slate-900 mt-0.5">
                    {ablationStress.p95Ms} мс
                  </div>
                </div>
              </div>

              <p className="text-xs text-slate-600 leading-relaxed">
                {ablationStress.summaryRu}
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Section 4: Falsifiable Hypotheses H1–H7 (Section 13) */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-3">
        <div className="border-b border-slate-100 pb-3">
          <h2 className="text-base font-semibold text-slate-900">
            Проверяемые гипотезы и критерии фальсификации (H1–H7 · Раздел 13)
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Нулевой результат публикуется как нормальный научный исход. Ни одна гипотеза не считается доказанной до эксперимента.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs">
          {FALSIFICATION_HYPOTHESES.map((h) => (
            <div
              key={h.id}
              className="border border-slate-200/80 rounded-md p-3 bg-[#F8FAFC] flex flex-col justify-between gap-2"
            >
              <div>
                <div className="font-semibold text-slate-900">
                  <span className="font-mono text-blue-700 mr-1.5">{h.id}</span>{' '}
                  {h.claimRu}
                </div>
                <p className="text-[11px] text-slate-600 mt-1 leading-relaxed">
                  {h.falsificationRu}
                </p>
              </div>
              {h.verifyTab !== 'hub' && (
                <button
                  type="button"
                  onClick={() => onNavigateTab(h.verifyTab)}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-blue-700 hover:text-blue-800 underline underline-offset-2 w-fit"
                >
                  <span>Перейти к стенду проверки</span>
                  <ArrowRight className="w-3 h-3" aria-hidden="true" />
                </button>
              )}
            </div>
          ))}
        </div>
      </section>
        </>
      )}
    </div>
  );
}
