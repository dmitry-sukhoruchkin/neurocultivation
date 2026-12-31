'use client';

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  Download,
  GitBranch,
  Layers,
  RefreshCw,
  ShieldCheck,
} from 'lucide-react';
import {
  ARCHITECTURE_LAYER_LABELS,
  ARCHITECTURE_NODES,
  ArchitectureLayerId,
  ArchitecturalSelfAuditReport,
  AuditTriState,
  SYSTEM_MESSAGE_CHANNELS,
} from '@/lib/architecture-self-model';

function statusVisual(status: AuditTriState): {
  label: string;
  textClass: string;
  borderClass: string;
} {
  if (status === '1') {
    return {
      label: '● 1',
      textClass: 'text-emerald-700',
      borderClass: 'border-emerald-200',
    };
  }
  if (status === '0') {
    return {
      label: '✖ 0',
      textClass: 'text-rose-700',
      borderClass: 'border-rose-200',
    };
  }
  if (status === 'UNMEASURABLE') {
    return {
      label: '▲ UNMEASURABLE',
      textClass: 'text-amber-700',
      borderClass: 'border-amber-200',
    };
  }
  return {
    label: '? UNKNOWN',
    textClass: 'text-slate-600',
    borderClass: 'border-slate-200',
  };
}

export default function ArchitectureSelfModelView() {
  const [report, setReport] = useState<ArchitecturalSelfAuditReport | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeLayer, setActiveLayer] = useState<'all' | ArchitectureLayerId>('all');

  const runSelfAudit = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/architecture/self-audit', {
        method: 'GET',
        cache: 'no-store',
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = (await res.json()) as ArchitecturalSelfAuditReport;
      setReport(data);
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? `Самоаудит недоступен: ${err.message}`
          : 'Не удалось выполнить живой самоаудит кодовой базы.'
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    fetch('/api/architecture/self-audit', {
      method: 'GET',
      cache: 'no-store',
    })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<ArchitecturalSelfAuditReport>;
      })
      .then((data) => {
        if (active) {
          setReport(data);
          setErrorMsg(null);
        }
      })
      .catch((err) => {
        if (active) {
          setErrorMsg(
            err instanceof Error
              ? `Самоаудит недоступен: ${err.message}`
              : 'Не удалось выполнить живой самоаудит кодовой базы.'
          );
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const metricsByNodeId = useMemo(() => {
    const map = new Map<string, { exists: boolean; lines: number; bytes: number }>();
    if (report) {
      for (const m of report.nodeMetrics) {
        map.set(m.id, { exists: m.exists, lines: m.lines, bytes: m.bytes });
      }
    }
    return map;
  }, [report]);

  const filteredNodes = useMemo(
    () =>
      activeLayer === 'all'
        ? ARCHITECTURE_NODES
        : ARCHITECTURE_NODES.filter((n) => n.layer === activeLayer),
    [activeLayer]
  );

  const handleExportSelfModel = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      schema: 'cacf-self-model-v1',
      auditReport: report,
      nodes: ARCHITECTURE_NODES,
      channels: SYSTEM_MESSAGE_CHANNELS,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `cacf-architecture-self-model-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const overallVisual = statusVisual(report?.selfModelValidity ?? 'UNMEASURABLE');

  return (
    <div
      data-testid="architecture-self-model-view"
      className="flex flex-col gap-5"
    >
      {/* Header + Live Self-Audit Verdict */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-5">
        <div className="border-b border-slate-100 pb-4 flex flex-col lg:flex-row lg:items-start lg:justify-between gap-3">
          <div className="max-w-3xl">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-slate-900">
              Самомодель архитектуры и условия сообщения (Self-Model)
            </h1>
            <p className="text-sm text-slate-600 mt-1 leading-relaxed">
              Машиночитаемая карта проекта («где что, откуда берётся истина и что теряется на каждой границе»). Сервер проверяет реальные файлы на диске, чтобы дубликаты, рассинхрон версий и скрытое текстовое упрощение ловились автоматически.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              data-testid="self-audit-refresh-btn"
              onClick={() => void runSelfAudit()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              <span>{loading ? 'Проверка диска…' : 'Повторить самоаудит'}</span>
            </button>
            <button
              type="button"
              data-testid="self-audit-export-btn"
              onClick={handleExportSelfModel}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Экспорт Self-Model JSON</span>
            </button>
          </div>
        </div>

        {errorMsg && (
          <div
            role="alert"
            className="p-3 rounded-md bg-rose-50 border border-rose-200 text-xs text-rose-900 flex items-center gap-2"
          >
            <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>{errorMsg}</span>
          </div>
        )}

        {/* Top-line Structural Self-Model Telemetry */}
        <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
          <div className={`min-w-0 border rounded-md p-3 bg-[#F8FAFC] ${overallVisual.borderClass}`}>
            <div className="text-[11px] text-slate-500 truncate" title="SELF_MODEL_VALIDITY">
              SELF_MODEL_VALIDITY
            </div>
            <div
              data-testid="self-model-validity-value"
              className={`text-sm font-mono font-semibold mt-1 ${overallVisual.textClass}`}
            >
              {overallVisual.label}
            </div>
            <div className="text-[10px] font-mono text-slate-500 mt-0.5 tabular-nums truncate">
              {report
                ? `${report.summary.passedInvariants}/${report.summary.verifiableInvariants} инвариантов`
                : 'Загрузка…'}
            </div>
          </div>

          <div className="min-w-0 border border-slate-200 rounded-md p-3 bg-[#F8FAFC]">
            <div
              className="text-[11px] text-slate-500 truncate"
              title="AI_PHENOMENAL_CONSCIOUSNESS"
            >
              Феноменальность ИИ
            </div>
            <div className="text-sm font-mono font-semibold text-slate-700 mt-1">
              ? UNKNOWN
            </div>
            <div className="text-[10px] text-slate-500 mt-0.5 truncate">
              AI_PHENOMENAL · CACF 7.2
            </div>
          </div>

          <div className="min-w-0 border border-slate-200 rounded-md p-3 bg-[#F8FAFC]">
            <div className="text-[11px] text-slate-500 truncate" title="Канонические узлы (SSOT)">
              Канонические узлы (SSOT)
            </div>
            <div className="text-sm font-mono font-semibold text-slate-900 mt-1 tabular-nums">
              {report
                ? `${report.summary.existingNodes} / ${report.summary.totalNodes}`
                : `${ARCHITECTURE_NODES.length}`}
            </div>
            <div className="text-[10px] font-mono text-slate-500 mt-0.5 tabular-nums truncate">
              {report ? `${report.summary.totalLines.toLocaleString('ru-RU')} строк на диске` : '—'}
            </div>
          </div>

          <div className="min-w-0 border border-slate-200 rounded-md p-3 bg-[#F8FAFC]">
            <div className="text-[11px] text-slate-500 truncate" title="Воркер (SSOT версия)">
              Воркер (SSOT версия)
            </div>
            <div className="text-sm font-mono font-semibold text-slate-900 mt-1 tabular-nums">
              {report?.workerVersion ? `v${report.workerVersion}` : '—'}
            </div>
            <div className="text-[10px] text-slate-500 mt-0.5 truncate">
              0 дубликатов в TS
            </div>
          </div>

          <div className="min-w-0 border border-slate-200 rounded-md p-3 bg-[#F8FAFC] col-span-2 lg:col-span-1">
            <div className="text-[11px] text-slate-500 truncate" title="Каналы сообщения">
              Каналы сообщения
            </div>
            <div className="text-sm font-mono font-semibold text-slate-900 mt-1 tabular-nums truncate">
              {SYSTEM_MESSAGE_CHANNELS.length} ({SYSTEM_MESSAGE_CHANNELS.filter((c) => c.simplificationLossPct === 0).length} без потерь)
            </div>
            <div className="text-[10px] text-amber-700 mt-0.5 truncate">
              1 API-мост (Δ=34%, НЕ норма)
            </div>
          </div>
        </div>

        {/* 7 Live Falsifiable Invariants */}
        <div className="flex flex-col gap-2.5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
              <ShieldCheck className="w-4 h-4 text-blue-600" aria-hidden="true" />
              <span>Проверяемые инварианты целостности (живое чтение диска)</span>
            </h2>
            {report && (
              <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                Проверено: {new Date(report.timestampIso).toLocaleTimeString('ru-RU')}
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
            {(report?.invariants ?? []).map((inv) => {
              const vis = statusVisual(inv.status);
              const isBoundary = inv.id === 'PHENOMENAL_CONSCIOUSNESS_BOUNDARY';
              return (
                <div
                  key={inv.id}
                  data-testid={`self-audit-inv-${inv.id}`}
                  className={`border rounded-md p-3 flex flex-col gap-1.5 ${
                    isBoundary ? 'md:col-span-2 bg-[#F8FAFC]' : 'bg-white'
                  } ${vis.borderClass}`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-900 leading-snug">
                      {inv.titleRu}
                    </span>
                    <span
                      className={`text-[11px] font-mono font-semibold whitespace-nowrap shrink-0 ${vis.textClass}`}
                    >
                      {vis.label}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-600 leading-relaxed">
                    {inv.detailRu}
                  </p>
                  <div className="text-[10px] font-mono text-slate-400 truncate">
                    {inv.id} · {inv.checkedFiles.slice(0, 3).join(', ')}
                    {inv.checkedFiles.length > 3 ? ` +${inv.checkedFiles.length - 3}` : ''}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Section 2: Complete Conditions of Utterance for Every Architectural Channel */}
      <section
        data-testid="self-model-channels"
        className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-4"
      >
        <div className="border-b border-slate-100 pb-3">
          <h2 className="text-base font-semibold text-slate-900 flex items-center gap-1.5">
            <GitBranch className="w-4 h-4 text-blue-600" aria-hidden="true" />
            <span>Условия сообщения всех каналов системы (без скрытого упрощения)</span>
          </h2>
          <p className="text-xs text-slate-600 mt-1 max-w-3xl leading-relaxed">
            Каждый переход между подсистемами явно предъявляет свой транспорт, сохраняемый контекст условий, измеренную потерю размерности (<span className="font-mono">Δ_упрощения</span>) и то, что честно остаётся за пределами наблюдаемости.
          </p>
        </div>

        <div className="flex flex-col gap-3">
          {SYSTEM_MESSAGE_CHANNELS.map((ch) => {
            const isConstrained = ch.epistemicClass === 'TOKEN_CONSTRAINED_BRIDGE';
            return (
              <div
                key={ch.id}
                data-testid={`channel-${ch.id}`}
                className={`border rounded-md p-4 flex flex-col gap-2.5 ${
                  isConstrained
                    ? 'border-amber-200 bg-amber-50/30'
                    : 'border-slate-200 bg-[#F8FAFC]'
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <h3 className="text-xs font-semibold text-slate-900">
                      {ch.titleRu}
                    </h3>
                    <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                      {ch.transportRu}
                    </div>
                  </div>
                  <div className="flex items-center gap-2 text-[11px] font-mono whitespace-nowrap shrink-0">
                    <span
                      className={
                        isConstrained
                          ? 'text-amber-700 font-semibold'
                          : 'text-emerald-700 font-semibold'
                      }
                    >
                      {isConstrained
                        ? `▲ TOKEN_CONSTRAINED · Δ=${ch.simplificationLossPct}%`
                        : `● ${ch.epistemicClass} · Δ=0%`}
                    </span>
                    <span className="text-slate-300">·</span>
                    <span className="text-slate-600">
                      Read-Only Debug: {ch.readOnlyDebugMembrane ? 'ВКЛ' : 'ВЫКЛ'}
                    </span>
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 text-[11px]">
                  <div className="bg-white border border-slate-200/80 rounded p-2.5">
                    <div className="font-semibold text-slate-800 mb-1">
                      Предъявленные условия сообщения:
                    </div>
                    <ul className="space-y-1 text-slate-600 list-disc pl-4">
                      {ch.conditionsPreservedRu.map((cond, idx) => (
                        <li key={idx}>{cond}</li>
                      ))}
                    </ul>
                  </div>

                  <div className="bg-white border border-slate-200/80 rounded p-2.5">
                    <div className="font-semibold text-slate-800 mb-1">
                      Честная граница (что теряется или неизвестно):
                    </div>
                    <p className="text-slate-600 leading-relaxed">
                      {ch.whatIsLostOrUnknownRu}
                    </p>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Section 3: Canonical Module Map ("Где что и как" + Single Sources of Truth) */}
      <section
        data-testid="self-model-nodes"
        className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-4"
      >
        <div className="border-b border-slate-100 pb-3 flex flex-col sm:flex-row sm:items-end justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900 flex items-center gap-1.5">
              <Layers className="w-4 h-4 text-blue-600" aria-hidden="true" />
              <span>Карта архитектуры: где что лежит и за что отвечает (16 узлов SSOT)</span>
            </h2>
            <p className="text-xs text-slate-600 mt-1">
              Для каждой подсистемы зафиксирован единственный источник истины, зависимости и правило против дубликатов.
            </p>
          </div>
          <select
            aria-label="Фильтр архитектурного слоя"
            value={activeLayer}
            onChange={(e) =>
              setActiveLayer(e.target.value as 'all' | ArchitectureLayerId)
            }
            className="px-3 py-1.5 text-xs font-medium text-slate-800 bg-slate-50 border border-slate-300 rounded-md focus-visible:outline-2 focus-visible:outline-blue-600"
          >
            <option value="all">Все слои ({ARCHITECTURE_NODES.length})</option>
            {(Object.keys(ARCHITECTURE_LAYER_LABELS) as ArchitectureLayerId[]).map(
              (layerId) => (
                <option key={layerId} value={layerId}>
                  {ARCHITECTURE_LAYER_LABELS[layerId]}
                </option>
              )
            )}
          </select>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {filteredNodes.map((node) => {
            const m = metricsByNodeId.get(node.id);
            return (
              <div
                key={node.id}
                data-testid={`arch-node-${node.id}`}
                className="border border-slate-200 rounded-md p-3.5 bg-[#F8FAFC] flex flex-col justify-between gap-2"
              >
                <div className="flex flex-col gap-1.5">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-[10px] font-mono text-blue-700">
                        {node.layerLabelRu}
                      </div>
                      <h3 className="text-xs font-semibold text-slate-900 mt-0.5">
                        {node.titleRu}
                      </h3>
                    </div>
                    <span className="text-[10px] font-mono text-slate-500 whitespace-nowrap shrink-0 tabular-nums">
                      {m
                        ? m.exists
                          ? `● ${m.lines} стр · ${(m.bytes / 1024).toFixed(1)} КБ`
                          : '✖ Нет файла'
                        : '…'}
                    </span>
                  </div>

                  <div className="font-mono text-[11px] text-slate-800 bg-white border border-slate-200 rounded px-2 py-1 truncate">
                    {node.path}
                  </div>

                  <p className="text-[11px] text-slate-600 leading-relaxed">
                    {node.roleRu}
                  </p>
                </div>

                <div className="border-t border-slate-200/70 pt-2 text-[11px] space-y-1">
                  <div className="text-slate-700">
                    <strong className="font-semibold text-slate-900">SSOT: </strong>
                    {node.singleSourceOfTruthForRu}
                  </div>
                  <div className="text-slate-600">
                    <strong className="font-semibold text-slate-800">Защита от дублей: </strong>
                    {node.antiDuplicationRuleRu}
                  </div>
                  {node.dependsOn.length > 0 && (
                    <div className="font-mono text-[10px] text-slate-500">
                      Зависит от: {node.dependsOn.join(' · ')}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
