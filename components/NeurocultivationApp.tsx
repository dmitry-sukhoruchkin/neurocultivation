'use client';

import React, { useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import TopBar, { LabTab } from '@/components/TopBar';
import EstimatorSidebar from '@/components/EstimatorSidebar';
import TaskWorkbench from '@/components/TaskWorkbench';
import DagWorldWorkbench from '@/components/DagWorldWorkbench';
import ValueMatrixView from '@/components/ValueMatrixView';
import FreeEegWorkbench from '@/components/FreeEegWorkbench';
import ModelHubView from '@/components/ModelHubView';
import CreativeArenaWorkbench from '@/components/CreativeArenaWorkbench';
import ExportModal from '@/components/ExportModal';
import {
  createInitialWMState,
  updateWMStateFromObservation,
} from '@/lib/wm-estimator';
import {
  ContextFactors,
  FusionCondition,
  TrialObservation,
  WMState,
} from '@/lib/wm-types';
import {
  AutostartPreferences,
  DEFAULT_AUTOSTART_PREFS,
  loadAutostartPrefs,
  saveAutostartPrefs,
} from '@/lib/autostart-prefs';
import { INTERNAL_LOCAL_SANDBOX_SENTINEL } from '@/lib/sandbox-proxy';

const STORAGE_KEY = 'neurocultivation_wm_session_v02';

interface PersistedSession {
  wmState: WMState;
  observations: TrialObservation[];
}

export default function NeurocultivationApp() {
  const [activeTab, setActiveTab] = useState<LabTab>('hub');
  const [wmState, setWmState] = useState<WMState>(() => createInitialWMState());
  const [observations, setObservations] = useState<TrialObservation[]>([]);
  const [selectedScenarioId, setSelectedScenarioId] =
    useState<string>('dag_safety_col');
  const [fusionCondition, setFusionCondition] =
    useState<FusionCondition>('behaviour_only');
  const [exportOpen, setExportOpen] = useState<boolean>(false);
  const [hydrated, setHydrated] = useState<boolean>(false);
  const [autostartPrefs, setAutostartPrefs] = useState<AutostartPreferences>(
    DEFAULT_AUTOSTART_PREFS
  );
  const [updateBanner, setUpdateBanner] = useState<{
    kind: 'info' | 'staged';
    text: string;
    canApplyNow?: boolean;
  } | null>(null);
  // Shared sandbox connection credentials — strictly held in React RAM, never written to localStorage
  const [sandboxUrl, setSandboxUrl] = useState<string>('http://localhost:8765');
  const [sandboxBearerToken, setSandboxBearerToken] = useState<string>('');

  useEffect(() => {
    let active = true;
    Promise.resolve().then(() => {
      if (!active) return;
      try {
        const raw = window.localStorage.getItem(STORAGE_KEY);
        if (raw) {
          const parsed = JSON.parse(raw) as PersistedSession;
          if (
            parsed?.wmState?.dimensions &&
            Array.isArray(parsed.observations)
          ) {
            setWmState(parsed.wmState);
            setObservations(parsed.observations);
          }
        }
        setAutostartPrefs(loadAutostartPrefs());
        const params = new URLSearchParams(window.location.search);
        const tabParam = params.get('tab');
        if (
          tabParam === 'hub' ||
          tabParam === 'arena' ||
          tabParam === 'tasks' ||
          tabParam === 'dag' ||
          tabParam === 'matrix' ||
          tabParam === 'eeg'
        ) {
          setActiveTab(tabParam);
        }
      } catch {
        // ignore corrupted local storage
      } finally {
        setHydrated(true);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!hydrated) return;
    try {
      const payload: PersistedSession = { wmState, observations };
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // ignore quota errors
    }
  }, [wmState, observations, hydrated]);

  const handleChangeAutostartPrefs = (next: AutostartPreferences) => {
    setAutostartPrefs(next);
    saveAutostartPrefs(next);
  };

  // Global Zero-Click Local Boot + Background Local/GitHub Seamless Update Watcher
  useEffect(() => {
    if (!hydrated || !autostartPrefs.autoStartEverything) return;
    let cancelled = false;

    const bootLocalStack = async () => {
      try {
        const proxyRes = await fetch('/api/sandbox/proxy', { method: 'GET' });
        if (!proxyRes.ok || cancelled) return;
        const proxyData = (await proxyRes.json()) as {
          localSandboxConfigured?: boolean;
          localDevZeroKeyMode?: boolean;
          localWorkerReachable?: boolean;
        };
        if (!proxyData.localSandboxConfigured || cancelled) return;
        setSandboxUrl(INTERNAL_LOCAL_SANDBOX_SENTINEL);

        if (
          proxyData.localDevZeroKeyMode &&
          !proxyData.localWorkerReachable &&
          autostartPrefs.autoConnectSandbox
        ) {
          await fetch('/api/system/runtime', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'ensure_worker' }),
          }).catch(() => {});
        }
      } catch {
        // offline or static build
      }
    };

    bootLocalStack();

    // Watch for local worker code changes every 20s and hot-swap via Blue-Green
    const localWatcher = window.setInterval(async () => {
      if (cancelled || !autostartPrefs.autoApplyLocalUpdates) return;
      try {
        const res = await fetch('/api/system/updates', { method: 'GET' });
        if (!res.ok || cancelled) return;
        const data = (await res.json()) as {
          isLocalDev?: boolean;
          decision?: {
            action?: string;
            hasLocalWorkerUpdate?: boolean;
            canZeroDropSwap?: boolean;
            reasonRu?: string;
          };
        };
        if (!data.isLocalDev || !data.decision?.hasLocalWorkerUpdate) return;
        if (
          autostartPrefs.seamlessUpdatePolicy === 'blue_green_immediate' ||
          data.decision.action === 'blue_green_hot_swap_worker'
        ) {
          const swapRes = await fetch('/api/system/updates', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'apply_local_worker_reload' }),
          });
          if (swapRes.ok && !cancelled) {
            const swapped = (await swapRes.json()) as { detailRu?: string };
            setUpdateBanner({
              kind: 'info',
              text:
                swapped.detailRu ||
                'Локальное обновление воркера применено бесшовно (BLE → LSL сохранён).',
            });
          }
        } else {
          setUpdateBanner({
            kind: 'staged',
            text:
              data.decision.reasonRu ||
              'Обнаружено локальное обновление воркера — отложено до паузы нейрофидбека.',
            canApplyNow: true,
          });
        }
      } catch {
        // ignore transient poll error
      }
    }, 20000);

    // Optional background GitHub check (only when user explicitly enables autoUpdateFromGithub)
    const githubWatcher = autostartPrefs.autoUpdateFromGithub
      ? window.setInterval(async () => {
          if (cancelled) return;
          try {
            const res = await fetch('/api/system/updates', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                action: 'check_all',
                policy: autostartPrefs.seamlessUpdatePolicy,
              }),
            });
            if (!res.ok || cancelled) return;
            const data = (await res.json()) as {
              git?: { behindCount?: number; dirtyFilesCount?: number };
              decision?: { action?: string; reasonRu?: string };
            };
            if (
              (data.git?.behindCount ?? 0) > 0 &&
              (data.git?.dirtyFilesCount ?? 0) === 0
            ) {
              if (
                autostartPrefs.seamlessUpdatePolicy === 'blue_green_immediate' ||
                data.decision?.action === 'pull_github_and_swap'
              ) {
                const pullRes = await fetch('/api/system/updates', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ action: 'pull_github' }),
                });
                if (pullRes.ok && !cancelled) {
                  const pulled = (await pullRes.json()) as { detailRu?: string };
                  setUpdateBanner({
                    kind: 'info',
                    text: pulled.detailRu || 'Автообновление с GitHub применено.',
                  });
                }
              } else {
                setUpdateBanner({
                  kind: 'staged',
                  text:
                    data.decision?.reasonRu ||
                    'На GitHub вышла новая версия — отложено до паузы нейрофидбека.',
                  canApplyNow: true,
                });
              }
            }
          } catch {
            // ignore network hiccups
          }
        }, 180000)
      : null;

    return () => {
      cancelled = true;
      window.clearInterval(localWatcher);
      if (githubWatcher !== null) window.clearInterval(githubWatcher);
    };
  }, [
    hydrated,
    autostartPrefs.autoStartEverything,
    autostartPrefs.autoConnectSandbox,
    autostartPrefs.autoApplyLocalUpdates,
    autostartPrefs.autoUpdateFromGithub,
    autostartPrefs.seamlessUpdatePolicy,
  ]);

  const handleApplyStagedUpdateNow = async () => {
    try {
      const res = await fetch('/api/system/updates', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'apply_local_worker_reload' }),
      });
      if (res.ok) {
        const data = (await res.json()) as { detailRu?: string };
        setUpdateBanner({
          kind: 'info',
          text: data.detailRu || 'Бесшовное обновление применено.',
        });
      }
    } catch {
      // ignore
    }
  };

  const handleRecordObservation = (obs: TrialObservation) => {
    setObservations((prev) => [obs, ...prev].slice(0, 200));
    setWmState((prev) => updateWMStateFromObservation(prev, obs));
  };

  const handleChangeContext = (nextContext: ContextFactors) => {
    setWmState((prev) => ({
      ...prev,
      context: nextContext,
    }));
  };

  const handleSelectTab = (tab: LabTab) => {
    setActiveTab(tab);
    if (typeof window !== 'undefined') {
      window.scrollTo({ top: 0, behavior: 'instant' });
    }
  };

  const handleLaunchScenario = (scenarioId: string) => {
    setSelectedScenarioId(scenarioId);
    handleSelectTab('dag');
  };

  const handleResetSession = () => {
    setWmState(createInitialWMState());
    setObservations([]);
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
  };

  return (
    <div id="top" className="min-h-screen flex flex-col bg-[#F8FAFC]">
      <TopBar
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        onOpenExport={() => setExportOpen(true)}
      />

      {updateBanner && (
        <div
          data-testid="seamless-update-banner"
          className={`border-b px-4 sm:px-6 py-2 text-xs ${
            updateBanner.kind === 'staged'
              ? 'bg-amber-50 border-amber-200 text-amber-950'
              : 'bg-emerald-50 border-emerald-200 text-emerald-950'
          }`}
        >
          <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-2">
            <span>{updateBanner.text}</span>
            <div className="flex items-center gap-2">
              {updateBanner.canApplyNow && (
                <button
                  type="button"
                  onClick={handleApplyStagedUpdateNow}
                  className="px-2.5 py-1 text-[11px] font-medium text-white bg-blue-600 hover:bg-blue-700 rounded transition-colors"
                >
                  Применить сейчас (Blue-Green)
                </button>
              )}
              <button
                type="button"
                onClick={() => setUpdateBanner(null)}
                className="px-2 py-1 text-[11px] font-medium text-slate-700 hover:text-slate-900 underline underline-offset-2"
              >
                Скрыть
              </button>
            </div>
          </div>
        </div>
      )}

      <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 sm:px-6 py-6">
        <div className="flex flex-col-reverse lg:flex-row items-start gap-6">
          {/* Left Calibration & Bayesian State-Space Estimator Column */}
          <EstimatorSidebar
            wmState={wmState}
            neuralFusedActive={fusionCondition === 'fused'}
            onChangeContext={handleChangeContext}
          />

          {/* Main Interactive Research Viewport */}
          <div className="flex-1 min-w-0 w-full">
            <AnimatePresence initial={false}>
              <motion.div
                key={activeTab}
                initial={{ opacity: 0, y: 4 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.14, ease: [0.16, 1, 0.3, 1] }}
              >
                {activeTab === 'hub' && (
                  <ModelHubView
                    wmState={wmState}
                    onNavigateTab={handleSelectTab}
                    sandboxUrl={sandboxUrl}
                    onChangeSandboxUrl={setSandboxUrl}
                    sandboxBearerToken={sandboxBearerToken}
                    onChangeSandboxBearerToken={setSandboxBearerToken}
                    autostartPrefs={autostartPrefs}
                    onChangeAutostartPrefs={handleChangeAutostartPrefs}
                  />
                )}
                {activeTab === 'arena' && (
                  <CreativeArenaWorkbench
                    wmState={wmState}
                    sandboxUrl={sandboxUrl}
                    sandboxBearerToken={sandboxBearerToken}
                    onNavigateTab={handleSelectTab}
                  />
                )}
                {activeTab === 'tasks' && (
                  <TaskWorkbench
                    wmState={wmState}
                    observations={observations}
                    context={wmState.context}
                    onRecordObservation={handleRecordObservation}
                  />
                )}
                {(activeTab === 'dag' || activeTab === 'matrix') && (
                  <div className="space-y-4">
                    <div
                      role="tablist"
                      aria-label="Переключатель Среда DAG и Матрица 5×2"
                      className="inline-flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg"
                    >
                      <button
                        type="button"
                        role="tab"
                        aria-selected={activeTab === 'dag'}
                        onClick={() => handleSelectTab('dag')}
                        className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                          activeTab === 'dag'
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        Среда DAG (Вагонетка прогресса)
                      </button>
                      <button
                        type="button"
                        role="tab"
                        aria-selected={activeTab === 'matrix'}
                        onClick={() => handleSelectTab('matrix')}
                        className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                          activeTab === 'matrix'
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        Матрица потребностей 5×2
                      </button>
                    </div>
                    {activeTab === 'dag' ? (
                      <DagWorldWorkbench
                        selectedScenarioId={selectedScenarioId}
                        onSelectScenarioId={setSelectedScenarioId}
                        context={wmState.context}
                        onRecordObservation={handleRecordObservation}
                      />
                    ) : (
                      <ValueMatrixView
                        observations={observations}
                        onLaunchScenario={handleLaunchScenario}
                      />
                    )}
                  </div>
                )}
                {activeTab === 'eeg' && (
                  <FreeEegWorkbench
                    wmState={wmState}
                    observations={observations}
                    fusionCondition={fusionCondition}
                    onChangeFusionCondition={setFusionCondition}
                    sandboxUrl={sandboxUrl}
                    onChangeSandboxUrl={setSandboxUrl}
                    sandboxBearerToken={sandboxBearerToken}
                    onChangeSandboxBearerToken={setSandboxBearerToken}
                    autostartPrefs={autostartPrefs}
                  />
                )}
              </motion.div>
            </AnimatePresence>
          </div>
        </div>
      </main>

      <footer className="border-t border-slate-200 bg-white mt-auto">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            Neurocultivation Research Workbench · Все конструкты — проверяемые гипотезы до валидации измерением.
          </span>
          <span>Локальное хранение без внешнего трекинга</span>
        </div>
      </footer>

      <ExportModal
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        wmState={wmState}
        observations={observations}
        onResetSession={handleResetSession}
      />
    </div>
  );
}
