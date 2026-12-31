'use client';

import React, { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  GitBranch,
  Play,
  RefreshCw,
  ShieldCheck,
  Zap,
} from 'lucide-react';
import {
  AutostartPreferences,
  SeamlessUpdatePolicy,
} from '@/lib/autostart-prefs';

export interface SystemRuntimeSnapshot {
  isLocalDev: boolean;
  frontendRuntime: string;
  workerDiskSha256: string | null;
  workerNeedsReload: boolean;
  activeWorker: {
    reachable: boolean;
    port: number;
    workerVersion: string | null;
    workerCodeSha256: string | null;
    workerPid: number | null;
    localNoAuthMode: boolean;
    bleLslRunning: boolean;
    bleLslPid: number | null;
    eegLiveSource: string;
    loadedModelId: string | null;
  } | null;
  supervisor: {
    activePort: number;
    standbyPort: number;
    managedPorts: number[];
    lastSwap: {
      swappedAtIso: string;
      fromPort: number;
      toPort: number;
      prevSha: string | null;
      nextSha: string | null;
      bleLslPreserved: boolean;
      detailRu: string;
    } | null;
  } | null;
}

export interface SystemUpdatesSnapshot {
  isLocalDev: boolean;
  workerDiskSha256: string | null;
  workerRunningSha256: string | null;
  workerReachable: boolean;
  workerPort: number | null;
  git: {
    gitAvailable: boolean;
    branch: string | null;
    localHeadShort: string | null;
    localHeadSubject: string | null;
    remoteOriginSafe: string | null;
    dirtyFilesCount: number;
    behindCount: number;
    aheadCount: number;
    remoteHeadLine: string | null;
    remoteChecked: boolean;
    remoteError: string | null;
    checkedAtIso: string;
  };
  decision: {
    action: string;
    hasLocalWorkerUpdate: boolean;
    hasRemoteGithubUpdate: boolean;
    canZeroDropSwap: boolean;
    reasonRu: string;
  };
}

interface AutostartUpdatesPanelProps {
  prefs: AutostartPreferences;
  onChangePrefs: (next: AutostartPreferences) => void;
  onWorkerConnected?: () => void;
}

export default function AutostartUpdatesPanel({
  prefs,
  onChangePrefs,
  onWorkerConnected,
}: AutostartUpdatesPanelProps) {
  const [runtime, setRuntime] = useState<SystemRuntimeSnapshot | null>(null);
  const [updates, setUpdates] = useState<SystemUpdatesSnapshot | null>(null);
  const [busy, setBusy] = useState<
    'boot' | 'check' | 'pull' | 'swap' | null
  >(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fetchRuntimeAndLocalUpdates = useCallback(async () => {
    try {
      const [rRes, uRes] = await Promise.all([
        fetch('/api/system/runtime', { method: 'GET' }),
        fetch('/api/system/updates', { method: 'GET' }),
      ]);
      if (rRes.ok) {
        setRuntime((await rRes.json()) as SystemRuntimeSnapshot);
      }
      if (uRes.ok) {
        setUpdates((await uRes.json()) as SystemUpdatesSnapshot);
      }
    } catch {
      // static build without API routes
    }
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [rRes, uRes] = await Promise.all([
          fetch('/api/system/runtime', { method: 'GET' }),
          fetch('/api/system/updates', { method: 'GET' }),
        ]);
        if (!active) return;
        if (rRes.ok) {
          setRuntime((await rRes.json()) as SystemRuntimeSnapshot);
        }
        if (uRes.ok) {
          setUpdates((await uRes.json()) as SystemUpdatesSnapshot);
        }
      } catch {
        // static build without API routes
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const handleEnsureLocalWorker = async () => {
    setBusy('boot');
    setErrorMsg(null);
    setNotice(null);
    try {
      const res = await fetch('/api/system/runtime', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'ensure_worker' }),
      });
      const data = (await res.json()) as {
        ok?: boolean;
        detailRu?: string;
      };
      if (!res.ok) {
        setErrorMsg(data.detailRu || `Ошибка запуска (HTTP ${res.status})`);
      } else {
        setNotice(data.detailRu || 'Локальный GPU-воркер поднят.');
        onWorkerConnected?.();
      }
      await fetchRuntimeAndLocalUpdates();
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Не удалось запустить воркер.'
      );
    } finally {
      setBusy(null);
    }
  };

  const handleCheckUpdates = async () => {
    setBusy('check');
    setErrorMsg(null);
    setNotice(null);
    try {
      const res = await fetch('/api/system/updates', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'check_all',
          policy: prefs.seamlessUpdatePolicy,
        }),
      });
      const data = (await res.json()) as SystemUpdatesSnapshot & {
        detailRu?: string;
      };
      if (!res.ok) {
        setErrorMsg(data.detailRu || `Ошибка проверки (HTTP ${res.status})`);
      } else {
        setUpdates(data);
        setNotice(data.decision?.reasonRu || 'Проверка обновлений завершена.');
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Не удалось проверить обновления.'
      );
    } finally {
      setBusy(null);
    }
  };

  const handleBlueGreenSwap = async () => {
    setBusy('swap');
    setErrorMsg(null);
    setNotice(null);
    try {
      const res = await fetch('/api/system/updates', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'apply_local_worker_reload' }),
      });
      const data = (await res.json()) as {
        ok?: boolean;
        detailRu?: string;
      };
      if (!res.ok) {
        setErrorMsg(data.detailRu || `Сбой Blue-Green свопа (HTTP ${res.status})`);
      } else {
        setNotice(data.detailRu || 'Бесшовный Blue-Green своп выполнен.');
        onWorkerConnected?.();
      }
      await fetchRuntimeAndLocalUpdates();
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Ошибка Blue-Green перезагрузки.'
      );
    } finally {
      setBusy(null);
    }
  };

  const handlePullGithub = async () => {
    setBusy('pull');
    setErrorMsg(null);
    setNotice(null);
    try {
      const res = await fetch('/api/system/updates', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'pull_github' }),
      });
      const data = (await res.json()) as {
        ok?: boolean;
        detailRu?: string;
      };
      if (!res.ok) {
        setErrorMsg(data.detailRu || `Обновление с GitHub не выполнено (HTTP ${res.status})`);
      } else {
        setNotice(data.detailRu || 'Обновлено с GitHub.');
        onWorkerConnected?.();
      }
      await fetchRuntimeAndLocalUpdates();
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Не удалось обновить с GitHub.'
      );
    } finally {
      setBusy(null);
    }
  };

  const togglePref = (
    key: Exclude<keyof AutostartPreferences, 'seamlessUpdatePolicy'>
  ) => {
    const nextVal = !prefs[key];
    if (key === 'autoStartEverything') {
      onChangePrefs({
        ...prefs,
        autoStartEverything: nextVal,
        autoConnectSandbox: nextVal,
        autoStartLslAndBle: nextVal,
        autoLoadCachedModelToVram: nextVal,
        autoApplyLocalUpdates: nextVal,
      });
      return;
    }
    onChangePrefs({ ...prefs, [key]: nextVal });
  };

  const setPolicy = (policy: SeamlessUpdatePolicy) => {
    onChangePrefs({ ...prefs, seamlessUpdatePolicy: policy });
  };

  const workerAlive = Boolean(runtime?.activeWorker?.reachable);
  const needsLocalSwap = Boolean(
    runtime?.workerNeedsReload || updates?.decision?.hasLocalWorkerUpdate
  );
  const behindCount = updates?.git?.behindCount ?? 0;

  return (
    <div
      data-testid="autostart-updates-panel"
      className="border border-slate-200 bg-slate-50/70 rounded-md p-4 flex flex-col gap-3.5"
    >
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-2.5">
        <div>
          <div className="text-xs font-semibold text-slate-900 flex items-center gap-1.5">
            <Zap className="w-3.5 h-3.5 text-blue-600 shrink-0" aria-hidden="true" />
            <span>
              Автозапуск по умолчанию, единый локальный сервер и бесшовные обновления
            </span>
          </div>
          <p className="text-[11px] text-slate-600 mt-0.5 leading-relaxed">
            Локально (<span className="font-mono">localhost</span>) ключи и Bearer-токены не требуются. Фронтенд сам поднимает GPU-воркер, подхватывает BLE → LSL и выполняет Blue-Green обновление (<span className="font-mono">8765 ↔ 8766</span>) без разрыва потока.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {!workerAlive && runtime?.isLocalDev && (
            <button
              type="button"
              onClick={handleEnsureLocalWorker}
              disabled={busy !== null}
              data-testid="ensure-local-worker-btn"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-emerald-600 hover:bg-emerald-700 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>
                {busy === 'boot' ? 'Запуск воркера...' : 'Поднять локальный воркер'}
              </span>
            </button>
          )}

          <button
            type="button"
            onClick={handleCheckUpdates}
            disabled={busy !== null}
            data-testid="check-updates-btn"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-100 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
          >
            <RefreshCw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>
              {busy === 'check'
                ? 'Проверка...'
                : 'Проверить обновления (локально + GitHub)'}
            </span>
          </button>

          <button
            type="button"
            onClick={handlePullGithub}
            disabled={busy !== null || !updates?.isLocalDev}
            data-testid="pull-github-btn"
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
              behindCount > 0
                ? 'text-white bg-blue-600 hover:bg-blue-700'
                : 'text-slate-700 bg-white border border-slate-300 hover:bg-slate-100'
            } disabled:opacity-50`}
          >
            <GitBranch className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>
              {busy === 'pull'
                ? 'Обновление...'
                : behindCount > 0
                  ? `Обновить с GitHub (+${behindCount})`
                  : 'Обновить с GitHub'}
            </span>
          </button>

          {needsLocalSwap && (
            <button
              type="button"
              onClick={handleBlueGreenSwap}
              disabled={busy !== null}
              data-testid="blue-green-swap-btn"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-amber-600 hover:bg-amber-700 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
            >
              <RefreshCw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>
                {busy === 'swap'
                  ? 'Своп слотов...'
                  : 'Применить локальный апдейт (Blue-Green)'}
              </span>
            </button>
          )}
        </div>
      </div>

      {/* Live Stack Telemetry Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-[11px] font-mono">
        <div className="bg-white border border-slate-200 rounded px-3 py-2 flex flex-col gap-0.5">
          <span className="font-sans text-[10px] text-slate-500">
            Единый контур (Фронтенд + Воркер)
          </span>
          <span className={workerAlive ? 'text-emerald-700 font-semibold' : 'text-slate-600'}>
            {workerAlive
              ? `● Слот :${runtime?.activeWorker?.port} · без ключа (PID ${runtime?.activeWorker?.workerPid ?? '—'})`
              : '○ Локальный воркер не запущен'}
          </span>
          <span className="text-[10px] text-slate-500 truncate">
            Код: {runtime?.activeWorker?.workerCodeSha256 ?? '—'} / диск: {runtime?.workerDiskSha256 ?? '—'}
          </span>
        </div>

        <div className="bg-white border border-slate-200 rounded px-3 py-2 flex flex-col gap-0.5">
          <span className="font-sans text-[10px] text-slate-500">
            Бессмертный аппаратный слой BLE → LSL
          </span>
          <span
            className={
              runtime?.activeWorker?.bleLslRunning
                ? 'text-emerald-700 font-semibold'
                : 'text-slate-600'
            }
          >
            {runtime?.activeWorker?.bleLslRunning
              ? `● Активен (PID ${runtime.activeWorker.bleLslPid}) · переживает своп`
              : '○ Автоподнятие при наличии гарнитуры'}
          </span>
          <span className="text-[10px] text-slate-500">
            PID-привязка в /dev/shm · 0 мс разрыва
          </span>
        </div>

        <div className="bg-white border border-slate-200 rounded px-3 py-2 flex flex-col gap-0.5">
          <span className="font-sans text-[10px] text-slate-500">
            Репозиторий GitHub и локальные правки
          </span>
          <span className="text-slate-800 font-semibold truncate">
            {updates?.git?.gitAvailable
              ? `${updates.git.branch ?? 'main'} @ ${updates.git.localHeadShort ?? '—'}${behindCount > 0 ? ` (отстаёт на ${behindCount})` : ' · актуален'}`
              : 'Локальная папка без .git'}
          </span>
          <span className="text-[10px] text-slate-500 truncate">
            {updates?.git?.gitAvailable
              ? updates.git.dirtyFilesCount > 0
                ? `Локальных правок: ${updates.git.dirtyFilesCount}`
                : 'Рабочее дерево чистое'
              : 'Для GitHub-апдейтов используйте git clone'}
          </span>
        </div>
      </div>

      {/* Persistent Default Auto-Start Checkboxes */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 pt-1 border-t border-slate-200/80 text-xs">
        <label className="flex items-start gap-2 cursor-pointer select-none bg-white border border-slate-200 rounded px-2.5 py-2">
          <input
            type="checkbox"
            checked={prefs.autoStartEverything}
            onChange={() => togglePref('autoStartEverything')}
            data-testid="pref-autostart-all"
            className="mt-0.5 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
          />
          <span className="leading-snug">
            <strong className="text-slate-900 block">Автозапуск всего по умолчанию</strong>
            <span className="text-[11px] text-slate-500">
              Сразу поднимать воркер, LSL и кэш VRAM без кнопок
            </span>
          </span>
        </label>

        <label className="flex items-start gap-2 cursor-pointer select-none bg-white border border-slate-200 rounded px-2.5 py-2">
          <input
            type="checkbox"
            checked={prefs.autoStartLslAndBle}
            onChange={() => togglePref('autoStartLslAndBle')}
            data-testid="pref-autostart-lsl"
            className="mt-0.5 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
          />
          <span className="leading-snug">
            <strong className="text-slate-900 block">Авто-LSL и BLE-мост сходу</strong>
            <span className="text-[11px] text-slate-500">
              Сразу принимать LSL-поток FreeEEG16 при открытии
            </span>
          </span>
        </label>

        <label className="flex items-start gap-2 cursor-pointer select-none bg-white border border-slate-200 rounded px-2.5 py-2">
          <input
            type="checkbox"
            checked={prefs.autoLoadCachedModelToVram}
            onChange={() => togglePref('autoLoadCachedModelToVram')}
            data-testid="pref-autoload-vram"
            className="mt-0.5 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
          />
          <span className="leading-snug">
            <strong className="text-slate-900 block">Автозагрузка кэша в VRAM</strong>
            <span className="text-[11px] text-slate-500">
              Только уже скачанные модели (0 байт по сети)
            </span>
          </span>
        </label>

        <label className="flex items-start gap-2 cursor-pointer select-none bg-white border border-slate-200 rounded px-2.5 py-2">
          <input
            type="checkbox"
            checked={prefs.autoApplyLocalUpdates}
            onChange={() => togglePref('autoApplyLocalUpdates')}
            data-testid="pref-auto-local-updates"
            className="mt-0.5 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
          />
          <span className="leading-snug">
            <strong className="text-slate-900 block">Автоподхват локальных правок</strong>
            <span className="text-[11px] text-slate-500">
              Автоматический Blue-Green своп при правке воркера
            </span>
          </span>
        </label>

        <label className="flex items-start gap-2 cursor-pointer select-none bg-white border border-slate-200 rounded px-2.5 py-2">
          <input
            type="checkbox"
            checked={prefs.autoUpdateFromGithub}
            onChange={() => togglePref('autoUpdateFromGithub')}
            data-testid="pref-auto-github-updates"
            className="mt-0.5 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
          />
          <span className="leading-snug">
            <strong className="text-slate-900 block">Автообновление с GitHub</strong>
            <span className="text-[11px] text-slate-500">
              Фоновый fast-forward pull (только при чистом git)
            </span>
          </span>
        </label>

        <div className="bg-white border border-slate-200 rounded px-2.5 py-2 flex flex-col gap-1">
          <span className="text-[11px] font-semibold text-slate-900 flex items-center gap-1">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 shrink-0" aria-hidden="true" />
            <span>Во время живого нейрофидбека</span>
          </span>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setPolicy('defer_during_neurofeedback')}
              aria-pressed={prefs.seamlessUpdatePolicy === 'defer_during_neurofeedback'}
              className={`flex-1 px-2 py-1 text-[10px] font-medium rounded transition-colors ${
                prefs.seamlessUpdatePolicy === 'defer_during_neurofeedback'
                  ? 'bg-slate-900 text-white'
                  : 'bg-slate-100 text-slate-600 hover:text-slate-900'
              }`}
            >
              На паузе (0 потерь)
            </button>
            <button
              type="button"
              onClick={() => setPolicy('blue_green_immediate')}
              aria-pressed={prefs.seamlessUpdatePolicy === 'blue_green_immediate'}
              className={`flex-1 px-2 py-1 text-[10px] font-medium rounded transition-colors ${
                prefs.seamlessUpdatePolicy === 'blue_green_immediate'
                  ? 'bg-blue-600 text-white'
                  : 'bg-slate-100 text-slate-600 hover:text-slate-900'
              }`}
            >
              Своп сразу
            </button>
          </div>
        </div>
      </div>

      {/* Single-Command Local Unified Launcher Hint */}
      <div className="text-[11px] text-slate-600 bg-white border border-slate-200/80 rounded px-3 py-1.5 flex flex-wrap items-center justify-between gap-2">
        <span>
          Единый запуск фронтенда + GPU-воркера с авто-перезагрузкой одной командой:{' '}
          <code className="font-mono font-semibold text-slate-900 bg-slate-100 px-1.5 py-0.5 rounded">
            npm run dev:all
          </code>
        </span>
        {runtime?.supervisor?.lastSwap && (
          <span className="font-mono text-[10px] text-emerald-700 flex items-center gap-1">
            <CheckCircle2 className="w-3 h-3 shrink-0" aria-hidden="true" />
            <span>
              Последний своп: :{runtime.supervisor.lastSwap.fromPort} → :
              {runtime.supervisor.lastSwap.toPort}
            </span>
          </span>
        )}
      </div>

      {notice && (
        <div
          data-testid="autostart-updates-notice"
          className="text-xs text-emerald-900 bg-emerald-50 border border-emerald-200 rounded px-3 py-2"
        >
          {notice}
        </div>
      )}

      {errorMsg && (
        <div
          role="alert"
          className="text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded px-3 py-2"
        >
          {errorMsg}
        </div>
      )}
    </div>
  );
}
