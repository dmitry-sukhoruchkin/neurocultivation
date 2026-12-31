'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Check,
  Copy,
  Cpu,
  Download,
  HardDrive,
  Play,
  RefreshCw,
  Rocket,
  Server,
  Terminal,
} from 'lucide-react';
import { LccsEvaluation, ProjectorBridgeType } from '@/lib/model-hub';
import {
  buildSandboxDeploymentPayload,
  buildSandboxKitFiles,
  callSandboxEndpoint,
  CombinedProbeReport,
  estimateLccsVramGb,
  getHardwareTargetById,
  SANDBOX_HARDWARE_TARGETS,
  SandboxConnectionState,
  SandboxDeployResponse,
  SandboxHardwareTargetId,
  SandboxHealthResponse,
  SandboxKitFile,
  SandboxModelCacheItem,
  SandboxModelsCacheStatusResponse,
  SandboxProbeResponse,
  SandboxProvisionStatusResponse,
  summarizeLatencies,
  validateSandboxUrl,
} from '@/lib/sandbox-bridge';
import {
  INTERNAL_LOCAL_SANDBOX_SENTINEL,
  isInternalSandboxSentinel,
  isProxyEligibleUrl,
  SandboxProxyEndpoint,
} from '@/lib/sandbox-proxy';
import {
  AutostartPreferences,
  DEFAULT_AUTOSTART_PREFS,
  requiresManualBearerToken,
} from '@/lib/autostart-prefs';
import { triggerTextDownload } from '@/lib/export-utils';
import AutostartUpdatesPanel from './AutostartUpdatesPanel';

interface SandboxBridgePanelProps {
  activeLccs: LccsEvaluation;
  sandboxUrl?: string;
  onChangeSandboxUrl?: (url: string) => void;
  bearerToken?: string;
  onChangeBearerToken?: (token: string) => void;
  autostartPrefs?: AutostartPreferences;
  onChangeAutostartPrefs?: (next: AutostartPreferences) => void;
}

const DEFAULT_MODEL_CATALOG: Array<{
  model_id: string;
  shortLabel: string;
  expected_gb: number;
  vramHint: string;
}> = [
  {
    model_id: 'Qwen/Qwen2.5-0.5B-Instruct',
    shortLabel: 'Qwen2.5-0.5B',
    expected_gb: 1.0,
    vramHint: 'CPU / ~1.1 ГБ',
  },
  {
    model_id: 'Qwen/Qwen2.5-1.5B-Instruct',
    shortLabel: 'Qwen2.5-1.5B',
    expected_gb: 3.1,
    vramHint: 'RTX 3060 быстрый · ~3.2 ГБ',
  },
  {
    model_id: 'Qwen/Qwen2.5-3B-Instruct',
    shortLabel: 'Qwen2.5-3B',
    expected_gb: 6.2,
    vramHint: 'RTX 3060 12 ГБ · ~6.2 ГБ',
  },
  {
    model_id: 'Qwen/Qwen2.5-7B-Instruct',
    shortLabel: 'Qwen2.5-7B',
    expected_gb: 15.2,
    vramHint: 'RTX 4090 / 5090 · ~15.2 ГБ',
  },
];

function monotonicNowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

export default function SandboxBridgePanel({
  activeLccs,
  sandboxUrl: controlledUrl,
  onChangeSandboxUrl,
  bearerToken: controlledToken,
  onChangeBearerToken,
  autostartPrefs,
  onChangeAutostartPrefs,
}: SandboxBridgePanelProps) {
  const [localPrefs, setLocalPrefs] = useState<AutostartPreferences>(
    DEFAULT_AUTOSTART_PREFS
  );
  const effectivePrefs = autostartPrefs ?? localPrefs;
  const handleChangePrefs = (next: AutostartPreferences) => {
    setLocalPrefs(next);
    onChangeAutostartPrefs?.(next);
  };

  const [hardwareTargetId, setHardwareTargetId] =
    useState<SandboxHardwareTargetId>('local_3060_12gb');
  const [localUrl, setLocalUrl] = useState<string>('http://localhost:8765');
  // Held strictly in React memory (never persisted to localStorage / sessionStorage)
  const [localToken, setLocalToken] = useState<string>('');
  const sandboxUrl = controlledUrl !== undefined ? controlledUrl : localUrl;
  const setSandboxUrl = (next: string) => {
    setLocalUrl(next);
    onChangeSandboxUrl?.(next);
  };
  const bearerToken =
    controlledToken !== undefined ? controlledToken : localToken;
  const setBearerToken = (next: string) => {
    setLocalToken(next);
    onChangeBearerToken?.(next);
  };

  const [connectionState, setConnectionState] =
    useState<SandboxConnectionState>('disconnected');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [cacheNotice, setCacheNotice] = useState<string | null>(null);
  const [health, setHealth] = useState<SandboxHealthResponse | null>(null);
  const [provisionStatus, setProvisionStatus] =
    useState<SandboxProvisionStatusResponse | null>(null);
  const [cacheStatus, setCacheStatus] =
    useState<SandboxModelsCacheStatusResponse | null>(null);
  const [projectorType, setProjectorType] = useState<ProjectorBridgeType>('mlp');
  const [deployment, setDeployment] = useState<SandboxDeployResponse | null>(
    null
  );
  const [probeReport, setProbeReport] = useState<CombinedProbeReport | null>(
    null
  );
  const [canonicalWorker, setCanonicalWorker] = useState<{
    source: string;
    version: string;
    bleBridgeSource?: string;
  } | null>(null);
  const [busyAction, setBusyAction] = useState<
    'health' | 'cache' | 'download' | 'load' | 'deploy' | 'probe' | null
  >(null);
  const [busyModelId, setBusyModelId] = useState<string | null>(null);

  // Collapsed by default so end-users never have to look at raw Dockerfiles
  const [showKit, setShowKit] = useState<boolean>(false);
  const [useServerProxy, setUseServerProxy] = useState<boolean>(true);
  const [serverProxyAvailable, setServerProxyAvailable] = useState<boolean>(true);
  const [coLocatedSandboxAvailable, setCoLocatedSandboxAvailable] =
    useState<boolean>(false);
  const [localAutoAuthConfigured, setLocalAutoAuthConfigured] =
    useState<boolean>(false);
  const [activeKitFileId, setActiveKitFileId] =
    useState<SandboxKitFile['id']>('setup');
  const [copiedFile, setCopiedFile] = useState<boolean>(false);
  const [allowedOrigin, setAllowedOrigin] = useState<string>(
    'http://localhost:3000'
  );

  const onChangeUrlRef = useRef(onChangeSandboxUrl);
  useEffect(() => {
    onChangeUrlRef.current = onChangeSandboxUrl;
  }, [onChangeSandboxUrl]);

  const autoConnectOnMountRef = useRef(effectivePrefs.autoConnectSandbox);
  useEffect(() => {
    autoConnectOnMountRef.current = effectivePrefs.autoConnectSandbox;
  }, [effectivePrefs.autoConnectSandbox]);

  const canAutoAuth =
    localAutoAuthConfigured && isInternalSandboxSentinel(sandboxUrl);
  const needsManualToken = requiresManualBearerToken(sandboxUrl, canAutoAuth);
  const effectiveToken = needsManualToken ? bearerToken.trim() : undefined;

  const callSandbox = useCallback(
    async (
      normalizedBaseUrl: string,
      endpoint: SandboxProxyEndpoint,
      token?: string,
      payload?: unknown
    ): Promise<Response> => {
      return callSandboxEndpoint({
        normalizedBaseUrl,
        endpoint,
        token: token?.trim() || undefined,
        payload,
        serverProxyAvailable,
        useServerProxy,
      });
    },
    [serverProxyAvailable, useServerProxy]
  );

  useEffect(() => {
    let active = true;
    Promise.resolve().then(() => {
      if (active && typeof window !== 'undefined' && window.location?.origin) {
        setAllowedOrigin(window.location.origin);
      }
    });

    fetch('/api/sandbox/proxy', { method: 'GET' })
      .then((res) => (res.ok ? res.json() : null))
      .then(
        async (
          data: {
            proxyAvailable?: boolean;
            localSandboxConfigured?: boolean;
            localAutoAuthConfigured?: boolean;
            localDevZeroKeyMode?: boolean;
            localWorkerReachable?: boolean;
          } | null
        ) => {
          if (!active) return;
          if (!data || !data.proxyAvailable) {
            setServerProxyAvailable(false);
            setUseServerProxy(false);
            return;
          }
          setServerProxyAvailable(true);
          if (data.localSandboxConfigured) {
            setCoLocatedSandboxAvailable(true);
            setLocalAutoAuthConfigured(
              Boolean(data.localAutoAuthConfigured || data.localDevZeroKeyMode)
            );
            setLocalUrl(INTERNAL_LOCAL_SANDBOX_SENTINEL);
            onChangeUrlRef.current?.(INTERNAL_LOCAL_SANDBOX_SENTINEL);

            // In local dev mode, auto-boot local worker if offline when auto-connect is ON
            if (
              data.localDevZeroKeyMode &&
              !data.localWorkerReachable &&
              autoConnectOnMountRef.current
            ) {
              try {
                await fetch('/api/system/runtime', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ action: 'ensure_worker' }),
                });
              } catch {
                // non-fatal
              }
            }

            // Auto-connect to co-located Docker / RunPod / Local Dev sandbox on mount
            try {
              const [hRes, pRes, cRes] = await Promise.all([
                callSandboxEndpoint({
                  normalizedBaseUrl: INTERNAL_LOCAL_SANDBOX_SENTINEL,
                  endpoint: '/v1/health',
                  serverProxyAvailable: true,
                  useServerProxy: true,
                }),
                callSandboxEndpoint({
                  normalizedBaseUrl: INTERNAL_LOCAL_SANDBOX_SENTINEL,
                  endpoint: '/v1/sandbox/provision/status',
                  serverProxyAvailable: true,
                  useServerProxy: true,
                }),
                callSandboxEndpoint({
                  normalizedBaseUrl: INTERNAL_LOCAL_SANDBOX_SENTINEL,
                  endpoint: '/v1/models/cache-status',
                  serverProxyAvailable: true,
                  useServerProxy: true,
                }),
              ]);
              if (!active) return;
              if (hRes.ok) {
                const hData = (await hRes.json()) as SandboxHealthResponse;
                if (hData.status === 'ok') {
                  setHealth(hData);
                  setConnectionState('connected');
                }
              }
              if (pRes.ok) {
                const pData =
                  (await pRes.json()) as SandboxProvisionStatusResponse;
                setProvisionStatus(pData);
              }
              if (cRes.ok) {
                const cData =
                  (await cRes.json()) as SandboxModelsCacheStatusResponse;
                setCacheStatus(cData);
              }
            } catch {
              // Sandbox may still be booting; user can click Re-check
            }
          }
        }
      )
      .catch(() => {
        if (!active) return;
        setServerProxyAvailable(false);
        setUseServerProxy(false);
      });

    return () => {
      active = false;
    };
  }, []);

  const hasActiveDownload = useMemo(
    () =>
      Boolean(
        cacheStatus?.models.some((m) => m.download_status === 'downloading')
      ),
    [cacheStatus]
  );

  // Poll provision + disk cache status while downloading to disk or loading into VRAM
  useEffect(() => {
    if (provisionStatus?.status !== 'loading' && !hasActiveDownload) return;
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) return;

    const timer = window.setInterval(async () => {
      try {
        const [pRes, cRes] = await Promise.all([
          callSandbox(check.normalizedUrl, '/v1/sandbox/provision/status'),
          callSandbox(check.normalizedUrl, '/v1/models/cache-status'),
        ]);
        if (pRes.ok) {
          const data = (await pRes.json()) as SandboxProvisionStatusResponse;
          setProvisionStatus(data);
        }
        if (cRes.ok) {
          const cData = (await cRes.json()) as SandboxModelsCacheStatusResponse;
          setCacheStatus(cData);
        }
      } catch {
        // ignore transient poll error
      }
    }, 2000);

    return () => window.clearInterval(timer);
  }, [provisionStatus?.status, hasActiveDownload, sandboxUrl, callSandbox]);

  const hardwareTarget = useMemo(
    () => getHardwareTargetById(hardwareTargetId),
    [hardwareTargetId]
  );

  const vramEstimate = useMemo(
    () => estimateLccsVramGb(activeLccs, hardwareTargetId),
    [activeLccs, hardwareTargetId]
  );

  useEffect(() => {
    if (!showKit || canonicalWorker) return;
    let active = true;
    Promise.all([
      fetch('/api/sandbox/worker', { method: 'GET' }).then((res) =>
        res.ok ? res.json() : null
      ),
      fetch('/api/sandbox/ble-bridge', { method: 'GET' }).then((res) =>
        res.ok ? res.json() : null
      ),
    ])
      .then(
        ([workerData, bleData]: [
          { source?: string; version?: string } | null,
          { source?: string } | null,
        ]) => {
          if (active && workerData?.source) {
            setCanonicalWorker({
              source: workerData.source,
              version: workerData.version || '1.6.0',
              bleBridgeSource: bleData?.source,
            });
          }
        }
      )
      .catch(() => {
        // Keep fallback pointer text if static export has no API route
      });
    return () => {
      active = false;
    };
  }, [showKit, canonicalWorker]);

  const kitFiles = useMemo(
    () =>
      buildSandboxKitFiles(
        allowedOrigin,
        hardwareTargetId,
        canonicalWorker ?? undefined
      ),
    [allowedOrigin, hardwareTargetId, canonicalWorker]
  );

  const activeKitFile =
    kitFiles.find((f) => f.id === activeKitFileId) ?? kitFiles[0];

  const handleSelectHardwareTarget = (nextId: SandboxHardwareTargetId) => {
    setHardwareTargetId(nextId);
    const next = getHardwareTargetById(nextId);
    if (!coLocatedSandboxAvailable || next.isRemoteRunpod) {
      setSandboxUrl(next.defaultUrl);
    }
    setErrorMsg(null);
  };

  const proxyEligible = useMemo(
    () => isProxyEligibleUrl(sandboxUrl),
    [sandboxUrl]
  );

  const readErrorDetail = async (res: Response, fallback: string) => {
    try {
      const body = (await res.json()) as {
        detail?: string;
        detail_ru?: string;
        error?: string;
      };
      if (body?.detail_ru) return body.detail_ru;
      if (body?.detail) return body.detail;
      if (body?.error) return `${fallback} (${body.error})`;
    } catch {
      // ignore non-json error body
    }
    return `${fallback} (HTTP ${res.status})`;
  };

  const handleCheckHealth = async () => {
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) {
      setConnectionState('error');
      setErrorMsg(check.errorRu);
      return;
    }

    setBusyAction('health');
    setConnectionState('connecting');
    setErrorMsg(null);

    try {
      const res = await callSandbox(check.normalizedUrl, '/v1/health');
      if (!res.ok) {
        throw new Error(await readErrorDetail(res, 'Ошибка проверки связи'));
      }
      const data = (await res.json()) as SandboxHealthResponse;
      if (data.status !== 'ok') {
        throw new Error('Неожиданный ответ /v1/health');
      }
      setHealth(data);
      setConnectionState('connected');

      // Also refresh PyTorch inputs_embeds provision status AND local disk cache
      try {
        const [pRes, cRes] = await Promise.all([
          callSandbox(check.normalizedUrl, '/v1/sandbox/provision/status'),
          callSandbox(check.normalizedUrl, '/v1/models/cache-status'),
        ]);
        if (pRes.ok) {
          setProvisionStatus(
            (await pRes.json()) as SandboxProvisionStatusResponse
          );
        }
        if (cRes.ok) {
          setCacheStatus(
            (await cRes.json()) as SandboxModelsCacheStatusResponse
          );
        }
      } catch {
        // older worker without cache/provision endpoints
      }
    } catch (err) {
      setConnectionState('error');
      setHealth(null);
      const isHttpsToLoopback =
        typeof window !== 'undefined' &&
        window.location.protocol === 'https:' &&
        check.normalizedUrl.startsWith('http://');
      const rawErr = err instanceof Error ? err.message : 'сеть недоступна';
      if (isHttpsToLoopback) {
        setErrorMsg(
          `Браузер заблокировал запрос с HTTPS-страницы на ${check.normalizedUrl} (${rawErr}). ` +
            `Запустите стек через «docker compose up --build» (откроется на http://localhost:3000 с автоподключением) или в RunPod All-in-One.`
        );
      } else {
        setErrorMsg(
          `Не удалось подключиться к ${check.normalizedUrl}: ${rawErr}`
        );
      }
    } finally {
      setBusyAction(null);
    }
  };

  const handleRefreshCacheStatus = async () => {
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) {
      setErrorMsg(check.errorRu);
      return;
    }
    setBusyAction('cache');
    setErrorMsg(null);
    try {
      const [cRes, pRes] = await Promise.all([
        callSandbox(check.normalizedUrl, '/v1/models/cache-status'),
        callSandbox(check.normalizedUrl, '/v1/sandbox/provision/status'),
      ]);
      if (!cRes.ok) {
        throw new Error(
          await readErrorDetail(
            cRes,
            'Не удалось прочитать статус кэша моделей (обновите cacf_sandbox_worker.py)'
          )
        );
      }
      setCacheStatus((await cRes.json()) as SandboxModelsCacheStatusResponse);
      if (pRes.ok) {
        setProvisionStatus(
          (await pRes.json()) as SandboxProvisionStatusResponse
        );
      }
      setConnectionState('connected');
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : 'Не удалось просканировать локальный кэш моделей.'
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleDownloadModelToCache = async (modelId: string) => {
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) {
      setErrorMsg(check.errorRu);
      return;
    }
    if (needsManualToken && !bearerToken.trim()) {
      setErrorMsg(
        'Для удалённого HTTPS-сэндбокса укажите Bearer-токен (локально на localhost ключи не требуются).'
      );
      return;
    }
    setBusyAction('download');
    setBusyModelId(modelId);
    setErrorMsg(null);
    setCacheNotice(null);
    try {
      const res = await callSandbox(
        check.normalizedUrl,
        '/v1/models/download',
        effectiveToken,
        { model_id: modelId, force: false }
      );
      const data = (await res.json()) as {
        already_cached?: boolean;
        detail_ru?: string;
        detail?: string;
        error?: string;
      };
      if (!res.ok && res.status !== 202) {
        setErrorMsg(
          data.detail_ru || data.detail || `Ошибка скачивания (HTTP ${res.status})`
        );
      } else {
        setConnectionState('connected');
        setCacheNotice(
          data.detail_ru ||
            (data.already_cached
              ? `${modelId} уже полностью в кэше (0 байт по сети).`
              : `Запущено фоновое скачивание ${modelId} в локальный кэш...`)
        );
      }
      const cRes = await callSandbox(
        check.normalizedUrl,
        '/v1/models/cache-status'
      );
      if (cRes.ok) {
        setCacheStatus((await cRes.json()) as SandboxModelsCacheStatusResponse);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : 'Не удалось запустить скачивание модели в кэш.'
      );
    } finally {
      setBusyAction(null);
      setBusyModelId(null);
    }
  };

  const handleLoadModelFromDisk = async (modelId: string) => {
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) {
      setErrorMsg(check.errorRu);
      return;
    }
    if (needsManualToken && !bearerToken.trim()) {
      setErrorMsg(
        'Для удалённого HTTPS-сэндбокса укажите Bearer-токен (локально на localhost ключи не требуются).'
      );
      return;
    }
    setBusyAction('load');
    setBusyModelId(modelId);
    setErrorMsg(null);
    setCacheNotice(null);
    try {
      const res = await callSandbox(
        check.normalizedUrl,
        '/v1/models/load',
        effectiveToken,
        {
          model_id: modelId,
          projector_type: projectorType,
          local_files_only: true,
        }
      );
      const data = (await res.json()) as SandboxProvisionStatusResponse & {
        detail?: string;
        error?: string;
      };
      if (data.status) {
        setProvisionStatus(data);
      }
      if (!res.ok && res.status !== 202) {
        setErrorMsg(
          data.detail_ru ||
            data.detail ||
            `Не удалось загрузить с диска (HTTP ${res.status})`
        );
      } else {
        setConnectionState('connected');
        setCacheNotice(
          data.already_loaded_in_vram
            ? `${modelId} (${projectorType.toUpperCase()}) уже активна в VRAM — перезагрузка не потребовалась.`
            : `Загрузка ${modelId} в VRAM строго с локального диска (local_files_only=True, 0 байт по сети)...`
        );
      }
      const cRes = await callSandbox(
        check.normalizedUrl,
        '/v1/models/cache-status'
      );
      if (cRes.ok) {
        setCacheStatus((await cRes.json()) as SandboxModelsCacheStatusResponse);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : 'Не удалось загрузить модель с диска в VRAM.'
      );
    } finally {
      setBusyAction(null);
      setBusyModelId(null);
    }
  };

  const handleDeployLccs = async () => {
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) {
      setConnectionState('error');
      setErrorMsg(check.errorRu);
      return;
    }
    if (needsManualToken && !bearerToken.trim()) {
      setErrorMsg(
        'Для удалённого HTTPS-сэндбокса укажите Bearer-токен (локально ключи не нужны).'
      );
      return;
    }

    setBusyAction('deploy');
    setErrorMsg(null);
    const payload = buildSandboxDeploymentPayload(activeLccs, hardwareTargetId);

    try {
      const res = await callSandbox(
        check.normalizedUrl,
        '/v1/lccs/deploy',
        effectiveToken,
        payload
      );
      if (res.status === 401) {
        throw new Error('Отклонён токен авторизации (401 Unauthorized)');
      }
      if (!res.ok) {
        throw new Error(await readErrorDetail(res, 'Ошибка развёртывания'));
      }
      const data = (await res.json()) as SandboxDeployResponse;
      setDeployment(data);
      setConnectionState('connected');
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : 'Ошибка отправки конфигурации в сэндбокс'
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunLiveProbe = async () => {
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) {
      setErrorMsg(check.errorRu);
      return;
    }
    if (needsManualToken && !bearerToken.trim()) {
      setErrorMsg('Для удалённого HTTPS-сэндбокса нужен Bearer-токен.');
      return;
    }
    if (!deployment) {
      setErrorMsg('Сначала нажмите «Развернуть LCCS в сэндбоксе».');
      return;
    }

    setBusyAction('probe');
    setErrorMsg(null);

    try {
      const e2eSamples: number[] = [];
      let lastServerData: SandboxProbeResponse | null = null;
      const rounds = 5;

      for (let i = 0; i < rounds; i++) {
        const t0 = monotonicNowMs();
        const res = await callSandbox(
          check.normalizedUrl,
          '/v1/lccs/run-probe',
          effectiveToken,
          { cycles: 15 }
        );
        const t1 = monotonicNowMs();
        if (!res.ok) {
          throw new Error(await readErrorDetail(res, 'Ошибка замера'));
        }
        lastServerData = (await res.json()) as SandboxProbeResponse;
        e2eSamples.push(t1 - t0);
      }

      if (lastServerData) {
        const e2eStats = summarizeLatencies(e2eSamples);
        const targetMs = activeLccs.deadlineProfile.targetMs;
        setProbeReport({
          timestampIso: new Date().toISOString(),
          deployedLccsId: lastServerData.deployed_lccs_id,
          cycles: lastServerData.cycles * rounds,
          serverP50Ms: lastServerData.server_p50_ms,
          serverP95Ms: lastServerData.server_p95_ms,
          serverP99Ms: lastServerData.server_p99_ms,
          serverJitterMs: lastServerData.server_jitter_ms,
          e2eP50Ms: e2eStats.p50,
          e2eP95Ms: e2eStats.p95,
          e2eP99Ms: e2eStats.p99,
          e2eJitterMs: e2eStats.jitter,
          deadlineTargetMs: targetMs,
          deadlineMet: e2eStats.p95 <= targetMs,
          neuralBackendMode: lastServerData.neural_backend_mode,
          generalFmMode: lastServerData.general_fm_mode,
          coupledSystemValid: lastServerData.coupled_system_valid,
          note: lastServerData.note,
        });
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Сбой во время живого замера'
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleCopyKitFile = async () => {
    try {
      await navigator.clipboard.writeText(activeKitFile.content);
      setCopiedFile(true);
      window.setTimeout(() => setCopiedFile(false), 1800);
    } catch {
      // clipboard unavailable
    }
  };

  const handleDownloadKitFile = () => {
    triggerTextDownload(
      activeKitFile.content,
      activeKitFile.filename,
      'text/plain;charset=utf-8'
    );
  };

  const statusText =
    connectionState === 'connected'
      ? '● Подключён'
      : connectionState === 'connecting'
        ? '▲ Подключение...'
        : connectionState === 'error'
          ? '✖ Нет связи'
          : '○ Не подключён';

  const statusClass =
    connectionState === 'connected'
      ? 'text-emerald-700'
      : connectionState === 'connecting'
        ? 'text-amber-700'
        : connectionState === 'error'
          ? 'text-rose-700'
          : 'text-slate-500';

  return (
    <section
      data-testid="sandbox-bridge-panel"
      className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-5"
    >
      <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-3 border-b border-slate-100 pb-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            GPU-сэндбокс (PyTorch + HuggingFace inputs_embeds · без Ollama)
          </h2>
          <p className="text-xs text-slate-600 mt-0.5 max-w-3xl leading-relaxed">
            Внутри Docker Compose (RTX 3060) и RunPod All-in-One (RTX 4090/5090) сэндбокс подключается и авторизуется автоматически. Одним нажатием загружаются открытые веса PyTorch и обучаемый проектор{' '}
            <span className="font-mono">Z_neural (140-D) → [1, 4, D_llm]</span>.
          </p>
        </div>
        <div
          data-testid="sandbox-connection-status"
          className={`text-xs font-mono font-semibold whitespace-nowrap shrink-0 ${statusClass}`}
        >
          {statusText}
        </div>
      </div>

      {/* Hardware Profile Selector + VRAM Budget Assessment */}
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div
            role="group"
            aria-label="Целевой профиль железа сэндбокса"
            className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md w-fit"
          >
            {SANDBOX_HARDWARE_TARGETS.map((target) => {
              const active = target.id === hardwareTargetId;
              return (
                <button
                  key={target.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => handleSelectHardwareTarget(target.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    active
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {target.shortLabelRu}
                </button>
              );
            })}
          </div>
          <div className="text-[11px] font-mono text-slate-500 whitespace-nowrap">
            Сеть: {hardwareTarget.typicalRttMs}
          </div>
        </div>

        {/* Honest VRAM & Split-Loop Placement Card */}
        <div
          data-testid="sandbox-vram-budget"
          className={`rounded-md border px-3.5 py-2.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs ${
            vramEstimate.fitsTarget &&
            activeLccs.generalFm.embeddingCoupling !== 'TEXT_ONLY_FORBIDDEN'
              ? 'bg-slate-50 border-slate-200/90 text-slate-700'
              : 'bg-amber-50 border-amber-200 text-amber-900'
          }`}
        >
          <div className="leading-relaxed">
            <span className="font-semibold text-slate-900">
              {hardwareTarget.gpuName}:{' '}
            </span>
            {vramEstimate.adviceRu}
          </div>
          <div className="font-mono text-xs tabular-nums whitespace-nowrap shrink-0">
            <span
              className={
                activeLccs.generalFm.embeddingCoupling === 'TEXT_ONLY_FORBIDDEN'
                  ? 'text-rose-700 font-semibold'
                  : vramEstimate.fitsTarget
                    ? 'text-emerald-700 font-semibold'
                    : 'text-amber-800 font-semibold'
              }
            >
              {activeLccs.generalFm.embeddingCoupling === 'TEXT_ONLY_FORBIDDEN'
                ? '✖ ЗАПРЕЩЕНО'
                : vramEstimate.fitsTarget
                  ? '● Помещается'
                  : '▲ Превышает VRAM'}
            </span>
            <span aria-hidden="true" className="mx-1.5 text-slate-300">
              ·
            </span>
            <span>
              ~{vramEstimate.totalVramGb} ГБ /{' '}
              {hardwareTarget.vramGb > 0 ? `${hardwareTarget.vramGb} ГБ` : 'CPU'}
            </span>
          </div>
        </div>
      </div>

      {/* Zero-Key Local Auto-Start, Unified Server & Seamless Updates Control */}
      <AutostartUpdatesPanel
        prefs={effectivePrefs}
        onChangePrefs={handleChangePrefs}
        onWorkerConnected={handleCheckHealth}
      />

      {/* Step 1: Connect Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-end">
        <div className="lg:col-span-5 flex flex-col gap-1.5">
          <label
            htmlFor="sandbox-url-input"
            className="text-xs font-semibold text-slate-800"
          >
            {hardwareTarget.isRemoteRunpod
              ? 'HTTPS-адрес RunPod Proxy (порт 8765)'
              : 'Адрес GPU-сэндбокса (локальный под или localhost)'}
          </label>
          <input
            id="sandbox-url-input"
            type="url"
            value={sandboxUrl}
            onChange={(e) => setSandboxUrl(e.target.value)}
            placeholder={hardwareTarget.urlPlaceholder}
            className="w-full px-3 py-2 text-xs font-mono text-slate-900 bg-slate-50 border border-slate-300 rounded-md focus-visible:outline-2 focus-visible:outline-blue-600"
          />
        </div>

        <div className="lg:col-span-4 flex flex-col gap-1.5">
          {!needsManualToken ? (
            <>
              <span className="text-xs font-semibold text-slate-800">
                Авторизация сэндбокса
              </span>
              <div
                data-testid="sandbox-auto-auth-status"
                className="w-full px-3 py-2 text-xs font-mono text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-md truncate"
              >
                ● Локальный dev-режим (без ключа)
              </div>
            </>
          ) : (
            <>
              <label
                htmlFor="sandbox-token-input"
                className="text-xs font-semibold text-slate-800"
              >
                Bearer-токен (только для внешнего HTTPS URL)
              </label>
              <input
                id="sandbox-token-input"
                type="password"
                autoComplete="off"
                spellCheck={false}
                value={bearerToken}
                onChange={(e) => setBearerToken(e.target.value)}
                placeholder="Только для удалённого RunPod/туннеля..."
                className="w-full px-3 py-2 text-xs font-mono text-slate-900 bg-slate-50 border border-slate-300 rounded-md focus-visible:outline-2 focus-visible:outline-blue-600"
              />
            </>
          )}
        </div>

        <div className="lg:col-span-3 flex items-center gap-2">
          <button
            type="button"
            onClick={handleCheckHealth}
            disabled={busyAction !== null}
            className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
          >
            <Server className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>
              {busyAction === 'health' ? 'Проверка...' : 'Проверить связь'}
            </span>
          </button>
        </div>
      </div>

      {coLocatedSandboxAvailable &&
        sandboxUrl !== INTERNAL_LOCAL_SANDBOX_SENTINEL && (
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-emerald-900 bg-emerald-50 border border-emerald-200 rounded-md px-3 py-2">
            <span>
              Обнаружен сэндбокс внутри этого же пода/Docker-стека (
              <span className="font-mono">internal://local-sandbox</span>, &lt;1 мс, авто-токен).
            </span>
            <button
              type="button"
              onClick={() => setSandboxUrl(INTERNAL_LOCAL_SANDBOX_SENTINEL)}
              className="px-2.5 py-1 text-[11px] font-medium text-emerald-900 bg-white border border-emerald-300 hover:bg-emerald-100 rounded transition-colors whitespace-nowrap"
            >
              Подключить локальный под
            </button>
          </div>
        )}

      {/* Separated Model Disk Cache & Local-Only VRAM Loader (Download != Load) */}
      <div
        data-testid="sandbox-model-cache-panel"
        className="border border-blue-200 bg-blue-50/25 rounded-md p-4 flex flex-col gap-3"
      >
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex flex-col gap-0.5">
            <div className="text-xs font-semibold text-slate-900 flex items-center gap-1.5">
              <HardDrive className="w-3.5 h-3.5 text-blue-600 shrink-0" aria-hidden="true" />
              <span>
                Кэш моделей на диске и загрузка в VRAM (Скачивание ≠ Загрузка)
              </span>
            </div>
            <p className="text-[11px] text-slate-600">
              Шаг 1 — один раз скачать веса на диск (<span className="font-mono">HF_HOME</span>). Шаг 2 — загрузка в VRAM строго с{' '}
              <span className="font-mono">local_files_only=True</span> (0 байт по сети, уже скачанные модели повторно не качаются).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div
              role="group"
              aria-label="Тип моста проекции эмбеддингов"
              className="flex items-center gap-1 p-0.5 bg-white border border-slate-200 rounded-md"
            >
              {(
                [
                  { id: 'mlp', label: 'MLP Soft-Prompt' },
                  { id: 'qformer', label: 'Q-Former Cross-Attn' },
                ] as const
              ).map((pt) => (
                <button
                  key={pt.id}
                  type="button"
                  aria-pressed={projectorType === pt.id}
                  onClick={() => setProjectorType(pt.id)}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                    projectorType === pt.id
                      ? 'bg-slate-900 text-white'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {pt.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleRefreshCacheStatus}
              disabled={busyAction !== null}
              data-testid="sandbox-refresh-cache-btn"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
            >
              <RefreshCw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>
                {busyAction === 'cache'
                  ? 'Сканирование...'
                  : 'Проверить кэш на диске'}
              </span>
            </button>
          </div>
        </div>

        {/* Exact Local Disk Path Indicator */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-600 bg-white/80 border border-slate-200/80 rounded px-3 py-1.5">
          <span className="truncate">
            Папка кэша:{' '}
            <strong className="text-slate-900">
              {cacheStatus?.target_hub_dir ||
                '~/.cache/huggingface/hub (или /workspace/hf_cache/hub)'}
            </strong>
          </span>
          <span className="text-slate-500">
            {cacheStatus
              ? `Сканируется корней: ${cacheStatus.scanned_roots.length}`
              : 'Нажмите «Проверить кэш на диске» для проверки'}
          </span>
        </div>

        {/* Per-Model Cache Table: Separate Download vs Local-Only VRAM Load */}
        <div className="flex flex-col gap-2">
          {DEFAULT_MODEL_CATALOG.map((meta) => {
            const live: SandboxModelCacheItem | undefined =
              cacheStatus?.models.find((m) => m.model_id === meta.model_id);
            const isCached = Boolean(live?.cached_on_disk);
            const isLoaded = Boolean(live?.loaded_in_vram);
            const isDownloading = live?.download_status === 'downloading';
            const isRecommended =
              cacheStatus?.recommended_model === meta.model_id;
            const rowBusy = busyModelId === meta.model_id;

            return (
              <div
                key={meta.model_id}
                data-testid={`model-cache-row-${meta.shortLabel}`}
                className={`bg-white border rounded-md px-3 py-2.5 flex flex-col md:flex-row md:items-center justify-between gap-2.5 ${
                  isLoaded
                    ? 'border-emerald-300 bg-emerald-50/30'
                    : isCached
                      ? 'border-slate-200'
                      : 'border-slate-200/80'
                }`}
              >
                <div className="min-w-0 flex flex-col gap-0.5">
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="font-mono font-semibold text-slate-900">
                      {meta.model_id}
                    </span>
                    <span className="text-[11px] font-mono text-slate-500">
                      {meta.vramHint}
                    </span>
                    {isRecommended && (
                      <span className="text-[10px] font-medium text-blue-700 bg-blue-50 border border-blue-200 rounded px-1.5 py-0.5">
                        Рекомендована под GPU
                      </span>
                    )}
                  </div>

                  <div className="text-[11px] font-mono flex flex-wrap items-center gap-2">
                    {isLoaded ? (
                      <span className="text-emerald-700 font-semibold">
                        ● В VRAM ({cacheStatus?.loaded_projector_type?.toUpperCase() || projectorType.toUpperCase()}) · на диске {live?.disk_size_gb.toFixed(2)} ГБ — качать НЕ будет
                      </span>
                    ) : isCached ? (
                      <span className="text-emerald-700 font-semibold">
                        ● На диске ({live?.disk_size_gb.toFixed(2)} ГБ) — скачана, качать НЕ будет
                      </span>
                    ) : isDownloading ? (
                      <span className="text-blue-700 font-semibold">
                        ↓ Скачивание в кэш: {live?.disk_size_gb.toFixed(2)} / ~{meta.expected_gb} ГБ ({live?.download_progress_pct.toFixed(0)}%)
                      </span>
                    ) : live ? (
                      <span className="text-slate-500">
                        ○ Не скачана (~{meta.expected_gb} ГБ)
                      </span>
                    ) : (
                      <span className="text-slate-400">
                        Статус кэша неизвестен — подключитесь к сэндбоксу
                      </span>
                    )}
                  </div>

                  {isDownloading && live && (
                    <div className="w-full max-w-md h-1.5 bg-blue-100 rounded overflow-hidden mt-1">
                      <div
                        className="h-full bg-blue-600 transition-all duration-300"
                        style={{
                          width: `${Math.max(4, Math.min(100, live.download_progress_pct))}%`,
                        }}
                      />
                    </div>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => handleDownloadModelToCache(meta.model_id)}
                    disabled={
                      busyAction !== null ||
                      isCached ||
                      isDownloading
                    }
                    data-testid={`model-download-btn-${meta.shortLabel}`}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 text-[11px] font-medium rounded-md border transition-colors whitespace-nowrap ${
                      isCached
                        ? 'text-emerald-800 bg-emerald-50 border-emerald-200 cursor-default'
                        : 'text-slate-800 bg-white border-slate-300 hover:bg-slate-50 disabled:opacity-50'
                    }`}
                  >
                    {isCached ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-600 shrink-0" aria-hidden="true" />
                        <span>Уже в кэше</span>
                      </>
                    ) : (
                      <>
                        <Download className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                        <span>
                          {isDownloading || (rowBusy && busyAction === 'download')
                            ? 'Скачивание...'
                            : `Скачать в кэш (~${meta.expected_gb} ГБ)`}
                        </span>
                      </>
                    )}
                  </button>

                  <button
                    type="button"
                    onClick={() => handleLoadModelFromDisk(meta.model_id)}
                    disabled={
                      busyAction !== null ||
                      provisionStatus?.status === 'loading' ||
                      isDownloading ||
                      (Boolean(cacheStatus) && !isCached)
                    }
                    data-testid={`model-load-btn-${meta.shortLabel}`}
                    title={
                      Boolean(cacheStatus) && !isCached
                        ? 'Сначала скачайте модель в локальный кэш (Загрузка в VRAM работает только с local_files_only=True)'
                        : 'Загрузить веса в VRAM строго с локального диска без скачивания'
                    }
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap ${
                      isLoaded
                        ? 'text-white bg-emerald-600 hover:bg-emerald-700 disabled:opacity-60'
                        : 'text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-40'
                    }`}
                  >
                    <Cpu className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    <span>
                      {rowBusy && busyAction === 'load'
                        ? 'Загрузка...'
                        : isLoaded
                          ? '● В VRAM (переподкл.)'
                          : 'Загрузить в VRAM (с диска)'}
                    </span>
                  </button>
                </div>
              </div>
            );
          })}
        </div>

        {cacheNotice && (
          <div className="text-[11px] text-emerald-900 bg-emerald-50 border border-emerald-200 rounded px-3 py-1.5">
            {cacheNotice}
          </div>
        )}

        {provisionStatus && (
          <div className="flex flex-col gap-1.5 pt-2 border-t border-blue-100 text-[11px]">
            <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-slate-700">
              <span>
                VRAM-статус:{' '}
                <strong
                  className={
                    provisionStatus.status === 'ready'
                      ? 'text-emerald-700'
                      : provisionStatus.status === 'loading'
                        ? 'text-blue-700'
                        : 'text-amber-800'
                  }
                >
                  {provisionStatus.status.toUpperCase()}
                </strong>
                {provisionStatus.selected_model
                  ? ` · ${provisionStatus.selected_model}`
                  : ''}
                {provisionStatus.llm_hidden_dim > 0
                  ? ` · [1, ${provisionStatus.soft_prompt_tokens}, ${provisionStatus.llm_hidden_dim}]`
                  : ''}
              </span>
              <span>
                Мост: {provisionStatus.projector_type.toUpperCase()} · Align шагов:{' '}
                {provisionStatus.align_steps}
              </span>
            </div>

            {provisionStatus.status === 'loading' && (
              <div className="w-full h-1.5 bg-blue-100 rounded overflow-hidden">
                <div
                  className="h-full bg-blue-600 transition-all duration-300"
                  style={{
                    width: `${Math.max(5, Math.min(100, provisionStatus.progress_pct))}%`,
                  }}
                />
              </div>
            )}

            <div className="text-slate-600">{provisionStatus.detail_ru}</div>
          </div>
        )}
      </div>

      {proxyEligible && serverProxyAvailable && (
        <div
          data-testid="sandbox-proxy-toggle"
          className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600 bg-slate-50 border border-slate-200/80 rounded-md px-3 py-2"
        >
          {isInternalSandboxSentinel(sandboxUrl) ? (
            <span>
              Внутренний маршрут пода/Docker Compose: запросы идут напрямую к
              PyTorch-сэндбоксу (&lt;1 мс, без CORS и внешнего туннеля).
            </span>
          ) : (
            <label className="inline-flex items-center gap-2 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={useServerProxy}
                onChange={(e) => setUseServerProxy(e.target.checked)}
                className="rounded border-slate-300 text-blue-600 focus:ring-blue-600"
              />
              <span>
                Маршрут через сервер-прокси приложения (обходит DNS NXDOMAIN и CORS)
              </span>
            </label>
          )}
          <span className="font-mono text-slate-500">
            {isInternalSandboxSentinel(sandboxUrl)
              ? '● Same-Pod Bridge (/api/sandbox/proxy)'
              : useServerProxy
                ? '● Server Proxy (/api/sandbox/proxy)'
                : '○ Direct Browser'}
          </span>
        </div>
      )}

      {/* Primary Action Bar: Deploy LCCS & Run Live Probe */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-[#F8FAFC] border border-slate-200/80 rounded-md p-3.5">
        <div className="text-xs text-slate-700">
          <span className="font-semibold text-slate-900">
            Готово к развёртыванию:{' '}
          </span>
          <span className="font-mono text-[11px] text-slate-800">
            {activeLccs.neuralFm.id} ({activeLccs.neuralFm.embeddingDim}-D) →{' '}
            {activeLccs.generalFm.id} + {activeLccs.agent.id} (WM:{' '}
            {activeLccs.config.wmCoreEnabled ? 'ON' : 'OFF'})
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleDeployLccs}
            disabled={busyAction !== null}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
          >
            <Rocket className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>
              {busyAction === 'deploy'
                ? 'Развёртывание...'
                : 'Развернуть LCCS в сэндбоксе'}
            </span>
          </button>
          <button
            type="button"
            onClick={handleRunLiveProbe}
            disabled={busyAction !== null || !deployment}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
          >
            <Play className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>
              {busyAction === 'probe' ? 'Замер...' : 'Живой замер (5×15 циклов)'}
            </span>
          </button>
        </div>
      </div>

      {errorMsg && (
        <div
          data-testid="sandbox-error-banner"
          role="alert"
          className="text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded-md px-3.5 py-2.5 leading-relaxed"
        >
          {errorMsg}
        </div>
      )}

      {/* Live Sandbox Telemetry when connected */}
      {(health || deployment || probeReport) && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          {health && (
            <div className="min-w-0 border border-slate-200 rounded-md p-3.5 bg-white flex flex-col gap-1.5">
              <div className="font-semibold text-slate-900 truncate">
                Среда сэндбокса ({health.hostname} · v{health.worker_version})
              </div>
              <div className="font-mono text-[11px] text-slate-600 space-y-0.5 [overflow-wrap:anywhere]">
                <div>
                  GPU:{' '}
                  {health.runtime.gpu_name
                    ? `${health.runtime.gpu_name} (${health.runtime.vram_total_gb ?? '?'} ГБ)`
                    : health.runtime.cuda_available
                      ? 'CUDA активна'
                      : 'CPU'}
                </div>
                <div>
                  PyTorch / HF:{' '}
                  {health.runtime.torch_available ? 'Torch OK' : 'Нет Torch'} ·{' '}
                  {health.runtime.transformers_available ? 'HF OK' : 'Нет HF'}
                </div>
                <div>
                  Стыковка:{' '}
                  {health.runtime.coupling_mode === 'native_inputs_embeds'
                    ? `● inputs_embeds [1, ${health.runtime.soft_prompt_tokens ?? 4}, ${health.runtime.llm_hidden_dim ?? 0}]`
                    : 'Latent 140-D WM Core'}
                </div>
                <div>
                  General FM:{' '}
                  {health.runtime.general_fm_model || 'Не загружена (нажмите Авторазвернуть)'}
                </div>
                <div>
                  Text-Only: {health.runtime.text_only_agents_forbidden ? 'ЗАПРЕЩЕНО' : 'Нет'} · LSL:{' '}
                  {health.runtime.lsl_available ? 'Да' : 'Нет'}
                </div>
              </div>
            </div>
          )}

          {deployment && (
            <div className="min-w-0 border border-slate-200 rounded-md p-3.5 bg-white flex flex-col gap-1.5">
              <div className="font-semibold text-slate-900">
                Развёрнутая LCCS
              </div>
              <div className="font-mono text-[11px] text-slate-600 space-y-0.5 [overflow-wrap:anywhere]">
                <div>ID: {deployment.deployed_lccs_id}</div>
                <div>Neural: {deployment.loaded_components.neural_backend_mode}</div>
                <div>General: {deployment.loaded_components.general_fm_mode}</div>
                <div>
                  Изоляция: non-root={String(deployment.security_posture.non_root)},
                  shell=disabled
                </div>
              </div>
            </div>
          )}

          {probeReport && (
            <div className="min-w-0 border border-blue-200 rounded-md p-3.5 bg-blue-50/20 flex flex-col gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-slate-900 flex items-center gap-1">
                  <Activity
                    className="w-3.5 h-3.5 text-blue-600 shrink-0"
                    aria-hidden="true"
                  />
                  <span>Реальный замер ({probeReport.cycles} циклов)</span>
                </span>
                <span className="font-mono text-[11px] font-semibold text-slate-800 whitespace-nowrap">
                  VALID = {probeReport.coupledSystemValid}
                </span>
              </div>
              <div className="font-mono text-[11px] tabular-nums text-slate-700 space-y-0.5 [overflow-wrap:anywhere]">
                <div>
                  Внутри сэндбокса: p50 {probeReport.serverP50Ms} / p95{' '}
                  {probeReport.serverP95Ms} мс (±{probeReport.serverJitterMs})
                </div>
                <div>
                  С браузером (E2E): p50 {probeReport.e2eP50Ms} / p95{' '}
                  {probeReport.e2eP95Ms} мс
                </div>
                <div className="font-sans text-slate-600 pt-1">
                  {probeReport.note}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Collapsible Developer Kit (Hidden by default for clean user UX) */}
      <div className="border-t border-slate-100 pt-3 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-[11px] text-slate-500">
            Комплект Docker + сэндбокс (<span className="font-mono">Dockerfile.frontend</span> + <span className="font-mono">sandbox/Dockerfile.sandbox</span> · воркер v{canonicalWorker?.version ?? '1.6.0'})
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <a
              href="/api/sandbox/kit-archive"
              download="cacf-docker-sandbox-kit.zip"
              data-testid="download-kit-archive-btn"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Скачать архив Docker + Сэндбокс (.zip)</span>
            </a>
            <button
              type="button"
              onClick={() => setShowKit((v) => !v)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap"
            >
              <Terminal className="w-3.5 h-3.5" aria-hidden="true" />
              <span>
                {showKit ? 'Скрыть конфиги' : 'Просмотр файлов'}
              </span>
            </button>
          </div>
        </div>

        {showKit && (
          <div className="flex flex-col gap-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div
                role="tablist"
                aria-label="Файлы комплекта сэндбокса"
                className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md w-fit"
              >
                {kitFiles.map((file) => {
                  const active = file.id === activeKitFile.id;
                  return (
                    <button
                      key={file.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setActiveKitFileId(file.id)}
                      className={`px-3 py-1.5 text-xs font-mono rounded transition-colors whitespace-nowrap ${
                        active
                          ? 'bg-white text-slate-900 shadow-xs font-medium'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {file.labelRu}
                    </button>
                  );
                })}
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleCopyKitFile}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
                >
                  {copiedFile ? (
                    <Check
                      className="w-3.5 h-3.5 text-emerald-600"
                      aria-hidden="true"
                    />
                  ) : (
                    <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>{copiedFile ? 'Скопировано' : 'Копировать'}</span>
                </button>
                <button
                  type="button"
                  onClick={handleDownloadKitFile}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Скачать {activeKitFile.filename}</span>
                </button>
              </div>
            </div>

            <pre
              data-testid="sandbox-kit-preview"
              className="bg-slate-900 text-slate-100 text-[11px] font-mono leading-relaxed rounded-md p-3.5 max-h-64 overflow-auto"
            >
              {activeKitFile.content}
            </pre>
          </div>
        )}
      </div>
    </section>
  );
}
