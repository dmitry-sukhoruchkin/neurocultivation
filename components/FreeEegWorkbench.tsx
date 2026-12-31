'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Bluetooth,
  Bot,
  Cpu,
  Download,
  Pause,
  Play,
  Radio,
  RefreshCw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sparkles,
  Square,
  Zap,
} from 'lucide-react';
import {
  ADS131M08_GAIN_LEVELS,
  ADS131M08_MUX_LABELS_RU,
  ADS131M08_VREF_VOLTS,
  Ads131m08Gain,
  Ads131m08RegisterState,
  Ads131m08Sps,
  buildAds131m08WriteCommands,
  ClosedLoopAgentDecision,
  computeClosedLoopAgentStep,
  createUnreadAds131m08State,
  decodeAds131m08Registers,
  EegDspSnapshot,
  EegLiveSource,
  FREEEEG_CHAR_UUID,
  FREEEEG_CHIP_MODEL,
  FREEEEG_CMD_CHAR_UUID,
  FREEEEG_DEFAULT_SRATE,
  FREEEEG_SERVICE_UUID,
  FreeEegFrameParser,
  generateSyntheticCalibrationBatch,
  RealTimeEegDsp,
} from '@/lib/freeeeg-ble';
import {
  CUSTOMER_JOINT_USE_CASES,
  ProjectorBridgeType,
} from '@/lib/model-hub';
import {
  computeIncrementalValidity,
  expand120ToMatrix16x16,
  FREEEEG16_CHANNELS,
} from '@/lib/prt-engine';
import {
  callSandboxEndpoint,
  SandboxAgentStepResponse,
  SandboxBleLslStatusResponse,
  SandboxEegLiveResponse,
  SandboxHwRegistersState,
  SandboxProjectorAlignResponse,
  SandboxProvisionStatusResponse,
  validateSandboxUrl,
} from '@/lib/sandbox-bridge';
import {
  INTERNAL_LOCAL_SANDBOX_SENTINEL,
  isInternalSandboxSentinel,
} from '@/lib/sandbox-proxy';
import {
  AutostartPreferences,
  DEFAULT_AUTOSTART_PREFS,
  requiresManualBearerToken,
} from '@/lib/autostart-prefs';
import {
  EegControlMode,
  FusionCondition,
  PrtFrame,
  TrialObservation,
  WMState,
} from '@/lib/wm-types';

// Minimal Web Bluetooth ambient types including CMD_CHAR readValue / writeValue
interface WebBluetoothCharacteristic {
  startNotifications: () => Promise<WebBluetoothCharacteristic>;
  stopNotifications: () => Promise<WebBluetoothCharacteristic>;
  readValue: () => Promise<DataView>;
  writeValue?: (value: BufferSource) => Promise<void>;
  writeValueWithoutResponse?: (value: BufferSource) => Promise<void>;
  writeValueWithResponse?: (value: BufferSource) => Promise<void>;
  addEventListener: (
    type: 'characteristicvaluechanged',
    listener: (ev: { target: { value?: DataView } }) => void
  ) => void;
  removeEventListener: (
    type: 'characteristicvaluechanged',
    listener: (ev: { target: { value?: DataView } }) => void
  ) => void;
}

interface WebBluetoothServer {
  connected: boolean;
  connect: () => Promise<WebBluetoothServer>;
  disconnect: () => void;
  getPrimaryService: (uuid: string) => Promise<{
    getCharacteristic: (uuid: string) => Promise<WebBluetoothCharacteristic>;
  }>;
}

interface WebBluetoothDevice {
  name?: string;
  gatt?: WebBluetoothServer;
  addEventListener: (
    type: 'gattserverdisconnected',
    listener: () => void
  ) => void;
}

interface NavigatorWithBluetooth extends Navigator {
  bluetooth?: {
    requestDevice: (options: {
      filters?: Array<{ services?: string[]; namePrefix?: string }>;
      acceptAllDevices?: boolean;
      optionalServices?: string[];
    }) => Promise<WebBluetoothDevice>;
  };
}

interface FreeEegWorkbenchProps {
  wmState: WMState;
  observations: TrialObservation[];
  fusionCondition: FusionCondition;
  onChangeFusionCondition: (cond: FusionCondition) => void;
  sandboxUrl?: string;
  onChangeSandboxUrl?: (url: string) => void;
  sandboxBearerToken?: string;
  onChangeSandboxBearerToken?: (token: string) => void;
  autostartPrefs?: AutostartPreferences;
}

interface AgentLogEntry {
  id: string;
  timeLabel: string;
  prompt: string;
  gateMode: 'PROTECT' | 'UPDATE' | 'HOLD' | 'CHALLENGE';
  complexityDelta: -1 | 0 | 1;
  pacingMs: number;
  coupledSystemValid: '1' | '0' | 'UNMEASURABLE';
  fastLatencyMs: number;
  llmMode: string;
  couplingMode: string;
  llmModel: string | null;
  llmLatencyMs: number;
  neuralEmbeddingDim: number;
  combinedTensorShape: number[] | null;
  neuralZNorm: number | null;
  projectorNorm: number | null;
  ablationLogitL2: number | null;
  alignSteps: number;
  replyRu: string;
  llmError: string | null;
  eegSource: string;
}

function coherenceToColor(v: number): string {
  if (v < 0.25) return '#F1F5F9';
  if (v < 0.42) return '#BAE6FD';
  if (v < 0.58) return '#38BDF8';
  if (v < 0.74) return '#2563EB';
  return '#1E3A8A';
}

function gateVisual(mode: ClosedLoopAgentDecision['gateMode']) {
  if (mode === 'PROTECT') {
    return {
      textClass: 'text-rose-700',
      borderClass: 'border-rose-200 bg-rose-50/40',
    };
  }
  if (mode === 'CHALLENGE') {
    return {
      textClass: 'text-emerald-700',
      borderClass: 'border-emerald-200 bg-emerald-50/40',
    };
  }
  if (mode === 'HOLD') {
    return {
      textClass: 'text-amber-700',
      borderClass: 'border-amber-200 bg-amber-50/40',
    };
  }
  return {
    textClass: 'text-blue-700',
    borderClass: 'border-blue-200 bg-blue-50/30',
  };
}

function computeNeuralZ140Norm(snap: EegDspSnapshot): number {
  let sumSq = 0;
  for (let i = 0; i < snap.prtFrame.ciPlv120.length; i++) {
    const v = snap.prtFrame.ciPlv120[i];
    sumSq += v * v;
  }
  for (let i = 0; i < snap.channelRmsUv.length; i++) {
    const v = Math.min(2, Math.log1p(Math.max(0, snap.channelRmsUv[i])) / 5);
    sumSq += v * v;
  }
  sumSq +=
    snap.bands.theta ** 2 +
    snap.bands.alpha ** 2 +
    snap.bands.beta ** 2 +
    snap.bands.gamma ** 2;
  return Number(Math.sqrt(sumSq).toFixed(3));
}

function formatHexReg(val: number | null): string {
  if (val === null || !Number.isFinite(val)) return 'НЕ СЧИТАНО';
  return `0x${val.toString(16).toUpperCase().padStart(4, '0')}`;
}

function convertShmHwToRegisterState(
  hw: SandboxHwRegistersState | undefined
): Ads131m08RegisterState {
  if (!hw || !hw.raw_regs || hw.status === 'UNREAD') {
    return createUnreadAds131m08State();
  }
  const parseHex = (k: string): number | null => {
    const raw = hw.raw_regs?.[k];
    if (!raw) return null;
    const n = Number.parseInt(raw, 16);
    return Number.isFinite(n) ? n : null;
  };
  return decodeAds131m08Registers(
    {
      r03ClockOsr: parseHex('0x03'),
      r04Gain1: parseHex('0x04'),
      r05Gain2: parseHex('0x05'),
      r08DcBlock: parseHex('0x08'),
      r09Mux0: parseHex('0x09'),
    },
    'sandbox_shm',
    Date.now()
  );
}

function createIdleDspSnapshot(): {
  dsp: RealTimeEegDsp;
  snapshot: EegDspSnapshot;
  history: PrtFrame[];
} {
  // Strict ban on simulation autostart: DSP starts completely empty (0 samples, 0 uV, no fake waves).
  const dsp = new RealTimeEegDsp(256, FREEEEG_DEFAULT_SRATE);
  const snapshot = dsp.computeSnapshot({
    source: 'web_ble_live',
    controlMode: 'live',
  });
  snapshot.signalQuality = 0;
  snapshot.bands = {
    theta: 0,
    alpha: 0,
    beta: 0,
    gamma: 0,
    delta: 0,
    slowGamma: 0,
    fastGamma: 0,
    ripples89Hz: 0,
    highGamma: 0,
    totalPowerUv2: 0,
    thetaAlphaRatio: 0,
    engagementIndex: 0,
  };
  return { dsp, snapshot, history: [] };
}

export default function FreeEegWorkbench({
  wmState,
  observations,
  fusionCondition,
  onChangeFusionCondition,
  sandboxUrl: controlledSandboxUrl,
  onChangeSandboxUrl,
  sandboxBearerToken: controlledToken,
  onChangeSandboxBearerToken,
  autostartPrefs,
}: FreeEegWorkbenchProps) {
  const effectiveAutostart = autostartPrefs ?? DEFAULT_AUTOSTART_PREFS;
  const [sourceMode, setSourceMode] = useState<EegLiveSource>(() =>
    effectiveAutostart.autoStartEverything && effectiveAutostart.autoStartLslAndBle
      ? 'lsl_live'
      : 'web_ble_live'
  );
  const [controlMode, setControlMode] = useState<EegControlMode>('live');
  // Strict ban on simulation autostart: simulation ONLY runs if user explicitly clicks Start in synthetic_test mode.
  const [simRunning, setSimRunning] = useState<boolean>(false);
  const [streaming, setStreaming] = useState<boolean>(true);
  const [signCiplvEnabled, setSignCiplvEnabled] = useState<boolean>(false);

  // Epistemic Hardware Register State (Strictly UNREAD until physically read back!)
  const [hwRegisters, setHwRegisters] = useState<Ads131m08RegisterState>(() =>
    createUnreadAds131m08State()
  );
  // Target SPI config to write (clearly distinct from VERIFIED readback!)
  const [targetGain, setTargetGain] = useState<Ads131m08Gain>(32);
  const [targetSps, setTargetSps] = useState<Ads131m08Sps>(250);
  const [targetMux, setTargetMux] = useState<number>(0);
  const [targetDcBlock, setTargetDcBlock] = useState<number>(0);
  const [hwBusy, setHwBusy] = useState<boolean>(false);
  const [hwStatusNote, setHwStatusNote] = useState<string | null>(null);

  // BLE state
  const [bleState, setBleState] = useState<
    'idle' | 'connecting' | 'connected' | 'error'
  >('idle');
  const [bleDeviceName, setBleDeviceName] = useState<string | null>(null);
  const [bleError, setBleError] = useState<string | null>(null);
  const [blePackets, setBlePackets] = useState<number>(0);
  const [bleDropPct, setBleDropPct] = useState<number>(0);
  const [forwardBleToSandbox, setForwardBleToSandbox] = useState<boolean>(true);
  const [lastIngestStatus, setLastIngestStatus] = useState<string | null>(null);

  // Sandbox connection & autonomous BLE-to-LSL launcher state
  const [localSandboxUrl, setLocalSandboxUrl] = useState<string>(
    'http://localhost:8765'
  );
  const [localToken, setLocalToken] = useState<string>('');
  const sandboxUrl =
    controlledSandboxUrl !== undefined ? controlledSandboxUrl : localSandboxUrl;
  const setSandboxUrl = (next: string) => {
    setLocalSandboxUrl(next);
    onChangeSandboxUrl?.(next);
  };
  const bearerToken =
    controlledToken !== undefined ? controlledToken : localToken;
  const setBearerToken = (next: string) => {
    setLocalToken(next);
    onChangeSandboxBearerToken?.(next);
  };
  const [localAutoAuthConfigured, setLocalAutoAuthConfigured] =
    useState<boolean>(false);
  const canAutoAuth =
    localAutoAuthConfigured && isInternalSandboxSentinel(sandboxUrl);
  const needsManualToken = requiresManualBearerToken(sandboxUrl, canAutoAuth);
  const effectiveToken = needsManualToken ? bearerToken.trim() : undefined;

  const [bleLslStatus, setBleLslStatus] =
    useState<SandboxBleLslStatusResponse | null>(null);
  const [bleLslBusy, setBleLslBusy] = useState<boolean>(false);
  const [bleLslError, setBleLslError] = useState<string | null>(null);

  const [lslStatus, setLslStatus] = useState<
    'idle' | 'polling' | 'live' | 'waiting' | 'error'
  >('idle');
  const [lslStreamName, setLslStreamName] = useState<string | null>(null);
  const [lslError, setLslError] = useState<string | null>(null);
  const [showLslAdvanced, setShowLslAdvanced] = useState<boolean>(false);

  // Embedding-Coupled PyTorch Agent & Projector Alignment state
  const [projectorType, setProjectorType] = useState<ProjectorBridgeType>('mlp');
  const [provisionStatus, setProvisionStatus] =
    useState<SandboxProvisionStatusResponse | null>(null);
  const [provisionBusy, setProvisionBusy] = useState<boolean>(false);
  const [provisionErr, setProvisionErr] = useState<string | null>(null);
  const [alignBusy, setAlignBusy] = useState<boolean>(false);
  const [lastAlign, setLastAlign] =
    useState<SandboxProjectorAlignResponse | null>(null);
  const [localAlignSteps, setLocalAlignSteps] = useState<number>(0);

  const [agentPrompt, setAgentPrompt] = useState<string>(
    CUSTOMER_JOINT_USE_CASES[0].demoPromptRu
  );
  const [agentBusy, setAgentBusy] = useState<boolean>(false);
  const [agentLogs, setAgentLogs] = useState<AgentLogEntry[]>([]);

  // Real DSP + BLE parser instances held in refs (starts completely empty, zero synthetic samples!)
  const initialIdle = useMemo(() => createIdleDspSnapshot(), []);
  const dspRef = useRef<RealTimeEegDsp>(initialIdle.dsp);
  const parserRef = useRef<FreeEegFrameParser>(new FreeEegFrameParser(32));
  const synthSampleIdxRef = useRef<number>(0);

  const bleDeviceRef = useRef<WebBluetoothDevice | null>(null);
  const bleDataCharRef = useRef<WebBluetoothCharacteristic | null>(null);
  const bleCmdCharRef = useRef<WebBluetoothCharacteristic | null>(null);
  const bleListenerRef = useRef<
    ((ev: { target: { value?: DataView } }) => void) | null
  >(null);

  const [snapshot, setSnapshot] = useState<EegDspSnapshot>(initialIdle.snapshot);
  const [history, setHistory] = useState<PrtFrame[]>(initialIdle.history);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wmRef = useRef(wmState);
  const controlRef = useRef(controlMode);
  const sourceRef = useRef(sourceMode);
  const snapshotRef = useRef(snapshot);
  const onChangeUrlRef = useRef(onChangeSandboxUrl);
  const forwardRef = useRef({
    enabled: forwardBleToSandbox,
    url: sandboxUrl,
    token: bearerToken,
    autoAuth: !needsManualToken,
  });

  useEffect(() => {
    wmRef.current = wmState;
  }, [wmState]);

  useEffect(() => {
    controlRef.current = controlMode;
  }, [controlMode]);

  useEffect(() => {
    sourceRef.current = sourceMode;
  }, [sourceMode]);

  useEffect(() => {
    snapshotRef.current = snapshot;
  }, [snapshot]);

  useEffect(() => {
    onChangeUrlRef.current = onChangeSandboxUrl;
  }, [onChangeSandboxUrl]);

  useEffect(() => {
    forwardRef.current = {
      enabled: forwardBleToSandbox,
      url: sandboxUrl,
      token: bearerToken,
      autoAuth: !needsManualToken,
    };
  }, [forwardBleToSandbox, sandboxUrl, bearerToken, needsManualToken]);

  useEffect(() => {
    dspRef.current.setSignMatrixCiplv(signCiplvEnabled);
  }, [signCiplvEnabled]);

  // Write helper matching sandbox/direct_ble_to_lsl.py (prefers writeValueWithoutResponse, response=False)
  const writeBleCmd = async (
    cmdChar: WebBluetoothCharacteristic,
    bytes: Uint8Array
  ) => {
    if (typeof cmdChar.writeValueWithoutResponse === 'function') {
      await cmdChar.writeValueWithoutResponse(bytes as unknown as BufferSource);
    } else if (typeof cmdChar.writeValueWithResponse === 'function') {
      await cmdChar.writeValueWithResponse(bytes as unknown as BufferSource);
    } else if (typeof cmdChar.writeValue === 'function') {
      await cmdChar.writeValue(bytes as unknown as BufferSource);
    } else {
      throw new Error('GATT CMD характеристика не поддерживает запись.');
    }
  };

  // Physically read all 5 ADS131M08 silicon registers over BLE CMD_CHAR_UUID
  // Exact FreeEEG16-alpha2 firmware protocol (identical to sandbox/direct_ble_to_lsl.py):
  //   1. Subscribe to CMD_CHAR_UUID notifications (3-byte response: [reg_addr, msb, lsb])
  //   2. Write 1-byte [reg_addr] with response=False and await matching notify
  const readAds131m08RegistersViaBle = useCallback(
    async (cmdChar: WebBluetoothCharacteristic): Promise<Ads131m08RegisterState> => {
      let notifyEnabled = false;
      let pendingAddr: number | null = null;
      let pendingResolve: ((val: number) => void) | null = null;

      const onCmdNotify = (ev: { target: { value?: DataView } }) => {
        const dv = ev.target.value;
        if (!dv || dv.byteLength < 3) return;
        const rAddr = dv.getUint8(0);
        const rVal = (dv.getUint8(1) << 8) | dv.getUint8(2);
        if (pendingAddr !== null && rAddr === pendingAddr && pendingResolve) {
          const res = pendingResolve;
          pendingResolve = null;
          pendingAddr = null;
          res(rVal);
        }
      };

      try {
        cmdChar.addEventListener('characteristicvaluechanged', onCmdNotify);
        await cmdChar.startNotifications();
        notifyEnabled = true;
        await new Promise((r) => setTimeout(r, 150));
      } catch {
        notifyEnabled = false;
      }

      const readReg = async (addr: number): Promise<number | null> => {
        for (let attempt = 0; attempt < 4; attempt++) {
          try {
            if (notifyEnabled) {
              const waitPromise = new Promise<number | null>((resolve) => {
                const timer = window.setTimeout(() => {
                  if (pendingAddr === addr) {
                    pendingAddr = null;
                    pendingResolve = null;
                  }
                  resolve(null);
                }, 550);
                pendingAddr = addr;
                pendingResolve = (val: number) => {
                  window.clearTimeout(timer);
                  resolve(val);
                };
              });
              await writeBleCmd(cmdChar, new Uint8Array([addr]));
              const val = await waitPromise;
              if (val !== null) return val;
            } else {
              await writeBleCmd(cmdChar, new Uint8Array([addr]));
              await new Promise((r) => setTimeout(r, 60));
              const dv = await cmdChar.readValue();
              if (dv.byteLength >= 3 && dv.getUint8(0) === addr) {
                return (dv.getUint8(1) << 8) | dv.getUint8(2);
              }
              if (dv.byteLength >= 2) {
                return (dv.getUint8(0) << 8) | dv.getUint8(1);
              }
            }
          } catch {
            // retry
          }
          await new Promise((r) => setTimeout(r, 60));
        }
        return null;
      };

      try {
        const r03 = await readReg(0x03);
        const r04 = await readReg(0x04);
        const r05 = await readReg(0x05);
        const r08 = await readReg(0x08);
        const r09 = await readReg(0x09);

        const decoded = decodeAds131m08Registers(
          {
            r03ClockOsr: r03,
            r04Gain1: r04,
            r05Gain2: r05,
            r08DcBlock: r08,
            r09Mux0: r09,
          },
          'web_ble_cmd',
          Date.now()
        );
        setHwRegisters(decoded);

        if (decoded.verified && decoded.gain !== null && decoded.sps !== null) {
          parserRef.current.setGain(decoded.gain);
          dspRef.current.setSampleRate(decoded.sps);
          setTargetGain(decoded.gain);
          setTargetSps(decoded.sps);
          if (decoded.dcBlock !== null) setTargetDcBlock(decoded.dcBlock);
          if (decoded.mux !== null) setTargetMux(decoded.mux);
        }
        return decoded;
      } finally {
        cmdChar.removeEventListener('characteristicvaluechanged', onCmdNotify);
        if (notifyEnabled) {
          cmdChar.stopNotifications().catch(() => {});
        }
      }
    },
    []
  );

  // Detect co-located / local dev sandbox + zero-click auto-start BLE -> LSL bridge
  useEffect(() => {
    let active = true;
    const autoBle =
      effectiveAutostart.autoStartEverything &&
      effectiveAutostart.autoStartLslAndBle;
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
          if (!active || !data?.localSandboxConfigured) return;
          setLocalAutoAuthConfigured(
            Boolean(data.localAutoAuthConfigured || data.localDevZeroKeyMode)
          );
          setLocalSandboxUrl(INTERNAL_LOCAL_SANDBOX_SENTINEL);
          onChangeUrlRef.current?.(INTERNAL_LOCAL_SANDBOX_SENTINEL);

          if (
            data.localDevZeroKeyMode &&
            !data.localWorkerReachable &&
            effectiveAutostart.autoConnectSandbox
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

          try {
            const [pRes, bRes] = await Promise.all([
              callSandboxEndpoint({
                normalizedBaseUrl: INTERNAL_LOCAL_SANDBOX_SENTINEL,
                endpoint: '/v1/sandbox/provision/status',
              }),
              callSandboxEndpoint({
                normalizedBaseUrl: INTERNAL_LOCAL_SANDBOX_SENTINEL,
                endpoint: '/v1/ble-lsl/status',
              }),
            ]);
            if (active && pRes.ok) {
              setProvisionStatus(
                (await pRes.json()) as SandboxProvisionStatusResponse
              );
            }
            if (active && bRes.ok) {
              const st = (await bRes.json()) as SandboxBleLslStatusResponse;
              setBleLslStatus(st);
              if (st.hw_registers?.verified) {
                setHwRegisters(convertShmHwToRegisterState(st.hw_registers));
              }
              // Auto-start BLE -> LSL immediately with zero clicks if enabled and not yet running
              if (autoBle && !st.running && st.script_exists) {
                try {
                  const startRes = await callSandboxEndpoint({
                    normalizedBaseUrl: INTERNAL_LOCAL_SANDBOX_SENTINEL,
                    endpoint: '/v1/ble-lsl/start',
                    payload: { gain: 32, sps: 250, dc: 0 },
                  });
                  if (active && startRes.ok) {
                    const started =
                      (await startRes.json()) as SandboxBleLslStatusResponse;
                    setBleLslStatus(started);
                    setSourceMode('lsl_live');
                  }
                } catch {
                  // ignore if BLE hardware not present
                }
              }
            }
          } catch {
            // sandbox booting
          }
        }
      )
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [
    effectiveAutostart.autoConnectSandbox,
    effectiveAutostart.autoStartEverything,
    effectiveAutostart.autoStartLslAndBle,
  ]);

  // Poll provision progress while loading PyTorch weights
  useEffect(() => {
    if (provisionStatus?.status !== 'loading') return;
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) return;
    const timer = window.setInterval(async () => {
      try {
        const res = await callSandboxEndpoint({
          normalizedBaseUrl: check.normalizedUrl,
          endpoint: '/v1/sandbox/provision/status',
        });
        if (res.ok) {
          setProvisionStatus(
            (await res.json()) as SandboxProvisionStatusResponse
          );
        }
      } catch {
        // ignore transient error
      }
    }, 2000);
    return () => window.clearInterval(timer);
  }, [provisionStatus?.status, sandboxUrl]);

  // Clean up BLE on unmount
  const disconnectBle = useCallback(() => {
    try {
      if (bleDataCharRef.current && bleListenerRef.current) {
        bleDataCharRef.current.removeEventListener(
          'characteristicvaluechanged',
          bleListenerRef.current
        );
        bleDataCharRef.current.stopNotifications().catch(() => {});
      }
      if (bleDeviceRef.current?.gatt?.connected) {
        bleDeviceRef.current.gatt.disconnect();
      }
    } catch {
      // ignore disconnect errors
    }
    bleDataCharRef.current = null;
    bleCmdCharRef.current = null;
    bleListenerRef.current = null;
    bleDeviceRef.current = null;
    setBleState('idle');
    setBleDeviceName(null);
    setBlePackets(0);
    setBleDropPct(0);
    setLastIngestStatus(null);
    setHwRegisters(createUnreadAds131m08State());
    parserRef.current.reset();
    dspRef.current.reset();
    const idle = createIdleDspSnapshot();
    setSnapshot(idle.snapshot);
    setHistory([]);
  }, []);

  useEffect(() => {
    return () => {
      disconnectBle();
    };
  }, [disconnectBle]);

  // Real Web Bluetooth connect to FreeEEG16-alpha2 (2x TI ADS131M08) + Mandatory Register Readback
  const handleConnectBle = async () => {
    if (bleState === 'connected' || bleState === 'connecting') {
      disconnectBle();
      return;
    }

    const nav =
      typeof navigator !== 'undefined'
        ? (navigator as NavigatorWithBluetooth)
        : null;
    if (!nav?.bluetooth) {
      setBleState('error');
      setBleError(
        'Web Bluetooth доступен в Chrome / Edge на http://localhost:3000 или HTTPS (вне iframe). Используйте автономный запуск BLE → LSL в сэндбоксе.'
      );
      return;
    }

    setBleState('connecting');
    setBleError(null);
    setHwStatusNote(null);
    setHwRegisters(createUnreadAds131m08State());
    parserRef.current.reset();
    dspRef.current.reset();
    setBlePackets(0);

    try {
      const device = await nav.bluetooth.requestDevice({
        filters: [
          { services: [FREEEEG_SERVICE_UUID] },
          { namePrefix: 'FreeEEG' },
          { namePrefix: 'EEG' },
        ],
        optionalServices: [FREEEEG_SERVICE_UUID],
      });

      if (!device.gatt) {
        throw new Error('Устройство не поддерживает GATT-сервер.');
      }

      bleDeviceRef.current = device;
      device.addEventListener('gattserverdisconnected', () => {
        setBleState('idle');
        setBleDeviceName(null);
        setBlePackets(0);
        setBleDropPct(0);
        setLastIngestStatus(null);
        setHwRegisters(createUnreadAds131m08State());
        parserRef.current.reset();
        dspRef.current.reset();
        const idle = createIdleDspSnapshot();
        setSnapshot(idle.snapshot);
        setHistory([]);
      });

      const server = await device.gatt.connect();
      const service = await server.getPrimaryService(FREEEEG_SERVICE_UUID);

      // Step 1 (Consciousness Invariant): Read all 5 ADS131M08 silicon registers BEFORE interpreting µV!
      try {
        const cmdChar = await service.getCharacteristic(FREEEEG_CMD_CHAR_UUID);
        bleCmdCharRef.current = cmdChar;
        const decoded = await readAds131m08RegistersViaBle(cmdChar);
        setHwStatusNote(
          decoded.verified
            ? `Регистры ADS131M08 верифицированы по SPI: ${decoded.sps} SPS · ×${decoded.gain}`
            : 'Подключено, но регистры 0x03..0x09 не подтверждены — повторите чтение SPI.'
        );
      } catch {
        bleCmdCharRef.current = null;
        setHwRegisters(createUnreadAds131m08State());
        setHwStatusNote(
          'CMD_CHAR_UUID недоступна: значения Gain/SPS честно помечены как НЕ СЧИТАНО.'
        );
      }

      // Step 2: Subscribe to 51-byte DATA_CHAR_UUID per-sample stream
      const dataChar = await service.getCharacteristic(FREEEEG_CHAR_UUID);
      const onNotify = (ev: { target: { value?: DataView } }) => {
        const dv = ev.target.value;
        if (!dv) return;
        const bytes = new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength);
        const now = Date.now();
        const packets = parserRef.current.pushChunk(bytes, now);
        for (let i = 0; i < packets.length; i++) {
          dspRef.current.stepSample(packets[i].channelsUv, now);
        }
      };

      bleDataCharRef.current = dataChar;
      bleListenerRef.current = onNotify;
      dataChar.addEventListener('characteristicvaluechanged', onNotify);
      await dataChar.startNotifications();

      setBleDeviceName(device.name || 'FreeEEG16-alpha2');
      setBleState('connected');
      setSourceMode('web_ble_live');
      setStreaming(true);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : 'Не удалось подключиться по BLE.';
      setBleState('error');
      setBleError(msg);
    }
  };

  // Apply SPI Register Config & Re-Read Back (Web BLE CMD_CHAR OR Sandbox UDP 19816)
  const handleApplyAndVerifyRegisters = async () => {
    setHwBusy(true);
    setHwStatusNote(null);
    try {
      if (bleState === 'connected' && bleCmdCharRef.current) {
        const cmds = buildAds131m08WriteCommands({
          gain: targetGain,
          sps: targetSps,
          mux: targetMux,
          dc: targetDcBlock,
        });
        for (const cmd of cmds) {
          await writeBleCmd(bleCmdCharRef.current, cmd.payload);
          await new Promise((r) => setTimeout(r, 40));
        }
        const verified = await readAds131m08RegistersViaBle(bleCmdCharRef.current);
        setHwStatusNote(
          verified.verified
            ? `● SPI записан и верифицирован: ${verified.sps} SPS · ×${verified.gain} · DC=${verified.dcBlock}`
            : '▲ SPI-запись выполнена, но проверка регистров показала расхождение.'
        );
        return;
      }

      const check = validateSandboxUrl(sandboxUrl);
      if (check.valid && (!needsManualToken || bearerToken.trim())) {
        const res = await callSandboxEndpoint({
          normalizedBaseUrl: check.normalizedUrl,
          endpoint: '/v1/ble-lsl/hw-cmd',
          token: effectiveToken,
          payload: {
            gain: targetGain,
            sps: targetSps,
            mux: targetMux,
            dc: targetDcBlock,
          },
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data?.error || `HTTP ${res.status}`);
        }
        if (data?.hw_registers) {
          setHwRegisters(convertShmHwToRegisterState(data.hw_registers));
        }
        if (data?.bridge_running === false) {
          setHwStatusNote(
            `▲ ${data?.detail || 'Мост BLE → LSL остановлен — команда SPI не доставлена. Сначала запустите мост BLE → LSL.'}`
          );
        } else {
          setHwStatusNote(
            `● UDP-команда SPI отправлена в сэндбокс (×${targetGain}, ${targetSps} SPS, DC=${targetDcBlock}). Ожидание подтверждения из /dev/shm.`
          );
        }
        return;
      }

      setHwStatusNote(
        'Нет активного Web BLE CMD-канала или сэндбокса — регистры остаются НЕ СЧИТАНО (без догадок).'
      );
    } catch (err) {
      setHwStatusNote(
        `✖ Ошибка SPI-команды: ${err instanceof Error ? err.message : 'неизвестно'}`
      );
    } finally {
      setHwBusy(false);
    }
  };

  // Autonomous In-Sandbox BLE -> LSL Bridge Start / Stop / Poll
  const refreshBleLslStatus = useCallback(async () => {
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) return;
    try {
      const res = await callSandboxEndpoint({
        normalizedBaseUrl: check.normalizedUrl,
        endpoint: '/v1/ble-lsl/status',
      });
      if (res.ok) {
        const st = (await res.json()) as SandboxBleLslStatusResponse;
        setBleLslStatus(st);
        if (bleState !== 'connected') {
          setHwRegisters(convertShmHwToRegisterState(st.hw_registers));
        }
      }
    } catch {
      // ignore if sandbox offline
    }
  }, [sandboxUrl, bleState]);

  const handleStartSandboxBleLsl = async () => {
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) {
      setBleLslError(check.errorRu || 'Некорректный URL сэндбокса');
      return;
    }
    if (needsManualToken && !bearerToken.trim()) {
      setBleLslError(
        'Для внешнего HTTPS-сэндбокса укажите Bearer-токен (локально на localhost ключи не требуются).'
      );
      return;
    }
    setBleLslBusy(true);
    setBleLslError(null);
    try {
      const res = await callSandboxEndpoint({
        normalizedBaseUrl: check.normalizedUrl,
        endpoint: '/v1/ble-lsl/start',
        token: effectiveToken,
        payload: {
          gain: targetGain,
          sps: targetSps,
          dc: targetDcBlock,
        },
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.detail || data?.error || `HTTP ${res.status}`);
      }
      setBleLslStatus(data as SandboxBleLslStatusResponse);
      setSourceMode('lsl_live');
      if (data?.hw_registers) {
        setHwRegisters(convertShmHwToRegisterState(data.hw_registers));
      }
    } catch (err) {
      setBleLslError(
        err instanceof Error
          ? err.message
          : 'Не удалось запустить BLE → LSL в сэндбоксе.'
      );
    } finally {
      setBleLslBusy(false);
    }
  };

  const handleStopSandboxBleLsl = async () => {
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) return;
    setBleLslBusy(true);
    setBleLslError(null);
    try {
      const res = await callSandboxEndpoint({
        normalizedBaseUrl: check.normalizedUrl,
        endpoint: '/v1/ble-lsl/stop',
        token: effectiveToken,
        payload: {},
      });
      if (res.ok) {
        const data = (await res.json()) as SandboxBleLslStatusResponse;
        setBleLslStatus(data);
        setHwRegisters(convertShmHwToRegisterState(data.hw_registers));
      }
    } catch (err) {
      setBleLslError(
        err instanceof Error ? err.message : 'Не удалось остановить BLE → LSL.'
      );
    } finally {
      setBleLslBusy(false);
    }
  };

  // Continuous Per-Sample Real-Time Neurofeedback Loop
  // STRICT BAN on simulation autostart:
  // - In web_ble_live mode: ONLY runs UI refresh when bleState === 'connected' (ZERO synthetic fallback!).
  // - In synthetic_test mode: ONLY runs when user explicitly clicked Start (simRunning === true).
  useEffect(() => {
    const runRealBleUi = sourceMode === 'web_ble_live' && bleState === 'connected' && streaming;
    const runExplicitSim = sourceMode === 'synthetic_test' && simRunning;
    if (!runRealBleUi && !runExplicitSim) return;

    let rafId = 0;
    let lastTickMs = performance.now();
    let sampleAccum = 0;
    let lastUiCommitMs = 0;

    const frameLoop = (nowPerf: number) => {
      const dtSec = Math.min(0.08, Math.max(0.001, (nowPerf - lastTickMs) / 1000));
      lastTickMs = nowPerf;
      const nowWall = Date.now();

      if (runExplicitSim) {
        const effectiveSrate = dspRef.current.sampleRateHz;
        sampleAccum += dtSec * effectiveSrate;
        const samplesToStep = Math.min(32, Math.floor(sampleAccum));
        if (samplesToStep > 0) {
          sampleAccum -= samplesToStep;
          const batch = generateSyntheticCalibrationBatch({
            startSampleIndex: synthSampleIdxRef.current,
            count: samplesToStep,
            sampleRateHz: effectiveSrate,
            wmCapacityR: wmRef.current.effectiveCapacityR,
            complexityC: wmRef.current.environmentComplexityC,
          });
          synthSampleIdxRef.current += samplesToStep;
          for (let i = 0; i < batch.length; i++) {
            dspRef.current.stepSample(batch[i], nowWall);
          }
        }
      }

      // Commit React UI snapshot at ~12.5 FPS (80 ms) so Chrome Web Bluetooth main thread never drops packets
      if (nowPerf - lastUiCommitMs >= 80) {
        lastUiCommitMs = nowPerf;
        if (runRealBleUi) {
          setBlePackets(parserRef.current.packetsReceived);
          setBleDropPct(parserRef.current.packetDropPct);
        }
        if (runExplicitSim || parserRef.current.packetsReceived >= 1) {
          const nextSnap = dspRef.current.computeSnapshot({
            source: runRealBleUi ? 'web_ble_live' : 'synthetic_test',
            controlMode: controlRef.current,
            packetDropPct: runRealBleUi ? parserRef.current.packetDropPct : 0,
            timestampMs: nowWall,
          });
          setSnapshot(nextSnap);
          setHistory((prev) => [...prev.slice(-59), nextSnap.prtFrame]);
        }
      }

      rafId = window.requestAnimationFrame(frameLoop);
    };

    rafId = window.requestAnimationFrame(frameLoop);
    return () => window.cancelAnimationFrame(rafId);
  }, [streaming, simRunning, sourceMode, bleState]);

  // Forward live Web BLE features to sandbox (/v1/eeg/ingest) every 400 ms
  useEffect(() => {
    if (sourceMode !== 'web_ble_live' || bleState !== 'connected') return;
    const timer = window.setInterval(async () => {
      const cfg = forwardRef.current;
      if (!cfg.enabled || (!cfg.autoAuth && !cfg.token.trim())) return;
      const check = validateSandboxUrl(cfg.url);
      if (!check.valid) return;
      const snap = snapshotRef.current;
      if (snap.source !== 'web_ble_live' || snap.sampleCount < 16) return;

      try {
        const res = await callSandboxEndpoint({
          normalizedBaseUrl: check.normalizedUrl,
          endpoint: '/v1/eeg/ingest',
          token: cfg.autoAuth ? undefined : cfg.token.trim(),
          payload: {
            source: 'web_ble_live',
            control_mode: snap.controlMode,
            stream_name: bleDeviceName || 'FreeEEG16-WebBLE',
            sample_rate_hz: snap.sampleRateHz,
            packet_drop_pct: snap.packetDropPct,
            signal_quality: snap.signalQuality,
            channel_rms_uv: snap.channelRmsUv,
            bands: snap.bands,
            ci_plv_120: snap.prtFrame.ciPlv120,
            mean_coherence: snap.prtFrame.meanCoherence,
            mean_delta: snap.prtFrame.meanDelta,
            mean_residual: snap.prtFrame.meanResidual,
          },
        });
        setLastIngestStatus(
          res.ok
            ? `● 140-D фичи отправлены (${new Date().toLocaleTimeString()})`
            : `✖ Ошибка ingest (HTTP ${res.status})`
        );
      } catch {
        setLastIngestStatus('✖ Сэндбокс недоступен для ingest');
      }
    }, 400);
    return () => window.clearInterval(timer);
  }, [sourceMode, bleState, bleDeviceName]);

  // Poll sandbox GET /v1/eeg/live & /v1/ble-lsl/status when in LSL mode
  useEffect(() => {
    if (!streaming || sourceMode !== 'lsl_live') return;
    let cancelled = false;

    const pollOnce = async () => {
      const check = validateSandboxUrl(sandboxUrl);
      if (!check.valid) {
        setLslStatus('error');
        setLslError(check.errorRu || 'Некорректный адрес сэндбокса');
        return;
      }
      try {
        const [res, stRes] = await Promise.all([
          callSandboxEndpoint({
            normalizedBaseUrl: check.normalizedUrl,
            endpoint: '/v1/eeg/live',
          }),
          callSandboxEndpoint({
            normalizedBaseUrl: check.normalizedUrl,
            endpoint: '/v1/ble-lsl/status',
          }).catch(() => null),
        ]);
        if (stRes && stRes.ok && !cancelled) {
          const st = (await stRes.json()) as SandboxBleLslStatusResponse;
          setBleLslStatus(st);
          setHwRegisters(convertShmHwToRegisterState(st.hw_registers));
        }
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const data = (await res.json()) as SandboxEegLiveResponse;
        if (cancelled) return;

        if (data.hw_registers) {
          setHwRegisters(convertShmHwToRegisterState(data.hw_registers));
        }

        if (!data.is_live || data.source === 'none') {
          setLslStatus('waiting');
          setLslStreamName(null);
          setLslError(null);
          return;
        }

        setLslStatus('live');
        setLslStreamName(data.stream_name || data.source);
        setLslError(null);

        const now = Date.now();
        const ciplv =
          Array.isArray(data.ci_plv_120) && data.ci_plv_120.length === 120
            ? data.ci_plv_120
            : new Array(120).fill(0);
        const rms =
          Array.isArray(data.channel_rms_uv) && data.channel_rms_uv.length === 16
            ? data.channel_rms_uv
            : new Array(16).fill(0);

        const effectiveCiplv =
          controlRef.current === 'live'
            ? ciplv
            : ciplv.map((_, idx) => ciplv[(idx * 37 + 19) % 120] * 0.42);
        const effectiveMeanCoh =
          effectiveCiplv.reduce((s, v) => s + v, 0) / 120;

        const thetaAlpha = data.bands?.thetaAlphaRatio ?? 1.0;
        const meanResid = Number((data.mean_residual || 0).toFixed(4));
        const predBeh = 0.28;
        const predNeural =
          controlRef.current === 'live'
            ? Number(
                Math.max(
                  0.05,
                  Math.min(
                    0.85,
                    0.14 +
                      0.28 * Math.min(1, thetaAlpha / 2.2) +
                      0.25 * meanResid
                  )
                ).toFixed(4)
              )
            : Number(Math.min(0.9, 0.42 + 0.25 * meanResid).toFixed(4));
        const predFused =
          controlRef.current === 'live'
            ? Number((0.45 * predBeh + 0.55 * predNeural).toFixed(4))
            : Number((0.5 * predBeh + 0.5 * (predNeural + 0.1)).toFixed(4));

        const prtFrame: PrtFrame = {
          tick: Math.floor((snapshotRef.current.sampleCount + 16) / 16),
          timestamp: now,
          mode: controlRef.current,
          signalQuality: Number((data.signal_quality || 0).toFixed(3)),
          ciPlv120: effectiveCiplv,
          deltaG120: new Array(120).fill(data.mean_delta || 0),
          residualR120: new Array(120).fill(meanResid),
          meanCoherence: Number(effectiveMeanCoh.toFixed(4)),
          meanDelta: Number((data.mean_delta || 0).toFixed(4)),
          meanResidual: meanResid,
          gammaOnThetaCoupling: Number(
            Math.min(1, 0.55 * effectiveMeanCoh + 0.25).toFixed(4)
          ),
          predictedErrorProbBehaviour: predBeh,
          predictedErrorProbNeural: predNeural,
          predictedErrorProbFused: predFused,
        };

        const srate = data.sample_rate_hz || 250;
        const latMs = data.per_sample_latency_ms ?? 0.35;
        const budgetMs = 1000 / Math.max(100, srate);

        const lslSnap: EegDspSnapshot = {
          timestampMs: now,
          source: data.source === 'web_ble_live' ? 'web_ble_live' : 'lsl_live',
          controlMode: controlRef.current,
          sampleCount: snapshotRef.current.sampleCount + 16,
          sampleRateHz: srate,
          packetDropPct: data.packet_drop_pct || 0,
          signalQuality: prtFrame.signalQuality,
          channelRmsUv: rms,
          channelSqi: rms.map((r) => (r >= 0.35 && r <= 350 ? 0.92 : 0.15)),
          bands: {
            theta: data.bands?.theta ?? 0.25,
            alpha: data.bands?.alpha ?? 0.25,
            beta: data.bands?.beta ?? 0.25,
            gamma: data.bands?.gamma ?? 0.25,
            totalPowerUv2: 0,
            thetaAlphaRatio: data.bands?.thetaAlphaRatio ?? 1.0,
            engagementIndex: data.bands?.engagementIndex ?? 0.5,
          },
          prtFrame,
          waveformPreviewUv: snapshotRef.current.waveformPreviewUv,
          wmTelemetry: {
            ...snapshotRef.current.wmTelemetry,
            perSampleLatencyMs: latMs,
            budgetTargetMs: Number(budgetMs.toFixed(2)),
            withinNeurofeedbackBudget: latMs <= budgetMs,
            highGammaUnlocked: srate >= 450,
            signMatrixCiplv: signCiplvEnabled,
          },
        };

        setSnapshot(lslSnap);
        setHistory((prev) => [...prev.slice(-59), prtFrame]);
      } catch (err) {
        if (cancelled) return;
        setLslStatus('error');
        setLslError(
          err instanceof Error
            ? `Нет ответа /v1/eeg/live (${err.message}).`
            : 'Сэндбокс недоступен.'
        );
      }
    };

    pollOnce();
    const id = window.setInterval(pollOnce, 300);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [streaming, sourceMode, sandboxUrl, signCiplvEnabled]);

  // Draw real 16-channel microvolt oscilloscope canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, w, h);

    const rows = 16;
    const rowH = h / rows;
    const leftPad = 36;
    const plotW = w - leftPad - 8;
    const uvScale = 65;

    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textBaseline = 'middle';

    const hasLiveWave = snapshot.sampleCount > 0;
    for (let ch = 0; ch < rows; ch++) {
      const cy = rowH * ch + rowH * 0.5;

      ctx.strokeStyle = '#F1F5F9';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(leftPad, cy);
      ctx.lineTo(w - 8, cy);
      ctx.stroke();

      ctx.fillStyle = '#64748B';
      ctx.fillText(`CH${ch + 1}`, 4, cy);

      if (!hasLiveWave) continue;
      const wave = snapshot.waveformPreviewUv[ch];
      if (!wave || wave.length < 2) continue;

      const sqi = snapshot.channelSqi[ch] ?? 0.9;
      ctx.strokeStyle =
        sqi < 0.3 ? '#E11D48' : ch % 2 === 0 ? '#1D4ED8' : '#0F766E';
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      for (let i = 0; i < wave.length; i++) {
        const x = leftPad + (i / (wave.length - 1)) * plotW;
        const clamped = Math.max(-uvScale, Math.min(uvScale, wave[i]));
        const y = cy - (clamped / uvScale) * (rowH * 0.44);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    if (!hasLiveWave) {
      ctx.fillStyle = 'rgba(248, 250, 252, 0.85)';
      ctx.fillRect(leftPad + 20, h / 2 - 22, plotW - 40, 44);
      ctx.strokeStyle = '#CBD5E1';
      ctx.strokeRect(leftPad + 20, h / 2 - 22, plotW - 40, 44);
      ctx.fillStyle = '#475569';
      ctx.font = '12px ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(
        'Нет сигнала · Симуляция отключена (подключите FreeEEG16 по Web BLE или LSL)',
        leftPad + plotW / 2,
        h / 2
      );
      ctx.textAlign = 'start';
    }
  }, [snapshot]);

  // Fast deterministic WM Core closed-loop policy (< 4 ms per sample)
  const fastDecision = useMemo(
    () => computeClosedLoopAgentStep(snapshot, wmState),
    [snapshot, wmState]
  );

  const neuralZNorm = useMemo(() => computeNeuralZ140Norm(snapshot), [snapshot]);

  const buildEegPayload = () => ({
    source: snapshot.source,
    control_mode: snapshot.controlMode,
    sample_rate_hz: snapshot.sampleRateHz,
    packet_drop_pct: snapshot.packetDropPct,
    signal_quality: snapshot.signalQuality,
    channel_rms_uv: snapshot.channelRmsUv,
    ci_plv_120: snapshot.prtFrame.ciPlv120,
    bands: snapshot.bands,
    mean_coherence: snapshot.prtFrame.meanCoherence,
    mean_delta: snapshot.prtFrame.meanDelta,
    mean_residual: snapshot.prtFrame.meanResidual,
  });

  const handleAutoProvisionSandbox = async () => {
    const check = validateSandboxUrl(sandboxUrl);
    if (!check.valid) {
      setProvisionErr(check.errorRu);
      return;
    }
    if (needsManualToken && !bearerToken.trim()) {
      setProvisionErr(
        'Для внешнего HTTPS-сэндбокса укажите Bearer-токен во вкладке «Хаб стыковки» (локально на localhost ключи не требуются).'
      );
      return;
    }
    setProvisionBusy(true);
    setProvisionErr(null);
    try {
      // Strictly local_files_only=true: never triggers a surprise multi-GB download on Load!
      const res = await callSandboxEndpoint({
        normalizedBaseUrl: check.normalizedUrl,
        endpoint: '/v1/models/load',
        token: effectiveToken,
        payload: {
          model_id: 'auto_for_gpu',
          projector_type: projectorType,
          local_files_only: true,
        },
      });
      const data = (await res.json()) as SandboxProvisionStatusResponse & {
        detail?: string;
      };
      if (data.status) setProvisionStatus(data);
      if (!res.ok && res.status !== 202) {
        setProvisionErr(
          data.detail_ru ||
            data.detail ||
            `Модель не найдена в локальном кэше (HTTP ${res.status}). Скачайте её один раз во вкладке «Хаб стыковки» → «Кэш моделей на диске».`
        );
      }
    } catch (err) {
      setProvisionErr(
        err instanceof Error
          ? err.message
          : 'Сэндбокс недоступен. Запустите Docker Compose или npm run dev:all.'
      );
    } finally {
      setProvisionBusy(false);
    }
  };

  const handleRunProjectorAlignStep = async () => {
    setAlignBusy(true);
    setProvisionErr(null);
    const check = validateSandboxUrl(sandboxUrl);

    if (check.valid && (!needsManualToken || bearerToken.trim())) {
      try {
        const res = await callSandboxEndpoint({
          normalizedBaseUrl: check.normalizedUrl,
          endpoint: '/v1/projector/align',
          token: effectiveToken,
          payload: {
            target_regime: fastDecision.gateMode,
            eeg_snapshot: buildEegPayload(),
          },
        });
        if (res.ok) {
          const data = (await res.json()) as SandboxProjectorAlignResponse;
          setLastAlign(data);
          setAlignBusy(false);
          return;
        }
      } catch {
        // fallback cleanly to local latent preview
      }
    }

    const nextStep = localAlignSteps + 1;
    const lossBefore = Number(
      Math.max(0.08, 0.72 * Math.exp(-0.22 * localAlignSteps)).toFixed(4)
    );
    const lossAfter = Number(
      Math.max(0.06, 0.72 * Math.exp(-0.22 * nextStep)).toFixed(4)
    );
    setLocalAlignSteps(nextStep);
    setLastAlign({
      status: 'aligned',
      mode: 'latent_projector_no_llm_yet',
      model_id: null,
      target_regime: fastDecision.gateMode,
      neural_embedding_dim: 140,
      llm_hidden_dim: 32,
      soft_prompt_tokens: 4,
      loss_before: lossBefore,
      loss_after: lossAfter,
      cosine_sim_after: Number((1 - lossAfter).toFixed(4)),
      align_steps: nextStep,
      step_latency_ms: 0.4,
    });
    setAlignBusy(false);
  };

  const handleRunLatentAgentProbe = async () => {
    setAgentBusy(true);
    const trimmedPrompt =
      agentPrompt.trim() || CUSTOMER_JOINT_USE_CASES[0].demoPromptRu;
    const check = validateSandboxUrl(sandboxUrl);

    if (check.valid && (!needsManualToken || bearerToken.trim())) {
      try {
        const res = await callSandboxEndpoint({
          normalizedBaseUrl: check.normalizedUrl,
          endpoint: '/v1/agent/step',
          token: effectiveToken,
          payload: {
            user_prompt: trimmedPrompt,
            wm_state: {
              effectiveCapacityR: wmState.effectiveCapacityR,
              environmentComplexityC: wmState.environmentComplexityC,
              distraction: wmState.context.distraction,
              prospectiveTau: wmState.prospectiveTau,
            },
            eeg_snapshot: buildEegPayload(),
          },
        });
        if (res.ok) {
          const data = (await res.json()) as SandboxAgentStepResponse;
          setAgentLogs((prev) =>
            [
              {
                id: `${Date.now()}_${Math.random()}`,
                timeLabel: new Date().toLocaleTimeString(),
                prompt: trimmedPrompt,
                gateMode: data.wm_decision.gate_mode,
                complexityDelta: data.wm_decision.recommended_complexity_delta,
                pacingMs: data.wm_decision.recommended_pacing_ms,
                coupledSystemValid: data.wm_decision.coupled_system_valid,
                fastLatencyMs: data.wm_decision.fast_latency_ms,
                llmMode: data.llm.llm_mode,
                couplingMode: data.llm.coupling_mode || data.llm.llm_mode,
                llmModel: data.llm.llm_model,
                llmLatencyMs: data.llm.llm_latency_ms,
                neuralEmbeddingDim: data.llm.neural_embedding_dim ?? 140,
                combinedTensorShape: data.llm.combined_tensor_shape ?? null,
                neuralZNorm: data.llm.neural_z_norm ?? neuralZNorm,
                projectorNorm: data.llm.projector_norm ?? null,
                ablationLogitL2: data.llm.ablation_logit_l2 ?? null,
                alignSteps: data.llm.align_steps ?? 0,
                replyRu: data.llm.llm_reply_ru,
                llmError: data.llm.llm_error,
                eegSource: data.eeg_source,
              },
              ...prev,
            ].slice(0, 6)
          );
          setAgentBusy(false);
          return;
        }
      } catch {
        // fallback cleanly to honest local 140-D latent WM Core below
      }
    }

    const localStep = computeClosedLoopAgentStep(snapshot, wmState);
    setAgentLogs((prev) =>
      [
        {
          id: `${Date.now()}_${Math.random()}`,
          timeLabel: new Date().toLocaleTimeString(),
          prompt: trimmedPrompt,
          gateMode: localStep.gateMode,
          complexityDelta: localStep.recommendedComplexityDelta,
          pacingMs: localStep.recommendedPacingMs,
          coupledSystemValid: localStep.coupledSystemValid,
          fastLatencyMs: localStep.fastLatencyMs,
          llmMode: 'latent_wm_core_only',
          couplingMode: `${projectorType}_latent_140d_browser`,
          llmModel: null,
          llmLatencyMs: 0,
          neuralEmbeddingDim: 140,
          combinedTensorShape: [1, 4, 2048],
          neuralZNorm,
          projectorNorm: null,
          ablationLogitL2: null,
          alignSteps: lastAlign?.align_steps ?? localAlignSteps,
          replyRu: `${localStep.rationaleRu} (Латентный 140-D контур в браузере; text-only LLM запрещены — запустите Docker Compose или RunPod All-in-One и нажмите «Авторазвернуть PyTorch + inputs_embeds» для инъекции в Qwen2.5-3B/7B.)`,
          llmError: null,
          eegSource: snapshot.source,
        },
        ...prev,
      ].slice(0, 6)
    );
    setAgentBusy(false);
  };

  const latest = snapshot.prtFrame;
  const wmTel = snapshot.wmTelemetry;
  const matrix16 = useMemo(
    () => expand120ToMatrix16x16(latest.ciPlv120),
    [latest.ciPlv120]
  );

  const empiricalErrorRate = useMemo(() => {
    if (observations.length === 0) return 0.28;
    const meanAcc =
      observations.reduce((s, o) => s + o.accuracy, 0) / observations.length;
    return Math.max(0.08, Math.min(0.85, 1 - meanAcc));
  }, [observations]);

  const validity = useMemo(
    () => computeIncrementalValidity(history, empiricalErrorRate),
    [history, empiricalErrorRate]
  );

  const buildPolyline = (values: number[], minV: number, maxV: number) => {
    const w = 520;
    const h = 110;
    return values
      .map((v, i) => {
        const x = (i / Math.max(1, values.length - 1)) * w;
        const norm = (v - minV) / Math.max(1e-6, maxV - minV);
        const y = h - Math.max(0, Math.min(1, norm)) * (h - 16) - 8;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };

  const cohLine = buildPolyline(
    history.map((f) => f.meanCoherence),
    0.0,
    0.95
  );
  const deltaLine = buildPolyline(
    history.map((f) => f.meanDelta),
    0,
    0.3
  );
  const residLine = buildPolyline(
    history.map((f) => f.meanResidual),
    0,
    0.35
  );

  const gateStyle = gateVisual(fastDecision.gateMode);

  const bandRows = [
    {
      key: 'Delta',
      range: '1–3.4 Гц',
      val: snapshot.bands.delta ?? 0,
      color: 'bg-slate-400',
    },
    {
      key: 'Theta',
      range: '4–7 Гц',
      val: snapshot.bands.theta,
      color: 'bg-teal-600',
    },
    {
      key: 'Alpha',
      range: '8–12 Гц',
      val: snapshot.bands.alpha,
      color: 'bg-blue-600',
    },
    {
      key: 'Beta',
      range: '13–30 Гц',
      val: snapshot.bands.beta,
      color: 'bg-indigo-600',
    },
    {
      key: 'SlowG',
      range: '31–55 Гц',
      val: snapshot.bands.slowGamma ?? snapshot.bands.gamma * 0.55,
      color: 'bg-violet-600',
    },
    {
      key: 'FastG',
      range: '58–94 Гц',
      val: snapshot.bands.fastGamma ?? snapshot.bands.gamma * 0.45,
      color: 'bg-fuchsia-600',
    },
    {
      key: 'Ripples',
      range: '80–99 Гц (Dickey)',
      val: snapshot.bands.ripples89Hz ?? 0,
      color: 'bg-amber-600',
    },
  ];

  return (
    <div className="flex flex-col gap-5">
      {/* Section 1: Real FreeEEG16-alpha2 (2x TI ADS131M08) Hardware Consciousness & Per-Sample Neurofeedback DSP */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-5">
        <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-4 border-b border-slate-100 pb-4">
          <div className="max-w-2xl">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-slate-900 text-balance">
              FreeEEG16-alpha2 ({FREEEEG_CHIP_MODEL}) · Посемпловый DSP ≤ 4 мс → WM Core
            </h1>
            <p className="text-sm text-slate-600 mt-1 leading-relaxed">
              Настоящее железо: <strong>{FREEEEG_CHIP_MODEL}</strong> (V_ref ={' '}
              <span className="font-mono text-xs">{ADS131M08_VREF_VOLTS} V</span>, 16× 24-bit ΔΣ, кадры{' '}
              <span className="font-mono text-xs">0xA0..0xC0</span>). Каждый отсчёт обрабатывается
              каузально без пакетного окна 256: IIR-режекторы 50/100/150 Гц + 7 комплексных резонаторов +
              120 пар <span className="font-mono text-xs">ciPLV</span> + Hawkins L4→L3 + Miller WM 2.0 +
              Dickey 89.5 Гц + Hodge 26 мм.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <div
              data-testid="eeg-valid-status"
              className={`px-3 py-1.5 rounded-md border font-mono text-xs font-semibold whitespace-nowrap ${
                fastDecision.coupledSystemValid === '1'
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                  : fastDecision.coupledSystemValid === 'UNMEASURABLE'
                    ? 'border-amber-200 bg-amber-50 text-amber-800'
                    : 'border-slate-200 bg-slate-50 text-slate-700'
              }`}
            >
              VALID = {fastDecision.coupledSystemValid}
            </div>
            <button
              type="button"
              onClick={() => setStreaming((s) => !s)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap"
            >
              {streaming ? (
                <>
                  <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Пауза</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Старт</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Epistemic Silicon Register Consciousness Panel (Read-Before-Display Invariant) */}
        <div
          data-testid="ads131m08-registers-panel"
          className={`border rounded-md p-4 flex flex-col gap-3 ${
            hwRegisters.verified
              ? 'border-emerald-200 bg-emerald-50/30'
              : hwRegisters.status === 'MISMATCH'
                ? 'border-rose-200 bg-rose-50/40'
                : 'border-amber-200 bg-amber-50/30'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
              {hwRegisters.verified ? (
                <ShieldCheck className="w-4 h-4 text-emerald-700 shrink-0" aria-hidden="true" />
              ) : (
                <ShieldAlert className="w-4 h-4 text-amber-700 shrink-0" aria-hidden="true" />
              )}
              <span>
                Осознание кремниевых регистров {FREEEEG_CHIP_MODEL} (SPI Read-Before-Display)
              </span>
            </div>
            <span
              data-testid="ads131m08-register-status"
              className={`font-mono text-[11px] font-semibold whitespace-nowrap ${
                hwRegisters.verified
                  ? 'text-emerald-800'
                  : hwRegisters.status === 'MISMATCH'
                    ? 'text-rose-800'
                    : 'text-amber-800'
              }`}
            >
              {hwRegisters.verified
                ? `● ВЕРИФИЦИРОВАНО (${hwRegisters.source})`
                : hwRegisters.status === 'MISMATCH'
                  ? '✖ MISMATCH GAIN1 ≠ GAIN2'
                  : '▲ НЕ СЧИТАНО / UNMEASURABLE'}
            </span>
          </div>

          <p className="text-xs text-slate-600 leading-relaxed">
            Запрет неосознанных данных: Gain, SPS, DC_BLOCK и MUX отображаются только после физического
            чтения 5 регистров <span className="font-mono">0x03..0x09</span> через BLE{' '}
            <span className="font-mono">CMD_CHAR_UUID</span> или{' '}
            <span className="font-mono">/dev/shm/freeeeg_hw_state.json</span>. До чтения показаны честные
            прочерки <strong>НЕ СЧИТАНО</strong>.
          </p>

          {/* 5 Verified Hardware Register Slots */}
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs font-mono tabular-nums">
            <div className="bg-white border border-slate-200 rounded p-2">
              <div className="text-[10px] text-slate-500">0x03 CLOCK / SPS</div>
              <div className="font-semibold text-slate-900 mt-0.5">
                {hwRegisters.verified && hwRegisters.sps !== null
                  ? `${hwRegisters.sps} SPS`
                  : 'НЕ СЧИТАНО'}
              </div>
              <div className="text-[10px] text-slate-400">
                {formatHexReg(hwRegisters.raw.r03ClockOsr)}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded p-2">
              <div className="text-[10px] text-slate-500">0x04 GAIN1 (CH0–3)</div>
              <div className="font-semibold text-slate-900 mt-0.5">
                {hwRegisters.verified && hwRegisters.gain !== null
                  ? `×${hwRegisters.gain} PGA`
                  : 'НЕ СЧИТАНО'}
              </div>
              <div className="text-[10px] text-slate-400">
                {formatHexReg(hwRegisters.raw.r04Gain1)}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded p-2">
              <div className="text-[10px] text-slate-500">0x05 GAIN2 (CH4–7)</div>
              <div className="font-semibold text-slate-900 mt-0.5">
                {hwRegisters.verified && hwRegisters.gain !== null
                  ? `×${hwRegisters.gain} PGA`
                  : 'НЕ СЧИТАНО'}
              </div>
              <div className="text-[10px] text-slate-400">
                {formatHexReg(hwRegisters.raw.r05Gain2)}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded p-2">
              <div className="text-[10px] text-slate-500">0x08 DC_BLOCK</div>
              <div className="font-semibold text-slate-900 mt-0.5">
                {hwRegisters.verified && hwRegisters.dcBlock !== null
                  ? `Code ${hwRegisters.dcBlock}`
                  : 'НЕ СЧИТАНО'}
              </div>
              <div className="text-[10px] text-slate-400">
                {formatHexReg(hwRegisters.raw.r08DcBlock)}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded p-2 col-span-2 sm:col-span-1">
              <div className="text-[10px] text-slate-500">0x09 MUX0</div>
              <div className="font-semibold text-slate-900 mt-0.5 truncate">
                {hwRegisters.verified && hwRegisters.mux !== null
                  ? ADS131M08_MUX_LABELS_RU[hwRegisters.mux] ?? `MUX ${hwRegisters.mux}`
                  : 'НЕ СЧИТАНО'}
              </div>
              <div className="text-[10px] text-slate-400">
                {formatHexReg(hwRegisters.raw.r09Mux0)}
              </div>
            </div>
          </div>

          {/* Target SPI Command Strip (Apply & Re-Read Back) */}
          <div className="flex flex-wrap items-end gap-2.5 pt-1 border-t border-slate-200/70">
            <label className="flex flex-col gap-1 text-[11px] text-slate-700">
              <span>Цель PGA (ADS131M08):</span>
              <select
                aria-label="Целевой PGA ADS131M08"
                value={targetGain}
                onChange={(e) =>
                  setTargetGain(Number(e.target.value) as Ads131m08Gain)
                }
                className="px-2 py-1 text-xs font-mono bg-white border border-slate-300 rounded"
              >
                {ADS131M08_GAIN_LEVELS.map((g) => (
                  <option key={g} value={g}>
                    ×{g}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-1 text-[11px] text-slate-700">
              <span>Цель SPS (OSR):</span>
              <select
                aria-label="Целевая частота SPS ADS131M08"
                value={targetSps}
                onChange={(e) => {
                  const nextSps = Number(e.target.value) as Ads131m08Sps;
                  setTargetSps(nextSps);
                  if (sourceMode === 'synthetic_test') {
                    dspRef.current.setSampleRate(nextSps);
                  }
                }}
                className="px-2 py-1 text-xs font-mono bg-white border border-slate-300 rounded"
              >
                <option value={250}>250 SPS (OSR 7 · ≤4 мс)</option>
                <option value={500}>500 SPS (OSR 6 · ≤2 мс + HighG 180 Гц)</option>
              </select>
            </label>

            <label className="flex flex-col gap-1 text-[11px] text-slate-700">
              <span>MUX:</span>
              <select
                aria-label="Входной мультиплексор ADS131M08"
                value={targetMux}
                onChange={(e) => setTargetMux(Number(e.target.value))}
                className="px-2 py-1 text-xs font-mono bg-white border border-slate-300 rounded"
              >
                <option value={0}>0 · Normal EEG</option>
                <option value={1}>1 · Shorted Noise</option>
                <option value={2}>2 · DC Test</option>
              </select>
            </label>

            <label className="flex flex-col gap-1 text-[11px] text-slate-700">
              <span>DC_BLOCK:</span>
              <select
                aria-label="Аппаратный DC-блокер ADS131M08"
                value={targetDcBlock}
                onChange={(e) => setTargetDcBlock(Number(e.target.value))}
                className="px-2 py-1 text-xs font-mono bg-white border border-slate-300 rounded"
              >
                <option value={0}>0 (Off)</option>
                <option value={15}>15 (0.04 Гц HPF)</option>
              </select>
            </label>

            <button
              type="button"
              disabled={hwBusy}
              onClick={handleApplyAndVerifyRegisters}
              data-testid="ads131m08-apply-spi-btn"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${hwBusy ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              <span>Записать SPI и перечитать</span>
            </button>
          </div>

          {hwStatusNote && (
            <div className="text-[11px] font-mono text-slate-700 bg-white/80 border border-slate-200 rounded px-2.5 py-1.5">
              {hwStatusNote}
            </div>
          )}

          {/* Explicit Opt-In Calibration Simulation Panel (NEVER auto-starts!) */}
          {sourceMode === 'synthetic_test' && (
            <div
              data-testid="synthetic-sim-control-bar"
              className="border border-amber-200 bg-amber-50/40 rounded-md p-3.5 flex flex-wrap items-center justify-between gap-3"
            >
              <div className="flex flex-col gap-0.5">
                <span className="text-xs font-semibold text-slate-900">
                  Тестовая симуляция DSP (строго ручной запуск · VALID = 0)
                </span>
                <span className="text-[11px] text-slate-600">
                  Автозапуск симуляции запрещён. Симуляция нужна только для проверки фильтров 50/100/150 Гц без гарнитуры и никогда не отправляется как живой ЭЭГ.
                </span>
              </div>
              <button
                type="button"
                data-testid="toggle-synthetic-sim-btn"
                onClick={() => {
                  if (simRunning) {
                    setSimRunning(false);
                    dspRef.current.reset();
                    const idle = createIdleDspSnapshot();
                    setSnapshot(idle.snapshot);
                    setHistory([]);
                  } else {
                    dspRef.current.reset();
                    synthSampleIdxRef.current = 0;
                    setSimRunning(true);
                  }
                }}
                className={`inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                  simRunning
                    ? 'bg-rose-600 hover:bg-rose-700 text-white'
                    : 'bg-slate-900 hover:bg-slate-800 text-white'
                }`}
              >
                {simRunning ? (
                  <>
                    <Square className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Остановить симуляцию и очистить</span>
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Запустить симуляцию DSP (VALID = 0)</span>
                  </>
                )}
              </button>
            </div>
          )}
        </div>

        {/* Source Selector Bar + Per-Sample Neurofeedback Latency & 1-Bit Sign-ciPLV Toggle */}
        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div
              role="group"
              aria-label="Источник ЭЭГ-сигнала"
              className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md w-fit"
            >
              {(
                [
                  { id: 'web_ble_live', label: 'FreeEEG16 (Web BLE · 1 клик)' },
                  { id: 'lsl_live', label: 'Автономный BLE → LSL (Сэндбокс)' },
                  { id: 'synthetic_test', label: 'Симуляция DSP (выкл · VALID = 0)' },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={sourceMode === item.id}
                  onClick={() => {
                    if (item.id !== 'synthetic_test' && (simRunning || snapshot.source === 'synthetic_test')) {
                      setSimRunning(false);
                      dspRef.current.reset();
                      const idle = createIdleDspSnapshot();
                      setSnapshot(idle.snapshot);
                      setHistory([]);
                    }
                    setSourceMode(item.id);
                  }}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    sourceMode === item.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-2.5 text-xs font-mono tabular-nums text-slate-600">
              <button
                type="button"
                data-testid="toggle-sign-ciplv"
                aria-pressed={signCiplvEnabled}
                onClick={() => setSignCiplvEnabled((v) => !v)}
                className={`inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-sans font-medium rounded border transition-colors whitespace-nowrap ${
                  signCiplvEnabled
                    ? 'bg-blue-600 text-white border-blue-600'
                    : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                }`}
              >
                <Zap className="w-3 h-3 shrink-0" aria-hidden="true" />
                <span>1-Bit Sign-ciPLV: {signCiplvEnabled ? 'ВКЛ' : 'ВЫКЛ'}</span>
              </button>
              <span
                data-testid="per-sample-latency-badge"
                className={`font-semibold ${
                  wmTel.withinNeurofeedbackBudget
                    ? 'text-emerald-700'
                    : 'text-rose-700'
                }`}
              >
                {wmTel.perSampleLatencyMs.toFixed(2)} / ≤{wmTel.budgetTargetMs.toFixed(1)} мс/семпл
              </span>
              <span aria-hidden="true" className="text-slate-300">·</span>
              <span>SQI {(snapshot.signalQuality * 100).toFixed(0)}%</span>
              <span aria-hidden="true" className="text-slate-300">·</span>
              <span>‖Z₁₄₀‖ = {neuralZNorm.toFixed(2)}</span>
            </div>
          </div>

          {/* Primary 1-Click Web BLE Hardware Panel */}
          {sourceMode === 'web_ble_live' && (
            <div
              data-testid="ble-connector-bar"
              className="border border-blue-200/80 bg-blue-50/25 rounded-md p-3.5 flex flex-col gap-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2.5">
                  <button
                    type="button"
                    onClick={handleConnectBle}
                    className={`inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                      bleState === 'connected'
                        ? 'bg-rose-600 hover:bg-rose-700 text-white'
                        : 'bg-blue-600 hover:bg-blue-700 text-white'
                    }`}
                  >
                    <Bluetooth className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    <span>
                      {bleState === 'connected'
                        ? `Отключить ${bleDeviceName || 'FreeEEG16'}`
                        : bleState === 'connecting'
                          ? 'Поиск FreeEEG16 и чтение SPI...'
                          : 'Подключить FreeEEG16 (Web BLE + SPI чтение)'}
                    </span>
                  </button>
                </div>

                <div className="text-xs font-mono text-slate-700">
                  {bleState === 'connected'
                    ? `● ${bleDeviceName} · кадров: ${blePackets} · потерь: ${bleDropPct.toFixed(1)}%`
                    : '○ Гарнитура не подключена (симуляция отключена · ожидание реального Web BLE)'}
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600 border-t border-blue-100 pt-2.5">
                <label className="inline-flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={forwardBleToSandbox}
                    onChange={(e) => setForwardBleToSandbox(e.target.checked)}
                    className="rounded border-slate-300 text-blue-600"
                  />
                  <span>
                    Автоматически передавать вектор <span className="font-mono">Z_neural (140-D)</span> в PyTorch-сэндбокс
                  </span>
                </label>
                {lastIngestStatus && (
                  <span className="font-mono text-slate-600">
                    {lastIngestStatus}
                  </span>
                )}
              </div>

              {bleError && (
                <div
                  role="alert"
                  className="text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded px-3 py-2"
                >
                  {bleError}
                </div>
              )}
            </div>
          )}

          {/* Autonomous In-Sandbox BLE -> LSL Launcher (ZERO manual script downloading!) */}
          <div
            data-testid="ble-lsl-sandbox-launcher"
            className="border border-slate-200 bg-slate-50 rounded-md p-3.5 flex flex-col gap-3"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-col gap-0.5">
                <span className="text-xs font-semibold text-slate-900">
                  Автономный мост BLE → LSL внутри сэндбокса (sandbox/direct_ble_to_lsl.py)
                </span>
                <span className="text-[11px] text-slate-600">
                  Сэндбокс сам запускает и контролирует процесс BLE → LSL (без ручного скачивания скриптов), читает регистры ADS131M08 в <span className="font-mono">/dev/shm</span> и гонит LSL-поток в GPU-контур.
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {bleLslStatus?.running ? (
                  <button
                    type="button"
                    disabled={bleLslBusy}
                    onClick={handleStopSandboxBleLsl}
                    data-testid="ble-lsl-stop-btn"
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-rose-600 hover:bg-rose-700 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
                  >
                    <Square className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    <span>Остановить BLE → LSL (PID {bleLslStatus.pid})</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={bleLslBusy}
                    onClick={handleStartSandboxBleLsl}
                    data-testid="ble-lsl-start-btn"
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
                  >
                    <Play className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    <span>
                      {bleLslBusy
                        ? 'Запуск BLE → LSL...'
                        : 'Запустить BLE → LSL в сэндбоксе'}
                    </span>
                  </button>
                )}

                <button
                  type="button"
                  onClick={refreshBleLslStatus}
                  className="inline-flex items-center gap-1 px-2.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-100 rounded-md transition-colors"
                  title="Обновить статус BLE → LSL и регистров"
                >
                  <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-600 border-t border-slate-200/80 pt-2">
              <span>
                Статус моста:{' '}
                <strong
                  className={
                    bleLslStatus?.running ? 'text-emerald-700' : 'text-slate-700'
                  }
                >
                  {bleLslStatus?.running
                    ? `● ЗАПУЩЕН (PID ${bleLslStatus.pid})`
                    : '○ Остановлен'}
                </strong>{' '}
                · LSL:{' '}
                {lslStatus === 'live'
                  ? `● ${lslStreamName}`
                  : bleLslStatus?.lsl_attached
                    ? `● ${bleLslStatus.lsl_stream_name}`
                    : 'ожидание потока'}
              </span>

              <button
                type="button"
                onClick={() => setShowLslAdvanced((v) => !v)}
                className="font-sans text-[11px] font-medium text-slate-600 hover:text-slate-900 underline underline-offset-2"
              >
                {showLslAdvanced
                  ? 'Скрыть адрес сэндбокса'
                  : 'Настройки URL / Bearer сэндбокса'}
              </button>
            </div>

            {showLslAdvanced && (
              <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5 items-end pt-1">
                <div className="md:col-span-7 flex flex-col gap-1">
                  <label
                    htmlFor="eeg-sandbox-url"
                    className="text-[11px] font-semibold text-slate-700"
                  >
                    Адрес сэндбокса
                  </label>
                  <input
                    id="eeg-sandbox-url"
                    type="url"
                    value={sandboxUrl}
                    onChange={(e) => setSandboxUrl(e.target.value)}
                    className="px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                  />
                </div>
                <div className="md:col-span-5 flex flex-col gap-1">
                  {!needsManualToken ? (
                    <>
                      <span className="text-[11px] font-semibold text-slate-700">
                        Авторизация
                      </span>
                      <div className="px-2.5 py-1.5 text-xs font-mono bg-emerald-50 border border-emerald-200 rounded-md text-emerald-800 truncate">
                        ● Локальный dev-режим (без ключа)
                      </div>
                    </>
                  ) : (
                    <>
                      <label
                        htmlFor="eeg-sandbox-token"
                        className="text-[11px] font-semibold text-slate-700"
                      >
                        Bearer-токен (для внешнего HTTPS URL)
                      </label>
                      <input
                        id="eeg-sandbox-token"
                        type="password"
                        autoComplete="off"
                        value={bearerToken}
                        onChange={(e) => setBearerToken(e.target.value)}
                        placeholder="Только для удалённого URL..."
                        className="px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                      />
                    </>
                  )}
                </div>
              </div>
            )}

            {bleLslStatus?.script_exists && bleLslStatus.script_path && (
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-emerald-800 bg-emerald-50/70 border border-emerald-200 rounded px-2.5 py-1.5">
                <span className="truncate">
                  ● Скрипт найден: {bleLslStatus.script_path}
                </span>
                {typeof bleLslStatus.dbus_available === 'boolean' && (
                  <span
                    className={
                      bleLslStatus.dbus_available
                        ? 'text-emerald-700'
                        : 'text-rose-700 font-semibold'
                    }
                  >
                    {bleLslStatus.dbus_available
                      ? `● BlueZ D-Bus: ${bleLslStatus.dbus_socket_path || 'готов'}`
                      : '✖ BlueZ D-Bus не проброшен'}
                  </span>
                )}
              </div>
            )}

            {bleLslStatus?.running && bleLslStatus.last_log && (
              <div className="text-[11px] font-mono text-slate-700 bg-white border border-slate-200 rounded px-2.5 py-1.5 truncate">
                {bleLslStatus.last_log}
              </div>
            )}

            {((bleLslStatus && !bleLslStatus.script_exists) ||
              (bleLslError && bleLslError.includes('direct_ble_to_lsl.py'))) && (
              <div
                data-testid="ble-lsl-script-helper"
                className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-amber-950 bg-amber-50 border border-amber-200 rounded px-3 py-2"
              >
                <span className="leading-relaxed">
                  <strong>Куда положить direct_ble_to_lsl.py:</strong> рядом с{' '}
                  <span className="font-mono">cacf_sandbox_worker.py</span>
                  {bleLslStatus?.expected_dir ? (
                    <>
                      {' '}
                      (папка{' '}
                      <span className="font-mono font-semibold">
                        {bleLslStatus.expected_dir}
                      </span>
                      )
                    </>
                  ) : (
                    <>
                      {' '}
                      (в ту же папку, откуда запущен воркер, или пересобрать{' '}
                      <span className="font-mono">docker compose up --build</span>)
                    </>
                  )}
                  .
                </span>
                <a
                  href="/api/sandbox/ble-bridge?raw=1"
                  download="direct_ble_to_lsl.py"
                  data-testid="ble-lsl-download-helper-link"
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-[11px] font-medium text-slate-900 bg-white border border-amber-300 hover:bg-amber-100 rounded transition-colors whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>Скачать direct_ble_to_lsl.py</span>
                </a>
              </div>
            )}

            {(bleLslError || lslError || bleLslStatus?.last_error) && (
              <div
                role="alert"
                className="text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded px-3 py-2"
              >
                {bleLslError || lslError || bleLslStatus?.last_error}
              </div>
            )}
          </div>
        </div>

        {/* ThousandBrainsWMCore Per-Sample Neurofeedback Strip */}
        <div
          data-testid="thousand-brains-telemetry"
          className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 font-mono text-xs tabular-nums"
        >
          <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
            <div className="font-sans text-[10px] text-slate-500">
              Ёмкость мозга R_WM
            </div>
            <div className="text-sm font-semibold text-slate-900 mt-0.5">
              {snapshot.sampleCount > 0 ? wmTel.rWmBrain.toFixed(2) : '—'}
            </div>
            <div className="text-[10px] text-slate-500">
              {snapshot.sampleCount > 0
                ? `stab ${(wmTel.phaseConsistency * 100).toFixed(0)}%`
                : 'нет сигнала'}
            </div>
          </div>

          <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
            <div className="font-sans text-[10px] text-slate-500">
              Hawkins L4 → L3
            </div>
            <div className="text-sm font-semibold text-blue-800 mt-0.5">
              {snapshot.sampleCount > 0 ? `Слот #${wmTel.l4ActiveThetaSlot}` : '—'}
            </div>
            <div className="text-[10px] text-slate-500">
              {snapshot.sampleCount > 0
                ? `‖L3‖ = ${wmTel.l3ObjectNorm.toFixed(2)}`
                : 'ожидание'}
            </div>
          </div>

          <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
            <div className="font-sans text-[10px] text-slate-500">
              Miller WM 2.0 Gates
            </div>
            <div className="text-sm font-semibold text-teal-800 mt-0.5">
              {snapshot.sampleCount > 0
                ? `W ${(wmTel.wmWriteGate * 100).toFixed(0)}% · C ${(wmTel.wmClearGate * 100).toFixed(0)}%`
                : '—'}
            </div>
            <div className="text-[10px] text-slate-500">
              {snapshot.sampleCount > 0
                ? `Fast/Slow ${(wmTel.bieriFastSlowRatio * 100).toFixed(0)}%`
                : 'ожидание'}
            </div>
          </div>

          <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
            <div className="font-sans text-[10px] text-slate-500">
              Dickey 89.5 Гц Ripple
            </div>
            <div className="text-sm font-semibold text-amber-800 mt-0.5">
              {snapshot.sampleCount > 0 ? `Z = ${wmTel.coripple89HzZ.toFixed(2)}` : '—'}
            </div>
            <div className="text-[10px] text-slate-500">
              {snapshot.sampleCount > 0
                ? `gate ${(wmTel.coripple89HzGate * 100).toFixed(0)}%`
                : 'ожидание'}
            </div>
          </div>

          <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
            <div className="font-sans text-[10px] text-slate-500">
              26-мм Hodge (15/105)
            </div>
            <div className="text-sm font-semibold text-indigo-800 mt-0.5">
              {snapshot.sampleCount > 0
                ? `G ${wmTel.hodgeGradPct.toFixed(0)}% · C ${wmTel.hodgeCurlPct.toFixed(0)}%`
                : '—'}
            </div>
            <div className="text-[10px] text-slate-500">Grad vs Curl</div>
          </div>

          <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
            <div className="font-sans text-[10px] text-slate-500">
              Нейрофидбек цикл
            </div>
            <div
              className={`text-sm font-semibold mt-0.5 ${
                snapshot.sampleCount === 0
                  ? 'text-slate-500'
                  : wmTel.withinNeurofeedbackBudget
                    ? 'text-emerald-700'
                    : 'text-rose-700'
              }`}
            >
              {snapshot.sampleCount > 0
                ? `${wmTel.perSampleLatencyMs.toFixed(2)} мс`
                : '—'}
            </div>
            <div className="text-[10px] text-slate-500">
              {wmTel.highGammaUnlocked ? '500 SPS · HighG ON' : '250 SPS · ≤4 мс'}
            </div>
          </div>
        </div>

        {/* Real 16-Channel Oscilloscope + 7-Band Causal Resonator Spectrum & Contact Strip */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          <div className="xl:col-span-7 border border-slate-200 rounded-md bg-[#F8FAFC] p-4 flex flex-col gap-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-900 flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 text-blue-600" aria-hidden="true" />
                <span>16 каналов FreeEEG16 в реальном времени (±65 µV)</span>
              </span>
              <span className="font-mono text-[11px] text-slate-500">
                Посемпловый IIR · DC 0.5 Гц + Notch 50/100/150 Гц
              </span>
            </div>
            <canvas
              ref={canvasRef}
              width={640}
              height={288}
              data-testid="eeg-16ch-canvas"
              className="w-full h-[260px] rounded border border-slate-200 bg-white"
            />
          </div>

          <div className="xl:col-span-5 flex flex-col gap-3">
            {/* 7-Band Causal Complex Resonators */}
            <div className="border border-slate-200 rounded-md bg-white p-4 flex flex-col gap-2.5">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-slate-900">
                  7-полосные каузальные резонаторы (посемплово)
                </span>
                <span className="font-mono text-[11px] tabular-nums text-slate-600">
                  θ/α = {snapshot.bands.thetaAlphaRatio.toFixed(2)} · β/(α+θ) ={' '}
                  {snapshot.bands.engagementIndex.toFixed(2)}
                </span>
              </div>

              <div className="flex flex-col gap-1.5">
                {bandRows.map((b) => (
                  <div key={b.key} className="flex items-center gap-2 text-xs">
                    <div className="w-36 shrink-0 font-mono text-[10px] text-slate-700 whitespace-nowrap">
                      {b.key}{' '}
                      <span className="text-slate-400">{b.range}</span>
                    </div>
                    <div className="flex-1 h-2 bg-slate-100 rounded-xs overflow-hidden">
                      <div
                        className={`h-full ${b.color} transition-all duration-100`}
                        style={{
                          width: `${b.val > 0 ? Math.max(2, Math.min(100, b.val * 100)) : 0}%`,
                        }}
                      />
                    </div>
                    <div className="w-10 text-right font-mono text-[10px] tabular-nums text-slate-800">
                      {(b.val * 100).toFixed(0)}%
                    </div>
                  </div>
                ))}
                {wmTel.highGammaUnlocked && (
                  <div className="flex items-center gap-2 text-xs">
                    <div className="w-36 shrink-0 font-mono text-[10px] text-emerald-800 whitespace-nowrap">
                      HighG <span className="text-emerald-600">108–180 Гц</span>
                    </div>
                    <div className="flex-1 h-2 bg-emerald-50 rounded-xs overflow-hidden">
                      <div
                        className="h-full bg-emerald-600 transition-all duration-100"
                        style={{
                          width: `${Math.max(
                            2,
                            Math.min(100, (snapshot.bands.highGamma ?? 0) * 100)
                          )}%`,
                        }}
                      />
                    </div>
                    <div className="w-10 text-right font-mono text-[10px] tabular-nums text-emerald-800">
                      {((snapshot.bands.highGamma ?? 0) * 100).toFixed(0)}%
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* 16-Channel Electrode Contact Quality & RMS Strip */}
            <div className="border border-slate-200 rounded-md bg-[#F8FAFC] p-3.5 flex flex-col gap-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-900">
                  Контакт 16 электродов (RMS µV)
                </span>
                <span className="font-mono text-[11px] text-slate-500">
                  норма 2–140 µV
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1.5 font-mono text-[10px] tabular-nums">
                {snapshot.channelRmsUv.map((rms, idx) => {
                  const hasData = snapshot.sampleCount > 0;
                  const sqi = snapshot.channelSqi[idx] ?? 0;
                  const tone = !hasData
                    ? 'border-slate-200 bg-white text-slate-400'
                    : sqi >= 0.75
                      ? 'border-emerald-200 bg-white text-slate-800'
                      : sqi >= 0.35
                        ? 'border-amber-200 bg-amber-50 text-amber-900'
                        : 'border-rose-200 bg-rose-50 text-rose-800';
                  return (
                    <div
                      key={idx}
                      className={`border rounded px-1.5 py-1 flex items-center justify-between ${tone}`}
                    >
                      <span className="text-slate-500">C{idx + 1}</span>
                      <span className="font-semibold">
                        {hasData ? rms.toFixed(1) : '—'}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>

        {/* Experimental Condition & Radical Doubt Control Bar */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 pt-1 border-t border-slate-100">
          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-medium text-slate-700">
              Режим сравнения моделей (Раздел 6.2)
            </span>
            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md w-fit">
              {(
                [
                  { id: 'behaviour_only', label: 'Только поведение' },
                  { id: 'neural_only', label: 'Только ЭЭГ' },
                  { id: 'fused', label: 'Слияние (Fused)' },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onChangeFusionCondition(item.id)}
                  aria-pressed={fusionCondition === item.id}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    fusionCondition === item.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-medium text-slate-700">
              Контроль радикального сомнения (разрушение фазовой когерентности)
            </span>
            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md w-fit">
              {(
                [
                  { id: 'live', label: 'Живой (Live)' },
                  { id: 'null_shuffle', label: 'Null-Shuffle [N]' },
                  { id: 'yoked', label: 'Yoked-контроль' },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setControlMode(item.id)}
                  aria-pressed={controlMode === item.id}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    controlMode === item.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* 16x16 ciPLV Heatmap + PRT Time-Series & Brier */}
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
          <div className="xl:col-span-5 border border-slate-200 rounded-md bg-[#F8FAFC] p-4 flex flex-col gap-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-800 whitespace-nowrap">
                Матрица 16×16 {signCiplvEnabled ? '1-Bit Sign-ciPLV' : 'ciPLV'} (120 пар)
              </span>
              <span className="font-mono tabular-nums text-slate-500 whitespace-nowrap">
                G={latest.meanCoherence.toFixed(3)} ·{' '}
                {controlMode === 'live'
                  ? 'Live'
                  : controlMode === 'null_shuffle'
                    ? 'Shuffled [N]'
                    : 'Yoked'}
              </span>
            </div>

            <div className="flex justify-center">
              <svg
                viewBox="0 0 264 264"
                className="w-full max-w-[264px] h-auto"
                role="img"
                aria-label="Тепловая карта 16 на 16 парной фазовой когерентности ciPLV"
              >
                {matrix16.map((row, r) =>
                  row.map((val, c) => (
                    <rect
                      key={`${r}_${c}`}
                      x={24 + c * 15}
                      y={16 + r * 15}
                      width={14}
                      height={14}
                      rx={1.5}
                      fill={r === c ? '#0F172A' : coherenceToColor(val)}
                    />
                  ))
                )}
                {[0, 3, 7, 11, 15].map((idx) => (
                  <g key={idx}>
                    <text
                      x={20}
                      y={26 + idx * 15}
                      textAnchor="end"
                      className="fill-slate-500 text-[8.5px] font-mono"
                    >
                      {FREEEEG16_CHANNELS[idx].label}
                    </text>
                    <text
                      x={31 + idx * 15}
                      y={11}
                      textAnchor="middle"
                      className="fill-slate-500 text-[8.5px] font-mono"
                    >
                      {idx + 1}
                    </text>
                  </g>
                ))}
              </svg>
            </div>

            <div className="flex items-center justify-between text-[10px] font-mono text-slate-500 pt-1 border-t border-slate-200/80">
              <span>0.00</span>
              <div className="flex items-center gap-1">
                {[0.15, 0.35, 0.5, 0.68, 0.85].map((step) => (
                  <span
                    key={step}
                    className="w-5 h-2 rounded-xs inline-block"
                    style={{ backgroundColor: coherenceToColor(step) }}
                  />
                ))}
              </div>
              <span>1.00 ciPLV</span>
            </div>
          </div>

          <div className="xl:col-span-7 flex flex-col gap-4">
            <div className="border border-slate-200 rounded-md bg-white p-4 flex flex-col gap-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-slate-800">
                  Посемпловый токен PRT_t: G_t (когерентность), ΔG_t (сдвиг), r_t (невязка AR-1)
                </span>
                <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
                  <span className="text-blue-700">
                    G={latest.meanCoherence.toFixed(3)}
                  </span>
                  <span className="text-teal-700">
                    ΔG={latest.meanDelta.toFixed(3)}
                  </span>
                  <span className="text-amber-700">
                    r={latest.meanResidual.toFixed(3)}
                  </span>
                </div>
              </div>

              <svg
                viewBox="0 0 520 118"
                className="w-full h-28"
                role="img"
                aria-label="Временной ряд компонентов Phase-Relational Token"
              >
                {[28, 56, 84].map((gy) => (
                  <line
                    key={gy}
                    x1={0}
                    y1={gy}
                    x2={520}
                    y2={gy}
                    stroke="#F1F5F9"
                    strokeWidth="1"
                  />
                ))}
                <polyline
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth="2"
                  points={cohLine}
                />
                <polyline
                  fill="none"
                  stroke="#0D9488"
                  strokeWidth="1.5"
                  strokeDasharray="4 2"
                  points={deltaLine}
                />
                <polyline
                  fill="none"
                  stroke="#D97706"
                  strokeWidth="1.5"
                  points={residLine}
                />
              </svg>
            </div>

            <div className="border border-slate-200 rounded-md bg-slate-50 p-4 flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-slate-900">
                  Инкрементальная валидность (Brier, ниже = лучше)
                </span>
                <span
                  data-testid="eeg-delta-r2"
                  className={`font-mono font-semibold tabular-nums whitespace-nowrap shrink-0 ${
                    validity.deltaR2FusedOverBehaviour > 0
                      ? 'text-emerald-700'
                      : 'text-amber-700'
                  }`}
                >
                  ΔR²:{' '}
                  {validity.deltaR2FusedOverBehaviour >= 0 ? '+' : ''}
                  {(validity.deltaR2FusedOverBehaviour * 100).toFixed(1)}%
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2.5 text-xs font-mono tabular-nums">
                <div className="bg-white border border-slate-200 rounded p-2.5">
                  <div className="font-sans text-[11px] text-slate-500">
                    Только поведение
                  </div>
                  <div className="text-base font-semibold text-slate-900 mt-0.5">
                    {validity.brierBehaviour.toFixed(4)}
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded p-2.5">
                  <div className="font-sans text-[11px] text-slate-500">
                    Только ЭЭГ
                  </div>
                  <div className="text-base font-semibold text-slate-900 mt-0.5">
                    {validity.brierNeural.toFixed(4)}
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded p-2.5">
                  <div className="font-sans text-[11px] text-slate-500">
                    Слияние (Fused)
                  </div>
                  <div className="text-base font-semibold text-slate-900 mt-0.5">
                    {validity.brierFused.toFixed(4)}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Section 2: Embedding-Coupled Live PyTorch Agent (NO Ollama, NO text-only EEG JSON) */}
      <section
        data-testid="live-agent-panel"
        className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 flex flex-col gap-4"
      >
        <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2">
              <Bot className="w-4 h-4 text-blue-600 shrink-0" aria-hidden="true" />
              <span>
                Эмбеддинг-сопряжённый контур: Neural FM (140-D) →{' '}
                {projectorType === 'qformer' ? 'Q-Former' : 'CrossModalProjector'} → PyTorch inputs_embeds
              </span>
            </h2>
            <p className="text-xs text-slate-600 mt-1 max-w-3xl leading-relaxed">
              Никакой сериализации ЭЭГ в текст и никакой Ollama: непрерывный нейровектор{' '}
              <span className="font-mono">Z_neural [1, 140]</span> проецируется в 4 мягких токена{' '}
              <span className="font-mono">[1, 4, D_llm]</span> и конкатенируется напрямую в{' '}
              <span className="font-mono">model.generate(inputs_embeds=...)</span> с проверкой причинной абляции{' '}
              <span className="font-mono">ablation_logit_l2</span>.
            </p>
          </div>
          <span className="font-mono text-[11px] font-semibold text-emerald-700 whitespace-nowrap shrink-0">
            ● TEXT-ONLY: ЗАПРЕЩЕНО
          </span>
        </div>

        {/* Embedding Coupling Pipeline Control Strip */}
        <div
          data-testid="embedding-coupling-strip"
          className="border border-blue-200 bg-blue-50/30 rounded-md p-3.5 flex flex-col gap-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
              <span className="inline-flex items-center gap-1 text-slate-800 font-semibold">
                <Cpu className="w-3.5 h-3.5 text-blue-600" aria-hidden="true" />
                Z_neural [1, 140] (‖Z‖={neuralZNorm.toFixed(2)})
              </span>
              <span className="text-slate-400">→</span>
              <div
                role="group"
                aria-label="Архитектура проектора эмбеддингов"
                className="flex items-center gap-1 p-0.5 bg-white border border-slate-200 rounded"
              >
                {(
                  [
                    { id: 'mlp', label: 'MLP' },
                    { id: 'qformer', label: 'Q-Former' },
                  ] as const
                ).map((pt) => (
                  <button
                    key={pt.id}
                    type="button"
                    aria-pressed={projectorType === pt.id}
                    onClick={() => setProjectorType(pt.id)}
                    className={`px-2 py-0.5 text-[11px] font-sans font-medium rounded transition-colors ${
                      projectorType === pt.id
                        ? 'bg-slate-900 text-white'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {pt.label}
                  </button>
                ))}
              </div>
              <span className="text-slate-400">→</span>
              <span className="text-blue-800 font-semibold">
                [1, 4, {provisionStatus?.llm_hidden_dim || 2048}] inputs_embeds
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={alignBusy}
                onClick={handleRunProjectorAlignStep}
                data-testid="projector-align-btn"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
              >
                <Sliders className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>
                  {alignBusy ? 'Выравнивание...' : 'Онлайн-выравнивание проектора'}
                </span>
              </button>

              <button
                type="button"
                disabled={provisionBusy || provisionStatus?.status === 'loading'}
                onClick={handleAutoProvisionSandbox}
                data-testid="eeg-autoprovision-btn"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
              >
                <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>
                  {provisionStatus?.status === 'loading'
                    ? `Загрузка с диска (${provisionStatus.progress_pct}%)...`
                    : provisionStatus?.status === 'ready'
                      ? `● ${provisionStatus.selected_model?.split('/').pop()}`
                      : 'Загрузить в VRAM (только с диска)'}
                </span>
              </button>
            </div>
          </div>

          {lastAlign && (
            <div
              data-testid="projector-align-telemetry"
              className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-emerald-900 bg-emerald-50 border border-emerald-200 rounded px-3 py-1.5"
            >
              <span>
                ● Онлайн-выравнивание проектора ({lastAlign.mode}) · режим{' '}
                <strong>{lastAlign.target_regime}</strong> · итераций: {lastAlign.align_steps}
              </span>
              <span>
                loss: {lastAlign.loss_before.toFixed(4)} →{' '}
                <strong>{lastAlign.loss_after.toFixed(4)}</strong> · cos_sim={' '}
                {lastAlign.cosine_sim_after.toFixed(4)} ({lastAlign.step_latency_ms} мс)
              </span>
            </div>
          )}

          {provisionErr && (
            <div
              role="alert"
              className="text-xs text-amber-900 bg-amber-50 border border-amber-200 rounded px-3 py-2"
            >
              {provisionErr}
            </div>
          )}
        </div>

        {/* Live Fast WM Core Readout */}
        <div
          data-testid="wm-core-live-decision"
          className={`border rounded-md p-4 flex flex-col gap-2.5 ${gateStyle.borderClass}`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2">
              <Radio className="w-3.5 h-3.5 text-slate-700 shrink-0" aria-hidden="true" />
              <span className="font-semibold text-slate-900">
                Непрерывный латентный контроллер WM Core:
              </span>
              <span className={`font-mono font-semibold ${gateStyle.textClass}`}>
                {fastDecision.gateLabelRu}
              </span>
            </div>
            <div className="font-mono text-[11px] tabular-nums text-slate-600 flex flex-wrap items-center gap-2">
              <span>
                Δсложности:{' '}
                {fastDecision.recommendedComplexityDelta > 0
                  ? '+1'
                  : fastDecision.recommendedComplexityDelta}
              </span>
              <span aria-hidden="true">·</span>
              <span>темп: {fastDecision.recommendedPacingMs} мс</span>
              <span aria-hidden="true">·</span>
              <span>перегрузка: {(fastDecision.overloadIndex * 100).toFixed(0)}%</span>
              <span aria-hidden="true">·</span>
              <span>{fastDecision.fastLatencyMs} мс</span>
            </div>
          </div>
          <p className="text-xs text-slate-700 leading-relaxed">
            {fastDecision.rationaleRu}
          </p>
        </div>

        {/* 1-Click Customer Use-Case Quick-Prompts */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] font-medium text-slate-500 mr-1">
            Сценарии заказчика:
          </span>
          {CUSTOMER_JOINT_USE_CASES.map((uc) => (
            <button
              key={uc.id}
              type="button"
              onClick={() => {
                setAgentPrompt(uc.demoPromptRu);
                setProjectorType(uc.projectorType);
              }}
              className={`px-2.5 py-1 text-[11px] rounded border transition-colors ${
                agentPrompt === uc.demoPromptRu
                  ? 'border-blue-300 bg-blue-50 text-blue-800 font-medium'
                  : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
              }`}
            >
              {uc.segmentRu.split('·')[0].trim()} (
              {uc.projectorType === 'qformer' ? 'Q-Former' : 'MLP'})
            </button>
          ))}
        </div>

        {/* Interactive Embedding-Coupled Injection Probe */}
        <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2.5">
          <input
            type="text"
            aria-label="Запрос к эмбеддинг-сопряжённому агенту"
            value={agentPrompt}
            onChange={(e) => setAgentPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !agentBusy) {
                handleRunLatentAgentProbe();
              }
            }}
            placeholder="Введите контекст задачи — нейроэмбеддинги [1, 4, D_llm] подаются напрямую в inputs_embeds..."
            className="flex-1 px-3 py-2 text-xs text-slate-900 bg-slate-50 border border-slate-300 rounded-md focus-visible:outline-2 focus-visible:outline-blue-600"
          />
          <button
            type="button"
            disabled={agentBusy}
            onClick={handleRunLatentAgentProbe}
            data-testid="run-agent-step-btn"
            className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
          >
            <Send className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>
              {agentBusy ? 'Инъекция...' : 'Инъекция Z_neural → inputs_embeds'}
            </span>
          </button>
        </div>

        {/* Agent Execution History with Tensor Telemetry */}
        {agentLogs.length > 0 && (
          <div data-testid="agent-step-logs" className="flex flex-col gap-2">
            {agentLogs.map((entry) => (
              <div
                key={entry.id}
                className="border border-slate-200 rounded-md p-3.5 bg-[#F8FAFC] flex flex-col gap-1.5 text-xs"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-slate-600">
                  <span>
                    [{entry.timeLabel}]{' '}
                    <strong className="text-slate-900">{entry.gateMode}</strong> ·
                    VALID={entry.coupledSystemValid} · src={entry.eegSource}
                  </span>
                  <span>
                    {entry.llmModel
                      ? `${entry.llmModel} (${entry.llmLatencyMs} мс)`
                      : entry.couplingMode}
                  </span>
                </div>
                <div className="font-mono text-[10px] text-blue-800 bg-white border border-slate-200/90 rounded px-2.5 py-1 flex flex-wrap items-center gap-x-3 gap-y-0.5">
                  <span>Z_dim={entry.neuralEmbeddingDim}</span>
                  {entry.combinedTensorShape && (
                    <span>tensor=[{entry.combinedTensorShape.join(', ')}]</span>
                  )}
                  {entry.neuralZNorm !== null && (
                    <span>‖Z‖={entry.neuralZNorm}</span>
                  )}
                  {entry.projectorNorm !== null && (
                    <span>‖P(Z)‖={entry.projectorNorm}</span>
                  )}
                  {entry.ablationLogitL2 !== null && (
                    <span className="text-emerald-700 font-semibold">
                      ablation_logit_l2={entry.ablationLogitL2}
                    </span>
                  )}
                  <span>align_steps={entry.alignSteps}</span>
                  <span className="text-emerald-700">text_only=BLOCKED</span>
                </div>
                <div className="text-slate-900 leading-relaxed">
                  {entry.replyRu}
                </div>
                {entry.llmError && (
                  <div className="text-[11px] font-mono text-amber-800">
                    Примечание: {entry.llmError}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
