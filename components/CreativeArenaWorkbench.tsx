'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  Camera,
  CameraOff,
  Cpu,
  Layers,
  Pause,
  Play,
  ShieldCheck,
  Shuffle,
  Sliders,
  Volume2,
  VolumeX,
  Zap,
} from 'lucide-react';
import type { WMState } from '@/lib/wm-types';
import { NEURAL_FM_REGISTRY } from '@/lib/model-hub';
import {
  ALL_CONNECTOR_MODES,
  ArenaWorldState,
  CHOREO_IMPULSE_PRESETS,
  ConnectorModeId,
  DancerKinematics,
  MusicalScaleId,
  NeuralLiveFeatures,
  buildConditionsOfUtterancePacket,
  createInitialArenaWorldState,
  getConnectorModeById,
} from '@/lib/creative-arena';
import {
  FREEEEG_DEFAULT_SRATE,
  generateSyntheticCalibrationBatch,
  RealTimeEegDsp,
  ThousandBrainsSampleTelemetry,
} from '@/lib/freeeeg-ble';
import {
  CandidateTokenLogit,
  ContinuousCoThinkEngine,
  CoThinkTokenStep,
  MergingRegime,
  probeMergingBoundaryCurve,
} from '@/lib/cothink-engine';
import { callSandboxEndpoint, validateSandboxUrl } from '@/lib/sandbox-bridge';
import RiemannianMeaningPanel from './RiemannianMeaningPanel';

interface CreativeArenaWorkbenchProps {
  wmState: WMState;
  sandboxUrl: string;
  sandboxBearerToken: string;
  onNavigateTab: (tab: 'hub' | 'arena' | 'eeg' | 'tasks' | 'dag' | 'matrix') => void;
}

const SCALE_SEMITONES: Record<MusicalScaleId, number[]> = {
  lydian: [0, 2, 4, 6, 7, 9, 11, 12, 14, 18],
  dorian: [0, 2, 3, 5, 7, 9, 10, 12, 14, 17],
  phrygian: [0, 1, 3, 5, 7, 8, 10, 12, 13, 15],
  pentatonic_minor: [0, 3, 5, 7, 10, 12, 15, 17, 19, 22],
  whole_tone: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18],
};

const ARENA_NEURAL_FM_IDS = [
  'ubm_meta',
  'reve_base',
  'cbramod',
  'neurolm_base',
  'labram_base',
  'eegpt_large',
  'prt_wm_core',
];

function regimeBadgeMeta(regime: MergingRegime) {
  if (regime === 'INDEPENDENT_LLM') {
    return {
      labelRu: 'INDEPENDENT_LLM (мозг не вмешивается)',
      className: 'border-slate-300 bg-slate-100 text-slate-800',
    };
  }
  if (regime === 'OVER_MERGED_COLLAPSE') {
    return {
      labelRu: 'OVER_MERGED_COLLAPSE (граница адекватности нарушена)',
      className: 'border-rose-300 bg-rose-50 text-rose-800',
    };
  }
  return {
    labelRu: 'CO_THINKING_SWEET_SPOT (адекватное со-мышление)',
    className: 'border-emerald-300 bg-emerald-50 text-emerald-800',
  };
}

function createInitialPerSampleSeed(wmState: WMState) {
  const dsp = new RealTimeEegDsp(256, FREEEEG_DEFAULT_SRATE);
  const batch = generateSyntheticCalibrationBatch({
    startSampleIndex: 0,
    count: 96,
    sampleRateHz: FREEEEG_DEFAULT_SRATE,
    wmCapacityR: wmState.effectiveCapacityR,
    complexityC: wmState.environmentComplexityC,
  });
  for (let i = 0; i < batch.length; i++) {
    dsp.stepSample(batch[i], Date.now());
  }
  const snap = dsp.computeSnapshot({
    source: 'synthetic_test',
    controlMode: 'live',
  });
  const cothink = new ContinuousCoThinkEngine();
  const initialCandidates = cothink.previewLiveLogits({
    wm: snap.wmTelemetry,
    stochasticS: 0.05,
    mergeRadiusAlpha: 0.65,
    nullShuffleActive: false,
  });
  const firstToken = cothink.emitToken({
    wm: snap.wmTelemetry,
    stochasticS: 0.05,
    mergeRadiusAlpha: 0.65,
    nullShuffleActive: false,
    timestampMs: 0,
  });
  return { dsp, snap, cothink, initialCandidates, firstToken };
}

export default function CreativeArenaWorkbench({
  wmState,
  sandboxUrl,
  sandboxBearerToken,
  onNavigateTab,
}: CreativeArenaWorkbenchProps) {
  const [selectedNeuralFmId, setSelectedNeuralFmId] = useState<string>('ubm_meta');
  const [connectorId, setConnectorId] = useState<ConnectorModeId>('ubm_multispace_native');
  const [wmCorePluginEnabled, setWmCorePluginEnabled] = useState<boolean>(true);
  const [world, setWorld] = useState<ArenaWorldState>(() => createInitialArenaWorldState());
  const [kinematics, setKinematics] = useState<DancerKinematics>(
    CHOREO_IMPULSE_PRESETS[0].kinematics
  );
  const [creativeImpulse, setCreativeImpulse] = useState<string>(
    CHOREO_IMPULSE_PRESETS[0].impulseRu
  );

  // Continuous Real-Time Stream Controls (Strict ban on simulation autostart — user starts explicitly)
  const [streamRunning, setStreamRunning] = useState<boolean>(false);
  const [stochasticS, setStochasticS] = useState<number>(0.05);
  const [mergeAlpha, setMergeAlpha] = useState<number>(0.65);
  const [signCiplv, setSignCiplv] = useState<boolean>(false);
  const [nullShuffle, setNullShuffle] = useState<boolean>(false);
  const [highSps500, setHighSps500] = useState<boolean>(false);

  // Audio & Webcam state
  const [audioEnabled, setAudioEnabled] = useState<boolean>(false);
  const [cameraEnabled, setCameraEnabled] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  // Continuous per-sample WM DSP + Continuous Token-by-Token Co-Thinking Engine
  const initialSeed = useMemo(() => createInitialPerSampleSeed(wmState), []); // eslint-disable-line react-hooks/exhaustive-deps
  const dspRef = useRef<RealTimeEegDsp>(initialSeed.dsp);
  const cothinkRef = useRef<ContinuousCoThinkEngine>(initialSeed.cothink);
  const sampleIdxRef = useRef<number>(96);

  const [wmTelemetry, setWmTelemetry] = useState<ThousandBrainsSampleTelemetry>(
    initialSeed.snap.wmTelemetry
  );
  const [channelRmsUv, setChannelRmsUv] = useState<number[]>(
    initialSeed.snap.channelRmsUv
  );
  const [neuralFeatures, setNeuralFeatures] = useState<NeuralLiveFeatures>(() => ({
    neuralFmId: 'ubm_meta',
    source: 'calibration_preview',
    coupledValid: 0,
    signalQuality: initialSeed.snap.signalQuality,
    meanCoherence: initialSeed.snap.prtFrame.meanCoherence,
    theta: initialSeed.snap.bands.theta,
    alpha: initialSeed.snap.bands.alpha,
    beta: initialSeed.snap.bands.beta,
    gamma: initialSeed.snap.bands.gamma,
    thetaAlphaRatio: initialSeed.snap.bands.thetaAlphaRatio,
    engagementIndex: initialSeed.snap.bands.engagementIndex,
    topPhaseEdges: [
      { pair: 'Fp1–Pz', ciplv: initialSeed.snap.prtFrame.meanCoherence },
      { pair: 'C3–P4', ciplv: initialSeed.snap.prtFrame.meanCoherence },
      { pair: 'F3–O1', ciplv: initialSeed.snap.prtFrame.meanCoherence },
      { pair: 'Cz–T6', ciplv: initialSeed.snap.prtFrame.meanCoherence },
    ],
    zNorm140: 7.4,
  }));

  const [liveCandidates, setLiveCandidates] = useState<CandidateTokenLogit[]>(
    initialSeed.initialCandidates
  );
  const [tokenStream, setTokenStream] = useState<CoThinkTokenStep[]>([
    initialSeed.firstToken,
  ]);
  const [sandboxCoThinkOverride, setSandboxCoThinkOverride] = useState<string | null>(
    null
  );
  const sandboxCoThinkMode =
    sandboxCoThinkOverride ??
    `Локальный WM Gumbel-Merge (${highSps500 ? '500' : '250'} Гц)`;

  // Refs for 60 FPS canvas, audio scheduler, webcam motion, and live sliders
  const stageCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const worldRef = useRef<ArenaWorldState>(world);
  const kinematicsRef = useRef<DancerKinematics>(kinematics);
  const neuralRef = useRef<NeuralLiveFeatures>(neuralFeatures);
  const wmTelRef = useRef<ThousandBrainsSampleTelemetry>(wmTelemetry);
  const wmStateRef = useRef<WMState>(wmState);
  const paramsRef = useRef({
    stochasticS,
    mergeAlpha,
    nullShuffle,
    signCiplv,
    wmCorePluginEnabled,
    selectedNeuralFmId,
  });

  const audioCtxRef = useRef<AudioContext | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const motionCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const prevMotionFrameRef = useRef<Uint8ClampedArray | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    worldRef.current = world;
  }, [world]);
  useEffect(() => {
    kinematicsRef.current = kinematics;
  }, [kinematics]);
  useEffect(() => {
    neuralRef.current = neuralFeatures;
  }, [neuralFeatures]);
  useEffect(() => {
    wmTelRef.current = wmTelemetry;
  }, [wmTelemetry]);
  useEffect(() => {
    wmStateRef.current = wmState;
  }, [wmState]);
  useEffect(() => {
    paramsRef.current = {
      stochasticS,
      mergeAlpha,
      nullShuffle,
      signCiplv,
      wmCorePluginEnabled,
      selectedNeuralFmId,
    };
  }, [
    stochasticS,
    mergeAlpha,
    nullShuffle,
    signCiplv,
    wmCorePluginEnabled,
    selectedNeuralFmId,
  ]);

  useEffect(() => {
    dspRef.current.setSignMatrixCiplv(signCiplv);
  }, [signCiplv]);

  useEffect(() => {
    dspRef.current.setSampleRate(highSps500 ? 500 : 250);
  }, [highSps500]);

  const activeConnector = useMemo(() => getConnectorModeById(connectorId), [connectorId]);

  const availableNeuralFms = useMemo(
    () => NEURAL_FM_REGISTRY.filter((n) => ARENA_NEURAL_FM_IDS.includes(n.id)),
    []
  );

  const conditionsPacket = useMemo(
    () =>
      buildConditionsOfUtterancePacket({
        connectorId,
        neural: neuralFeatures,
        kinematics,
        wmState,
        wmCorePluginEnabled,
        creativeImpulse,
      }),
    [connectorId, neuralFeatures, kinematics, wmState, wmCorePluginEnabled, creativeImpulse]
  );

  const frontierCurve = useMemo(
    () => probeMergingBoundaryCurve(wmTelemetry, stochasticS, nullShuffle),
    [wmTelemetry, stochasticS, nullShuffle]
  );

  // --------------------------------------------------------------------------
  // Continuous 250/500 Hz Per-Sample WM Neurofeedback + Real-Time Token Co-Thinking Loop
  // (NEVER turn-based: Pause/Resume only!)
  // --------------------------------------------------------------------------
  useEffect(() => {
    if (!streamRunning) return;

    let raf = 0;
    let lastPerf = performance.now();
    let sampleAccum = 0;
    let lastLogitUiMs = 0;
    let lastTokenEmitMs = 0;

    const tick = (nowPerf: number) => {
      const dtSec = Math.min(0.06, Math.max(0.001, (nowPerf - lastPerf) / 1000));
      lastPerf = nowPerf;
      const p = paramsRef.current;

      // 1. Step every single EEG sample causally at 250 or 500 Hz
      const srate = dspRef.current.sampleRateHz;
      sampleAccum += dtSec * srate;
      const nStep = Math.min(28, Math.floor(sampleAccum));
      if (nStep > 0) {
        sampleAccum -= nStep;
        const batch = generateSyntheticCalibrationBatch({
          startSampleIndex: sampleIdxRef.current,
          count: nStep,
          sampleRateHz: srate,
          wmCapacityR: wmStateRef.current.effectiveCapacityR,
          complexityC: wmStateRef.current.environmentComplexityC,
        });
        sampleIdxRef.current += nStep;
        const nowWall = Date.now();
        for (let i = 0; i < batch.length; i++) {
          dspRef.current.stepSample(batch[i], nowWall);
        }
      }

      // 2. Refresh live Top-8 competing next-token logits & stage telemetry at ~16 Hz
      if (nowPerf - lastLogitUiMs >= 65) {
        lastLogitUiMs = nowPerf;
        const snap = dspRef.current.computeSnapshot({
          source: 'synthetic_test',
          controlMode: p.nullShuffle ? 'null_shuffle' : 'live',
          timestampMs: Date.now(),
        });
        const tel = snap.wmTelemetry;
        setWmTelemetry(tel);
        setChannelRmsUv(snap.channelRmsUv);

        const effectiveAlpha = p.wmCorePluginEnabled ? p.mergeAlpha : 0.0;
        const preview = cothinkRef.current.previewLiveLogits({
          wm: tel,
          stochasticS: p.stochasticS,
          mergeRadiusAlpha: effectiveAlpha,
          nullShuffleActive: p.nullShuffle,
        });
        setLiveCandidates(preview);

        // Update continuous neural features + smoothly steer music/choreo without discrete steps
        const meanCoh = snap.prtFrame.meanCoherence;
        setNeuralFeatures({
          neuralFmId: p.selectedNeuralFmId,
          source: 'calibration_preview',
          coupledValid: 0,
          signalQuality: snap.signalQuality,
          meanCoherence: meanCoh,
          theta: snap.bands.theta,
          alpha: snap.bands.alpha,
          beta: snap.bands.beta,
          gamma: snap.bands.gamma,
          thetaAlphaRatio: snap.bands.thetaAlphaRatio,
          engagementIndex: snap.bands.engagementIndex,
          topPhaseEdges: [
            { pair: 'Fp1–Pz', ciplv: Number(Math.min(0.99, meanCoh + 0.12).toFixed(3)) },
            { pair: 'C3–P4', ciplv: Number(Math.min(0.99, meanCoh + 0.07).toFixed(3)) },
            { pair: 'F3–O1', ciplv: Number(Math.min(0.99, meanCoh + 0.04).toFixed(3)) },
            { pair: 'Cz–T6', ciplv: Number(meanCoh.toFixed(3)) },
          ],
          zNorm140: Number((5.8 + tel.l3ObjectNorm * 1.4).toFixed(2)),
        });

        setWorld((prev) => {
          const formations: ArenaWorldState['choreo']['formation'][] = [
            'duet_orbit',
            'mirror_resonance',
            'spiral_ascension',
            'counterpoint_wave',
            'lake_ceremony',
          ];
          const scales: MusicalScaleId[] = [
            'lydian',
            'dorian',
            'phrygian',
            'pentatonic_minor',
            'whole_tone',
          ];
          const formIdx = Math.floor((tel.l4ActiveThetaSlot / 16) * formations.length) % formations.length;
          const scaleIdx = Math.floor((tel.hodgeCurlPct / 100) * scales.length) % scales.length;
          const nextBpm = Math.max(
            78,
            Math.min(138, Math.round(92 + tel.wmWriteGate * 32 + kinematicsRef.current.tempoEnergy * 14))
          );
          return {
            ...prev,
            music: {
              ...prev.music,
              scale: scales[scaleIdx],
              bpm: nextBpm,
              rootHz: Number((130.81 + snap.bands.alpha * 58).toFixed(2)),
              bassPulse: Number(Math.max(0.25, Math.min(0.95, 0.35 + tel.wmWriteGate * 0.55)).toFixed(2)),
              choirShimmer: Number(Math.max(0.25, Math.min(0.95, 0.3 + meanCoh * 0.65)).toFixed(2)),
              harmonicTension: Number(Math.max(0.15, Math.min(0.9, 0.2 + tel.coripple89HzGate * 0.65)).toFixed(2)),
              polyrhythmRatio: tel.coripple89HzGate > 0.55 ? '5:4' : meanCoh > 0.5 ? '3:2' : '4:3',
              motifTitleRu: `Поток L4#${tel.l4ActiveThetaSlot} · Hodge Curl ${tel.hodgeCurlPct.toFixed(0)}%`,
            },
            choreo: {
              ...prev.choreo,
              formation: formations[formIdx],
              worldTitleRu: 'Непрерывное фазовое поле со-мышления',
              worldAtmosphereRu:
                'Посемпловый 250/500 Гц контур рабочей памяти напрямую управляет фазовым кольцом, 3D-хореографией и токен-за-токеном генерацией.',
              emergentEventRu: `L4 слот #${tel.l4ActiveThetaSlot} · Miller Write ${(tel.wmWriteGate * 100).toFixed(0)}% · Dickey 89.5 Гц Z=${tel.coripple89HzZ.toFixed(2)}`,
              agentProximity: Number(Math.max(0.3, Math.min(0.9, 0.4 + meanCoh * 0.45)).toFixed(2)),
              limbAmplitude: Number(Math.max(0.38, Math.min(0.98, 0.45 + tel.wmWriteGate * 0.48)).toFixed(2)),
              spinVelocity: Number(Math.max(0.35, Math.min(1.4, 0.4 + (tel.hodgeCurlPct / 100) * 0.9)).toFixed(2)),
              ribbonTrails: Number(Math.max(0.35, Math.min(0.98, 0.45 + tel.coripple89HzGate * 0.5)).toFixed(2)),
            },
          };
        });
      }

      // 3. Emit next brain-merged token continuously (~3.2 tokens/sec)
      if (nowPerf - lastTokenEmitMs >= 310) {
        lastTokenEmitMs = nowPerf;
        const tel = wmTelRef.current;
        const effectiveAlpha = p.wmCorePluginEnabled ? p.mergeAlpha : 0.0;
        const nextStep = cothinkRef.current.emitToken({
          wm: tel,
          stochasticS: p.stochasticS,
          mergeRadiusAlpha: effectiveAlpha,
          nullShuffleActive: p.nullShuffle,
          timestampMs: Date.now(),
        });
        setTokenStream((prev) => [...prev.slice(-31), nextStep]);
      }

      raf = window.requestAnimationFrame(tick);
    };

    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  }, [streamRunning]);

  // Optional periodic probe to GPU PyTorch /v1/agent/cothink-token when sandbox is configured
  useEffect(() => {
    if (!streamRunning) return;
    const check = validateSandboxUrl(sandboxUrl);
    const isLocalNoKey =
      sandboxUrl.trim() === 'internal://local-sandbox' ||
      check.normalizedUrl.startsWith('http://localhost') ||
      check.normalizedUrl.startsWith('http://127.0.0.1');
    const hasAuth = isLocalNoKey || sandboxBearerToken.trim().length > 0;
    if (!check.valid || !hasAuth) {
      return;
    }

    let cancelled = false;
    const id = window.setInterval(async () => {
      try {
        const res = await callSandboxEndpoint({
          normalizedBaseUrl: check.normalizedUrl,
          endpoint: '/v1/agent/cothink-token',
          token: isLocalNoKey ? undefined : sandboxBearerToken.trim(),
          payload: {
            stochasticity_s: paramsRef.current.stochasticS,
            merging_alpha: paramsRef.current.wmCorePluginEnabled
              ? paramsRef.current.mergeAlpha
              : 0.0,
            context_text: creativeImpulse,
          },
        });
        if (!cancelled && res.ok) {
          const data = await res.json();
          setSandboxCoThinkOverride(
            data.mode === 'pytorch_live_logits_wm_merge'
              ? `PyTorch Live Logits · ${data.llm_model} (${data.latency_ms} мс)`
              : `Sandbox Latent Bus (${data.latency_ms} мс)`
          );
        }
      } catch {
        // stay on local real-time engine seamlessly
      }
    }, 2500);

    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [streamRunning, sandboxUrl, sandboxBearerToken, creativeImpulse]);

  // --------------------------------------------------------------------------
  // Live WebAudio Generative Duet Synthesizer
  // --------------------------------------------------------------------------
  useEffect(() => {
    if (!audioEnabled) {
      if (audioCtxRef.current && audioCtxRef.current.state === 'running') {
        audioCtxRef.current.suspend().catch(() => {});
      }
      return;
    }

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext })
        .webkitAudioContext;
    if (!AudioCtx) return;

    if (!audioCtxRef.current) {
      audioCtxRef.current = new AudioCtx();
    }
    const ctx = audioCtxRef.current;
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }

    let noteIdx = 0;
    const playPulse = () => {
      if (!audioCtxRef.current || audioCtxRef.current.state !== 'running') return;
      const now = ctx.currentTime;
      const m = worldRef.current.music;
      const n = neuralRef.current;
      const k = kinematicsRef.current;
      const semis = SCALE_SEMITONES[m.scale] ?? SCALE_SEMITONES.lydian;
      const stepSec = 60 / Math.max(68, m.bpm) / 2;

      const polyMod =
        m.polyrhythmRatio === '5:4' ? 5 : m.polyrhythmRatio === '3:2' ? 3 : 4;
      if (noteIdx % polyMod === 0) {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'triangle';
        osc.frequency.setValueAtTime(m.rootHz * 0.5, now);
        gain.gain.setValueAtTime(0.001, now);
        gain.gain.exponentialRampToValueAtTime(0.1 * m.bassPulse, now + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0008, now + stepSec * 1.9);
        osc.connect(gain).connect(ctx.destination);
        osc.start(now);
        osc.stop(now + stepSec * 2.0);
      }

      const idx =
        (noteIdx + Math.floor(k.elevation * 5) + Math.floor(n.meanCoherence * 4)) %
        semis.length;
      const freq = m.rootHz * Math.pow(2, semis[idx] / 12);
      const lead = ctx.createOscillator();
      const filter = ctx.createBiquadFilter();
      const leadGain = ctx.createGain();
      lead.type = m.harmonicTension > 0.6 ? 'sawtooth' : 'sine';
      lead.frequency.setValueAtTime(freq * 2, now);
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(680 + k.tempoEnergy * 1700 + n.gamma * 900, now);
      leadGain.gain.setValueAtTime(0.0008, now);
      leadGain.gain.exponentialRampToValueAtTime(0.05 * (0.4 + k.tempoEnergy * 0.6), now + 0.025);
      leadGain.gain.exponentialRampToValueAtTime(0.0006, now + stepSec * 1.3);
      lead.connect(filter).connect(leadGain).connect(ctx.destination);
      lead.start(now);
      lead.stop(now + stepSec * 1.4);

      noteIdx += 1;
    };

    const intervalMs = Math.max(160, Math.round((60 / Math.max(68, world.music.bpm)) * 500));
    const timer = window.setInterval(playPulse, intervalMs);
    return () => window.clearInterval(timer);
  }, [audioEnabled, world.music.bpm]);

  useEffect(() => {
    return () => {
      if (audioCtxRef.current) {
        audioCtxRef.current.close().catch(() => {});
      }
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((tr) => tr.stop());
      }
    };
  }, []);

  // Optional Webcam Dance Motion Extractor
  const toggleCamera = useCallback(async () => {
    setCameraError(null);
    if (cameraEnabled) {
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((tr) => tr.stop());
        mediaStreamRef.current = null;
      }
      prevMotionFrameRef.current = null;
      setCameraEnabled(false);
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Веб-камера недоступна в этом браузере. Используйте пресеты пластики ниже.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 160, height: 120, facingMode: 'user' },
        audio: false,
      });
      mediaStreamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraEnabled(true);
    } catch {
      setCameraError('Нет доступа к камере. Работают пресеты хореографии.');
    }
  }, [cameraEnabled]);

  useEffect(() => {
    if (!cameraEnabled) return;
    const id = window.setInterval(() => {
      const video = videoRef.current;
      const canvas = motionCanvasRef.current;
      if (!video || !canvas || video.readyState < 2) return;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;
      const w = 64;
      const h = 48;
      ctx.drawImage(video, 0, 0, w, h);
      const frame = ctx.getImageData(0, 0, w, h).data;
      const prev = prevMotionFrameRef.current;
      if (prev && prev.length === frame.length) {
        let totalDiff = 0;
        let leftEnergy = 0;
        let rightEnergy = 0;
        let yWeighted = 0;
        for (let y = 0; y < h; y++) {
          for (let x = 0; x < w; x++) {
            const idx = (y * w + x) * 4;
            const d =
              Math.abs(frame[idx] - prev[idx]) +
              Math.abs(frame[idx + 1] - prev[idx + 1]) +
              Math.abs(frame[idx + 2] - prev[idx + 2]);
            if (d > 28) {
              totalDiff += d;
              if (x < w / 2) leftEnergy += d;
              else rightEnergy += d;
              yWeighted += (1 - y / h) * d;
            }
          }
        }
        const normEnergy = Math.min(1, totalDiff / (w * h * 65));
        const elev = totalDiff > 100 ? yWeighted / totalDiff : 0.55;
        const sym =
          leftEnergy + rightEnergy > 100
            ? (rightEnergy - leftEnergy) / (leftEnergy + rightEnergy)
            : 0;
        setKinematics((old) => ({
          source: 'webcam_motion',
          tempoEnergy: Number((old.tempoEnergy * 0.45 + normEnergy * 0.55).toFixed(2)),
          elevation: Number((old.elevation * 0.5 + elev * 0.5).toFixed(2)),
          lateralSymmetry: Number((old.lateralSymmetry * 0.5 + sym * 0.5).toFixed(2)),
          spinFlow: Number(
            Math.min(1, old.spinFlow * 0.5 + (Math.abs(sym) * 0.6 + normEnergy * 0.6) * 0.5).toFixed(2)
          ),
          gestureLabelRu:
            normEnergy > 0.55
              ? 'Активная фаза движения (живая камера)'
              : 'Плавная пластика / дыхание (живая камера)',
        }));
      }
      prevMotionFrameRef.current = new Uint8ClampedArray(frame);
    }, 180);
    return () => window.clearInterval(id);
  }, [cameraEnabled]);

  // --------------------------------------------------------------------------
  // 60 FPS 3D-Projected Choreography & 16-Node FreeEEG16 Phase Ring Canvas
  // --------------------------------------------------------------------------
  useEffect(() => {
    let raf = 0;
    const startTs = performance.now();

    const drawArticulatedDancer = (
      ctx: CanvasRenderingContext2D,
      cx: number,
      cy: number,
      scale: number,
      t: number,
      phaseOffset: number,
      amp: number,
      elev: number,
      color: string,
      label: string
    ) => {
      const sway = Math.sin(t * 2.1 + phaseOffset) * 14 * amp * scale;
      const bounce = Math.abs(Math.sin(t * 2.1 + phaseOffset)) * 10 * amp * scale;
      const hipX = cx + sway * 0.4;
      const hipY = cy - 26 * scale - bounce;
      const shoulderX = cx + sway;
      const shoulderY = hipY - 38 * scale - elev * 8 * scale;
      const headX = shoulderX + sway * 0.25;
      const headY = shoulderY - 14 * scale;

      const armAngleL = -0.9 + Math.sin(t * 2.6 + phaseOffset) * 1.15 * amp;
      const armAngleR = 0.9 + Math.cos(t * 2.4 + phaseOffset) * 1.15 * amp;
      const armLen = 30 * scale;

      const handLX = shoulderX + Math.cos(armAngleL - Math.PI / 2) * armLen;
      const handLY = shoulderY + Math.sin(armAngleL - Math.PI / 2) * armLen;
      const handRX = shoulderX + Math.cos(armAngleR - Math.PI / 2) * armLen;
      const handRY = shoulderY + Math.sin(armAngleR - Math.PI / 2) * armLen;

      const footLX = hipX - 14 * scale + Math.sin(t * 2.1 + phaseOffset) * 10 * scale;
      const footLY = cy + 6 * scale;
      const footRX = hipX + 14 * scale - Math.sin(t * 2.1 + phaseOffset) * 10 * scale;
      const footRY = cy + 6 * scale;

      ctx.save();
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.35;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.ellipse(cx, cy + 8 * scale, 22 * scale, 7 * scale, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, 3 * scale);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(hipX, hipY);
      ctx.lineTo(shoulderX, shoulderY);
      ctx.moveTo(shoulderX, shoulderY);
      ctx.quadraticCurveTo(
        (shoulderX + handLX) * 0.5 - 8 * scale,
        (shoulderY + handLY) * 0.5 - 6 * scale,
        handLX,
        handLY
      );
      ctx.moveTo(shoulderX, shoulderY);
      ctx.quadraticCurveTo(
        (shoulderX + handRX) * 0.5 + 8 * scale,
        (shoulderY + handRY) * 0.5 - 6 * scale,
        handRX,
        handRY
      );
      ctx.moveTo(hipX, hipY);
      ctx.lineTo(footLX, footLY);
      ctx.moveTo(hipX, hipY);
      ctx.lineTo(footRX, footRY);
      ctx.stroke();

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(headX, headY, 7.5 * scale, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(handLX, handLY, 3.2 * scale, 0, Math.PI * 2);
      ctx.arc(handRX, handRY, 3.2 * scale, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = '500 11px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = '#CBD5E1';
      ctx.textAlign = 'center';
      ctx.fillText(label, cx, cy + 25 * scale);
      ctx.restore();

      return { shoulderX, shoulderY };
    };

    const render = (now: number) => {
      const canvas = stageCanvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const w = canvas.width;
          const h = canvas.height;
          const t = (now - startTs) * 0.001;
          const curWorld = worldRef.current;
          const curK = kinematicsRef.current;
          const curN = neuralRef.current;
          const curTel = wmTelRef.current;
          const c = curWorld.choreo;

          ctx.fillStyle = '#0B1120';
          ctx.fillRect(0, 0, w, h);

          const centerX = w * 0.5;
          const floorY = h * 0.72;
          const ringRx = w * 0.36;
          const ringRy = h * 0.17;

          ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
          ctx.lineWidth = 1;
          for (let r = 0.35; r <= 1.05; r += 0.35) {
            ctx.beginPath();
            ctx.ellipse(centerX, floorY, ringRx * r, ringRy * r, 0, 0, Math.PI * 2);
            ctx.stroke();
          }

          // 16-node FreeEEG16 phase ring + active Hawkins L4 Theta slot highlight
          const nodes: Array<{ x: number; y: number }> = [];
          for (let i = 0; i < 16; i++) {
            const ang = (i / 16) * Math.PI * 2 + t * 0.18 * c.spinVelocity;
            nodes.push({
              x: centerX + Math.cos(ang) * ringRx,
              y: floorY + Math.sin(ang) * ringRy,
            });
          }

          ctx.save();
          for (let i = 0; i < 16; i++) {
            const j = (i + 5) % 16;
            const wave = 0.5 + 0.5 * Math.sin(t * 2.2 + i * 0.7);
            ctx.strokeStyle = i % 2 === 0 ? c.paletteAccentHex : c.paletteSecondaryHex;
            ctx.globalAlpha = 0.12 + curN.meanCoherence * 0.28 * wave;
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(nodes[i].x, nodes[i].y);
            ctx.lineTo(nodes[j].x, nodes[j].y);
            ctx.stroke();
          }
          for (let i = 0; i < 16; i++) {
            const isActiveSlot = i === curTel.l4ActiveThetaSlot;
            ctx.fillStyle = isActiveSlot
              ? '#F59E0B'
              : i % 2 === 0
                ? c.paletteAccentHex
                : c.paletteSecondaryHex;
            ctx.globalAlpha = isActiveSlot ? 1 : 0.75;
            ctx.beginPath();
            ctx.arc(nodes[i].x, nodes[i].y, isActiveSlot ? 5.2 : 3, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.restore();

          const orbitRadX = ringRx * (0.42 + (1 - c.agentProximity) * 0.35);
          const orbitRadY = ringRy * (0.45 + (1 - c.agentProximity) * 0.35);
          const spinAng = t * 0.75 * c.spinVelocity;

          let lyraX = centerX + Math.cos(spinAng) * orbitRadX;
          let lyraY = floorY + Math.sin(spinAng) * orbitRadY;
          let kinX = centerX + Math.cos(spinAng + Math.PI) * orbitRadX;
          let kinY = floorY + Math.sin(spinAng + Math.PI) * orbitRadY;
          const humanX = centerX + curK.lateralSymmetry * ringRx * 0.25;
          const humanY = floorY - curK.elevation * 14;

          if (c.formation === 'mirror_resonance') {
            lyraX = humanX - orbitRadX * 0.78;
            lyraY = floorY - 8;
            kinX = humanX + orbitRadX * 0.78;
            kinY = floorY - 8;
          } else if (c.formation === 'spiral_ascension') {
            const lift = Math.sin(t * 1.1) * 18;
            lyraX = centerX + Math.cos(spinAng * 1.3) * orbitRadX * 0.8;
            lyraY = floorY - 22 + lift;
            kinX = centerX + Math.cos(spinAng * 1.3 + Math.PI) * orbitRadX * 0.8;
            kinY = floorY - 22 - lift;
          }

          const actors = [
            {
              x: humanX,
              y: humanY,
              phase: 0,
              amp: 0.45 + curK.tempoEnergy * 0.65,
              elev: curK.elevation,
              color: '#F8FAFC',
              label: 'Хореограф (WM+Поза)',
            },
            {
              x: lyraX,
              y: lyraY,
              phase: 1.55,
              amp: c.limbAmplitude,
              elev: curWorld.music.choirShimmer,
              color: c.paletteAccentHex,
              label: 'Лира (w2v-BERT)',
            },
            {
              x: kinX,
              y: kinY,
              phase: 3.1,
              amp: c.limbAmplitude * 1.05,
              elev: curK.spinFlow,
              color: c.paletteSecondaryHex,
              label: 'Кинетика (DINOv2)',
            },
          ].sort((a, b) => a.y - b.y);

          const joints: Array<{ shoulderX: number; shoulderY: number; color: string }> = [];
          for (const a of actors) {
            const depthScale =
              0.78 + ((a.y - (floorY - ringRy)) / Math.max(1, ringRy * 2.2)) * 0.36;
            const res = drawArticulatedDancer(
              ctx,
              a.x,
              a.y,
              Math.max(0.72, Math.min(1.18, depthScale)),
              t,
              a.phase,
              a.amp,
              a.elev,
              a.color,
              a.label
            );
            joints.push({
              shoulderX: res.shoulderX,
              shoulderY: res.shoulderY,
              color: a.color,
            });
          }

          ctx.save();
          ctx.globalAlpha = 0.25 + c.ribbonTrails * 0.42;
          ctx.lineWidth = 1.6;
          for (let i = 0; i < joints.length; i++) {
            const a = joints[i];
            const b = joints[(i + 1) % joints.length];
            const midX = (a.shoulderX + b.shoulderX) * 0.5;
            const midY = (a.shoulderY + b.shoulderY) * 0.5 - 22 * Math.sin(t * 1.8 + i);
            ctx.strokeStyle = b.color;
            ctx.beginPath();
            ctx.moveTo(a.shoulderX, a.shoulderY);
            ctx.quadraticCurveTo(midX, midY, b.shoulderX, b.shoulderY);
            ctx.stroke();
          }
          ctx.restore();

          ctx.save();
          ctx.fillStyle = '#E2E8F0';
          ctx.font = '600 13px system-ui, -apple-system, sans-serif';
          ctx.fillText(curWorld.choreo.worldTitleRu, 16, 26);
          ctx.fillStyle = '#94A3B8';
          ctx.font = '400 11px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.fillText(
            `REAL-TIME ${curTel.perSampleLatencyMs.toFixed(2)} ms/sample · L4#${curTel.l4ActiveThetaSlot} · Hodge Curl ${curTel.hodgeCurlPct.toFixed(0)}% · ciPLV ${curN.meanCoherence.toFixed(2)}`,
            16,
            45
          );
          ctx.restore();
        }
      }
      raf = window.requestAnimationFrame(render);
    };

    raf = window.requestAnimationFrame(render);
    return () => window.cancelAnimationFrame(raf);
  }, []);

  const latestToken = tokenStream[tokenStream.length - 1];
  const regimeMeta = regimeBadgeMeta(
    latestToken?.mergingRegime ?? 'CO_THINKING_SWEET_SPOT'
  );

  // Build SVG coordinates for Adequacy vs. Coupling Frontier Curve
  const frontierW = 360;
  const frontierH = 96;
  const adeqPoints = frontierCurve
    .map((pt) => {
      const x = (pt.alpha / 2.5) * (frontierW - 24) + 12;
      const y = frontierH - 12 - (pt.adequacyPct / 100) * (frontierH - 24);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  const steerPoints = frontierCurve
    .map((pt) => {
      const x = (pt.alpha / 2.5) * (frontierW - 24) + 12;
      const y = frontierH - 12 - (pt.brainSteeredPct / 100) * (frontierH - 24);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  const currentAlphaX = (mergeAlpha / 2.5) * (frontierW - 24) + 12;

  return (
    <div className="space-y-6">
      {/* Header: Continuous Real-Time Brain-Merged Co-Thinking & Anti-Simplification */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5 max-w-3xl">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-slate-900">
              Непрерывное со-мышление (Мозг × LLM) · 60 FPS Фазовая арена
            </h1>
            <p className="text-sm text-slate-600 leading-relaxed">
              Никаких пошаговых кнопок: рабочая память работает непрерывно на{' '}
              <strong className="font-mono text-xs">{highSps500 ? '500' : '250'} Гц</strong> (≤{' '}
              <span className="font-mono text-xs">{wmTelemetry.budgetTargetMs.toFixed(1)} мс/семпл</span>) и
              заменяет PRNG-стохастику в генерации токенов живым полноранговым тензором мозга (
              <span className="font-mono text-xs">L3_object_120</span> +{' '}
              <span className="font-mono text-xs">7×120 ciPLV</span> + Dickey 89.5 Гц).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <span className="text-xs font-mono text-emerald-700 font-medium">
              ● CONTINUOUS STREAM · 0% ПОШАГОВОСТИ
            </span>
            <button
              type="button"
              data-testid="arena-stream-toggle"
              onClick={() => setStreamRunning((r) => !r)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                streamRunning
                  ? 'bg-slate-900 text-white hover:bg-slate-800'
                  : 'bg-blue-600 text-white hover:bg-blue-700'
              }`}
            >
              {streamRunning ? (
                <>
                  <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Пауза потока</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Возобновить поток</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Row 1: Neural FM + Modular WM Core A/B Toggle + FreeEEG16 Shortcut */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-1">
          <div className="space-y-1.5">
            <label
              htmlFor="arena-neural-fm"
              className="block text-xs font-medium text-slate-700"
            >
              Нейро-фундаментальная модель (Neural FM)
            </label>
            <select
              id="arena-neural-fm"
              value={selectedNeuralFmId}
              onChange={(e) => setSelectedNeuralFmId(e.target.value)}
              className="w-full h-10 px-3 text-sm bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            >
              {availableNeuralFms.map((fm) => (
                <option key={fm.id} value={fm.id}>
                  {fm.name} ({fm.embeddingDim}-D)
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5">
            <span className="block text-xs font-medium text-slate-700">
              Слот твоей WM Core (A/B плагин)
            </span>
            <div
              role="group"
              aria-label="Переключатель плагина WM Core"
              className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md h-10"
            >
              <button
                type="button"
                onClick={() => setWmCorePluginEnabled(true)}
                aria-pressed={wmCorePluginEnabled}
                className={`text-xs font-medium rounded transition-colors whitespace-nowrap ${
                  wmCorePluginEnabled
                    ? 'bg-blue-600 text-white shadow-xs'
                    : 'text-slate-700 hover:text-slate-900'
                }`}
              >
                WM Core: ВКЛ
              </button>
              <button
                type="button"
                onClick={() => setWmCorePluginEnabled(false)}
                aria-pressed={!wmCorePluginEnabled}
                className={`text-xs font-medium rounded transition-colors whitespace-nowrap ${
                  !wmCorePluginEnabled
                    ? 'bg-slate-900 text-white shadow-xs'
                    : 'text-slate-700 hover:text-slate-900'
                }`}
              >
                ВЫКЛ (Независимый LLM)
              </button>
            </div>
          </div>

          <div className="space-y-1.5">
            <span className="block text-xs font-medium text-slate-700">
              Железо (FreeEEG16 · 2× TI ADS131M08 · 26 мм uHD)
            </span>
            <button
              type="button"
              onClick={() => onNavigateTab('eeg')}
              className="w-full h-10 px-3 text-xs font-medium text-slate-800 bg-slate-50 hover:bg-slate-100 border border-slate-300 rounded-md flex items-center justify-between gap-2 transition-colors whitespace-nowrap"
            >
              <span className="truncate">Регистры SPI &amp; BLE → LSL</span>
              <span className="font-mono text-slate-500 shrink-0">
                {wmTelemetry.perSampleLatencyMs.toFixed(2)} мс →
              </span>
            </button>
          </div>
        </div>

        {/* Row 2: All 5 Anti-Simplification Connectors */}
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-slate-700">
              Все 5 видов коннектов (запрет извращающего снижения размерности)
            </span>
            <span className="text-xs font-mono text-slate-500 tabular-nums">
              Δ_упрощения: {activeConnector.simplificationLossPct.toFixed(1)}% · D_eff:{' '}
              {activeConnector.effectiveDims}
            </span>
          </div>

          <div
            role="tablist"
            aria-label="Выбор типа коннекта между Neural FM и агентами"
            className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-2"
          >
            {ALL_CONNECTOR_MODES.map((conn) => {
              const selected = conn.id === connectorId;
              const isConstrained = conn.epistemicClass === 'TOKEN_CONSTRAINED_BRIDGE';
              return (
                <button
                  key={conn.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  data-testid={`connector-${conn.id}`}
                  onClick={() => setConnectorId(conn.id)}
                  className={`text-left p-2.5 rounded-md border transition-colors ${
                    selected
                      ? isConstrained
                        ? 'border-amber-500 bg-amber-50/70'
                        : 'border-blue-600 bg-blue-50/60'
                      : 'border-slate-200 bg-white hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1 text-xs font-semibold text-slate-900">
                    <span className="truncate">{conn.shortLabelRu}</span>
                    <span
                      className={`font-mono text-[11px] shrink-0 ${
                        conn.simplificationLossPct === 0
                          ? 'text-emerald-700'
                          : isConstrained
                            ? 'text-amber-700'
                            : 'text-slate-600'
                      }`}
                    >
                      Δ {conn.simplificationLossPct}%
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] text-slate-500 truncate">
                    {conn.epistemicClass === 'LOSSLESS_CONTINUOUS'
                      ? '● Непрерывные тензоры'
                      : conn.epistemicClass === 'DISCRETE_NEURAL_CODEBOOK'
                        ? '○ Нейро-словарь VQ'
                        : '▲ API-мост (НЕ норма)'}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </section>

      {/* RIEMANNIAN MEANING-BOUNDARY & CONTINUOUS COCONUT THOUGHT NEUROFEEDBACK (RTX 3060 / 5090) */}
      <RiemannianMeaningPanel
        wmTelemetry={wmTelemetry}
        channelRmsUv={channelRmsUv}
        wmRadius={wmCorePluginEnabled ? mergeAlpha : 0}
        stochasticS={stochasticS}
        nullShuffleActive={nullShuffle}
        streamRunning={streamRunning}
        sandboxUrl={sandboxUrl}
        sandboxBearerToken={sandboxBearerToken}
        contextText={creativeImpulse}
      />

      {/* CORE PANEL: Continuous Brain-Merged Token Co-Thinking & Adequacy Boundary Probing */}
      <section
        data-testid="cothink-stream-panel"
        className="bg-white border border-slate-200 rounded-lg p-5 sm:p-6 space-y-5"
      >
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
          <div className="space-y-1 max-w-3xl">
            <h2 className="text-base sm:text-lg font-semibold text-slate-900 flex items-center gap-2">
              <Activity className="w-4 h-4 text-blue-600 shrink-0" aria-hidden="true" />
              <span>
                Непрерывный поток со-мышления (Замена PRNG-стохастики тензором WM)
              </span>
            </h2>
            <p className="text-xs font-mono text-slate-600">
              score(v_k, t) = logit_k/T + s·g_rand + (1 − s)·(g_det + α·WM_Bias_k(t)) ·{' '}
              <span className="text-blue-700">{sandboxCoThinkMode}</span>
            </p>
          </div>
          <div
            data-testid="cothink-regime-badge"
            className={`px-3 py-1.5 rounded-md border font-mono text-xs font-semibold whitespace-nowrap ${regimeMeta.className}`}
          >
            {regimeMeta.labelRu}
          </div>
        </div>

        {/* Adequacy vs. Merging Boundary Controls + Live Frontier Curve */}
        <div
          data-testid="cothink-boundary-controls"
          className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start"
        >
          {/* Left 7 cols: Live Sliders, Presets, Null-Shuffle & 1-Bit Sign-ciPLV */}
          <div className="xl:col-span-7 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="p-3.5 rounded-md bg-slate-50 border border-slate-200 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <label
                    htmlFor="cothink-stochastic-s"
                    className="font-semibold text-slate-900 flex items-center gap-1.5"
                  >
                    <Sliders className="w-3.5 h-3.5 text-blue-600" aria-hidden="true" />
                    <span>Стохастика s (PRNG)</span>
                  </label>
                  <span className="font-mono font-semibold text-blue-800 tabular-nums">
                    s = {stochasticS.toFixed(2)}
                  </span>
                </div>
                <input
                  id="cothink-stochastic-s"
                  data-testid="slider-stochastic-s"
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={stochasticS}
                  onChange={(e) => setStochasticS(Number(e.target.value))}
                  className="w-full accent-blue-600"
                />
                <div className="flex justify-between text-[10px] font-mono text-slate-500">
                  <span>0.00 (100% мозг, 0% PRNG)</span>
                  <span>1.00 (чистый PRNG)</span>
                </div>
              </div>

              <div className="p-3.5 rounded-md bg-slate-50 border border-slate-200 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <label
                    htmlFor="cothink-merge-alpha"
                    className="font-semibold text-slate-900 flex items-center gap-1.5"
                  >
                    <Zap className="w-3.5 h-3.5 text-teal-600" aria-hidden="true" />
                    <span>Граница мерджинга α</span>
                  </label>
                  <span className="font-mono font-semibold text-teal-800 tabular-nums">
                    α = {mergeAlpha.toFixed(2)}
                  </span>
                </div>
                <input
                  id="cothink-merge-alpha"
                  data-testid="slider-merge-alpha"
                  type="range"
                  min={0}
                  max={2.5}
                  step={0.05}
                  value={mergeAlpha}
                  onChange={(e) => setMergeAlpha(Number(e.target.value))}
                  className="w-full accent-teal-600"
                />
                <div className="flex justify-between text-[10px] font-mono text-slate-500">
                  <span>0.00 (LLM)</span>
                  <span>0.65 (Sweet-Spot)</span>
                  <span>2.50 (Коллапс)</span>
                </div>
              </div>
            </div>

            {/* Regime Probing Presets + Falsification Controls */}
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                data-testid="preset-independent-llm"
                onClick={() => {
                  setMergeAlpha(0.0);
                  setStochasticS(0.0);
                  setNullShuffle(false);
                }}
                className="px-2.5 py-1.5 text-xs font-medium rounded border border-slate-300 bg-white hover:bg-slate-50 text-slate-800 whitespace-nowrap"
              >
                Независимый LLM (α=0)
              </button>
              <button
                type="button"
                data-testid="preset-sweet-spot"
                onClick={() => {
                  setMergeAlpha(0.65);
                  setStochasticS(0.0);
                  setNullShuffle(false);
                }}
                className="px-2.5 py-1.5 text-xs font-medium rounded border border-emerald-300 bg-emerald-50 hover:bg-emerald-100 text-emerald-900 whitespace-nowrap"
              >
                Со-мышление Sweet-Spot (α=0.65, s=0)
              </button>
              <button
                type="button"
                data-testid="preset-collapse-probe"
                onClick={() => {
                  setMergeAlpha(2.35);
                  setStochasticS(0.0);
                  setNullShuffle(false);
                }}
                className="px-2.5 py-1.5 text-xs font-medium rounded border border-rose-300 bg-rose-50 hover:bg-rose-100 text-rose-900 whitespace-nowrap"
              >
                Граница коллапса (α=2.35, s=0)
              </button>

              <button
                type="button"
                data-testid="arena-toggle-sign-ciplv"
                aria-pressed={signCiplv}
                onClick={() => setSignCiplv((v) => !v)}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded border transition-colors whitespace-nowrap ${
                  signCiplv
                    ? 'bg-blue-600 text-white border-blue-600'
                    : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                }`}
              >
                <Zap className="w-3 h-3" aria-hidden="true" />
                <span>1-Bit Sign-ciPLV</span>
              </button>

              <button
                type="button"
                data-testid="arena-toggle-null-shuffle"
                aria-pressed={nullShuffle}
                onClick={() => setNullShuffle((v) => !v)}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded border transition-colors whitespace-nowrap ${
                  nullShuffle
                    ? 'bg-amber-600 text-white border-amber-600'
                    : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                }`}
              >
                <Shuffle className="w-3 h-3" aria-hidden="true" />
                <span>Null-Shuffle [N]</span>
              </button>

              <button
                type="button"
                aria-pressed={highSps500}
                onClick={() => setHighSps500((v) => !v)}
                className={`px-2.5 py-1.5 text-xs font-mono font-medium rounded border transition-colors whitespace-nowrap ${
                  highSps500
                    ? 'bg-emerald-700 text-white border-emerald-700'
                    : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                }`}
              >
                {highSps500 ? '500 SPS (HighG 180 Гц)' : '250 SPS'}
              </button>
            </div>

            {/* Live Continuous Co-Thinking Token Tape */}
            <div className="p-4 rounded-md bg-slate-950 text-slate-100 border border-slate-800 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
                <span>
                  НЕПРЕРЫВНЫЙ ПОТОК ТОКЕНОВ (синий = перенаправлено мозгом · белый = базовый LLM)
                </span>
                <span>
                  токенов: {tokenStream.length} ·{' '}
                  {nullShuffle ? 'NULL-SHUFFLE [N]' : 'LIVE WM'}
                </span>
              </div>
              <div
                data-testid="cothink-live-tape"
                className="flex flex-wrap items-baseline gap-x-1.5 gap-y-1 text-sm leading-relaxed min-h-[60px]"
              >
                {tokenStream.map((tk, idx) => (
                  <span
                    key={`${tk.tokenIndex}-${idx}`}
                    title={`base: ${tk.baseTopToken} · D_KL=${tk.logitKlDivergence} · adeq=${tk.adequacyCoherencePct}%`}
                    className={`px-1 rounded transition-colors ${
                      tk.brainRedirected
                        ? tk.mergingRegime === 'OVER_MERGED_COLLAPSE'
                          ? 'bg-rose-500/25 text-rose-200 font-medium'
                          : 'bg-blue-500/25 text-sky-200 font-medium'
                        : 'text-slate-200'
                    }`}
                  >
                    {tk.chosenToken}
                  </span>
                ))}
                <span className="inline-block w-2 h-4 bg-sky-400 animate-pulse align-middle" />
              </div>
            </div>
          </div>

          {/* Right 5 cols: Live Adequacy KPIs + Frontier Curve + Top-8 Competing Next-Token Logits */}
          <div className="xl:col-span-5 space-y-4">
            {/* 4 Live Boundary KPIs */}
            <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-2 gap-2.5 font-mono text-xs tabular-nums">
              <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
                <div className="font-sans text-[10px] text-slate-500">
                  Адекватность текста
                </div>
                <div
                  data-testid="cothink-adequacy-pct"
                  className={`text-base font-semibold mt-0.5 ${
                    (latestToken?.adequacyCoherencePct ?? 100) >= 65
                      ? 'text-emerald-700'
                      : (latestToken?.adequacyCoherencePct ?? 100) >= 48
                        ? 'text-amber-700'
                        : 'text-rose-700'
                  }`}
                >
                  {(latestToken?.adequacyCoherencePct ?? 100).toFixed(1)}%
                </div>
              </div>
              <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
                <div className="font-sans text-[10px] text-slate-500">
                  Влияние мозга (Redirect)
                </div>
                <div
                  data-testid="cothink-brain-steered-pct"
                  className="text-base font-semibold text-blue-700 mt-0.5"
                >
                  {(latestToken?.brainSteeredPct ?? 0).toFixed(1)}%
                </div>
              </div>
              <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
                <div className="font-sans text-[10px] text-slate-500">
                  Сдвиг логитов D_KL
                </div>
                <div className="text-base font-semibold text-slate-900 mt-0.5">
                  {(latestToken?.logitKlDivergence ?? 0).toFixed(3)}
                </div>
              </div>
              <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
                <div className="font-sans text-[10px] text-slate-500">
                  Perplexity Ratio
                </div>
                <div className="text-base font-semibold text-slate-900 mt-0.5">
                  {(latestToken?.perplexityRatio ?? 1).toFixed(2)}×
                </div>
              </div>
            </div>

            {/* Adequacy vs. Brain-Coupling Frontier Curve */}
            <div className="p-3 rounded-md bg-slate-50 border border-slate-200 space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[11px] font-mono text-slate-600">
                <span className="font-sans font-semibold text-slate-800">
                  Граница адекватности (α ∈ [0..2.5])
                </span>
                <span className="shrink-0">
                  <span className="text-emerald-700">● Адекватность</span> ·{' '}
                  <span className="text-blue-700">● Мозг</span>
                </span>
              </div>
              <svg
                viewBox={`0 0 ${frontierW} ${frontierH}`}
                className="w-full h-24 bg-white border border-slate-200 rounded"
                role="img"
                aria-label="Кривая компромисса адекватности и слияния мозга по параметру альфа"
              >
                <line
                  x1={currentAlphaX}
                  y1={6}
                  x2={currentAlphaX}
                  y2={frontierH - 6}
                  stroke="#0F172A"
                  strokeWidth="1.5"
                  strokeDasharray="3 2"
                />
                <polyline
                  fill="none"
                  stroke="#059669"
                  strokeWidth="2"
                  points={adeqPoints}
                />
                <polyline
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth="2"
                  points={steerPoints}
                />
              </svg>
            </div>

            {/* Live Top-8 Competing Next-Token Logits */}
            <div
              data-testid="cothink-topk-bars"
              className="p-3.5 rounded-md bg-white border border-slate-200 space-y-2"
            >
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-900">
                  Топ-8 конкурирующих токенов (живые логиты)
                </span>
                <span className="font-mono text-[10px] text-slate-500">
                  серый = LLM · синий = WM+LLM
                </span>
              </div>
              <div className="space-y-1.5">
                {liveCandidates.slice(0, 8).map((cand, idx) => (
                  <div
                    key={`${cand.token}-${idx}`}
                    className="grid grid-cols-12 items-center gap-2 text-[11px] font-mono tabular-nums"
                  >
                    <span className="col-span-4 truncate text-slate-900 font-medium">
                      {cand.token}
                    </span>
                    <div className="col-span-5 flex flex-col gap-0.5">
                      <div className="h-1.5 bg-slate-100 rounded-xs overflow-hidden">
                        <div
                          className="h-full bg-slate-400"
                          style={{
                            width: `${Math.max(2, Math.min(100, cand.baseProb * 100))}%`,
                          }}
                        />
                      </div>
                      <div className="h-1.5 bg-blue-50 rounded-xs overflow-hidden">
                        <div
                          className="h-full bg-blue-600 transition-all duration-75"
                          style={{
                            width: `${Math.max(2, Math.min(100, cand.steeredProb * 100))}%`,
                          }}
                        />
                      </div>
                    </div>
                    <span className="col-span-3 text-right text-[10px] text-slate-600 whitespace-nowrap">
                      {(cand.steeredProb * 100).toFixed(0)}%{' '}
                      <span className="text-blue-600">
                        {cand.wmBias >= 0 ? '+' : ''}
                        {cand.wmBias.toFixed(1)}
                      </span>
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Main Split Console: 60 FPS 3D Choreography Stage + Meta UBM 3-Space & Read-Only Debug */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left 7 cols: Live 3D Stage + WebAudio + Webcam Dance Motion */}
        <section className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Живая 3D-сцена дуэта и фазового поля (60 FPS · Непрерывно)
              </h2>
              <p className="text-xs text-slate-500">
                {world.choreo.worldAtmosphereRu}
              </p>
            </div>
            <div className="text-xs font-mono text-slate-600 tabular-nums">
              L4#{wmTelemetry.l4ActiveThetaSlot} · {world.choreo.formation}
            </div>
          </div>

          {/* 3D Projected Choreography Canvas */}
          <div className="rounded-md overflow-hidden border border-slate-800 bg-[#0B1120]">
            <canvas
              ref={stageCanvasRef}
              width={720}
              height={350}
              data-testid="arena-stage-canvas"
              className="w-full h-[290px] sm:h-[340px] block"
            />
          </div>

          {/* Stage Action Bar: WebAudio + Webcam Dance ONLY (NO turn-based step buttons!) */}
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setAudioEnabled((v) => !v)}
              data-testid="arena-audio-toggle"
              className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                audioEnabled
                  ? 'bg-emerald-600 text-white border-emerald-600'
                  : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
              }`}
            >
              {audioEnabled ? (
                <Volume2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              ) : (
                <VolumeX className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>{audioEnabled ? 'Музыка дуэта: ВКЛ' : 'Музыка дуэта'}</span>
            </button>

            <button
              type="button"
              onClick={toggleCamera}
              className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                cameraEnabled
                  ? 'bg-blue-50 text-blue-800 border-blue-300'
                  : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
              }`}
            >
              {cameraEnabled ? (
                <Camera className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              ) : (
                <CameraOff className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>{cameraEnabled ? 'Камера танца: ВКЛ' : 'Камера танца'}</span>
            </button>

            <span className="text-xs font-mono text-slate-500 ml-auto">
              Hodge Grad {wmTelemetry.hodgeGradPct.toFixed(0)}% / Curl {wmTelemetry.hodgeCurlPct.toFixed(0)}%
            </span>
          </div>

          <video ref={videoRef} className="hidden" muted playsInline />
          <canvas ref={motionCanvasRef} width={64} height={48} className="hidden" />

          {cameraError && (
            <div className="p-2.5 rounded-md bg-amber-50 border border-amber-200 text-xs text-amber-900 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>{cameraError}</span>
            </div>
          )}

          {/* Musical Engine Telemetry Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-1">
            <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
              <div className="text-[11px] text-slate-500">Лад / Тоника</div>
              <div className="text-sm font-mono font-semibold text-slate-900 tabular-nums">
                {world.music.scale} · {world.music.rootHz} Гц
              </div>
            </div>
            <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
              <div className="text-[11px] text-slate-500">Темп / Полиритм</div>
              <div className="text-sm font-mono font-semibold text-slate-900 tabular-nums">
                {world.music.bpm} BPM · {world.music.polyrhythmRatio}
              </div>
            </div>
            <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
              <div className="text-[11px] text-slate-500">Miller Write / Clear</div>
              <div className="text-sm font-mono font-semibold text-slate-900 tabular-nums">
                {Math.round(wmTelemetry.wmWriteGate * 100)}% /{' '}
                {Math.round(wmTelemetry.wmClearGate * 100)}%
              </div>
            </div>
            <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
              <div className="text-[11px] text-slate-500">Кинематика танца</div>
              <div className="text-sm font-mono font-semibold text-slate-900 tabular-nums">
                E={kinematics.tempoEnergy.toFixed(2)} · Flow={kinematics.spinFlow.toFixed(2)}
              </div>
            </div>
          </div>

          {/* Choreography & Context Presets */}
          <div className="space-y-2 pt-1">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="arena-impulse-input"
                className="text-xs font-medium text-slate-700"
              >
                Контекст со-мышления и пресеты пластики
              </label>
              <span className="text-[11px] text-slate-500">
                {kinematics.gestureLabelRu}
              </span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {CHOREO_IMPULSE_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => {
                    setKinematics(preset.kinematics);
                    setCreativeImpulse(preset.impulseRu);
                  }}
                  className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded transition-colors whitespace-nowrap"
                >
                  {preset.labelRu}
                </button>
              ))}
            </div>
            <textarea
              id="arena-impulse-input"
              rows={2}
              value={creativeImpulse}
              onChange={(e) => setCreativeImpulse(e.target.value)}
              className="w-full px-3 py-2 text-xs text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
              placeholder="Контекст для непрерывного со-мышления..."
            />
          </div>
        </section>

        {/* Right 5 cols: Meta UBM 3-Space + Continuous Read-Only Debug Membrane */}
        <section className="xl:col-span-5 space-y-5">
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-blue-600 shrink-0" aria-hidden="true" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Полнота условий сообщения (Meta UBM 3-Space)
                </h2>
              </div>
              <span className="text-xs font-mono text-slate-600 tabular-nums">
                R_eff = {conditionsPacket.ubmThreeSpaces.effectiveRank}
              </span>
            </div>

            <p className="text-xs text-slate-600 leading-relaxed">
              Вместо «извращающего упрощения» поток несёт полный вектор условий: 3 нативных
              пространства Meta UBM, 7×120 граф <span className="font-mono">ciPLV</span>,
              кинематику тела и нелинейное состояние рабочей памяти в реальном времени.
            </p>

            <div className="space-y-2">
              <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200 flex items-center justify-between text-xs font-mono tabular-nums">
                <span className="text-slate-700 font-medium">Llama Space (Мышление)</span>
                <span className="text-slate-900">
                  ‖z‖={conditionsPacket.ubmThreeSpaces.llamaCognitiveNorm} · [
                  {conditionsPacket.ubmThreeSpaces.llamaCoords.slice(0, 3).join(', ')}]
                </span>
              </div>
              <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200 flex items-center justify-between text-xs font-mono tabular-nums">
                <span className="text-slate-700 font-medium">w2v-BERT Space (Музыка)</span>
                <span className="text-slate-900">
                  ‖z‖={conditionsPacket.ubmThreeSpaces.w2vAudioNorm} · [
                  {conditionsPacket.ubmThreeSpaces.w2vCoords.slice(0, 3).join(', ')}]
                </span>
              </div>
              <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200 flex items-center justify-between text-xs font-mono tabular-nums">
                <span className="text-slate-700 font-medium">DINOv2 Space (3D-Поза)</span>
                <span className="text-slate-900">
                  ‖z‖={conditionsPacket.ubmThreeSpaces.dinov2MotionNorm} · [
                  {conditionsPacket.ubmThreeSpaces.dinov2Coords.slice(0, 3).join(', ')}]
                </span>
              </div>
            </div>

            <div className="pt-2 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
              <span className="inline-flex items-center gap-1.5">
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-700 shrink-0" aria-hidden="true" />
                <span>Мембрана дебага: строго односторонняя</span>
              </span>
              <span className="font-mono tabular-nums">
                WM R={wmTelemetry.rWmBrain.toFixed(2)} · Dickey Z={wmTelemetry.coripple89HzZ.toFixed(2)}
              </span>
            </div>
          </div>

          {/* Card 2: Read-Only Debug Membrane — Continuous Agent State (NO step history!) */}
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Cpu className="w-4 h-4 text-slate-700 shrink-0" aria-hidden="true" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Сообщество агентов (Read-Only Debug)
                </h2>
              </div>
              <span className="text-[11px] font-mono text-emerald-700">
                {streamRunning ? '● LIVE STREAM' : '○ PAUSED'}
              </span>
            </div>

            <div className="space-y-3" data-testid="arena-society-utterances">
              <article className="p-3 rounded-md bg-slate-50 border border-slate-200 space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-900">Лира · Композитор</span>
                  <span className="font-mono text-[11px] text-blue-700">w2v-BERT Audio</span>
                </div>
                <p className="text-xs text-slate-700">
                  Лад {world.music.scale} ({world.music.bpm} BPM, {world.music.polyrhythmRatio}) напрямую модулируется фазовым графом ciPLV={neuralFeatures.meanCoherence.toFixed(2)} без текстового посредника.
                </p>
              </article>

              <article className="p-3 rounded-md bg-slate-50 border border-slate-200 space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-900">Кинетика · 3D-Хореограф</span>
                  <span className="font-mono text-[11px] text-teal-700">DINOv2 Motion</span>
                </div>
                <p className="text-xs text-slate-700">
                  Вихревая доля Hodge Curl={wmTelemetry.hodgeCurlPct.toFixed(0)}% и слот Hawkins L4#{wmTelemetry.l4ActiveThetaSlot} непрерывно ведут орбиту ({world.choreo.formation}).
                </p>
              </article>

              <article className="p-3 rounded-md bg-slate-50 border border-slate-200 space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-900">Сонет · Со-мыслитель</span>
                  <span className="font-mono text-[11px] text-indigo-700">WM Gumbel-Merge</span>
                </div>
                <p className="text-xs text-slate-700">
                  Токен-за-токеном выбор смещается мозгом на α={mergeAlpha.toFixed(2)} (s={stochasticS.toFixed(2)}): адекватность {(latestToken?.adequacyCoherencePct ?? 100).toFixed(0)}%, redirect {(latestToken?.brainSteeredPct ?? 0).toFixed(0)}%.
                </p>
              </article>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
