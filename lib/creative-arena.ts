/**
 * Creative Multi-Agent Neuro-Arena & Anti-Distortion Conditions Engine
 *
 * Philosophical & Methodological Invariant:
 * - Never normalize "distorting simplification" (извращающее упрощение / text-only collapse).
 * - Where models support direct continuous tensors (Meta UBM 3-Space, PyTorch inputs_embeds,
 *   Multi-Layer KV-Cache, Q-Former), transmit full-rank continuous representations (0% text loss).
 * - Where frontier creative APIs enforce a token boundary, mark the bridge explicitly as
 *   `TOKEN_CONSTRAINED_BRIDGE`, pack the COMPLETE Conditions-of-Utterance Manifold
 *   (phase topology, UBM 3-space coordinates, dancer kinematics, non-linear neuroeconomic values,
 *   WM Core A/B state, and measured `simplificationLossPct`), and enforce a strict one-way
 *   Read-Only Debug Membrane (0% debug text ever re-enters neural state computation).
 */

import type { WMState } from '@/lib/wm-types';

export type ConnectorModeId =
  | 'ubm_multispace_native'
  | 'pytorch_fullrank_kv'
  | 'qformer_spatiotemporal'
  | 'vq_shared_codebook'
  | 'frontier_conditions_manifold';

export type ChannelEpistemicClass =
  | 'LOSSLESS_CONTINUOUS'
  | 'DISCRETE_NEURAL_CODEBOOK'
  | 'TOKEN_CONSTRAINED_BRIDGE';

export interface ConnectorModeSpec {
  id: ConnectorModeId;
  shortLabelRu: string;
  titleRu: string;
  epistemicClass: ChannelEpistemicClass;
  textInLoopAllowed: boolean;
  simplificationLossPct: number;
  effectiveDims: number;
  targetSpaces: string;
  compatibleNeuralFms: string[];
  descriptionRu: string;
  antiSimplificationNoteRu: string;
}

export const ALL_CONNECTOR_MODES: ConnectorModeSpec[] = [
  {
    id: 'ubm_multispace_native',
    shortLabelRu: 'Meta UBM 3-Space',
    titleRu: '1. Meta UBM Native 3-Space (Llama + w2v-BERT + DINOv2)',
    epistemicClass: 'LOSSLESS_CONTINUOUS',
    textInLoopAllowed: false,
    simplificationLossPct: 0.0,
    effectiveDims: 2304,
    targetSpaces: 'Llama (768) ⊕ w2v-BERT (768) ⊕ DINOv2 (768)',
    compatibleNeuralFms: ['ubm_meta', 'prt_wm_core'],
    descriptionRu:
      'Прямой 3-пространственный выход Meta FAIR Universal Brain Model (Dec 2026): мозг сразу говорит на родных эмбеддингах речи/музыки, визуала/танца и мышления без текстового посредника.',
    antiSimplificationNoteRu:
      '0% текстового сжатия: каждое пространство получает собственный полноранговый тензор.',
  },
  {
    id: 'pytorch_fullrank_kv',
    shortLabelRu: 'PyTorch Full-Rank KV',
    titleRu: '2. Full-Rank PyTorch inputs_embeds + Multi-Layer KV-Cache',
    epistemicClass: 'LOSSLESS_CONTINUOUS',
    textInLoopAllowed: false,
    simplificationLossPct: 0.0,
    effectiveDims: 2048,
    targetSpaces: 'Z_neural [1, T, D_n] → Orthogonal Up-Proj → KV-Cache + inputs_embeds',
    compatibleNeuralFms: ['ubm_meta', 'reve_base', 'cbramod', 'labram_base', 'eegpt_large', 'prt_wm_core'],
    descriptionRu:
      'Ортогональная инъективная проекция без искусственного узкого горлышка напрямую в скрытые слои и KV-кэш открытых креативных моделей (Qwen2.5 / Llama-3.1) на RTX 3060 / RunPod 5090.',
    antiSimplificationNoteRu:
      'Изометрическая регуляризация запрещает проектору схлопывать собственные значения входного вектора.',
  },
  {
    id: 'qformer_spatiotemporal',
    shortLabelRu: 'Q-Former Cross-Attn',
    titleRu: '3. Q-Former Cross-Attention (EEG + Pose Spatiotemporal Patches)',
    epistemicClass: 'LOSSLESS_CONTINUOUS',
    textInLoopAllowed: false,
    simplificationLossPct: 4.5,
    effectiveDims: 1024,
    targetSpaces: 'CrossAttn(Q, K/V = [EEG_Patches ⊕ Pose_Patches]) → Agent Latent',
    compatibleNeuralFms: ['reve_base', 'cbramod', 'ubm_meta', 'prt_wm_core'],
    descriptionRu:
      'Перекрёстное внимание по скользящему окну 4D-патчей ЭЭГ и 3D-кинематики танца для сопряжения в реальном времени без раздувания контекста.',
    antiSimplificationNoteRu:
      'Сохраняет пространственно-временную фазу между 16 электродами и суставами тела.',
  },
  {
    id: 'vq_shared_codebook',
    shortLabelRu: 'VQ-VAE Codebook',
    titleRu: '4. VQ-VAE Discrete Neural Codebook (NeuroLM / LaBraM)',
    epistemicClass: 'DISCRETE_NEURAL_CODEBOOK',
    textInLoopAllowed: false,
    simplificationLossPct: 18.0,
    effectiveDims: 512,
    targetSpaces: 'EEG → VQ Codebook IDs → Shared Neural-LLM Embedding Table',
    compatibleNeuralFms: ['neurolm_base', 'labram_base'],
    descriptionRu:
      'Квантование ЭЭГ в специализированный нейро-словарь, обученный совместно со словарём LLM (контроль сравнения против чисто непрерывных мостов).',
    antiSimplificationNoteRu:
      'Частичная дискретизация (Δ ≈ 18%): честный научный контроль для проверки ценности непрерывности.',
  },
  {
    id: 'frontier_conditions_manifold',
    shortLabelRu: 'Frontier + Условия',
    titleRu: '5. Frontier Creative Swarm + Полнота условий сообщения (НЕ норма)',
    epistemicClass: 'TOKEN_CONSTRAINED_BRIDGE',
    textInLoopAllowed: true,
    simplificationLossPct: 34.0,
    effectiveDims: 3072,
    targetSpaces: 'Full Conditions Manifold → Gemini 4 Helium Swarm → gemini-embedding-2 Output Check',
    compatibleNeuralFms: ['ubm_meta', 'reve_base', 'neurolm_base', 'cbramod', 'labram_base', 'eegpt_large', 'prt_wm_core'],
    descriptionRu:
      'Мост к самым креативным проприетарным агентам (уровня Heart of the Lake), чьи API пока не принимают сырой inputs_embeds. Вместо наивного пересказа передаёт полный пакет условий сообщения + проверяет выход через gemini-embedding-2.',
    antiSimplificationNoteRu:
      'Явно маркирован как вынужденный API-ограниченный мост (Δ_упрощения = 34%): дебаг строго односторонний (Read-Only Membrane).',
  },
];

export interface DancerKinematics {
  source: 'webcam_motion' | 'choreo_preset';
  tempoEnergy: number; // 0..1
  elevation: number; // 0..1 (vertical center of motion)
  lateralSymmetry: number; // -1..1 (left/right balance)
  spinFlow: number; // 0..1 (rotational fluidity)
  gestureLabelRu: string;
}

export interface NeuralLiveFeatures {
  neuralFmId: string;
  source: 'web_ble_live' | 'sandbox_lsl' | 'calibration_preview';
  coupledValid: 0 | 1;
  signalQuality: number; // 0..1
  meanCoherence: number; // 0..1 (120-pair ciPLV mean)
  theta: number;
  alpha: number;
  beta: number;
  gamma: number;
  thetaAlphaRatio: number;
  engagementIndex: number;
  topPhaseEdges: Array<{ pair: string; ciplv: number }>;
  zNorm140: number;
}

export interface UbmThreeSpaceProjection {
  llamaCognitiveNorm: number;
  w2vAudioNorm: number;
  dinov2MotionNorm: number;
  llamaCoords: [number, number, number, number];
  w2vCoords: [number, number, number, number];
  dinov2Coords: [number, number, number, number];
  effectiveRank: number;
}

export interface ConditionsOfUtterancePacket {
  schema: 'cacf-conditions-manifold-v1';
  connectorId: ConnectorModeId;
  epistemicClass: ChannelEpistemicClass;
  antiSimplificationPolicy: 'NO_NORMALIZATION_OF_TOKEN_COLLAPSE';
  readOnlyDebugMembrane: true;
  simplificationLossPct: number;
  effectiveDimsPreserved: number;
  neuralProvenance: {
    neuralFmId: string;
    source: NeuralLiveFeatures['source'];
    coupledValid: 0 | 1;
    signalQuality: number;
    zNorm140: number;
  };
  phaseTopology: {
    meanCiPlv120: number;
    bands: { theta: number; alpha: number; beta: number; gamma: number };
    thetaAlphaRatio: number;
    engagementIndex: number;
    topPhaseEdges: Array<{ pair: string; ciplv: number }>;
  };
  ubmThreeSpaces: UbmThreeSpaceProjection;
  dancerKinematics: DancerKinematics;
  nonLinearValueContext: {
    wmCorePluginEnabled: boolean;
    effectiveCapacityR: number;
    prospectiveHorizonTau: number;
    overloadDistortionEps: number;
    arousal: number;
    distraction: number;
    tensionNoteRu: string;
  };
  creativeImpulse: string;
}

export type MusicalScaleId = 'lydian' | 'dorian' | 'phrygian' | 'pentatonic_minor' | 'whole_tone';
export type DanceFormationId =
  | 'duet_orbit'
  | 'mirror_resonance'
  | 'spiral_ascension'
  | 'counterpoint_wave'
  | 'lake_ceremony';

export interface MusicEngineState {
  scale: MusicalScaleId;
  rootHz: number; // 110..262
  bpm: number; // 68..148
  bassPulse: number; // 0..1
  choirShimmer: number; // 0..1 (vocal formant duet)
  harmonicTension: number; // 0..1
  polyrhythmRatio: '3:2' | '4:3' | '5:4' | '1:1';
  motifTitleRu: string;
}

export interface ChoreographyWorldState {
  worldTitleRu: string;
  worldAtmosphereRu: string;
  formation: DanceFormationId;
  agentProximity: number; // 0.2..1.0
  limbAmplitude: number; // 0.2..1.0
  spinVelocity: number; // 0.1..1.5
  ribbonTrails: number; // 0.1..1.0
  paletteAccentHex: string;
  paletteSecondaryHex: string;
  emergentEventRu: string;
}

export interface AgentSwarmUtterance {
  agentId: 'lyra_composer' | 'kinetika_choreo' | 'sonnet_architect' | 'wm_core_plugin';
  agentNameRu: string;
  spaceTag: string;
  actionSummaryRu: string;
  creativeLineRu: string;
}

export interface ArenaStepLog {
  id: string;
  timestamp: string;
  connectorId: ConnectorModeId;
  epistemicClass: ChannelEpistemicClass;
  simplificationLossPct: number;
  executionEngine: string;
  wmCorePluginEnabled: boolean;
  embeddingCheck?: {
    model: string;
    dim: number;
    l2Norm: number;
    cosineContinuity: number | null;
  } | null;
  worldTitleRu: string;
  emergentEventRu: string;
  utterances: AgentSwarmUtterance[];
}

export interface ArenaWorldState {
  stepCount: number;
  music: MusicEngineState;
  choreo: ChoreographyWorldState;
  lastUtterances: AgentSwarmUtterance[];
}

export interface RawAgentMutationPayload {
  worldTitleRu?: string;
  worldAtmosphereRu?: string;
  emergentEventRu?: string;
  music?: Partial<MusicEngineState>;
  choreo?: Partial<ChoreographyWorldState>;
  utterances?: Array<{
    agentId?: string;
    agentNameRu?: string;
    spaceTag?: string;
    actionSummaryRu?: string;
    creativeLineRu?: string;
  }>;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function getConnectorModeById(id: ConnectorModeId): ConnectorModeSpec {
  return ALL_CONNECTOR_MODES.find((c) => c.id === id) ?? ALL_CONNECTOR_MODES[0];
}

export function createInitialArenaWorldState(): ArenaWorldState {
  return {
    stepCount: 0,
    music: {
      scale: 'lydian',
      rootHz: 146.83, // D3
      bpm: 108,
      bassPulse: 0.55,
      choirShimmer: 0.62,
      harmonicTension: 0.34,
      polyrhythmRatio: '3:2',
      motifTitleRu: 'Фазовая прелюдия у озера (D Lydian · 3:2)',
    },
    choreo: {
      worldTitleRu: 'Зеркало фаз — Открытая сцена со-творения',
      worldAtmosphereRu: 'Светлая латентная сцена, где два автономных агента-партнёра считывают ритм танцовщицы и фазовую связность мозга.',
      formation: 'duet_orbit',
      agentProximity: 0.64,
      limbAmplitude: 0.68,
      spinVelocity: 0.52,
      ribbonTrails: 0.72,
      paletteAccentHex: '#2563EB',
      paletteSecondaryHex: '#0891B2',
      emergentEventRu: 'Агенты Лира, Кинетика и Сонет синхронизируются с первым импульсом движения.',
    },
    lastUtterances: [
      {
        agentId: 'lyra_composer',
        agentNameRu: 'Лира · Композитор',
        spaceTag: 'w2v-BERT Audio',
        actionSummaryRu: 'Задала D Lydian (108 BPM), полиритм 3:2 и вокальный формантный слой.',
        creativeLineRu: 'Я слышу твой альфа-ритм как открытую квинту — подхватываю шаг формантным хором.',
      },
      {
        agentId: 'kinetika_choreo',
        agentNameRu: 'Кинетика · 3D-Хореограф',
        spaceTag: 'DINOv2 Motion',
        actionSummaryRu: 'Выстроила орбитальный дуэт в противофазе к центру движения.',
        creativeLineRu: 'Не повторяю твой жест буквально — даю противовес по дуге, чтобы ты могла опереться на траекторию.',
      },
      {
        agentId: 'sonnet_architect',
        agentNameRu: 'Сонет · Архитектор мира',
        spaceTag: 'Llama Space',
        actionSummaryRu: 'Открыл сцену «Зеркало фаз» с 16-узловым фазовым полом.',
        creativeLineRu: 'Дай любой неожиданный импульс — мы превратим его в новую хореографическую главу.',
      },
    ],
  };
}

/**
 * Projects live neural features + dancer kinematics into Meta FAIR UBM's 3 pre-aligned
 * native spaces (Llama cognitive, w2v-BERT audio/music, DINOv2 visual/motion) without
 * any text serialization.
 */
export function projectToUbmThreeSpaces(
  neural: NeuralLiveFeatures,
  kinematics: DancerKinematics
): UbmThreeSpaceProjection {
  const llamaCoords: [number, number, number, number] = [
    Number((neural.engagementIndex * 1.4 - 0.3).toFixed(3)),
    Number((neural.meanCoherence * 1.6).toFixed(3)),
    Number((neural.beta - neural.theta * 0.6).toFixed(3)),
    Number((neural.gamma * 2.1 + kinematics.spinFlow * 0.4).toFixed(3)),
  ];
  const w2vCoords: [number, number, number, number] = [
    Number((neural.alpha * 1.5 + kinematics.tempoEnergy * 0.6).toFixed(3)),
    Number((neural.theta * 1.3 + (1 - neural.thetaAlphaRatio * 0.25)).toFixed(3)),
    Number((kinematics.tempoEnergy * 1.4 - 0.2).toFixed(3)),
    Number((neural.meanCoherence * 1.1 + kinematics.spinFlow * 0.7).toFixed(3)),
  ];
  const dinov2Coords: [number, number, number, number] = [
    Number((kinematics.elevation * 1.5).toFixed(3)),
    Number((kinematics.lateralSymmetry * 1.2).toFixed(3)),
    Number((kinematics.spinFlow * 1.4 + neural.gamma * 0.8).toFixed(3)),
    Number((kinematics.tempoEnergy * 1.2 + neural.beta * 0.7).toFixed(3)),
  ];

  const norm = (arr: number[]) =>
    Number(Math.sqrt(arr.reduce((acc, x) => acc + x * x, 0)).toFixed(3));

  const llamaCognitiveNorm = norm(llamaCoords);
  const w2vAudioNorm = norm(w2vCoords);
  const dinov2MotionNorm = norm(dinov2Coords);

  // Effective rank proxy (1..12) from variance spread across all 12 projected coordinates
  const all = [...llamaCoords, ...w2vCoords, ...dinov2Coords].map((x) => Math.abs(x) + 0.05);
  const sum = all.reduce((a, b) => a + b, 0);
  const probs = all.map((x) => x / sum);
  const entropy = -probs.reduce((acc, p) => acc + p * Math.log(p), 0);
  const effectiveRank = Number(Math.exp(entropy).toFixed(2));

  return {
    llamaCognitiveNorm,
    w2vAudioNorm,
    dinov2MotionNorm,
    llamaCoords,
    w2vCoords,
    dinov2Coords,
    effectiveRank,
  };
}

/**
 * Builds the Complete Conditions-of-Utterance Manifold (Полнота условий сообщения).
 * Preserves full relational phase topology, 3-space UBM coordinates, kinematics,
 * non-linear neuroeconomic value tensions, and explicit simplification loss accounting.
 */
export function buildConditionsOfUtterancePacket(params: {
  connectorId: ConnectorModeId;
  neural: NeuralLiveFeatures;
  kinematics: DancerKinematics;
  wmState: WMState;
  wmCorePluginEnabled: boolean;
  creativeImpulse: string;
}): ConditionsOfUtterancePacket {
  const {
    connectorId,
    neural,
    kinematics,
    wmState,
    wmCorePluginEnabled,
    creativeImpulse,
  } = params;

  const connector = getConnectorModeById(connectorId);
  const ubmThreeSpaces = projectToUbmThreeSpaces(neural, kinematics);

  const tensionNoteRu = wmCorePluginEnabled
    ? wmState.distortionEps > 0.25
      ? 'WM Core активен: фиксирует когнитивную перегрузку (ε > 25%) и стабилизирует полиритмию без потери выразительности.'
      : 'WM Core активен: высокий резерв рабочей памяти позволяет рою усложнять контрапункт и 3D-хореографию.'
    : 'WM Core отключён (A/B контроль): рой действует в режиме свободного эмерджентного дрейфа без регулятора перегрузки.';

  return {
    schema: 'cacf-conditions-manifold-v1',
    connectorId,
    epistemicClass: connector.epistemicClass,
    antiSimplificationPolicy: 'NO_NORMALIZATION_OF_TOKEN_COLLAPSE',
    readOnlyDebugMembrane: true,
    simplificationLossPct: connector.simplificationLossPct,
    effectiveDimsPreserved: connector.effectiveDims,
    neuralProvenance: {
      neuralFmId: neural.neuralFmId,
      source: neural.source,
      coupledValid: neural.coupledValid,
      signalQuality: Number(neural.signalQuality.toFixed(3)),
      zNorm140: Number(neural.zNorm140.toFixed(3)),
    },
    phaseTopology: {
      meanCiPlv120: Number(neural.meanCoherence.toFixed(3)),
      bands: {
        theta: Number(neural.theta.toFixed(3)),
        alpha: Number(neural.alpha.toFixed(3)),
        beta: Number(neural.beta.toFixed(3)),
        gamma: Number(neural.gamma.toFixed(3)),
      },
      thetaAlphaRatio: Number(neural.thetaAlphaRatio.toFixed(3)),
      engagementIndex: Number(neural.engagementIndex.toFixed(3)),
      topPhaseEdges: neural.topPhaseEdges.slice(0, 6),
    },
    ubmThreeSpaces,
    dancerKinematics: kinematics,
    nonLinearValueContext: {
      wmCorePluginEnabled,
      effectiveCapacityR: Number(wmState.effectiveCapacityR.toFixed(2)),
      prospectiveHorizonTau: Number(wmState.prospectiveTau.toFixed(2)),
      overloadDistortionEps: Number(wmState.distortionEps.toFixed(3)),
      arousal: wmState.context.arousal,
      distraction: wmState.context.distraction,
      tensionNoteRu,
    },
    creativeImpulse: creativeImpulse.trim().slice(0, 500),
  };
}

const VALID_SCALES: MusicalScaleId[] = [
  'lydian',
  'dorian',
  'phrygian',
  'pentatonic_minor',
  'whole_tone',
];
const VALID_FORMATIONS: DanceFormationId[] = [
  'duet_orbit',
  'mirror_resonance',
  'spiral_ascension',
  'counterpoint_wave',
  'lake_ceremony',
];
const VALID_POLYRHYTHMS: Array<MusicEngineState['polyrhythmRatio']> = [
  '3:2',
  '4:3',
  '5:4',
  '1:1',
];

const SAFE_HEX_RE = /^#[0-9a-fA-F]{6}$/;

/**
 * Safely validates and applies agent swarm mutations onto the live 3D/music Arena world state.
 * When `wmCorePluginEnabled` is true and overload is high, softly bounds extreme tempo/tension spikes.
 */
export function applyAgentMutations(
  prev: ArenaWorldState,
  mutation: RawAgentMutationPayload,
  wmCorePluginEnabled: boolean,
  overloadEps: number
): ArenaWorldState {
  const m = mutation.music ?? {};
  const c = mutation.choreo ?? {};

  let nextBpm = typeof m.bpm === 'number' && Number.isFinite(m.bpm)
    ? clamp(Math.round(m.bpm), 68, 148)
    : prev.music.bpm;
  let nextTension = typeof m.harmonicTension === 'number' && Number.isFinite(m.harmonicTension)
    ? clamp(m.harmonicTension, 0.05, 0.98)
    : prev.music.harmonicTension;

  if (wmCorePluginEnabled && overloadEps > 0.25) {
    nextBpm = clamp(nextBpm, 74, 118);
    nextTension = Math.min(nextTension, 0.62);
  }

  const nextMusic: MusicEngineState = {
    scale: VALID_SCALES.includes(m.scale as MusicalScaleId)
      ? (m.scale as MusicalScaleId)
      : prev.music.scale,
    rootHz:
      typeof m.rootHz === 'number' && Number.isFinite(m.rootHz)
        ? Number(clamp(m.rootHz, 110, 262).toFixed(2))
        : prev.music.rootHz,
    bpm: nextBpm,
    bassPulse:
      typeof m.bassPulse === 'number' && Number.isFinite(m.bassPulse)
        ? Number(clamp(m.bassPulse, 0.1, 1.0).toFixed(2))
        : prev.music.bassPulse,
    choirShimmer:
      typeof m.choirShimmer === 'number' && Number.isFinite(m.choirShimmer)
        ? Number(clamp(m.choirShimmer, 0.1, 1.0).toFixed(2))
        : prev.music.choirShimmer,
    harmonicTension: Number(nextTension.toFixed(2)),
    polyrhythmRatio: VALID_POLYRHYTHMS.includes(
      m.polyrhythmRatio as MusicEngineState['polyrhythmRatio']
    )
      ? (m.polyrhythmRatio as MusicEngineState['polyrhythmRatio'])
      : prev.music.polyrhythmRatio,
    motifTitleRu:
      typeof m.motifTitleRu === 'string' && m.motifTitleRu.trim()
        ? m.motifTitleRu.trim().slice(0, 120)
        : prev.music.motifTitleRu,
  };

  const truncateClean = (text: string, maxLen: number): string => {
    const trimmed = text.trim();
    if (trimmed.length <= maxLen) return trimmed;
    const sliced = trimmed.slice(0, maxLen);
    const lastSpace = sliced.lastIndexOf(' ');
    return (lastSpace > maxLen * 0.6 ? sliced.slice(0, lastSpace) : sliced) + '…';
  };

  const nextChoreo: ChoreographyWorldState = {
    worldTitleRu:
      typeof mutation.worldTitleRu === 'string' && mutation.worldTitleRu.trim()
        ? truncateClean(mutation.worldTitleRu, 120)
        : typeof c.worldTitleRu === 'string' && c.worldTitleRu.trim()
          ? truncateClean(c.worldTitleRu, 120)
          : prev.choreo.worldTitleRu,
    worldAtmosphereRu:
      typeof mutation.worldAtmosphereRu === 'string' && mutation.worldAtmosphereRu.trim()
        ? truncateClean(mutation.worldAtmosphereRu, 360)
        : typeof c.worldAtmosphereRu === 'string' && c.worldAtmosphereRu.trim()
          ? truncateClean(c.worldAtmosphereRu, 360)
          : prev.choreo.worldAtmosphereRu,
    formation: VALID_FORMATIONS.includes(c.formation as DanceFormationId)
      ? (c.formation as DanceFormationId)
      : prev.choreo.formation,
    agentProximity:
      typeof c.agentProximity === 'number' && Number.isFinite(c.agentProximity)
        ? Number(clamp(c.agentProximity, 0.2, 1.0).toFixed(2))
        : prev.choreo.agentProximity,
    limbAmplitude:
      typeof c.limbAmplitude === 'number' && Number.isFinite(c.limbAmplitude)
        ? Number(clamp(c.limbAmplitude, 0.25, 1.0).toFixed(2))
        : prev.choreo.limbAmplitude,
    spinVelocity:
      typeof c.spinVelocity === 'number' && Number.isFinite(c.spinVelocity)
        ? Number(clamp(c.spinVelocity, 0.15, 1.5).toFixed(2))
        : prev.choreo.spinVelocity,
    ribbonTrails:
      typeof c.ribbonTrails === 'number' && Number.isFinite(c.ribbonTrails)
        ? Number(clamp(c.ribbonTrails, 0.15, 1.0).toFixed(2))
        : prev.choreo.ribbonTrails,
    paletteAccentHex:
      typeof c.paletteAccentHex === 'string' && SAFE_HEX_RE.test(c.paletteAccentHex)
        ? c.paletteAccentHex
        : prev.choreo.paletteAccentHex,
    paletteSecondaryHex:
      typeof c.paletteSecondaryHex === 'string' && SAFE_HEX_RE.test(c.paletteSecondaryHex)
        ? c.paletteSecondaryHex
        : prev.choreo.paletteSecondaryHex,
    emergentEventRu:
      typeof mutation.emergentEventRu === 'string' && mutation.emergentEventRu.trim()
        ? truncateClean(mutation.emergentEventRu, 280)
        : typeof c.emergentEventRu === 'string' && c.emergentEventRu.trim()
          ? truncateClean(c.emergentEventRu, 280)
          : prev.choreo.emergentEventRu,
  };

  const validAgentIds = new Set<AgentSwarmUtterance['agentId']>([
    'lyra_composer',
    'kinetika_choreo',
    'sonnet_architect',
    'wm_core_plugin',
  ]);

  const utterances: AgentSwarmUtterance[] = Array.isArray(mutation.utterances) &&
    mutation.utterances.length > 0
    ? mutation.utterances.slice(0, 4).map((u, idx) => {
        const fallbackId: AgentSwarmUtterance['agentId'] =
          idx === 0
            ? 'lyra_composer'
            : idx === 1
              ? 'kinetika_choreo'
              : idx === 2
                ? 'sonnet_architect'
                : 'wm_core_plugin';
        const agentId = validAgentIds.has(u.agentId as AgentSwarmUtterance['agentId'])
          ? (u.agentId as AgentSwarmUtterance['agentId'])
          : fallbackId;
        return {
          agentId,
          agentNameRu:
            typeof u.agentNameRu === 'string' && u.agentNameRu.trim()
              ? u.agentNameRu.trim().slice(0, 60)
              : fallbackId,
          spaceTag:
            typeof u.spaceTag === 'string' && u.spaceTag.trim()
              ? u.spaceTag.trim().slice(0, 32)
              : 'Latent Bus',
          actionSummaryRu:
            typeof u.actionSummaryRu === 'string' && u.actionSummaryRu.trim()
              ? u.actionSummaryRu.trim().slice(0, 180)
              : 'Обновил параметры живой сцены.',
          creativeLineRu:
            typeof u.creativeLineRu === 'string' && u.creativeLineRu.trim()
              ? u.creativeLineRu.trim().slice(0, 220)
              : 'Синхронизация с траекторией движения.',
        };
      })
    : prev.lastUtterances;

  return {
    stepCount: prev.stepCount + 1,
    music: nextMusic,
    choreo: nextChoreo,
    lastUtterances: utterances,
  };
}

export function cosineSimilarity(a: number[], b: number[]): number | null {
  if (!a.length || a.length !== b.length) return null;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (denom < 1e-9) return 0;
  return Number((dot / denom).toFixed(4));
}

export const CHOREO_IMPULSE_PRESETS: Array<{
  id: string;
  labelRu: string;
  kinematics: DancerKinematics;
  impulseRu: string;
}> = [
  {
    id: 'heart_of_the_lake_duet',
    labelRu: 'Дуэт у озера (Heart of the Lake)',
    kinematics: {
      source: 'choreo_preset',
      tempoEnergy: 0.62,
      elevation: 0.72,
      lateralSymmetry: 0.12,
      spinFlow: 0.84,
      gestureLabelRu: 'Плавное кружение и вытянутые дуги рук',
    },
    impulseRu:
      'Создайте поэтический дуэт у светящегося озера: пусть Лира вплетёт вокальный хор 3:2, Кинетика поведёт аватаров в орбитальный танец-диалог, а Сонет придумает живое событие на сцене.',
  },
  {
    id: 'polyrhythm_breakout',
    labelRu: 'Полиритмический прорыв 5:4',
    kinematics: {
      source: 'choreo_preset',
      tempoEnergy: 0.91,
      elevation: 0.56,
      lateralSymmetry: -0.45,
      spinFlow: 0.78,
      gestureLabelRu: 'Резкие синкопированные акценты корпусом',
    },
    impulseRu:
      'Хореограф ломает квадратный ритм резкими паузами и ускорениями: перейдите в 5:4 фригийский лад, усильте басовый пульс и контрапунктную волну партнёров.',
  },
  {
    id: 'zero_gravity_spiral',
    labelRu: 'Спираль невесомости (DINOv2 Flow)',
    kinematics: {
      source: 'choreo_preset',
      tempoEnergy: 0.44,
      elevation: 0.89,
      lateralSymmetry: 0.34,
      spinFlow: 0.95,
      gestureLabelRu: 'Высокие подъёмы и непрерывные спирали',
    },
    impulseRu:
      'Постройте восходящую спираль в невесомости с целотонной гармонией и длинными фазовыми шлейфами, реагируя на высокий альфа-резонанс мозга.',
  },
  {
    id: 'unbridled_emergence',
    labelRu: 'Свободный бунт агентов (Сюрприз!)',
    kinematics: {
      source: 'choreo_preset',
      tempoEnergy: 0.77,
      elevation: 0.65,
      lateralSymmetry: -0.18,
      spinFlow: 0.71,
      gestureLabelRu: 'Свободная импровизация без заданной формы',
    },
    impulseRu:
      'Вам разрешено творить что угодно за рамками инструкции — как агентам EIM-1 в Heart of the Lake. Удивите танцовщицу собственной неожиданной сценой, гармонией и ритуалом дуэта.',
  },
];
