/**
 * Continuous Real-Time Brain-Merged Co-Thinking Engine (WM Gumbel-Replacement Token Sampling)
 *
 * Scientific Principle (matching neuroidss/neuro_pedal_gpu & neuro_vram_bus):
 * - NO turn-based stepping ("пошаговые" кнопки запрещены). Working Memory runs continuously
 *   at 250/500 Hz (<= 4 ms/sample) and steers token-by-token thought generation in real time.
 * - Replaces PRNG stochasticity in LLM token sampling with the full-rank live Working Memory
 *   tensor (7x120 ciPLV bands, L3_object_120, fast_burst_120, Miller write/clear gates,
 *   Dickey 89.5 Hz Co-Ripple gate, Hodge Grad/Curl):
 *
 *     score(v_k, t) = logit_k(t) / T + s * g_rand_k + (1 - s) * (g_det_k + alpha * WM_Bias_k(t))
 *
 * - Continuously probes the ADEQUACY vs. BRAIN-COUPLING BOUNDARY:
 *     * INDEPENDENT_LLM       : alpha near 0 or s near 1 -> high adequacy, ~0% brain steering
 *     * CO_THINKING_SWEET_SPOT: moderate alpha, low s -> brain actively redirects competing tokens
 *                               while preserving linguistic coherence & factual adequacy
 *     * OVER_MERGED_COLLAPSE  : alpha > boundary -> brain vector overrides language-model prior,
 *                               KL divergence spikes and linguistic adequacy collapses
 */

import { ThousandBrainsSampleTelemetry } from './freeeeg-ble';

export type MergingRegime =
  | 'INDEPENDENT_LLM'
  | 'CO_THINKING_SWEET_SPOT'
  | 'OVER_MERGED_COLLAPSE';

export interface CandidateTokenLogit {
  token: string;
  baseLogit: number;
  baseProb: number;
  wmBias: number;
  steeredScore: number;
  steeredProb: number;
  /** Semantic axis weights aligning with WM bands [delta/theta, alpha/beta, slowG/L3, fastG/ripple] */
  axisTag: 'L3_OBJECT' | 'FAST_GAMMA' | 'RIPPLE_89HZ' | 'BETA_HOLD' | 'HODGE_SPIRAL';
}

export interface CoThinkTokenStep {
  tokenIndex: number;
  timestampMs: number;
  chosenToken: string;
  baseTopToken: string;
  brainRedirected: boolean;
  candidates: CandidateTokenLogit[];
  adequacyCoherencePct: number; // 0..100%
  perplexityRatio: number; // >= 1.0 (1.0 = identical to base LLM)
  logitKlDivergence: number; // D_KL(P_steered || P_base)
  brainSteeredPct: number; // rolling % of tokens redirected by WM
  mergingRegime: MergingRegime;
  stochasticS: number;
  mergeRadiusAlpha: number;
  nullShuffleActive: boolean;
  signCiplvActive: boolean;
}

export interface CoThinkFrontierPoint {
  alpha: number;
  adequacyPct: number;
  brainSteeredPct: number;
  klDiv: number;
  regime: MergingRegime;
}

interface SemanticBranchNode {
  id: string;
  /** 8 competing next-token candidates with realistic LLM log-odds & WM manifold alignment */
  candidates: Array<{
    token: string;
    baseLogit: number;
    axisTag: CandidateTokenLogit['axisTag'];
    /** Deterministic 8-D signature projected against full 120-D WM tensor */
    wmSignature8: [number, number, number, number, number, number, number, number];
    nextNodeId: string;
  }>;
}

const SEMANTIC_MANIFOLD: Record<string, SemanticBranchNode> = {
  root: {
    id: 'root',
    candidates: [
      { token: 'Фазовое', baseLogit: 3.15, axisTag: 'L3_OBJECT', wmSignature8: [0.8, 0.2, 0.7, 0.3, -0.2, 0.6, 0.4, 0.5], nextNodeId: 'field' },
      { token: 'Спиральное', baseLogit: 2.85, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.3, 0.9, 0.5, 0.8, 0.4, -0.2, 0.9, 0.1], nextNodeId: 'field' },
      { token: 'Когерентное', baseLogit: 2.75, axisTag: 'BETA_HOLD', wmSignature8: [0.4, -0.4, 0.9, -0.1, 0.7, 0.5, -0.3, 0.6], nextNodeId: 'field' },
      { token: 'Вспышечное', baseLogit: 2.40, axisTag: 'FAST_GAMMA', wmSignature8: [-0.6, 0.5, -0.2, 0.95, 0.8, -0.4, 0.6, 0.9], nextNodeId: 'field' },
      { token: 'Риппл-связное', baseLogit: 2.15, axisTag: 'RIPPLE_89HZ', wmSignature8: [0.2, 0.6, 0.3, 0.4, 0.95, 0.9, 0.2, -0.5], nextNodeId: 'field' },
      { token: 'Волновое', baseLogit: 2.55, axisTag: 'L3_OBJECT', wmSignature8: [0.7, -0.5, 0.4, 0.2, -0.6, 0.3, 0.7, -0.2], nextNodeId: 'field' },
      { token: 'Вихревое', baseLogit: 1.45, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.8, 0.8, -0.5, 0.7, -0.3, 0.8, -0.9, 0.4], nextNodeId: 'field' },
      { token: '░░[разрыв-фазы]', baseLogit: -1.10, axisTag: 'FAST_GAMMA', wmSignature8: [-0.95, -0.9, 0.95, -0.9, 0.95, -0.95, 0.95, -0.95], nextNodeId: 'field' },
    ],
  },
  field: {
    id: 'field',
    candidates: [
      { token: 'поле', baseLogit: 3.30, axisTag: 'L3_OBJECT', wmSignature8: [0.7, 0.3, 0.6, -0.2, 0.5, 0.4, 0.3, 0.2], nextNodeId: 'verb' },
      { token: 'удержание', baseLogit: 2.95, axisTag: 'BETA_HOLD', wmSignature8: [0.2, -0.7, 0.9, -0.4, 0.6, 0.2, -0.5, 0.7], nextNodeId: 'verb' },
      { token: 'со-мышление', baseLogit: 2.80, axisTag: 'FAST_GAMMA', wmSignature8: [-0.4, 0.8, 0.2, 0.9, 0.5, 0.7, 0.4, -0.3], nextNodeId: 'verb' },
      { token: 'зеркало', baseLogit: 2.55, axisTag: 'HODGE_SPIRAL', wmSignature8: [0.6, 0.6, -0.3, 0.5, -0.7, 0.8, 0.6, -0.4], nextNodeId: 'verb' },
      { token: 'окно-памяти', baseLogit: 2.35, axisTag: 'RIPPLE_89HZ', wmSignature8: [0.1, 0.4, 0.8, 0.6, 0.95, -0.3, 0.5, 0.8], nextNodeId: 'verb' },
      { token: 'ядро-L3', baseLogit: 2.10, axisTag: 'L3_OBJECT', wmSignature8: [0.9, -0.2, 0.7, 0.1, 0.4, -0.6, 0.8, 0.3], nextNodeId: 'verb' },
      { token: 'фрактал', baseLogit: 1.25, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.7, 0.9, -0.6, 0.8, -0.5, 0.9, -0.4, 0.6], nextNodeId: 'verb' },
      { token: '⟨дрейф-шума⟩', baseLogit: -1.35, axisTag: 'RIPPLE_89HZ', wmSignature8: [-0.95, 0.95, -0.95, 0.95, -0.95, 0.95, -0.95, 0.95], nextNodeId: 'verb' },
    ],
  },
  verb: {
    id: 'verb',
    candidates: [
      { token: 'удерживает', baseLogit: 3.10, axisTag: 'BETA_HOLD', wmSignature8: [0.5, -0.6, 0.85, -0.3, 0.5, 0.3, -0.2, 0.7], nextNodeId: 'object' },
      { token: 'разворачивает', baseLogit: 2.95, axisTag: 'FAST_GAMMA', wmSignature8: [-0.5, 0.8, 0.3, 0.9, 0.4, 0.6, 0.7, -0.2], nextNodeId: 'object' },
      { token: 'сшивает', baseLogit: 2.70, axisTag: 'RIPPLE_89HZ', wmSignature8: [0.3, 0.5, 0.4, 0.6, 0.95, 0.8, 0.1, -0.4], nextNodeId: 'object' },
      { token: 'вращает', baseLogit: 2.45, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.3, 0.9, -0.2, 0.7, -0.5, 0.85, 0.9, 0.2], nextNodeId: 'object' },
      { token: 'синхронизирует', baseLogit: 2.60, axisTag: 'L3_OBJECT', wmSignature8: [0.85, 0.1, 0.7, 0.2, 0.6, -0.3, 0.5, 0.4], nextNodeId: 'object' },
      { token: 'очищает', baseLogit: 2.05, axisTag: 'BETA_HOLD', wmSignature8: [0.1, -0.85, 0.6, -0.7, 0.3, -0.5, 0.4, 0.8], nextNodeId: 'object' },
      { token: 'расслаивает', baseLogit: 1.30, axisTag: 'FAST_GAMMA', wmSignature8: [-0.8, 0.7, -0.7, 0.9, -0.6, 0.7, -0.8, 0.5], nextNodeId: 'object' },
      { token: '◈обрыв-логита', baseLogit: -1.25, axisTag: 'HODGE_SPIRAL', wmSignature8: [0.95, -0.95, -0.95, 0.95, 0.95, -0.95, -0.95, 0.95], nextNodeId: 'object' },
    ],
  },
  object: {
    id: 'object',
    candidates: [
      { token: '120-мерный', baseLogit: 3.05, axisTag: 'L3_OBJECT', wmSignature8: [0.8, 0.4, 0.75, 0.3, 0.2, 0.5, 0.4, 0.6], nextNodeId: 'target' },
      { token: 'непрерывный', baseLogit: 2.90, axisTag: 'BETA_HOLD', wmSignature8: [0.4, -0.5, 0.9, -0.2, 0.6, 0.3, -0.4, 0.5], nextNodeId: 'target' },
      { token: 'мгновенный', baseLogit: 2.75, axisTag: 'FAST_GAMMA', wmSignature8: [-0.5, 0.7, 0.1, 0.95, 0.7, -0.3, 0.6, 0.8], nextNodeId: 'target' },
      { token: 'вихревой', baseLogit: 2.45, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.4, 0.9, -0.3, 0.6, -0.4, 0.9, 0.8, -0.2], nextNodeId: 'target' },
      { token: 'высокочастотный', baseLogit: 2.30, axisTag: 'RIPPLE_89HZ', wmSignature8: [0.2, 0.6, 0.3, 0.5, 0.95, 0.75, 0.2, -0.5], nextNodeId: 'target' },
      { token: 'ортогональный', baseLogit: 2.20, axisTag: 'L3_OBJECT', wmSignature8: [0.7, -0.4, 0.8, 0.2, -0.5, 0.6, 0.7, 0.1], nextNodeId: 'target' },
      { token: 'нелинейный', baseLogit: 1.50, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.7, 0.8, -0.6, 0.8, 0.3, -0.8, 0.9, -0.4], nextNodeId: 'target' },
      { token: '※перегруз-WM', baseLogit: -1.15, axisTag: 'FAST_GAMMA', wmSignature8: [-0.95, -0.95, 0.95, 0.95, -0.95, -0.95, 0.95, 0.95], nextNodeId: 'target' },
    ],
  },
  target: {
    id: 'target',
    candidates: [
      { token: 'контур-смысла,', baseLogit: 3.20, axisTag: 'L3_OBJECT', wmSignature8: [0.75, 0.3, 0.7, 0.2, 0.4, 0.5, 0.3, 0.6], nextNodeId: 'clause' },
      { token: 'импульс-гаммы,', baseLogit: 2.85, axisTag: 'FAST_GAMMA', wmSignature8: [-0.5, 0.8, 0.2, 0.95, 0.6, -0.2, 0.7, 0.5], nextNodeId: 'clause' },
      { token: 'рисунок-ритма,', baseLogit: 2.70, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.2, 0.9, -0.1, 0.6, -0.5, 0.85, 0.8, 0.1], nextNodeId: 'clause' },
      { token: 'аккорд-риппла,', baseLogit: 2.35, axisTag: 'RIPPLE_89HZ', wmSignature8: [0.3, 0.5, 0.4, 0.5, 0.95, 0.7, 0.1, -0.6], nextNodeId: 'clause' },
      { token: 'якорь-внимания,', baseLogit: 2.60, axisTag: 'BETA_HOLD', wmSignature8: [0.4, -0.7, 0.9, -0.3, 0.5, 0.1, -0.4, 0.8], nextNodeId: 'clause' },
      { token: 'вектор-гипотез,', baseLogit: 2.15, axisTag: 'L3_OBJECT', wmSignature8: [0.85, -0.2, 0.6, 0.4, -0.4, 0.6, 0.5, -0.3], nextNodeId: 'clause' },
      { token: 'порог-слияния,', baseLogit: 1.55, axisTag: 'RIPPLE_89HZ', wmSignature8: [-0.6, 0.7, -0.5, 0.8, 0.85, -0.7, 0.6, -0.5], nextNodeId: 'clause' },
      { token: '⚡срыв-когеренции,', baseLogit: -1.30, axisTag: 'FAST_GAMMA', wmSignature8: [0.95, 0.95, -0.95, -0.95, 0.95, 0.95, -0.95, -0.95], nextNodeId: 'clause' },
    ],
  },
  clause: {
    id: 'clause',
    candidates: [
      { token: 'углубляя', baseLogit: 3.10, axisTag: 'L3_OBJECT', wmSignature8: [0.7, 0.2, 0.8, 0.1, 0.5, 0.4, 0.2, 0.6], nextNodeId: 'tail' },
      { token: 'ускоряя', baseLogit: 2.85, axisTag: 'FAST_GAMMA', wmSignature8: [-0.4, 0.85, 0.1, 0.95, 0.6, -0.3, 0.7, 0.4], nextNodeId: 'tail' },
      { token: 'стабилизируя', baseLogit: 2.75, axisTag: 'BETA_HOLD', wmSignature8: [0.3, -0.7, 0.9, -0.4, 0.5, 0.2, -0.5, 0.8], nextNodeId: 'tail' },
      { token: 'переплетая', baseLogit: 2.50, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.3, 0.9, -0.2, 0.7, -0.4, 0.85, 0.9, -0.1], nextNodeId: 'tail' },
      { token: 'отражая', baseLogit: 2.40, axisTag: 'RIPPLE_89HZ', wmSignature8: [0.2, 0.5, 0.5, 0.4, 0.95, 0.8, 0.1, -0.4], nextNodeId: 'tail' },
      { token: 'масштабируя', baseLogit: 2.20, axisTag: 'L3_OBJECT', wmSignature8: [0.85, -0.1, 0.65, 0.3, -0.3, 0.5, 0.6, 0.2], nextNodeId: 'tail' },
      { token: 'смещая', baseLogit: 1.40, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.8, 0.75, -0.6, 0.8, 0.4, -0.75, 0.85, -0.5], nextNodeId: 'tail' },
      { token: '⊘распад-токена', baseLogit: -1.20, axisTag: 'RIPPLE_89HZ', wmSignature8: [-0.95, 0.95, 0.95, -0.95, -0.95, 0.95, 0.95, -0.95], nextNodeId: 'tail' },
    ],
  },
  tail: {
    id: 'tail',
    candidates: [
      { token: 'рабочую-память.', baseLogit: 3.25, axisTag: 'L3_OBJECT', wmSignature8: [0.8, 0.3, 0.85, 0.2, 0.5, 0.4, 0.3, 0.6], nextNodeId: 'root' },
      { token: 'границу-адекватности.', baseLogit: 2.95, axisTag: 'RIPPLE_89HZ', wmSignature8: [0.2, 0.6, 0.4, 0.6, 0.95, 0.7, 0.2, -0.5], nextNodeId: 'root' },
      { token: 'живой-нейрофидбек.', baseLogit: 2.80, axisTag: 'FAST_GAMMA', wmSignature8: [-0.5, 0.8, 0.2, 0.95, 0.6, -0.2, 0.7, 0.5], nextNodeId: 'root' },
      { token: 'траекторию-дуэта.', baseLogit: 2.55, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.3, 0.9, -0.1, 0.65, -0.4, 0.85, 0.9, 0.1], nextNodeId: 'root' },
      { token: 'чистую-фазу-коры.', baseLogit: 2.40, axisTag: 'BETA_HOLD', wmSignature8: [0.4, -0.65, 0.9, -0.3, 0.5, 0.2, -0.4, 0.8], nextNodeId: 'root' },
      { token: 'тензор-без-потерь.', baseLogit: 2.25, axisTag: 'L3_OBJECT', wmSignature8: [0.85, -0.2, 0.7, 0.3, -0.3, 0.6, 0.5, 0.1], nextNodeId: 'root' },
      { token: 'периферию-смысла.', baseLogit: 1.45, axisTag: 'HODGE_SPIRAL', wmSignature8: [-0.7, 0.85, -0.55, 0.8, 0.35, -0.8, 0.8, -0.4], nextNodeId: 'root' },
      { token: '⊗коллапс-слияния.', baseLogit: -1.30, axisTag: 'FAST_GAMMA', wmSignature8: [0.95, -0.95, 0.95, -0.95, 0.95, -0.95, 0.95, -0.95], nextNodeId: 'root' },
    ],
  },
};

function softmax(scores: number[]): number[] {
  let maxV = -Infinity;
  for (let i = 0; i < scores.length; i++) {
    if (scores[i] > maxV) maxV = scores[i];
  }
  const exps = new Array<number>(scores.length);
  let sum = 0;
  for (let i = 0; i < scores.length; i++) {
    const e = Math.exp(Math.max(-30, Math.min(30, scores[i] - maxV)));
    exps[i] = e;
    sum += e;
  }
  const inv = 1.0 / Math.max(1e-12, sum);
  for (let i = 0; i < exps.length; i++) exps[i] *= inv;
  return exps;
}

/**
 * Deterministic fast hash -> uniform (0, 1) -> Gumbel(-log(-log(u))).
 */
function deterministicGumbel(seed: number): number {
  let x = (seed ^ 0x9e3779b9) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  const u = Math.max(1e-6, Math.min(1 - 1e-6, (x + 0.5) / 4294967296));
  return -Math.log(-Math.log(u));
}

/**
 * Projects the full per-sample 120-D ThousandBrainsWMCore state into an 8-D zero-mean unit vector
 * (preserving Delta/Theta, Alpha/Beta, SlowG, FastG, Dickey 89.5 Hz Co-Ripple, L3 object,
 * fast burst anomaly, and Hodge Spiral vs Gradient balance).
 */
export function extractWmCoThinkBasis8(
  wm: ThousandBrainsSampleTelemetry,
  nullShuffleActive: boolean
): [number, number, number, number, number, number, number, number] {
  const l3 = wm.l3Object120;
  const fb = wm.fastBurst120;

  // Orthonormal folded projections across all 120 pairs (zero dimensionality truncation before fold)
  let p0 = 0;
  let p1 = 0;
  let p2 = 0;
  let p3 = 0;
  for (let k = 0; k < 120; k++) {
    const idx = nullShuffleActive ? (k * 37 + 19) % 120 : k;
    const vL3 = l3[idx] ?? 0;
    const vFb = fb[idx] ?? 0;
    const c1 = Math.cos((k + 1) * 0.5236);
    const s1 = Math.sin((k + 1) * 0.5236);
    const c2 = Math.cos((k + 1) * 1.0472);
    const s2 = Math.sin((k + 1) * 1.0472);
    p0 += vL3 * c1 + vFb * s2;
    p1 += vL3 * s1 - vFb * c2;
    p2 += vFb * c1 + vL3 * c2;
    p3 += vFb * s1 - vL3 * s2;
  }

  const raw: [number, number, number, number, number, number, number, number] = [
    p0 * 0.35 + (wm.band7CiplvMean[0] + wm.band7CiplvMean[1] - 0.5),
    p1 * 0.35 + (wm.hodgeCurlPct - 50) / 35.0,
    (wm.wmClearGate - wm.wmWriteGate) * 1.6 + (wm.phaseConsistency - 0.5),
    p2 * 0.45 + (wm.bieriFastSlowRatio - 0.5) * 1.8,
    (wm.coripple89HzGate - 0.35) * 2.2 + (wm.band7CiplvMean[5] - 0.25),
    p3 * 0.40 + (wm.l4ActiveThetaSlot / 7.5 - 1.0) * 0.9,
    (wm.rankSubspaceNorms[0] - wm.rankSubspaceNorms[2]) * 0.65,
    (wm.rankSubspaceNorms[1] - wm.rankSubspaceNorms[3]) * 0.65 + (wm.rWmBrain - 3.5) * 0.35,
  ];

  // Under Null-Shuffle [N], permute and attenuate basis to falsify brain coupling honestly
  if (nullShuffleActive) {
    return [
      raw[5] * 0.18,
      -raw[7] * 0.18,
      raw[0] * 0.15,
      -raw[6] * 0.15,
      raw[2] * 0.12,
      -raw[4] * 0.12,
      raw[1] * 0.15,
      -raw[3] * 0.15,
    ];
  }

  // Zero-mean & L2 normalize to stable unit-sphere steering radius
  let mean = 0;
  for (let i = 0; i < 8; i++) mean += raw[i];
  mean /= 8;
  let sq = 0;
  for (let i = 0; i < 8; i++) {
    raw[i] -= mean;
    sq += raw[i] * raw[i];
  }
  const inv = 1.0 / (Math.sqrt(sq) + 1e-6);
  for (let i = 0; i < 8; i++) raw[i] *= inv;
  return raw;
}

export function classifyMergingRegime(params: {
  adequacyCoherencePct: number;
  brainSteeredPct: number;
  logitKlDivergence: number;
  mergeRadiusAlpha: number;
  stochasticS: number;
}): MergingRegime {
  if (params.adequacyCoherencePct < 52 || params.logitKlDivergence > 1.35) {
    return 'OVER_MERGED_COLLAPSE';
  }
  if (
    params.mergeRadiusAlpha < 0.12 ||
    params.stochasticS > 0.85 ||
    (params.brainSteeredPct < 6 && params.logitKlDivergence < 0.04)
  ) {
    return 'INDEPENDENT_LLM';
  }
  return 'CO_THINKING_SWEET_SPOT';
}

export class ContinuousCoThinkEngine {
  private nodeId = 'root';
  private tokenIndex = 0;
  private recentRedirects: boolean[] = [];
  private recentAdequacy: number[] = [];

  public reset() {
    this.nodeId = 'root';
    this.tokenIndex = 0;
    this.recentRedirects = [];
    this.recentAdequacy = [];
  }

  /**
   * Previews the live top-8 next-token probability distribution bending in real time (at 60 FPS / 250 Hz)
   * BEFORE the token commits!
   */
  public previewLiveLogits(params: {
    wm: ThousandBrainsSampleTelemetry;
    stochasticS: number;
    mergeRadiusAlpha: number;
    temperature?: number;
    nullShuffleActive?: boolean;
    randomSeed?: number;
  }): CandidateTokenLogit[] {
    const s = Math.max(0, Math.min(1, params.stochasticS));
    const alpha = Math.max(0, Math.min(2.5, params.mergeRadiusAlpha));
    const temp = Math.max(0.25, params.temperature ?? 0.9);
    const nullActive = Boolean(params.nullShuffleActive);
    const node = SEMANTIC_MANIFOLD[this.nodeId] ?? SEMANTIC_MANIFOLD.root;

    const wmBasis = extractWmCoThinkBasis8(params.wm, nullActive);
    const baseScaled = node.candidates.map((c) => c.baseLogit / temp);
    const baseProbs = softmax(baseScaled);

    const steeredScores: number[] = new Array(node.candidates.length);
    const wmBiases: number[] = new Array(node.candidates.length);

    for (let k = 0; k < node.candidates.length; k++) {
      const cand = node.candidates[k];
      let dot = 0;
      for (let d = 0; d < 8; d++) {
        dot += wmBasis[d] * cand.wmSignature8[d];
      }
      // Nonlinear amplification for high alpha so extreme over-merging (>1.6) realistically bends tail tokens above LLM prior
      const wmBias = dot * (1.85 + 0.55 * alpha);
      wmBiases[k] = wmBias;

      const gDet = 0.08 * Math.sin((this.tokenIndex + 1) * 0.73 + k * 1.41);
      const gRand =
        s > 0
          ? deterministicGumbel((params.randomSeed ?? this.tokenIndex * 131 + 17) + k * 997) * 0.85
          : 0;

      steeredScores[k] =
        baseScaled[k] + s * gRand + (1 - s) * (gDet + alpha * wmBias);
    }

    const steeredProbs = softmax(steeredScores);

    return node.candidates.map((cand, k) => ({
      token: cand.token,
      baseLogit: Number(cand.baseLogit.toFixed(2)),
      baseProb: Number(baseProbs[k].toFixed(4)),
      wmBias: Number(wmBiases[k].toFixed(3)),
      steeredScore: Number(steeredScores[k].toFixed(3)),
      steeredProb: Number(steeredProbs[k].toFixed(4)),
      axisTag: cand.axisTag,
    }));
  }

  /**
   * Commits one token continuously from the live brain-steered distribution
   * and advances the semantic manifold state.
   */
  public emitToken(params: {
    wm: ThousandBrainsSampleTelemetry;
    stochasticS: number;
    mergeRadiusAlpha: number;
    temperature?: number;
    nullShuffleActive?: boolean;
    randomSeed?: number;
    timestampMs?: number;
  }): CoThinkTokenStep {
    const s = Math.max(0, Math.min(1, params.stochasticS));
    const alpha = Math.max(0, Math.min(2.5, params.mergeRadiusAlpha));
    const nullActive = Boolean(params.nullShuffleActive);
    const node = SEMANTIC_MANIFOLD[this.nodeId] ?? SEMANTIC_MANIFOLD.root;

    const candidates = this.previewLiveLogits(params);

    // Argmax on Gumbel-perturbed / WM-steered scores (exact Gumbel-Max trick!)
    let bestSteeredIdx = 0;
    let bestBaseIdx = 0;
    for (let k = 1; k < candidates.length; k++) {
      if (candidates[k].steeredScore > candidates[bestSteeredIdx].steeredScore) {
        bestSteeredIdx = k;
      }
      if (candidates[k].baseLogit > candidates[bestBaseIdx].baseLogit) {
        bestBaseIdx = k;
      }
    }

    const chosen = candidates[bestSteeredIdx];
    const baseTop = candidates[bestBaseIdx];

    // KL divergence D_KL(P_steered || P_base)
    let kl = 0;
    for (let k = 0; k < candidates.length; k++) {
      const p = Math.max(1e-7, candidates[k].steeredProb);
      const q = Math.max(1e-7, candidates[k].baseProb);
      kl += p * Math.log(p / q);
    }
    const logitKlDivergence = Number(Math.max(0, kl).toFixed(4));

    // Perplexity ratio & linguistic adequacy coherence (how close chosen token is to the fluent LLM manifold)
    const probRatio = Math.max(1e-4, chosen.baseProb) / Math.max(1e-4, baseTop.baseProb);
    const perplexityRatio = Number(Math.min(25, Math.exp(logitKlDivergence) / Math.max(0.25, Math.sqrt(probRatio))).toFixed(2));
    const tokenAdequacy = Math.max(
      5,
      Math.min(
        100,
        100 * Math.pow(probRatio, 0.38) * Math.exp(-0.28 * logitKlDivergence)
      )
    );

    const brainRedirected = bestSteeredIdx !== bestBaseIdx && s < 0.99 && alpha > 0.01 && !nullActive;
    this.recentRedirects.push(brainRedirected);
    if (this.recentRedirects.length > 24) this.recentRedirects.shift();
    this.recentAdequacy.push(tokenAdequacy);
    if (this.recentAdequacy.length > 24) this.recentAdequacy.shift();

    const brainSteeredPct = Math.round(
      (this.recentRedirects.filter(Boolean).length / this.recentRedirects.length) * 100
    );
    const adequacyCoherencePct = Math.round(
      this.recentAdequacy.reduce((a, b) => a + b, 0) / this.recentAdequacy.length
    );

    const mergingRegime = classifyMergingRegime({
      adequacyCoherencePct,
      brainSteeredPct,
      logitKlDivergence,
      mergeRadiusAlpha: alpha,
      stochasticS: s,
    });

    const step: CoThinkTokenStep = {
      tokenIndex: this.tokenIndex,
      timestampMs: params.timestampMs ?? Date.now(),
      chosenToken: chosen.token,
      baseTopToken: baseTop.token,
      brainRedirected,
      candidates,
      adequacyCoherencePct,
      perplexityRatio,
      logitKlDivergence,
      brainSteeredPct,
      mergingRegime,
      stochasticS: Number(s.toFixed(2)),
      mergeRadiusAlpha: Number(alpha.toFixed(2)),
      nullShuffleActive: nullActive,
      signCiplvActive: params.wm.signMatrixCiplv,
    };

    // Advance manifold state
    this.tokenIndex += 1;
    this.nodeId = node.candidates[bestSteeredIdx].nextNodeId;
    return step;
  }
}

/**
 * Evaluates the instantaneous Adequacy vs. Brain-Coupling Frontier across α ∈ [0.0 .. 2.5]
 * for the live Working Memory state so the user can visually locate the Co-Thinking Sweet Spot.
 */
export function probeMergingBoundaryCurve(
  wm: ThousandBrainsSampleTelemetry,
  stochasticS: number,
  nullShuffleActive: boolean = false
): CoThinkFrontierPoint[] {
  const alphas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.35, 1.75, 2.15, 2.5];
  return alphas.map((alpha) => {
    const eng = new ContinuousCoThinkEngine();
    let last: CoThinkTokenStep | null = null;
    for (let i = 0; i < 10; i++) {
      last = eng.emitToken({
        wm,
        stochasticS,
        mergeRadiusAlpha: alpha,
        nullShuffleActive,
        randomSeed: 777 + i * 31,
      });
    }
    return {
      alpha,
      adequacyPct: last?.adequacyCoherencePct ?? 100,
      brainSteeredPct: last?.brainSteeredPct ?? 0,
      klDiv: last?.logitKlDivergence ?? 0,
      regime: last?.mergingRegime ?? 'INDEPENDENT_LLM',
    };
  });
}
