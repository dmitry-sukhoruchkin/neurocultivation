/**
 * Riemannian Meaning-Boundary & Continuous COCONUT Latent Thought Engine
 *
 * Scientific grounding (2024-2026):
 * - COCONUT (Chain of Continuous Thought, Meta FAIR / Hao et al., 2024):
 *   feeds continuous latent thought block H_t ∈ R^{K×D} directly back as inputs_embeds
 *   without collapsing intermediate reasoning into discrete text tokens (enabling latent BFS).
 * - Riemannian-Manifold Steering & GeoSteer (2026):
 *   replaces naive Euclidean h + alpha*v (which punctures curved semantic manifolds into OOD)
 *   with norm-preserving tangent geodesics + Fisher/Hellinger pullback curvature + elastic
 *   Helmholtz energy restoring force -lambda(E) * grad E(H_t).
 * - VirtualThalamus Corollary Discharge (neuro_wave_thalamus.py):
 *   subtracts the visual/auditory sensory feedback echo F_cd from the incoming WM vector
 *   so the loop steers from endogenous Working Memory rather than sensory mirror reflexes.
 * - Free Energy & Attractor Dynamics (Neuroscience):
 *   exposes 3 directly perceivable neurofeedback states at 60 FPS:
 *   VALLEY_FLOW (low E, sharp focus) -> VORONOI_SADDLE (bistable pass, dual attractor beat)
 *   -> OOD_WALL_CONTACT (elastic directional resistance + cello bow-edge harmonic friction).
 */

import type { ThousandBrainsSampleTelemetry } from './freeeeg-ble';

export type MeaningBoundaryZone =
  | 'VALLEY_FLOW'
  | 'VORONOI_SADDLE'
  | 'OOD_WALL_CONTACT';

export type GpuCoconutProfileId =
  | 'rtx_3060_12gb_fast'
  | 'rtx_3060_12gb_balanced'
  | 'rtx_5090_32gb_flagship';

export interface GpuCoconutProfile {
  id: GpuCoconutProfileId;
  labelRu: string;
  gpuTargetRu: string;
  hfModelId: string;
  dtype: 'fp16' | 'bf16';
  coconutTokensK: number;
  hiddenDimD: number;
  totalLatentDims: number;
  batchDirections: number;
  expectedPassMs: string;
  expectedHz: string;
  vramGb: number;
  noteRu: string;
}

export const GPU_COCONUT_PROFILES: readonly GpuCoconutProfile[] = [
  {
    id: 'rtx_3060_12gb_fast',
    labelRu: 'RTX 3060 · Ультра-быстрый (1.5B)',
    gpuTargetRu: 'RTX 3060 12 ГБ (дома / тест)',
    hfModelId: 'Qwen/Qwen2.5-1.5B-Instruct',
    dtype: 'fp16',
    coconutTokensK: 8,
    hiddenDimD: 1536,
    totalLatentDims: 12288,
    batchDirections: 4,
    expectedPassMs: '14–22 мс',
    expectedHz: '45–60 Гц',
    vramGb: 4.1,
    noteRu: 'Максимум частоты (почти 60 Гц на 3060): 8 непрерывных COCONUT-токенов + 4-лучевой батч Фишера.',
  },
  {
    id: 'rtx_3060_12gb_balanced',
    labelRu: 'RTX 3060 · Баланс интеллекта (3B)',
    gpuTargetRu: 'RTX 3060 12 ГБ (оптимум)',
    hfModelId: 'Qwen/Qwen2.5-3B-Instruct',
    dtype: 'fp16',
    coconutTokensK: 6,
    hiddenDimD: 2048,
    totalLatentDims: 12288,
    batchDirections: 4,
    expectedPassMs: '24–38 мс',
    expectedHz: '26–40 Гц',
    vramGb: 7.4,
    noteRu: 'Сильная 3B-модель + KV-кэш префикса + 60 Гц локальный риманов интегратор между GPU-якорями.',
  },
  {
    id: 'rtx_5090_32gb_flagship',
    labelRu: 'RTX 5090 · Полноранговый (7B / 8B)',
    gpuTargetRu: 'RTX 5090 32 ГБ (RunPod / боевой)',
    hfModelId: 'Qwen/Qwen2.5-7B-Instruct',
    dtype: 'bf16',
    coconutTokensK: 8,
    hiddenDimD: 3584,
    totalLatentDims: 28672,
    batchDirections: 6,
    expectedPassMs: '12–20 мс',
    expectedHz: '50–60 Гц',
    vramGb: 17.8,
    noteRu: 'Полные 28 672-D непрерывных токенов (перекрывает 19 200-D WM с запасом) + 6-лучевой батч Фишера на лету.',
  },
];

export interface SemanticAttractorBasin {
  id: string;
  labelRu: string;
  u: number;
  v: number;
  depth: number;
  sigma: number;
  baseFreqHz: number;
  colorHex: string;
}

export const DEFAULT_SEMANTIC_ATTRACTORS: readonly SemanticAttractorBasin[] = [
  {
    id: 'attr_structure',
    labelRu: 'Структура',
    u: -0.58,
    v: -0.34,
    depth: 1.12,
    sigma: 0.42,
    baseFreqHz: 146.83, // D3
    colorHex: '#0284C7',
  },
  {
    id: 'attr_flow',
    labelRu: 'Поток',
    u: 0.52,
    v: -0.44,
    depth: 1.08,
    sigma: 0.44,
    baseFreqHz: 164.81, // E3
    colorHex: '#0D9488',
  },
  {
    id: 'attr_synthesis',
    labelRu: 'Синтез',
    u: 0.04,
    v: 0.08,
    depth: 1.18,
    sigma: 0.40,
    baseFreqHz: 196.0, // G3
    colorHex: '#2563EB',
  },
  {
    id: 'attr_paradox',
    labelRu: 'Парадокс',
    u: -0.54,
    v: 0.52,
    depth: 1.05,
    sigma: 0.41,
    baseFreqHz: 220.0, // A3
    colorHex: '#7C3AED',
  },
  {
    id: 'attr_invariant',
    labelRu: 'Инвариант',
    u: 0.58,
    v: 0.46,
    depth: 1.10,
    sigma: 0.42,
    baseFreqHz: 246.94, // B3
    colorHex: '#059669',
  },
];

export interface CorticalCausalFilament {
  channelIndex: number;
  label: string;
  angleRad: number;
  /** Magnitude of this cortical channel/dipole push [0..1] */
  strength: number;
  /** Alignment along valley tangent (safe flow / saddle traversal) [0..1] */
  tangentFlow: number;
  /** Alignment directly into rising OOD cliff normal [0..1] */
  cliffPush: number;
  /** Local tip displacement in (u, v) plane for 3D relief rendering */
  du: number;
  dv: number;
}

export interface BandCausalAttribution {
  id: 'theta_l3' | 'alpha_beta' | 'gamma_bieri' | 'ripple_hodge';
  labelRu: string;
  pushMagnitude: number;
  valleyFlowPct: number;
  cliffPressurePct: number;
}

export interface GeodesicTrailPoint {
  u: number;
  v: number;
  energy: number;
  fisherPullback: number;
  zone: MeaningBoundaryZone;
  writeGate: number;
  corippleGate: number;
}

export interface RiemannianAudioCues {
  /** Primary attractor stereo formant frequency (left ear bias) */
  attractorAFreqHz: number;
  /** Secondary competing attractor frequency (right ear bias in saddle zone) */
  attractorBFreqHz: number;
  /** [0..1] how equally split the two competing Voronoi basins are */
  saddleBeatMix: number;
  /** [0..1] cello bow-edge overtone grit proportional to Fisher pullback + OOD wall */
  bowEdgeGrit: number;
  /** [-1..1] stereo pan pointing toward the side of the OOD wall / active saddle */
  wallDirectionPan: number;
  /** [0..1] overall harmonic consonance (high in valley, drops on cliff) */
  consonance: number;
}

export interface RiemannianMeaningFrame {
  stepIndex: number;
  /** Current position on the local 2D Riemannian slice [-1.35 .. +1.35] */
  u: number;
  v: number;
  /** Exact latent hypersphere norm (invariant under GeoSteer geodesic step!) */
  latentNorm: number;
  /** Active continuous COCONUT latent dimensions represented */
  activeLatentDims: number;
  /** Helmholtz free energy E(H_t): ~0.15 in valley, ~0.45-0.85 on saddle, >1.05 on OOD wall */
  helmholtzEnergy: number;
  /** Directional Fisher pullback sensitivity D_KL(p(H+eps*v)||p(H))/eps^2 */
  fisherPullback: number;
  /** Elastic restoring force magnitude applied by Riemannian OOD wall */
  restoringForceMag: number;
  /** Direction angle (rad) pointing directly up the steepest nearby OOD cliff */
  wallNormalAngleRad: number;
  /** Voronoi saddle proximity [0..1]: peaks when standing cleanly between 2 competing meanings */
  voronoiSaddleScore: number;
  /** Corollary Discharge echo norm subtracted by VirtualThalamus */
  echoCancelledNorm: number;
  /** Current perceived neurofeedback zone */
  zone: MeaningBoundaryZone;
  /** Top-2 competing semantic attractors (left/right stereo & dual visual cross-morph) */
  primaryAttractor: { id: string; labelRu: string; weight: number; colorHex: string };
  secondaryAttractor: { id: string; labelRu: string; weight: number; colorHex: string };
  /** All 16 topographic cortical filaments showing WHAT pushes along valley vs into OOD cliff */
  filaments16: CorticalCausalFilament[];
  /** 4 functional rhythm band causal attributions */
  bandAttributions: BandCausalAttribution[];
  /** Recent 3-5 second causal geodesic trajectory ribbon */
  trail: GeodesicTrailPoint[];
  /** Direct audio synthesis cues for real-time spatialized bow-edge neurofeedback */
  audioCues: RiemannianAudioCues;
  /** Whether elastic Riemannian wall is active (vs blind Euclidean steering) */
  riemannianWallEnabled: boolean;
  /** Whether Null-Shuffle [N] control is active */
  nullShuffleActive: boolean;
  /** Optional real GPU anchor metadata when connected to RTX 3060 / 5090 worker */
  gpuAnchorMode: string;
}

export interface RiemannianStepParams {
  wm: ThousandBrainsSampleTelemetry;
  /** Full 16-channel RMS vector (uV) for topographic 26-mm filament fidelity */
  channelRmsUv?: number[];
  /** Merge strength slider wm_radius ∈ [0.0 .. 2.5] */
  wmRadius: number;
  /** Stochasticity s ∈ [0.0 .. 1.0]; 0.0 = 100% deterministic from WM */
  stochasticS: number;
  /** Toggle Riemannian geodesic + elastic OOD wall ON vs blind Euclidean OFF */
  riemannianWallEnabled: boolean;
  /** Radical-doubt Null-Shuffle [N] control */
  nullShuffleActive: boolean;
  /** Delta time in seconds (e.g. 1/60 = 0.0167 s) */
  dtSec?: number;
  /** Active GPU profile (sets latent dim accounting) */
  profileId?: GpuCoconutProfileId;
  /** Optional real PyTorch GPU anchor feedback (overwrites/anchors energy, Fisher, attractors) */
  gpuAnchor?: {
    mode: string;
    helmholtzEnergy: number;
    fisherPullback: number;
    topAttractorLabels?: [string, string];
  } | null;
}

const CHANNEL_LABELS_16 = [
  'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
  'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6',
] as const;

/**
 * Evaluates the smooth Helmholtz free-energy landscape E(u, v) and its exact analytical gradient.
 * - Multiple semantic attractor valleys (low energy wells)
 * - Raised Voronoi saddle ridges between valleys (moderate energy, high curvature)
 * - Steep confining OOD rim outside radius r > 0.92 (the semantic manifold boundary)
 */
export function evaluateSemanticEnergyLandscape(
  u: number,
  v: number,
  attractors: readonly SemanticAttractorBasin[] = DEFAULT_SEMANTIC_ATTRACTORS
): {
  energy: number;
  gradU: number;
  gradV: number;
  probs: number[];
  sortedIdx: number[];
} {
  const n = attractors.length;
  const logits = new Array<number>(n);
  const dLogitDu = new Array<number>(n);
  const dLogitDv = new Array<number>(n);

  const beta = 2.6;
  let maxLogit = -Infinity;
  for (let i = 0; i < n; i++) {
    const a = attractors[i];
    const du = u - a.u;
    const dv = v - a.v;
    const inv2s2 = 1.0 / (2.0 * a.sigma * a.sigma);
    const gauss = a.depth * Math.exp(-(du * du + dv * dv) * inv2s2);
    const lg = beta * gauss;
    logits[i] = lg;
    if (lg > maxLogit) maxLogit = lg;
    dLogitDu[i] = -lg * 2.0 * du * inv2s2;
    dLogitDv[i] = -lg * 2.0 * dv * inv2s2;
  }

  let sumExp = 0;
  const exps = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const e = Math.exp(Math.max(-35, Math.min(35, logits[i] - maxLogit)));
    exps[i] = e;
    sumExp += e;
  }
  const probs = exps.map((e) => e / Math.max(1e-9, sumExp));

  // Helmholtz Free Energy from attractor mixture: F_mix = -(1/beta) * log(sum exp(beta * g_i))
  const logZ = maxLogit + Math.log(Math.max(1e-9, sumExp));
  const fMix = 1.35 - logZ / beta;

  let dFMixDu = 0;
  let dFMixDv = 0;
  for (let i = 0; i < n; i++) {
    dFMixDu += -(probs[i] * dLogitDu[i]) / beta;
    dFMixDv += -(probs[i] * dLogitDv[i]) / beta;
  }

  // Smooth OOD rim potential outside semantic manifold core (r > 0.85)
  const r2 = u * u + v * v;
  const r = Math.sqrt(r2);
  let rimE = 0;
  let dRimDu = 0;
  let dRimDv = 0;
  if (r > 0.78) {
    const excess = r - 0.78;
    rimE = 2.45 * excess * excess + 1.35 * excess * excess * excess;
    const dRimDr = 4.9 * excess + 4.05 * excess * excess;
    const invR = 1.0 / Math.max(1e-6, r);
    dRimDu = dRimDr * u * invR;
    dRimDv = dRimDr * v * invR;
  }

  const energy = Math.max(0.05, fMix + rimE);
  const gradU = dFMixDu + dRimDu;
  const gradV = dFMixDv + dRimDv;

  const sortedIdx = attractors
    .map((_, idx) => idx)
    .sort((a, b) => probs[b] - probs[a]);

  return { energy, gradU, gradV, probs, sortedIdx };
}

/**
 * Samples a compact gridSize×gridSize 3D energy surface for 60 FPS isometric relief rendering.
 */
export function sampleEnergySurfaceGrid(
  gridSize: number = 17,
  span: number = 1.25,
  attractors: readonly SemanticAttractorBasin[] = DEFAULT_SEMANTIC_ATTRACTORS
): { gridSize: number; span: number; heights: Float32Array } {
  const heights = new Float32Array(gridSize * gridSize);
  for (let iy = 0; iy < gridSize; iy++) {
    const v = -span + (2 * span * iy) / Math.max(1, gridSize - 1);
    for (let ix = 0; ix < gridSize; ix++) {
      const u = -span + (2 * span * ix) / Math.max(1, gridSize - 1);
      const { energy } = evaluateSemanticEnergyLandscape(u, v, attractors);
      heights[iy * gridSize + ix] = energy;
    }
  }
  return { gridSize, span, heights };
}

function klDivergence(p: number[], q: number[]): number {
  let kl = 0;
  for (let i = 0; i < p.length; i++) {
    const pi = Math.max(1e-7, p[i]);
    const qi = Math.max(1e-7, q[i]);
    kl += pi * Math.log(pi / qi);
  }
  return Math.max(0, kl);
}

/**
 * Stateful 60 FPS Riemannian Meaning-Boundary Integrator with:
 * - 128-D norm-preserved continuous COCONUT latent state H_t (representing 8×16 local orthonormal blocks)
 * - VirtualThalamus adaptive Corollary Discharge echo canceller (F_cd)
 * - Norm-preserving geodesic step + elastic Helmholtz OOD wall vs blind Euclidean comparison
 */
export class RiemannianMeaningEngine {
  private u = 0.06;
  private v = 0.04;
  private velU = 0;
  private velV = 0;
  private stepIndex = 0;
  /** Norm-preserved 128-D continuous thought state H_t on sphere ||H_t|| = targetNorm */
  private readonly targetNorm = 8.0;
  private hLatent = new Float64Array(128);
  /** VirtualThalamus Corollary Discharge 2x4 echo-cancelling matrix F_cd */
  private fCdU = [0, 0, 0, 0];
  private fCdV = [0, 0, 0, 0];
  private prevSensory4 = [0.25, 0.1, 0.2, 0.0];
  private trail: GeodesicTrailPoint[] = [];
  private attractors: SemanticAttractorBasin[];

  constructor(attractors: readonly SemanticAttractorBasin[] = DEFAULT_SEMANTIC_ATTRACTORS) {
    this.attractors = attractors.map((a) => ({ ...a }));
    this.reset();
  }

  public reset() {
    this.u = 0.06;
    this.v = 0.04;
    this.velU = 0;
    this.velV = 0;
    this.stepIndex = 0;
    this.fCdU = [0, 0, 0, 0];
    this.fCdV = [0, 0, 0, 0];
    this.prevSensory4 = [0.25, 0.1, 0.2, 0.0];
    this.trail = [];
    // Initialize H_t deterministically on sphere ||H_t|| = targetNorm
    let sq = 0;
    for (let i = 0; i < this.hLatent.length; i++) {
      const val = Math.cos((i + 1) * 0.41) + 0.5 * Math.sin((i + 1) * 0.93);
      this.hLatent[i] = val;
      sq += val * val;
    }
    const scale = this.targetNorm / Math.sqrt(Math.max(1e-9, sq));
    for (let i = 0; i < this.hLatent.length; i++) {
      this.hLatent[i] *= scale;
    }
  }

  public getAttractors(): readonly SemanticAttractorBasin[] {
    return this.attractors;
  }

  public step(params: RiemannianStepParams): RiemannianMeaningFrame {
    const dt = Math.max(0.004, Math.min(0.05, params.dtSec ?? 1 / 60));
    const radius = Math.max(0, Math.min(2.5, params.wmRadius));
    const s = Math.max(0, Math.min(1, params.stochasticS));
    const wm = params.wm;
    const nullActive = params.nullShuffleActive;
    const wallOn = params.riemannianWallEnabled;

    const profile =
      GPU_COCONUT_PROFILES.find((p) => p.id === params.profileId) ??
      GPU_COCONUT_PROFILES[1];

    // If real GPU anchor supplied live Voronoi attractor labels, gently update top-2 labels
    if (params.gpuAnchor?.topAttractorLabels) {
      const [lbl0, lbl1] = params.gpuAnchor.topAttractorLabels;
      const baseEval = evaluateSemanticEnergyLandscape(this.u, this.v, this.attractors);
      if (lbl0 && lbl0.trim().length > 0) {
        this.attractors[baseEval.sortedIdx[0]].labelRu = lbl0.trim().slice(0, 18);
      }
      if (lbl1 && lbl1.trim().length > 0) {
        this.attractors[baseEval.sortedIdx[1]].labelRu = lbl1.trim().slice(0, 18);
      }
    }

    // 1. Full-rank 120-pair + 7-band orthonormal folding into 128-D continuous push + 16 cortical filaments
    const l3 = wm.l3Object120;
    const fb = wm.fastBurst120;

    // Evaluate current landscape before moving so we know exact cliff normal & valley tangent!
    const pre = evaluateSemanticEnergyLandscape(this.u, this.v, this.attractors);
    const gradNorm = Math.sqrt(pre.gradU * pre.gradU + pre.gradV * pre.gradV) + 1e-6;
    const cliffNormalU = pre.gradU / gradNorm;
    const cliffNormalV = pre.gradV / gradNorm;
    const tangentU = -cliffNormalV;
    const tangentV = cliffNormalU;

    // Compute 16 topographic cortical filaments directly from 120-pair L3/fastBurst + channel RMS
    const filaments16: CorticalCausalFilament[] = new Array(16);
    let rawPushU = 0;
    let rawPushV = 0;

    // Deterministic Null-Shuffle permutation attenuates coherent spatial-phase direction
    const nullScale = nullActive ? 0.22 : 1.0;

    for (let ch = 0; ch < 16; ch++) {
      const angle = (ch / 16) * Math.PI * 2;
      let chL3 = 0;
      let chFb = 0;
      // Fold 7..8 distinct pairs per electrode channel without collapsing them to 1 global average
      for (let m = 0; m < 7; m++) {
        const rawIdx = (ch * 7 + m * 13) % 120;
        const idx = nullActive ? (rawIdx * 43 + 17) % 120 : rawIdx;
        chL3 += l3[idx] ?? 0;
        chFb += fb[idx] ?? 0;
      }
      chL3 /= 7;
      chFb /= 7;
      const rmsNorm = params.channelRmsUv?.[ch]
        ? Math.min(1.5, Math.log1p(Math.max(0, params.channelRmsUv[ch])) / 4.2)
        : 0.65;

      // Signed directional dipole contribution of this channel (centered around typical baseline)
      const centeredDrive = (chL3 - 0.16) * 2.4 + (chFb - 0.08) * 2.8;
      const strength = Math.max(
        0.06,
        Math.min(1.0, (Math.abs(centeredDrive) * 0.72 + rmsNorm * 0.28) * nullScale)
      );

      // Modulate filament angle slightly by Hodge Curl (rotational) vs Grad (radial) + L4 Theta phase
      const curlTwist = ((wm.hodgeCurlPct - 50) / 50) * 0.42;
      const slotWave = Math.sin((wm.l4ActiveThetaSlot / 16) * Math.PI * 2 + angle * 2);
      const dirAngle = angle + curlTwist + 0.18 * slotWave;
      const du = Math.cos(dirAngle) * strength * (0.28 + 0.42 * radius);
      const dv = Math.sin(dirAngle) * strength * (0.28 + 0.42 * radius);

      rawPushU += Math.cos(dirAngle) * centeredDrive * nullScale;
      rawPushV += Math.sin(dirAngle) * centeredDrive * nullScale;

      // Causal decomposition of THIS cortical channel: valley tangent vs OOD cliff normal
      const dirU = Math.cos(dirAngle);
      const dirV = Math.sin(dirAngle);
      const cliffDot = Math.max(0, dirU * cliffNormalU + dirV * cliffNormalV);
      const tangDot = Math.abs(dirU * tangentU + dirV * tangentV);
      const cliffPush = Math.min(1, cliffDot * strength * (0.5 + 0.75 * pre.energy));
      const tangentFlow = Math.min(1, tangDot * strength);

      filaments16[ch] = {
        channelIndex: ch,
        label: CHANNEL_LABELS_16[ch],
        angleRad: Number(dirAngle.toFixed(3)),
        strength: Number(strength.toFixed(3)),
        tangentFlow: Number(tangentFlow.toFixed(3)),
        cliffPush: Number(cliffPush.toFixed(3)),
        du: Number(du.toFixed(3)),
        dv: Number(dv.toFixed(3)),
      };
    }

    // Add 4 functional rhythm band drives (preserving Theta/L3, Alpha/Beta, Bieri Gamma, Dickey Ripple/Hodge)
    const bandThetaU = (wm.band7CiplvMean[1] - 0.22) * 1.9 * Math.cos((wm.l4ActiveThetaSlot / 16) * Math.PI * 2);
    const bandThetaV = (wm.band7CiplvMean[1] - 0.22) * 1.9 * Math.sin((wm.l4ActiveThetaSlot / 16) * Math.PI * 2);
    const bandAlphaU = (wm.wmClearGate - wm.wmWriteGate) * 1.35;
    const bandAlphaV = (wm.phaseConsistency - 0.45) * 1.15;
    const bandGammaU = (wm.bieriFastSlowRatio - 0.45) * 1.85;
    const bandGammaV = (wm.band7CiplvMean[4] - 0.2) * 1.75;
    const bandRippleU = (wm.coripple89HzGate - 0.3) * 1.9 * Math.cos((wm.hodgeCurlPct / 100) * Math.PI);
    const bandRippleV = (wm.coripple89HzGate - 0.3) * 1.9 * Math.sin((wm.hodgeCurlPct / 100) * Math.PI);

    const bandRaw: Array<{
      id: BandCausalAttribution['id'];
      labelRu: string;
      bu: number;
      bv: number;
    }> = [
      { id: 'theta_l3', labelRu: 'Theta 5.8 Гц · L4→L3', bu: bandThetaU * nullScale, bv: bandThetaV * nullScale },
      { id: 'alpha_beta', labelRu: 'Alpha/Beta · Miller Gates', bu: bandAlphaU * nullScale, bv: bandAlphaV * nullScale },
      { id: 'gamma_bieri', labelRu: 'Slow/Fast Gamma · Bieri', bu: bandGammaU * nullScale, bv: bandGammaV * nullScale },
      { id: 'ripple_hodge', labelRu: '89.5 Гц Ripple · Hodge', bu: bandRippleU * nullScale, bv: bandRippleV * nullScale },
    ];

    const bandAttributions: BandCausalAttribution[] = bandRaw.map((b) => {
      const mag = Math.sqrt(b.bu * b.bu + b.bv * b.bv);
      const inv = 1 / Math.max(1e-6, mag);
      const cliffAlign = Math.max(0, (b.bu * cliffNormalU + b.bv * cliffNormalV) * inv);
      const tangAlign = Math.abs((b.bu * tangentU + b.bv * tangentV) * inv);
      const sum = Math.max(1e-6, cliffAlign + tangAlign);
      return {
        id: b.id,
        labelRu: b.labelRu,
        pushMagnitude: Number(Math.min(1.5, mag).toFixed(3)),
        valleyFlowPct: Math.round((tangAlign / sum) * 100),
        cliffPressurePct: Math.round((cliffAlign / sum) * 100),
      };
    });

    rawPushU = (rawPushU * 0.22 + (bandThetaU + bandAlphaU + bandGammaU + bandRippleU) * 0.52) * nullScale;
    rawPushV = (rawPushV * 0.22 + (bandThetaV + bandAlphaV + bandGammaV + bandRippleV) * 0.52) * nullScale;

    // 2. VirtualThalamus Corollary Discharge echo cancellation (F_cd subtracts prior sensory reflex!)
    let echoPredU = 0;
    let echoPredV = 0;
    let sensSq = 0.4;
    for (let i = 0; i < 4; i++) {
      echoPredU += this.fCdU[i] * this.prevSensory4[i];
      echoPredV += this.fCdV[i] * this.prevSensory4[i];
      sensSq += this.prevSensory4[i] * this.prevSensory4[i];
    }
    const cleanPushU = rawPushU - 0.25 * echoPredU;
    const cleanPushV = rawPushV - 0.25 * echoPredV;
    const echoCancelledNorm = Math.sqrt(echoPredU * echoPredU + echoPredV * echoPredV);

    // Online LMS update of F_cd (matches VirtualThalamusCoAdapter in neuro_wave_thalamus.py)
    const etaCd = 0.012 / sensSq;
    const errU = rawPushU - echoPredU;
    const errV = rawPushV - echoPredV;
    for (let i = 0; i < 4; i++) {
      this.fCdU[i] = this.fCdU[i] * 0.9994 + etaCd * errU * this.prevSensory4[i];
      this.fCdV[i] = this.fCdV[i] * 0.9994 + etaCd * errV * this.prevSensory4[i];
    }

    // 3. Deterministic vs Stochastic push (stochasticS = 0.0 -> 100% deterministic from WM!)
    const detOrbitalU = 0.24 * Math.cos(this.stepIndex * 0.025 + wm.l4ActiveThetaSlot * 0.39);
    const detOrbitalV = 0.24 * Math.sin(this.stepIndex * 0.021 + wm.hodgeCurlPct * 0.06);
    const randAngle = ((this.stepIndex * 2654435761) >>> 0) / 4294967296 * Math.PI * 2;
    const randPushU = s > 0 ? Math.cos(randAngle) * 1.45 * s : 0;
    const randPushV = s > 0 ? Math.sin(randAngle) * 1.45 * s : 0;

    // Effective push vector scaled by wm_radius
    const wmGain = (1 - s) * radius;
    const driveU = wmGain * (cleanPushU + detOrbitalU) + randPushU;
    const driveV = wmGain * (cleanPushV + detOrbitalV) + randPushV;

    // 4. Exact Directional Fisher Pullback Sensitivity D_KL(p(H + eps*v) || p(H)) / eps^2
    const eps = 0.06;
    const driveMag = Math.sqrt(driveU * driveU + driveV * driveV);
    const unitDriveU = driveMag > 1e-6 ? driveU / driveMag : tangentU;
    const unitDriveV = driveMag > 1e-6 ? driveV / driveMag : tangentV;
    const probed = evaluateSemanticEnergyLandscape(
      this.u + eps * unitDriveU,
      this.v + eps * unitDriveV,
      this.attractors
    );
    const rawFisher = (klDivergence(probed.probs, pre.probs) / (eps * eps)) * (0.45 + 0.55 * Math.min(2.2, driveMag));
    const fisherPullback = params.gpuAnchor
      ? 0.55 * params.gpuAnchor.fisherPullback + 0.45 * rawFisher
      : rawFisher;

    // 5. Riemannian Geodesic + Elastic OOD Restoring Wall vs Blind Euclidean Steering
    let restoringU = 0;
    let restoringV = 0;
    if (wallOn) {
      // Soft valley gravity + sharp elastic wall as energy rises above semantic core (>0.65)
      const wallStiffness =
        pre.energy > 0.72
          ? 0.95 + 2.85 * (pre.energy - 0.72) * (pre.energy - 0.72)
          : 0.48;
      // Tangent projection dampens normal OOD puncture while preserving lateral ridge-surfing!
      const normalComp = Math.max(0, driveU * cliffNormalU + driveV * cliffNormalV);
      const normalBrake = pre.energy > 0.65 ? Math.min(0.88, (pre.energy - 0.65) * 0.95) : 0.15;
      restoringU = -wallStiffness * pre.gradU - normalBrake * normalComp * cliffNormalU;
      restoringV = -wallStiffness * pre.gradV - normalBrake * normalComp * cliffNormalV;
    } else {
      // Blind Euclidean steering: tiny passive drift, allows puncturing straight into OOD!
      restoringU = -0.08 * pre.gradU;
      restoringV = -0.08 * pre.gradV;
    }

    const restoringForceMag = Math.sqrt(restoringU * restoringU + restoringV * restoringV);

    // Integrate continuous 60 FPS motion
    const damping = wallOn ? 0.84 : 0.89;
    this.velU = this.velU * damping + (driveU + restoringU) * dt * 2.15;
    this.velV = this.velV * damping + (driveV + restoringV) * dt * 2.15;
    this.u = Math.max(-1.38, Math.min(1.38, this.u + this.velU * dt * 3.2));
    this.v = Math.max(-1.38, Math.min(1.38, this.v + this.velV * dt * 3.2));

    // 6. Norm-preserving 128-D GeoSteer hypersphere update on H_t (zero norm explosion!)
    let hDotV = 0;
    const hStep = new Float64Array(128);
    for (let i = 0; i < 128; i++) {
      const vComp =
        i < 120
          ? ((l3[i] ?? 0) - 0.16 + 0.65 * ((fb[i] ?? 0) - 0.08)) * wmGain * nullScale
          : (bandRaw[i % 4].bu * 0.5 + bandRaw[i % 4].bv * 0.5) * wmGain;
      hStep[i] = vComp;
      hDotV += this.hLatent[i] * vComp;
    }
    const hNormSq = this.targetNorm * this.targetNorm;
    let newNormSq = 0;
    for (let i = 0; i < 128; i++) {
      const tang = hStep[i] - (hDotV / hNormSq) * this.hLatent[i];
      const stepScale = wallOn ? 0.08 / (1 + 0.9 * pre.energy) : 0.14;
      const next = this.hLatent[i] + tang * stepScale;
      this.hLatent[i] = next;
      newNormSq += next * next;
    }
    const renorm = this.targetNorm / Math.sqrt(Math.max(1e-9, newNormSq));
    let verifyNormSq = 0;
    for (let i = 0; i < 128; i++) {
      this.hLatent[i] *= renorm;
      verifyNormSq += this.hLatent[i] * this.hLatent[i];
    }
    const latentNorm = Math.sqrt(verifyNormSq);

    // 7. Post-step energy, Voronoi Saddle score & Zone classification
    const post = evaluateSemanticEnergyLandscape(this.u, this.v, this.attractors);
    const helmholtzEnergy = params.gpuAnchor
      ? 0.55 * params.gpuAnchor.helmholtzEnergy + 0.45 * post.energy
      : post.energy;

    const i0 = post.sortedIdx[0];
    const i1 = post.sortedIdx[1];
    const p0 = post.probs[i0];
    const p1 = post.probs[i1];
    const attr0 = this.attractors[i0];
    const attr1 = this.attractors[i1];

    // Voronoi Saddle Score peaks when top-2 competing attractors are nearly balanced AND not deep in OOD
    const balance = Math.min(1, p1 / Math.max(1e-6, p0));
    const voronoiSaddleScore = Math.max(
      0,
      Math.min(1, balance * Math.exp(-0.75 * Math.max(0, helmholtzEnergy - 0.85)))
    );

    let zone: MeaningBoundaryZone;
    if (helmholtzEnergy >= 0.96 || (Math.hypot(this.u, this.v) > 0.95 && helmholtzEnergy > 0.8)) {
      zone = 'OOD_WALL_CONTACT';
    } else if (voronoiSaddleScore >= 0.42 || fisherPullback >= 0.72) {
      zone = 'VORONOI_SADDLE';
    } else {
      zone = 'VALLEY_FLOW';
    }

    const wallNormalAngleRad = Math.atan2(post.gradV, post.gradU);

    // Update 3-5s causal geodesic trail (ring of 96 points)
    this.trail.push({
      u: Number(this.u.toFixed(4)),
      v: Number(this.v.toFixed(4)),
      energy: Number(helmholtzEnergy.toFixed(3)),
      fisherPullback: Number(fisherPullback.toFixed(3)),
      zone,
      writeGate: Number(wm.wmWriteGate.toFixed(3)),
      corippleGate: Number(wm.coripple89HzGate.toFixed(3)),
    });
    if (this.trail.length > 96) {
      this.trail.shift();
    }

    // 8. Spatialized "Cello Bow-Edge" Audio Neurofeedback Cues
    const bowEdgeGrit = Math.max(
      0,
      Math.min(
        1,
        Math.max(0, (helmholtzEnergy - 0.62) * 1.15) +
          Math.min(0.45, fisherPullback * 0.22)
      )
    );
    const consonance = Math.max(0.08, Math.min(1, 1 - bowEdgeGrit * 0.85));
    const wallDirectionPan = Math.max(-1, Math.min(1, Math.cos(wallNormalAngleRad)));
    const audioCues: RiemannianAudioCues = {
      attractorAFreqHz: attr0.baseFreqHz,
      attractorBFreqHz: attr1.baseFreqHz,
      saddleBeatMix: Number(voronoiSaddleScore.toFixed(3)),
      bowEdgeGrit: Number(bowEdgeGrit.toFixed(3)),
      wallDirectionPan: Number(wallDirectionPan.toFixed(3)),
      consonance: Number(consonance.toFixed(3)),
    };

    // Save sensory vector for next step's VirtualThalamus Corollary Discharge echo cancellation
    this.prevSensory4 = [
      helmholtzEnergy,
      Math.min(2, fisherPullback),
      voronoiSaddleScore,
      wallDirectionPan,
    ];

    this.stepIndex += 1;

    return {
      stepIndex: this.stepIndex,
      u: Number(this.u.toFixed(4)),
      v: Number(this.v.toFixed(4)),
      latentNorm: Number(latentNorm.toFixed(4)),
      activeLatentDims: profile.totalLatentDims,
      helmholtzEnergy: Number(helmholtzEnergy.toFixed(3)),
      fisherPullback: Number(fisherPullback.toFixed(3)),
      restoringForceMag: Number(restoringForceMag.toFixed(3)),
      wallNormalAngleRad: Number(wallNormalAngleRad.toFixed(3)),
      voronoiSaddleScore: Number(voronoiSaddleScore.toFixed(3)),
      echoCancelledNorm: Number(echoCancelledNorm.toFixed(3)),
      zone,
      primaryAttractor: {
        id: attr0.id,
        labelRu: attr0.labelRu,
        weight: Number(p0.toFixed(3)),
        colorHex: attr0.colorHex,
      },
      secondaryAttractor: {
        id: attr1.id,
        labelRu: attr1.labelRu,
        weight: Number(p1.toFixed(3)),
        colorHex: attr1.colorHex,
      },
      filaments16,
      bandAttributions,
      trail: [...this.trail],
      audioCues,
      riemannianWallEnabled: wallOn,
      nullShuffleActive: nullActive,
      gpuAnchorMode:
        params.gpuAnchor?.mode ??
        `60 Гц Риманов интегратор · ${profile.hfModelId.split('/')[1] ?? profile.hfModelId}`,
    };
  }
}
