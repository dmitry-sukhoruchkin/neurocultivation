import {
  AdaptiveTarget,
  ContextFactors,
  ErrorCategory,
  LatentEstimate,
  TaskFamily,
  TrialObservation,
  WMDimensionKey,
  WMState,
} from './wm-types';

export const WM_DIMENSION_META: Record<
  WMDimensionKey,
  { labelRu: string; shortRu: string; descriptionRu: string }
> = {
  maintenanceStability: {
    labelRu: 'Стабильность удержания',
    shortRu: 'Удержание',
    descriptionRu: 'Сохранение активного набора элементов через задержку.',
  },
  updatingControl: {
    labelRu: 'Селективное обновление',
    shortRu: 'Обновление',
    descriptionRu: 'Замена одного слота без стирания остальных (write/erase gates).',
  },
  relationalBinding: {
    labelRu: 'Реляционное связывание',
    shortRu: 'Связывание',
    descriptionRu: 'Удержание соответствий «роль ↔ объект ↔ позиция» (2D-геометрия).',
  },
  interferenceResistance: {
    labelRu: 'Устойчивость к интерференции',
    shortRu: 'Помехоуст.',
    descriptionRu: 'Защита содержимого рабочей памяти от конкурирующего ввода.',
  },
  sequenceContinuity: {
    labelRu: 'Непрерывность порядка',
    shortRu: 'Порядок',
    descriptionRu: 'Сохранение временной последовательности шагов и переходов.',
  },
  prospectiveHorizon: {
    labelRu: 'Проспективный горизонт τ',
    shortRu: 'Горизонт τ',
    descriptionRu: 'Учёт отложенных последствий и ранних ограничений в графе.',
  },
  alternativeMaintenance: {
    labelRu: 'Удержание альтернатив',
    shortRu: 'Альтернативы',
    descriptionRu: 'Поддержание конкурирующих веток и обратимый пересмотр выбора.',
  },
};

export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function createInitialWMState(
  context: ContextFactors = { arousal: 3, distraction: 2 }
): WMState {
  const defaultPrior = (): LatentEstimate => ({
    mean: 0.5,
    sd: 0.24,
    nObs: 0,
  });

  const dimensions: Record<WMDimensionKey, LatentEstimate> = {
    maintenanceStability: defaultPrior(),
    updatingControl: defaultPrior(),
    relationalBinding: defaultPrior(),
    interferenceResistance: defaultPrior(),
    sequenceContinuity: defaultPrior(),
    prospectiveHorizon: defaultPrior(),
    alternativeMaintenance: defaultPrior(),
  };

  return {
    dimensions,
    writeGateReliability: 0.5,
    eraseGateSpecificity: 0.5,
    hierarchyIndexHRS: 0.0,
    effectiveCapacityR: 2.5,
    environmentComplexityC: 2.0,
    distortionEps: 0.0,
    prospectiveTau: 2.0,
    totalTrials: 0,
    context,
    lastUpdatedAt: Date.now(),
  };
}

/**
 * Classifies an item-slot error into cognitive neuroscience error taxonomy
 * (Chen et al., 2024: Swap vs Neighbor vs Far vs Omission).
 */
export function classifyResponseError(params: {
  expectedValue: string;
  observedValue: string | null;
  otherActiveValues: string[];
  neighborValues: string[];
}): ErrorCategory {
  const { expectedValue, observedValue, otherActiveValues, neighborValues } =
    params;
  if (observedValue === null || observedValue === '') {
    return 'omission';
  }
  if (observedValue === expectedValue) {
    return 'exact';
  }
  if (otherActiveValues.includes(observedValue)) {
    return 'swap';
  }
  if (neighborValues.includes(observedValue)) {
    return 'neighbor';
  }
  return 'far';
}

/**
 * Rational Inattention cognitive distortion law:
 * eps = max(0, C - R_WM) / max(C, 1e-6)
 */
export function computeDistortionEps(
  complexityC: number,
  capacityR: number
): number {
  if (complexityC <= 0) return 0;
  return clamp(Math.max(0, complexityC - capacityR) / complexityC, 0, 1);
}

/**
 * Context confound factor: high distraction or very low arousal increases
 * observation noise variance so the estimator avoids attributing environmental
 * noise purely to latent capacity drops (Section 4.1 & 4.5).
 */
export function computeContextObservationVariance(
  context: ContextFactors
): number {
  const distractionPenalty = (clamp(context.distraction, 1, 5) - 1) * 0.025;
  const arousalDeviation = Math.abs(clamp(context.arousal, 1, 5) - 3.5) * 0.015;
  return 0.045 + distractionPenalty + arousalDeviation;
}

/**
 * Kalman / conjugate Gaussian within-person update for one latent dimension.
 */
export function updateLatentDimension(
  prior: LatentEstimate,
  observedScore: number,
  obsVariance: number,
  weight: number = 1.0
): LatentEstimate {
  // Small state-space process drift so within-person state stays revisable over time
  const processNoise = 0.0025;
  const priorVar = prior.sd * prior.sd + processNoise;
  const effectiveObsVar = obsVariance / Math.max(0.15, weight);
  const kalmanGain = priorVar / (priorVar + effectiveObsVar);

  const nextMean = clamp(
    prior.mean + kalmanGain * (clamp(observedScore, 0, 1) - prior.mean),
    0.05,
    0.98
  );
  const nextVar = Math.max(0.0016, (1 - kalmanGain) * priorVar);

  return {
    mean: nextMean,
    sd: Math.sqrt(nextVar),
    nObs: prior.nObs + (weight >= 0.4 ? 1 : 0),
  };
}

/**
 * Maps a behavioural observation (task or DAG step) to affected WM dimensions
 * with weights, adjusting raw accuracy for difficulty and RT fluency.
 */
export function updateWMStateFromObservation(
  prev: WMState,
  obs: TrialObservation
): WMState {
  const obsVar = computeContextObservationVariance(obs.context);

  // Difficulty-calibrated score: solving harder tasks shifts latent performance higher
  const difficultyBonus = (clamp(obs.difficulty, 1, 5) - 2) * 0.06;
  const rtFluency =
    obs.rtMs > 0 ? clamp(1 - Math.max(0, obs.rtMs - 2500) / 14000, 0.72, 1.0) : 0.9;
  const calibratedScore = clamp(
    obs.accuracy * rtFluency + (obs.accuracy >= 0.75 ? difficultyBonus : -0.04),
    0.05,
    0.98
  );

  const dimWeights: Partial<Record<WMDimensionKey, number>> = {};

  switch (obs.taskFamily) {
    case 'maintenance':
      dimWeights.maintenanceStability = 1.0;
      dimWeights.sequenceContinuity = 0.45;
      break;
    case 'updating':
      dimWeights.updatingControl = 1.0;
      dimWeights.maintenanceStability = 0.5;
      dimWeights.interferenceResistance = 0.4;
      break;
    case 'binding2d':
      dimWeights.relationalBinding = 1.0;
      dimWeights.maintenanceStability = 0.4;
      dimWeights.sequenceContinuity = 0.5;
      break;
    case 'interference':
      dimWeights.interferenceResistance = 1.0;
      dimWeights.maintenanceStability = 0.55;
      dimWeights.updatingControl = 0.35;
      break;
    case 'dag_branching':
      dimWeights.prospectiveHorizon = 1.0;
      dimWeights.alternativeMaintenance = 0.95;
      dimWeights.relationalBinding = 0.45;
      dimWeights.updatingControl = 0.4;
      break;
  }

  const nextDimensions: Record<WMDimensionKey, LatentEstimate> = {
    ...prev.dimensions,
  };

  (Object.keys(dimWeights) as WMDimensionKey[]).forEach((key) => {
    const w = dimWeights[key];
    if (w !== undefined) {
      nextDimensions[key] = updateLatentDimension(
        prev.dimensions[key],
        calibratedScore,
        obsVar,
        w
      );
    }
  });

  // Update write_gate and erase_gate reliability from error taxonomy
  let writeGate = prev.writeGateReliability;
  let eraseGate = prev.eraseGateSpecificity;

  if (obs.errorCategory === 'exact') {
    writeGate = clamp(writeGate * 0.8 + 0.95 * 0.2, 0.05, 0.98);
    eraseGate = clamp(eraseGate * 0.82 + 0.92 * 0.18, 0.05, 0.98);
  } else if (obs.errorCategory === 'far' || obs.errorCategory === 'omission') {
    // Failure to encode/write item into WM
    writeGate = clamp(writeGate * 0.78 + 0.15 * 0.22, 0.05, 0.98);
  } else if (obs.errorCategory === 'swap') {
    // Routing / selective erase-binding mixup
    eraseGate = clamp(eraseGate * 0.78 + 0.22 * 0.22, 0.05, 0.98);
  } else if (obs.errorCategory === 'neighbor') {
    // Slot interference
    eraseGate = clamp(eraseGate * 0.85 + 0.4 * 0.15, 0.05, 0.98);
  }

  // Update 2D Hierarchy Index (HRS: positive = 2D chunking preserved, negative = 1D collapse)
  let hrs = prev.hierarchyIndexHRS;
  if (obs.taskFamily === 'binding2d') {
    if (obs.errorCategory === 'exact') {
      hrs = clamp(hrs * 0.8 + 0.65 * 0.2, -1, 1);
    } else if (obs.hierarchicalError) {
      hrs = clamp(hrs * 0.75 + 0.25 * 0.25, -1, 1);
    } else if (obs.continuousError) {
      hrs = clamp(hrs * 0.75 - 0.55 * 0.25, -1, 1);
    }
  }

  // Composite effective capacity R_WM in [1.0, 5.2]
  const meanValues = Object.values(nextDimensions).map((d) => d.mean);
  const avgLatent =
    meanValues.reduce((acc, v) => acc + v, 0) / meanValues.length;
  const effectiveCapacityR = clamp(1.0 + avgLatent * 4.2, 1.0, 5.2);

  // Environment complexity C tracks current demand
  const environmentComplexityC = clamp(
    prev.environmentComplexityC * 0.6 + (1.2 + obs.difficulty * 0.85) * 0.4,
    1.0,
    5.5
  );

  const distortionEps = computeDistortionEps(
    environmentComplexityC,
    effectiveCapacityR
  );

  // Prospective horizon tau in [1.0, 4.0] steps
  const prospectiveTau = clamp(
    1.0 +
      nextDimensions.prospectiveHorizon.mean * 2.1 +
      nextDimensions.alternativeMaintenance.mean * 0.9,
    1.0,
    4.0
  );

  return {
    dimensions: nextDimensions,
    writeGateReliability: writeGate,
    eraseGateSpecificity: eraseGate,
    hierarchyIndexHRS: hrs,
    effectiveCapacityR,
    environmentComplexityC,
    distortionEps,
    prospectiveTau,
    totalTrials: prev.totalTrials + 1,
    context: obs.context,
    lastUpdatedAt: obs.timestamp,
  };
}

/**
 * Uncertainty-aware adaptive complexity controller (Section 5.3):
 * Increases difficulty ONLY when posterior mean exceeds target AND uncertainty (sd)
 * is sufficiently narrow so a single noisy trial cannot cause abrupt jumps.
 */
export function computeAdaptiveTarget(
  state: WMState,
  taskFamily: TaskFamily,
  currentDifficulty: number
): AdaptiveTarget {
  const dimMap: Record<TaskFamily, WMDimensionKey> = {
    maintenance: 'maintenanceStability',
    updating: 'updatingControl',
    binding2d: 'relationalBinding',
    interference: 'interferenceResistance',
  };

  const est = state.dimensions[dimMap[taskFamily]];
  const lowerBound = est.mean - 1.28 * est.sd; // ~80% lower credible bound
  const upperBound = est.mean + 1.28 * est.sd;

  if (est.nObs < 2 || est.sd > 0.19) {
    return {
      recommendedDifficulty: clamp(currentDifficulty, 1, 5),
      canIncreaseDifficulty: false,
      uncertaintyBlocked: true,
      reason:
        'Недостаточно наблюдений или высокая неопределённость (±CI): сложность удерживается стабильной.',
    };
  }

  if (lowerBound >= 0.62 && currentDifficulty < 5) {
    return {
      recommendedDifficulty: currentDifficulty + 1,
      canIncreaseDifficulty: true,
      uncertaintyBlocked: false,
      reason:
        'Нижняя граница оценки устойчиво выше порога: можно плавно повысить нагрузку (+1).',
    };
  }

  if (upperBound < 0.48 && currentDifficulty > 1) {
    return {
      recommendedDifficulty: currentDifficulty - 1,
      canIncreaseDifficulty: false,
      uncertaintyBlocked: false,
      reason:
        'Оценка ниже целевого коридора при суженной неопределённости: рекомендовано снижение сложности (-1).',
    };
  }

  return {
    recommendedDifficulty: clamp(currentDifficulty, 1, 5),
    canIncreaseDifficulty: false,
    uncertaintyBlocked: false,
    reason: 'Оптимальная зона калибровки (разрыв C − R минимален).',
  };
}
