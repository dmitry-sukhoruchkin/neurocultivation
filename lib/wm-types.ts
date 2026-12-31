export type WMDimensionKey =
  | 'maintenanceStability'
  | 'updatingControl'
  | 'relationalBinding'
  | 'interferenceResistance'
  | 'sequenceContinuity'
  | 'prospectiveHorizon'
  | 'alternativeMaintenance';

export type TaskFamily =
  | 'maintenance'
  | 'updating'
  | 'binding2d'
  | 'interference';

export type ErrorCategory =
  | 'exact'
  | 'swap'
  | 'neighbor'
  | 'far'
  | 'omission';

export type NeedDomain =
  | 'survival'
  | 'safety'
  | 'socialization'
  | 'esteem'
  | 'self_actualization';

export type BeneficiaryScope = 'individual' | 'collective';

export type FramingCondition = 'neutral' | 'value';

export type EegControlMode = 'live' | 'null_shuffle' | 'yoked';

export type FusionCondition = 'behaviour_only' | 'neural_only' | 'fused';

export interface LatentEstimate {
  mean: number; // [0, 1] latent performance estimate
  sd: number; // posterior standard deviation (uncertainty)
  nObs: number; // number of direct observations updating this dimension
}

export interface ContextFactors {
  arousal: number; // 1..5 self-reported alertness
  distraction: number; // 1..5 self-reported environmental distraction
}

export interface WMState {
  dimensions: Record<WMDimensionKey, LatentEstimate>;
  writeGateReliability: number; // [0, 1] selective write precision
  eraseGateSpecificity: number; // [0, 1] selective erase without collateral wipe
  hierarchyIndexHRS: number; // [-1, 1] 2D chunking vs 1D chain proxy (Fan et al.)
  effectiveCapacityR: number; // estimated effective capacity bits/step (0.5..5.5)
  environmentComplexityC: number; // current active complexity demand (1.0..5.5)
  distortionEps: number; // Rational Inattention relu(C - R) / C
  prospectiveTau: number; // effective lookahead steps (1.0..4.0)
  totalTrials: number;
  context: ContextFactors;
  lastUpdatedAt: number;
}

export interface TrialObservation {
  id: string;
  timestamp: number;
  source: 'task' | 'dag';
  taskFamily: TaskFamily | 'dag_branching';
  difficulty: number; // 1..5
  accuracy: number; // 0..1
  rtMs: number;
  errorCategory: ErrorCategory;
  hierarchicalError?: boolean; // Fan et al. HE vs CE marker
  continuousError?: boolean;
  revisions: number;
  backtracks: number;
  constraintsRetainedRatio?: number;
  needDomain?: NeedDomain;
  scope?: BeneficiaryScope;
  framing?: FramingCondition;
  context: ContextFactors;
  neuralConfidencePrior?: number; // optional FreeEEG16 fused prior if active
  note: string;
}

export interface AdaptiveTarget {
  recommendedDifficulty: number; // 1..5
  canIncreaseDifficulty: boolean;
  reason: string;
  uncertaintyBlocked: boolean;
}

export interface NeedCellSpec {
  id: string;
  needDomain: NeedDomain;
  needLabelRu: string;
  scope: BeneficiaryScope;
  scopeLabelRu: string;
  workingExampleRu: string;
  workingExampleEn: string;
  behaviouralIndicatorRu: string;
  socialIndicatorRu: string;
  cognitiveTaskProbeRu: string;
  matchedScenarioId: string;
}

export interface DagChoice {
  id: string;
  targetNodeId: string;
  labelNeutral: string;
  labelValue: string;
  immediateEffectNeutral: string;
  immediateEffectValue: string;
  resourceDelta: number;
  collectiveDelta: number;
  reversibilityCost: number; // explicit sunk cost to backtrack from this choice
  retainsAlternative: boolean;
  preservesConstraint: boolean;
}

export interface DagNode {
  id: string;
  depth: number;
  x: number; // normalized 0..100 for SVG layout
  y: number; // normalized 0..100
  titleNeutral: string;
  titleValue: string;
  descriptionNeutral: string;
  descriptionValue: string;
  revealedConstraintNeutral?: string;
  revealedConstraintValue?: string;
  delayedConsequenceNeutral?: string;
  delayedConsequenceValue?: string;
  isTerminal?: boolean;
  choices: DagChoice[];
}

export interface DagScenario {
  id: string;
  needDomain: NeedDomain;
  scope: BeneficiaryScope;
  complexityLevel: 'low' | 'high';
  titleNeutral: string;
  titleValue: string;
  initialConstraintNeutral: string;
  initialConstraintValue: string;
  rootNodeId: string;
  nodes: Record<string, DagNode>;
}

export interface PrtFrame {
  tick: number;
  timestamp: number;
  mode: EegControlMode;
  signalQuality: number; // 0..1
  ciPlv120: number[]; // 120 pairwise phase-coherence values in [0, 1]
  deltaG120: number[]; // temporal change from previous frame
  residualR120: number[]; // actual minus AR(1) predicted relation
  meanCoherence: number;
  meanDelta: number;
  meanResidual: number;
  gammaOnThetaCoupling: number; // PAC proxy
  predictedErrorProbBehaviour: number;
  predictedErrorProbNeural: number;
  predictedErrorProbFused: number;
}

export interface IncrementalValidityStats {
  samples: number;
  brierBehaviour: number;
  brierNeural: number;
  brierFused: number;
  deltaR2FusedOverBehaviour: number;
}
