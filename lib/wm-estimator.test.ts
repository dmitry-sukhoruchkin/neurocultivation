import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import {
  classifyResponseError,
  computeAdaptiveTarget,
  computeContextObservationVariance,
  computeDistortionEps,
  createInitialWMState,
  updateWMStateFromObservation,
} from './wm-estimator';
import {
  evaluateBinding2DResponse,
  evaluateUpdatingResponse,
  generateTaskTrial,
  Binding2DTrial,
  UpdatingTrial,
} from './task-engine';
import {
  applyDagChoice,
  backtrackDagStep,
  createInitialDagRun,
  summarizeDagRun,
} from './dag-scenarios';
import {
  applyNullShuffle120,
  expand120ToMatrix16x16,
  generatePrtFrame,
  PAIR_INDICES,
} from './prt-engine';
import {
  AGENT_REGISTRY,
  BENCHMARK_LCCS_PRESETS,
  CUSTOMER_JOINT_USE_CASES,
  EMBEDDING_BRIDGE_PATTERNS,
  ENVIRONMENT_REGISTRY,
  evaluateLccs,
  GENERAL_FM_REGISTRY,
  NEURAL_FM_REGISTRY,
  runLccsStressTest,
} from './model-hub';
import {
  ALL_CONNECTOR_MODES,
  applyAgentMutations,
  buildConditionsOfUtterancePacket,
  cosineSimilarity,
  createInitialArenaWorldState,
  projectToUbmThreeSpaces,
} from './creative-arena';
import {
  buildSandboxDeploymentPayload,
  buildSandboxKitFiles,
  estimateLccsVramGb,
  summarizeLatencies,
  validateSandboxUrl,
} from './sandbox-bridge';
import {
  isProxyEligibleUrl,
  SANDBOX_PROXY_ENDPOINTS,
  validateProxyTarget,
} from './sandbox-proxy';
import {
  ARCHITECTURE_NODES,
  CodebaseFileFact,
  evaluateArchitectureAudit,
  SYSTEM_MESSAGE_CHANNELS,
} from './architecture-self-model';
import {
  adc24ToMicrovolts,
  ADS131M08_VREF_VOLTS,
  buildAds131m08WriteCommands,
  computeAds131m08UvScale,
  computeClosedLoopAgentStep,
  createUnreadAds131m08State,
  decodeAds131m08Registers,
  encodeFreeEegPacket,
  FREEEEG_PACKET_BYTES,
  FreeEegFrameParser,
  RealTimeEegDsp,
} from './freeeeg-ble';
import {
  ContinuousCoThinkEngine,
  probeMergingBoundaryCurve,
} from './cothink-engine';
import {
  GPU_COCONUT_PROFILES,
  RiemannianMeaningEngine,
  sampleEnergySurfaceGrid,
} from './riemannian-meaning';
import {
  DEFAULT_AUTOSTART_PREFS,
  isLoopbackSandboxUrl,
  parseAutostartPrefs,
  requiresManualBearerToken,
} from './autostart-prefs';
import {
  BLUE_WORKER_PORT,
  decideSeamlessUpdateAction,
  getStandbyWorkerPort,
  GREEN_WORKER_PORT,
  isLocalDevRequestHeaders,
} from './seamless-update';
import { buildZipArchive, crc32 } from './zip-builder';
import { TrialObservation } from './wm-types';

test('Rational Inattention distortion eps obeys relu(C - R) / C', () => {
  assert.equal(computeDistortionEps(2.0, 3.0), 0);
  assert.equal(Number(computeDistortionEps(4.0, 2.0).toFixed(4)), 0.5);
  assert.equal(computeDistortionEps(0, 2.0), 0);
});

test('Error taxonomy distinguishes exact, swap, neighbor, far, and omission', () => {
  assert.equal(
    classifyResponseError({
      expectedValue: 'A',
      observedValue: 'A',
      otherActiveValues: ['K', 'M'],
      neighborValues: ['R'],
    }),
    'exact'
  );
  assert.equal(
    classifyResponseError({
      expectedValue: 'A',
      observedValue: 'K',
      otherActiveValues: ['K', 'M'],
      neighborValues: ['R'],
    }),
    'swap'
  );
  assert.equal(
    classifyResponseError({
      expectedValue: 'A',
      observedValue: 'R',
      otherActiveValues: ['K', 'M'],
      neighborValues: ['R'],
    }),
    'neighbor'
  );
  assert.equal(
    classifyResponseError({
      expectedValue: 'A',
      observedValue: 'Z',
      otherActiveValues: ['K', 'M'],
      neighborValues: ['R'],
    }),
    'far'
  );
  assert.equal(
    classifyResponseError({
      expectedValue: 'A',
      observedValue: null,
      otherActiveValues: ['K', 'M'],
      neighborValues: ['R'],
    }),
    'omission'
  );
});

test('Bayesian WM estimator shrinks uncertainty and raises posterior on accurate trials', () => {
  let state = createInitialWMState({ arousal: 4, distraction: 1 });
  const initialSd = state.dimensions.updatingControl.sd;
  const initialMean = state.dimensions.updatingControl.mean;

  const obs: TrialObservation = {
    id: 't1',
    timestamp: Date.now(),
    source: 'task',
    taskFamily: 'updating',
    difficulty: 3,
    accuracy: 1,
    rtMs: 1400,
    errorCategory: 'exact',
    revisions: 0,
    backtracks: 0,
    context: { arousal: 4, distraction: 1 },
    note: 'Exact update',
  };

  state = updateWMStateFromObservation(state, obs);
  assert.ok(state.dimensions.updatingControl.sd < initialSd);
  assert.ok(state.dimensions.updatingControl.mean > initialMean);
  assert.equal(state.totalTrials, 1);

  // Higher distraction increases observation variance
  const lowDistVar = computeContextObservationVariance({ arousal: 4, distraction: 1 });
  const highDistVar = computeContextObservationVariance({ arousal: 4, distraction: 5 });
  assert.ok(highDistVar > lowDistVar);
});

test('Uncertainty-aware adaptive controller blocks premature difficulty jumps', () => {
  let state = createInitialWMState();
  // With 0 observations, difficulty increase must be blocked due to high uncertainty
  const early = computeAdaptiveTarget(state, 'updating', 2);
  assert.equal(early.uncertaintyBlocked, true);
  assert.equal(early.recommendedDifficulty, 2);

  // After 4 consistent high-accuracy trials with low distraction, difficulty may step up
  for (let i = 0; i < 4; i++) {
    state = updateWMStateFromObservation(state, {
      id: `ok_${i}`,
      timestamp: Date.now() + i,
      source: 'task',
      taskFamily: 'updating',
      difficulty: 2,
      accuracy: 1,
      rtMs: 1300,
      errorCategory: 'exact',
      revisions: 0,
      backtracks: 0,
      context: { arousal: 4, distraction: 1 },
      note: 'exact',
    });
  }
  const calibrated = computeAdaptiveTarget(state, 'updating', 2);
  assert.equal(calibrated.uncertaintyBlocked, false);
  assert.equal(calibrated.recommendedDifficulty, 3);
});

test('2D Binding task distinguishes Hierarchical Error (HE) vs Continuous Error (CE)', () => {
  const trial = generateTaskTrial('binding2d', 3, 12345) as Binding2DTrial;
  const heCell = trial.cells.find(
    (c) => c.chunk !== trial.probeChunk && c.rank === trial.probeRank
  )!;
  const ceCell = trial.cells.find(
    (c) =>
      c.chunk === trial.probeChunk &&
      Math.abs(c.rank - trial.probeRank) === 1
  )!;

  const heEval = evaluateBinding2DResponse(trial, heCell.symbol);
  assert.equal(heEval.hierarchicalError, true);
  assert.equal(heEval.continuousError, false);

  const ceEval = evaluateBinding2DResponse(trial, ceCell.symbol);
  assert.equal(ceEval.continuousError, true);
  assert.equal(ceEval.hierarchicalError, false);
});

test('Selective updating task evaluates exact response accurately', () => {
  const trial = generateTaskTrial('updating', 2, 777) as UpdatingTrial;
  const expected = trial.finalSlots[trial.probeSlotIndex];
  const res = evaluateUpdatingResponse(trial, expected);
  assert.equal(res.accuracy, 1);
  assert.equal(res.errorCategory, 'exact');
});

test('Trolley of Progress DAG transitions, backtrack reversibility cost, and summary work accurately', () => {
  let run = createInitialDagRun('dag_safety_col');
  assert.equal(run.currentNodeId, 'n0');

  run = applyDagChoice(run, 'c0_a'); // reversibilityCost = 12, resourceDelta = +18
  assert.equal(run.currentNodeId, 'n1a');
  assert.equal(run.resourceScore, 68);

  run = backtrackDagStep(run);
  assert.equal(run.currentNodeId, 'n0');
  assert.equal(run.backtrackCount, 1);
  assert.equal(run.sunkCostPaid, 12);
  assert.equal(run.resourceScore, 38); // 50 - 12 sunk cost

  run = applyDagChoice(run, 'c0_b');
  run = applyDagChoice(run, 'c1b_1');
  const summary = summarizeDagRun(run);
  assert.equal(summary.constraintsRetainedRatio, 1);
  assert.equal(summary.alternativesPreservedRatio, 1);
  assert.ok(summary.accuracyProxy > 0.85);
});

test('FreeEEG16 PRT generates 120 pairs and Null-Shuffle preserves exact marginal distribution', () => {
  assert.equal(PAIR_INDICES.length, 120);
  const live = generatePrtFrame({
    tick: 5,
    mode: 'live',
    wmCapacityR: 3.1,
    complexityC: 2.5,
    prevG120: null,
  });
  assert.equal(live.ciPlv120.length, 120);
  assert.equal(live.deltaG120.length, 120);
  assert.equal(live.residualR120.length, 120);

  const shuffled = applyNullShuffle120(live.ciPlv120, 42);
  const sumLive = live.ciPlv120.reduce((a, b) => a + b, 0);
  const sumShuffled = shuffled.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sumLive - sumShuffled) < 1e-9);

  const mat = expand120ToMatrix16x16(live.ciPlv120);
  assert.equal(mat.length, 16);
  assert.equal(mat[0].length, 16);
  assert.equal(mat[3][7], mat[7][3]);
});

test('CACF v1.0 LCCS engine enforces Evidence Vector, Embedding-Coupling Invariant, Rule of Zero, UNMEASURABLE, and WM Core A/B ablation', () => {
  assert.ok(NEURAL_FM_REGISTRY.length >= 11);
  assert.ok(NEURAL_FM_REGISTRY.some((m) => m.id === 'neurolm_base'));
  assert.ok(NEURAL_FM_REGISTRY.some((m) => m.id === 'reve_base'));
  assert.ok(NEURAL_FM_REGISTRY.some((m) => m.id === 'labram_base'));
  assert.ok(NEURAL_FM_REGISTRY.some((m) => m.id === 'cbramod'));
  assert.ok(NEURAL_FM_REGISTRY.some((m) => m.id === 'eegpt_large'));
  assert.ok(GENERAL_FM_REGISTRY.length >= 6);
  assert.ok(AGENT_REGISTRY.length >= 4);
  assert.ok(ENVIRONMENT_REGISTRY.length >= 3);
  assert.ok(BENCHMARK_LCCS_PRESETS.length >= 8);
  assert.equal(EMBEDDING_BRIDGE_PATTERNS.length, 4);
  assert.equal(CUSTOMER_JOINT_USE_CASES.length, 5);
  assert.equal(CUSTOMER_JOINT_USE_CASES[0].id, 'neuro_choreo_swarm');

  const wmState = createInitialWMState({ arousal: 3, distraction: 2 });

  // Config B: Live human + PRT-WM Core (140-D) + Qwen2.5-3B inputs_embeds (split loop) + Tool Agent + WM Core ON
  const liveValid = evaluateLccs(
    {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'freeeeg_live_loop',
      wmCoreEnabled: true,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'live_human',
    },
    wmState
  );
  assert.equal(liveValid.coupledSystemValid, '1');
  assert.equal(liveValid.evidenceVector.HUMAN_ANCHOR, '1');
  assert.equal(liveValid.evidenceVector.NEURAL_PROVENANCE, '1');
  assert.equal(liveValid.evidenceVector.CAUSAL_NEURAL_EFFECT, '1');
  assert.equal(liveValid.evidenceVector.WM_FUNCTIONS.count, 11);
  assert.equal(liveValid.evidenceVector.SELF_MODEL_VALIDITY, '1');
  assert.equal(liveValid.evidenceVector.AI_PHENOMENAL_CONSCIOUSNESS, 'UNKNOWN');
  assert.ok(liveValid.latency.p95Ms <= 250);
  assert.equal(liveValid.latency.slowLoopMs, 280);
  assert.ok(liveValid.yamlManifest.includes('coupled_system_valid: 1'));

  // Hard Embedding-Coupling Invariant: Text-Only API / Ollama MUST be blocked -> COUPLED_SYSTEM_VALID = 0
  const textOnlyBlocked = evaluateLccs(
    {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'text_only_wrapper_forbidden',
      agentId: 'tool_browser_agent',
      environmentId: 'freeeeg_live_loop',
      wmCoreEnabled: true,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'live_human',
    },
    wmState
  );
  assert.equal(textOnlyBlocked.coupledSystemValid, '0');
  assert.ok(textOnlyBlocked.validityLabelRu.includes('ЗАПРЕЩЕНО'));

  // Matched Ablation (Config A: exact same stack, WM Core OFF -> slow LLM blocks loop & WM ops drop)
  const wmAblated = evaluateLccs(
    {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'wm_tasks_suite',
      wmCoreEnabled: false,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'live_human',
    },
    wmState
  );
  assert.equal(wmAblated.coupledSystemValid, '0');
  assert.ok(wmAblated.evidenceVector.WM_FUNCTIONS.count < liveValid.evidenceVector.WM_FUNCTIONS.count);
  assert.equal(wmAblated.evidenceVector.SELF_MODEL_VALIDITY, '0');

  // Control F: Agent substitution -> strictly 0
  const botSub = evaluateLccs(
    {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'wm_tasks_suite',
      wmCoreEnabled: true,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'agent_substitution',
    },
    wmState
  );
  assert.equal(botSub.coupledSystemValid, '0');
  assert.equal(botSub.evidenceVector.HUMAN_ANCHOR, '0');
  assert.equal(botSub.evidenceVector.NEURAL_PROVENANCE, '0');

  // Control E: Shuffled neural stream -> strictly 0
  const shuffled = evaluateLccs(
    {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'freeeeg_live_loop',
      wmCoreEnabled: true,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'shuffled_neural',
    },
    wmState
  );
  assert.equal(shuffled.coupledSystemValid, '0');
  assert.equal(shuffled.evidenceVector.HUMAN_ANCHOR, '1');
  assert.equal(shuffled.evidenceVector.CAUSAL_NEURAL_EFFECT, '0');

  // Disconnected neural stream -> honest UNMEASURABLE (Rule 7.3)
  const disconnected = evaluateLccs(
    {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'freeeeg_live_loop',
      wmCoreEnabled: true,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'disconnected_neural',
    },
    wmState
  );
  assert.equal(disconnected.coupledSystemValid, 'UNMEASURABLE');
  assert.equal(disconnected.evidenceVector.NEURAL_SIGNAL_VALIDITY, 'UNMEASURABLE');
  assert.equal(disconnected.evidenceVector.SELF_MODEL_VALIDITY, '1');

  // Offline Descartes-Hemi -> strictly 0 in live LCCS
  const descartesOffline = evaluateLccs(
    {
      neuralFmId: 'descartes_hemi',
      generalFmId: 'qwen25_7b_embeds',
      agentId: 'autonomous_llm_agent',
      environmentId: 'wm_tasks_suite',
      wmCoreEnabled: false,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'live_human',
    },
    wmState
  );
  assert.equal(descartesOffline.coupledSystemValid, '0');
  assert.equal(descartesOffline.evidenceVector.LIVE_LOOP_VALIDITY, '0');

  // Upgraded Meta FAIR UBM (Dec 2026 3-Space) + Llama-3.1-8B + Neuroheterarchy + WM Core -> valid live coupling
  const ubmLive = evaluateLccs(
    {
      neuralFmId: 'ubm_meta',
      generalFmId: 'llama31_8b_embeds',
      agentId: 'neuroheterarchy_multi',
      environmentId: 'freeeeg_live_loop',
      wmCoreEnabled: true,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'live_human',
    },
    wmState
  );
  assert.equal(ubmLive.coupledSystemValid, '1');
  assert.equal(ubmLive.evidenceVector.LIVE_LOOP_VALIDITY, '1');

  // Behavioural-Only (Mode 11.1) -> NEURAL_PROVENANCE = 0, flags mimicry risk
  const behOnly = evaluateLccs(
    {
      neuralFmId: 'behavioural_only',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'wm_tasks_suite',
      wmCoreEnabled: true,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'live_human',
    },
    wmState
  );
  assert.equal(behOnly.coupledSystemValid, '0');
  assert.equal(behOnly.evidenceVector.NEURAL_PROVENANCE, '0');
  assert.equal(behOnly.behaviouralMimicryRisk, true);

  // Stress-test comparison reflects WM Core ablation
  const stressOn = runLccsStressTest('overload_inattention', liveValid, wmState);
  const stressOff = runLccsStressTest('overload_inattention', wmAblated, wmState);
  assert.ok(stressOn.distortionPct < stressOff.distortionPct);
  assert.ok(stressOn.retentionPct > stressOff.retentionPct);
});

test('Sandboxed backend bridge enforces strict URL policy, declarative deploy, and hardened PyTorch inputs_embeds kit', () => {
  // URL validation: allows loopback HTTP and remote HTTPS, blocks remote HTTP and unsafe schemes
  assert.equal(validateSandboxUrl('http://localhost:8765').valid, true);
  assert.equal(validateSandboxUrl('http://127.0.0.1:8765/').valid, true);
  assert.equal(validateSandboxUrl('https://gpu-box.example.org:8443').valid, true);
  assert.equal(validateSandboxUrl('http://remote-host.example.org:8765').valid, false);
  assert.equal(validateSandboxUrl('javascript:alert(1)').valid, false);
  assert.equal(validateSandboxUrl('https://user:pass@gpu.example.org').valid, false);

  // Latency statistics
  const stats = summarizeLatencies([10, 12, 14, 15, 22, 11, 13, 16, 18, 40]);
  assert.equal(stats.p50, 14);
  assert.equal(stats.p99, 40);
  assert.ok(stats.jitter > 0);

  // Declarative deployment payload
  const wmState = createInitialWMState();
  const lccs = evaluateLccs(
    {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'freeeeg_live_loop',
      wmCoreEnabled: true,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'live_human',
    },
    wmState
  );
  const payload = buildSandboxDeploymentPayload(lccs);
  assert.equal(payload.schema_version, 'cacf-lccs-v1');
  assert.equal(payload.neural_model_id, 'prt_wm_core');
  assert.equal(payload.general_model_id, 'qwen25_3b_embeds');
  assert.equal(payload.wm_core_enabled, true);

  // Hardened Sandbox Kit security invariants (Single Source of Truth: sandbox/cacf_sandbox_worker.py)
  const canonicalWorkerSource = readFileSync(
    path.join(process.cwd(), 'sandbox', 'cacf_sandbox_worker.py'),
    'utf8'
  );
  const sandboxBridgeSource = readFileSync(
    path.join(process.cwd(), 'lib', 'sandbox-bridge.ts'),
    'utf8'
  );
  // Architectural guard: never duplicate the Python worker inside lib/sandbox-bridge.ts
  assert.equal(sandboxBridgeSource.includes('def detect_nvidia_smi'), false);
  assert.equal(sandboxBridgeSource.includes('def verify_bearer'), false);

  const kit3060 = buildSandboxKitFiles('https://app.example.org', 'local_3060_12gb', {
    source: canonicalWorkerSource,
    version: '1.6.0',
  });
  const compose3060 = kit3060.find((f) => f.id === 'compose')!.content;
  const dockerfile3060 = kit3060.find((f) => f.id === 'dockerfile')!.content;
  const worker = kit3060.find((f) => f.id === 'worker')!.content;

  assert.ok(compose3060.includes('read_only: true'));
  assert.ok(compose3060.includes('cap_drop:\n      - ALL'));
  assert.ok(compose3060.includes('no-new-privileges:true'));
  assert.ok(compose3060.includes('driver: nvidia'));
  assert.ok(compose3060.includes('hf_models_cache'));
  assert.ok(compose3060.includes('dockerfile: Dockerfile.sandbox'));
  assert.ok(compose3060.includes('cacf-https-tunnel'));
  assert.ok(compose3060.includes('profiles: ["tunnel"]'));
  assert.ok(dockerfile3060.includes('USER 10001:10001'));
  assert.ok(dockerfile3060.includes('transformers'));
  assert.ok(dockerfile3060.includes('cacf_sandbox_worker.py'));
  assert.ok(worker.includes('hmac.compare_digest'));
  assert.ok(worker.includes('Access-Control-Allow-Private-Network'));
  assert.ok(worker.includes('detect_nvidia_smi'));
  assert.ok(worker.includes('inputs_embeds'));
  assert.ok(worker.includes('WORKER_VERSION = "1.6.0"'));
  assert.equal(worker.includes('v1.5'), false);
  assert.ok(worker.includes('/v1/arena/latent-step'));
  assert.equal(worker.includes('shell=True'), false);
  assert.equal(/(?<![.\w])eval\(/.test(worker), false);

  const kit5090 = buildSandboxKitFiles('https://app.example.org', 'runpod_5090_32gb');
  const dockerfile5090 = kit5090.find((f) => f.id === 'dockerfile')!.content;
  const setup5090 = kit5090.find((f) => f.id === 'setup')!.content;
  assert.ok(dockerfile5090.includes('nvidia/cuda:12.8.0'));
  assert.ok(setup5090.includes('proxy.runpod.net'));

  // VRAM budgeting: PRT + Qwen2.5-3B (6.2 GB) fits RTX 3060 12GB, while UBM + Qwen2.5-7B overflows 3060 and fits RunPod 5090 32GB
  const lightVram3060 = estimateLccsVramGb(lccs, 'local_3060_12gb');
  assert.equal(lightVram3060.fitsTarget, true);

  const heavyLccs = evaluateLccs(
    {
      neuralFmId: 'ubm_meta',
      generalFmId: 'qwen25_7b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'wm_tasks_suite',
      wmCoreEnabled: true,
      deadlineProfileId: 'COGNITIVE_INTERACTION',
      controlCondition: 'live_human',
    },
    wmState
  );
  assert.equal(estimateLccsVramGb(heavyLccs, 'local_3060_12gb').fitsTarget, false);
  assert.equal(estimateLccsVramGb(heavyLccs, 'runpod_5090_32gb').fitsTarget, true);

  // Server-side proxy SSRF allowlist invariants
  assert.equal(isProxyEligibleUrl('https://owen-prescription-hrs-athens.trycloudflare.com'), true);
  assert.equal(isProxyEligibleUrl('https://abc123-8765.proxy.runpod.net'), true);
  assert.equal(isProxyEligibleUrl('http://localhost:8765'), false);
  assert.equal(isProxyEligibleUrl('https://169.254.169.254'), false);

  const okTunnel = validateProxyTarget('https://owen-prescription-hrs-athens.trycloudflare.com/', '/v1/health');
  assert.equal(okTunnel.allowed, true);
  assert.equal(okTunnel.method, 'GET');
  assert.equal(okTunnel.targetUrl, 'https://owen-prescription-hrs-athens.trycloudflare.com/v1/health');

  const okRunpod = validateProxyTarget('https://pod123-8765.proxy.runpod.net', '/v1/lccs/deploy');
  assert.equal(okRunpod.allowed, true);
  assert.equal(okRunpod.method, 'POST');

  assert.equal(validateProxyTarget('http://169.254.169.254', '/v1/health').allowed, false);
  assert.equal(validateProxyTarget('https://169.254.169.254', '/v1/health').allowed, false);
  assert.equal(validateProxyTarget('https://localhost', '/v1/health').allowed, false);
  assert.equal(validateProxyTarget('https://metadata.google.internal', '/v1/health').allowed, false);
  assert.equal(validateProxyTarget('https://evil.example.com', '/v1/health').allowed, false);
  assert.equal(validateProxyTarget('https://abc.trycloudflare.com:8443', '/v1/health').allowed, false);
  assert.equal(validateProxyTarget('https://user:pass@abc.trycloudflare.com', '/v1/health').allowed, false);
  assert.equal(validateProxyTarget('https://abc.trycloudflare.com', '/etc/passwd').allowed, false);

  // Co-located RunPod / Docker Compose sentinel works ONLY when server env CACF_LOCAL_SANDBOX_URL is configured
  assert.equal(validateSandboxUrl('internal://local-sandbox').valid, true);
  assert.equal(validateProxyTarget('internal://local-sandbox', '/v1/health', '').allowed, false);
  const coLocated = validateProxyTarget('internal://local-sandbox', '/v1/health', 'http://127.0.0.1:8765');
  assert.equal(coLocated.allowed, true);
  assert.equal(coLocated.targetUrl, 'http://127.0.0.1:8765/v1/health');

  // Live EEG, embedding-coupled agent, 1-click provision, and projector align proxy endpoints
  const eegLive = validateProxyTarget('internal://local-sandbox', '/v1/eeg/live', 'http://127.0.0.1:8765');
  assert.equal(eegLive.allowed, true);
  assert.equal(eegLive.method, 'GET');
  const eegIngest = validateProxyTarget('internal://local-sandbox', '/v1/eeg/ingest', 'http://127.0.0.1:8765');
  assert.equal(eegIngest.allowed, true);
  assert.equal(eegIngest.method, 'POST');
  const agentStep = validateProxyTarget('internal://local-sandbox', '/v1/agent/step', 'http://127.0.0.1:8765');
  assert.equal(agentStep.allowed, true);
  assert.equal(agentStep.method, 'POST');
  const provPost = validateProxyTarget('internal://local-sandbox', '/v1/sandbox/provision', 'http://127.0.0.1:8765');
  assert.equal(provPost.allowed, true);
  assert.equal(provPost.method, 'POST');
  const provStatus = validateProxyTarget('internal://local-sandbox', '/v1/sandbox/provision/status', 'http://127.0.0.1:8765');
  assert.equal(provStatus.allowed, true);
  assert.equal(provStatus.method, 'GET');
  const alignPost = validateProxyTarget('internal://local-sandbox', '/v1/projector/align', 'http://127.0.0.1:8765');
  assert.equal(alignPost.allowed, true);
  assert.equal(alignPost.method, 'POST');
  const arenaLatentPost = validateProxyTarget('internal://local-sandbox', '/v1/arena/latent-step', 'http://127.0.0.1:8765');
  assert.equal(arenaLatentPost.allowed, true);
  assert.equal(arenaLatentPost.method, 'POST');
  const bleStartPost = validateProxyTarget('internal://local-sandbox', '/v1/ble-lsl/start', 'http://127.0.0.1:8765');
  assert.equal(bleStartPost.allowed, true);
  assert.equal(bleStartPost.method, 'POST');
  const bleStopPost = validateProxyTarget('internal://local-sandbox', '/v1/ble-lsl/stop', 'http://127.0.0.1:8765');
  assert.equal(bleStopPost.allowed, true);
  assert.equal(bleStopPost.method, 'POST');
  const bleStatusGet = validateProxyTarget('internal://local-sandbox', '/v1/ble-lsl/status', 'http://127.0.0.1:8765');
  assert.equal(bleStatusGet.allowed, true);
  assert.equal(bleStatusGet.method, 'GET');
  const bleHwPost = validateProxyTarget('internal://local-sandbox', '/v1/ble-lsl/hw-cmd', 'http://127.0.0.1:8765');
  assert.equal(bleHwPost.allowed, true);
  assert.equal(bleHwPost.method, 'POST');
  const cothinkPost = validateProxyTarget('internal://local-sandbox', '/v1/agent/cothink-token', 'http://127.0.0.1:8765');
  assert.equal(cothinkPost.allowed, true);
  assert.equal(cothinkPost.method, 'POST');
});

test('FreeEEG16 51-byte BLE parser handles fragmentation, resync, signed int24 uV scaling, and packet drops', () => {
  const parser = new FreeEegFrameParser(8);
  const expectedCh0 = Array.from({ length: 16 }, (_, i) => (i % 2 === 0 ? 42.5 : -31.25));
  const expectedCh1 = Array.from({ length: 16 }, (_, i) => (i - 8) * 12.0);

  const p0 = encodeFreeEegPacket(10, expectedCh0, 8);
  const p1 = encodeFreeEegPacket(13, expectedCh1, 8); // skipped 11, 12 -> 2 dropped packets
  assert.equal(p0.length, FREEEEG_PACKET_BYTES);

  // Prepend 3 garbage bytes and split across two misaligned BLE MTU chunks
  const combined = new Uint8Array(3 + p0.length + p1.length);
  combined.set([0x11, 0x22, 0x33], 0);
  combined.set(p0, 3);
  combined.set(p1, 3 + p0.length);

  const chunkA = combined.slice(0, 40);
  const chunkB = combined.slice(40);

  const outA = parser.pushChunk(chunkA, 1000);
  assert.equal(outA.length, 0);

  const outB = parser.pushChunk(chunkB, 1004);
  assert.equal(outB.length, 2);
  assert.equal(outB[0].packetId, 10);
  assert.equal(outB[1].packetId, 13);
  assert.equal(parser.packetsReceived, 2);
  assert.equal(parser.packetsDropped, 2);
  assert.equal(parser.resyncBytesSkipped, 3);

  for (let ch = 0; ch < 16; ch++) {
    assert.ok(Math.abs(outB[0].channelsUv[ch] - expectedCh0[ch]) < 0.2);
    assert.ok(Math.abs(outB[1].channelsUv[ch] - expectedCh1[ch]) < 0.2);
  }
  assert.ok(Math.abs(adc24ToMicrovolts(0, 8)) < 1e-9);
});

test('RealTimeEegDsp detects 10 Hz Alpha dominance, phase-lagged ciPLV, rejects zero-lag volume conduction, and enforces Rule of Zero in closed-loop agent', () => {
  const srate = 250;
  const dspLagged = new RealTimeEegDsp(256, srate);
  const dspZeroLag = new RealTimeEegDsp(256, srate);

  for (let n = 0; n < 256; n++) {
    const t = n / srate;
    const laggedRow = new Array<number>(16);
    const zeroRow = new Array<number>(16);
    for (let ch = 0; ch < 16; ch++) {
      // Non-zero constant phase lag across channels
      laggedRow[ch] = 25 * Math.sin(2 * Math.PI * 10 * t + ch * 0.35);
      // Pure zero-lag volume conduction (identical phase across all channels)
      zeroRow[ch] = 25 * Math.sin(2 * Math.PI * 10 * t);
    }
    dspLagged.pushSample(laggedRow, 1000 + n * 4);
    dspZeroLag.pushSample(zeroRow, 1000 + n * 4);
  }

  const snapLagged = dspLagged.computeSnapshot({
    source: 'web_ble_live',
    controlMode: 'live',
    packetDropPct: 0,
  });
  const snapZero = dspZeroLag.computeSnapshot({
    source: 'web_ble_live',
    controlMode: 'live',
    packetDropPct: 0,
  });

  // Alpha (8-12 Hz) must strongly dominate Theta/Beta/Gamma for a pure 10 Hz wave
  assert.ok(snapLagged.bands.alpha > 0.7);
  assert.ok(snapLagged.bands.alpha > snapLagged.bands.theta * 3);
  assert.ok(snapLagged.bands.alpha > snapLagged.bands.beta * 3);

  // Corrected Imaginary PLV must detect true non-zero phase lag while rejecting zero-lag volume conduction
  assert.ok(snapLagged.prtFrame.meanCoherence > 0.65);
  assert.ok(snapZero.prtFrame.meanCoherence < 0.05);

  // Closed-loop WM Core policy: live BLE intact -> VALID = 1; synthetic or Null-Shuffle -> VALID = 0; flatline -> UNMEASURABLE
  const wm = createInitialWMState({ arousal: 3, distraction: 2 });
  const liveDecision = computeClosedLoopAgentStep(snapLagged, wm);
  assert.equal(liveDecision.coupledSystemValid, '1');

  const synthSnap = dspLagged.computeSnapshot({
    source: 'synthetic_test',
    controlMode: 'live',
  });
  assert.equal(computeClosedLoopAgentStep(synthSnap, wm).coupledSystemValid, '0');

  const shuffledSnap = dspLagged.computeSnapshot({
    source: 'web_ble_live',
    controlMode: 'null_shuffle',
  });
  assert.equal(computeClosedLoopAgentStep(shuffledSnap, wm).coupledSystemValid, '0');

  const droppedSnap = { ...snapLagged, packetDropPct: 25 };
  assert.equal(computeClosedLoopAgentStep(droppedSnap, wm).coupledSystemValid, 'UNMEASURABLE');

  // High theta/alpha overload + high distraction must trigger PROTECT (-1 complexity)
  const overloadedSnap = {
    ...snapLagged,
    bands: { ...snapLagged.bands, thetaAlphaRatio: 2.6 },
    prtFrame: { ...snapLagged.prtFrame, meanResidual: 0.25 },
  };
  const overloadedWm = createInitialWMState({ arousal: 5, distraction: 5 });
  const protectDecision = computeClosedLoopAgentStep(overloadedSnap, overloadedWm);
  assert.equal(protectDecision.gateMode, 'PROTECT');
  assert.equal(protectDecision.recommendedComplexityDelta, -1);
});

test('Creative Arena engine supports all 5 connectors, UBM 3-space projection, Conditions-of-Utterance packaging, and WM Core A/B bounding', () => {
  assert.equal(ALL_CONNECTOR_MODES.length, 5);
  const nativeUbm = ALL_CONNECTOR_MODES.find((c) => c.id === 'ubm_multispace_native')!;
  const frontierBridge = ALL_CONNECTOR_MODES.find((c) => c.id === 'frontier_conditions_manifold')!;
  assert.equal(nativeUbm.simplificationLossPct, 0);
  assert.equal(nativeUbm.epistemicClass, 'LOSSLESS_CONTINUOUS');
  assert.equal(frontierBridge.epistemicClass, 'TOKEN_CONSTRAINED_BRIDGE');
  assert.ok(frontierBridge.simplificationLossPct > 0);

  const neural = {
    neuralFmId: 'ubm_meta',
    source: 'web_ble_live' as const,
    coupledValid: 1 as const,
    signalQuality: 0.96,
    meanCoherence: 0.64,
    theta: 0.24,
    alpha: 0.31,
    beta: 0.29,
    gamma: 0.16,
    thetaAlphaRatio: 0.77,
    engagementIndex: 0.53,
    topPhaseEdges: [
      { pair: 'Fp1–Pz', ciplv: 0.78 },
      { pair: 'C3–P4', ciplv: 0.71 },
    ],
    zNorm140: 7.45,
  };
  const kinematics = {
    source: 'choreo_preset' as const,
    tempoEnergy: 0.72,
    elevation: 0.64,
    lateralSymmetry: 0.18,
    spinFlow: 0.76,
    gestureLabelRu: 'Спираль на подъёме',
  };

  const ubmProj = projectToUbmThreeSpaces(neural, kinematics);
  assert.equal(ubmProj.llamaCoords.length, 4);
  assert.equal(ubmProj.w2vCoords.length, 4);
  assert.equal(ubmProj.dinov2Coords.length, 4);
  assert.ok(ubmProj.effectiveRank > 1 && ubmProj.effectiveRank <= 12);
  assert.ok(
    ubmProj.llamaCognitiveNorm > 0 &&
      ubmProj.w2vAudioNorm > 0 &&
      ubmProj.dinov2MotionNorm > 0
  );

  const wmState = createInitialWMState();
  const world = createInitialArenaWorldState();
  const nativePacket = buildConditionsOfUtterancePacket({
    connectorId: 'ubm_multispace_native',
    neural,
    kinematics,
    wmState,
    wmCorePluginEnabled: true,
    creativeImpulse: 'Танец на грани перегрузки',
  });
  assert.equal(nativePacket.schema, 'cacf-conditions-manifold-v1');
  assert.equal(nativePacket.readOnlyDebugMembrane, true);
  assert.equal(nativePacket.simplificationLossPct, 0);
  assert.equal(nativePacket.neuralProvenance.source, 'web_ble_live');

  const bridgePacket = buildConditionsOfUtterancePacket({
    connectorId: 'frontier_conditions_manifold',
    neural: { ...neural, source: 'calibration_preview', coupledValid: 0 },
    kinematics,
    wmState,
    wmCorePluginEnabled: false,
    creativeImpulse: 'Дуэт со сверхимпульсом',
  });
  assert.equal(bridgePacket.readOnlyDebugMembrane, true);
  assert.ok(bridgePacket.simplificationLossPct > 0);
  assert.equal(bridgePacket.epistemicClass, 'TOKEN_CONSTRAINED_BRIDGE');

  const aggressiveMutation = {
    worldTitleRu: 'Грозовой вальс',
    music: {
      scale: 'phrygian' as const,
      rootHz: 185,
      bpm: 146,
      bassPulse: 0.9,
      choirShimmer: 0.85,
      harmonicTension: 0.96,
      polyrhythmRatio: '5:4' as const,
      motifTitleRu: 'Каденция шторма',
    },
    choreo: {
      formation: 'counterpoint_wave' as const,
      agentProximity: 0.85,
      limbAmplitude: 0.92,
      spinVelocity: 1.4,
      ribbonTrails: 0.95,
      paletteAccentHex: '#F43F5E',
      paletteSecondaryHex: '#38BDF8',
    },
    emergentEventRu: 'Агенты перестраивают сцену в полиритм 5:4',
    utterances: [
      {
        agentId: 'lyra_composer',
        agentNameRu: 'Лира',
        spaceTag: 'w2v-BERT',
        actionSummaryRu: 'BPM 146 · 5:4',
        creativeLineRu: 'Поднимаю каденцию',
      },
      {
        agentId: 'kinetika_choreo',
        agentNameRu: 'Кинетика',
        spaceTag: 'DINOv2',
        actionSummaryRu: 'counterpoint_wave',
        creativeLineRu: 'Вращение дуэта',
      },
      {
        agentId: 'sonnet_architect',
        agentNameRu: 'Сонет',
        spaceTag: 'Llama',
        actionSummaryRu: 'Грозовой вальс',
        creativeLineRu: 'Меняю архитектуру света',
      },
    ],
  };

  // With WM Core plugin enabled + high overload -> soft cognitive bounding caps BPM & tension
  const boundedWorld = applyAgentMutations(world, aggressiveMutation, true, 0.42);
  const unboundedWorld = applyAgentMutations(world, aggressiveMutation, false, 0.42);
  assert.ok(boundedWorld.music.bpm < unboundedWorld.music.bpm);
  assert.ok(boundedWorld.music.harmonicTension < unboundedWorld.music.harmonicTension);
  assert.equal(boundedWorld.stepCount, world.stepCount + 1);

  // Cosine similarity sanity checks
  assert.ok(Math.abs(cosineSimilarity([1, 2, 3], [1, 2, 3]) - 1) < 1e-6);
  assert.ok(Math.abs(cosineSimilarity([1, 0, 0], [0, 1, 0])) < 1e-6);
});

test('Architectural Self-Model audits real codebase invariants and falsifies on duplicate worker, endpoint drift, or chained Docker pip layers', () => {
  const infraFiles = [
    'docker-compose.yml',
    'Dockerfile.runpod',
    'sandbox/Dockerfile.sandbox',
    'scripts/runpod-all-in-one.sh',
    'README.md',
    'components/FreeEegWorkbench.tsx',
    'components/CreativeArenaWorkbench.tsx',
  ];
  const allPaths = Array.from(
    new Set([...ARCHITECTURE_NODES.map((n) => n.path), ...infraFiles])
  );
  const files: Record<string, CodebaseFileFact> = {};
  for (const relPath of allPaths) {
    const content = readFileSync(path.join(process.cwd(), relPath), 'utf8');
    files[relPath] = {
      path: relPath,
      exists: true,
      bytes: Buffer.byteLength(content, 'utf8'),
      lines: content.split('\n').length,
      content,
    };
  }

  const realReport = evaluateArchitectureAudit({
    timestampIso: '2026-12-30T23:20:00.000Z',
    files,
    declaredNeuralFmIds: NEURAL_FM_REGISTRY.map((m) => m.id),
    declaredProxyEndpoints: [...SANDBOX_PROXY_ENDPOINTS],
  });

  assert.equal(realReport.schema, 'cacf-self-model-v1');
  assert.equal(realReport.selfModelValidity, '1');
  assert.equal(realReport.aiPhenomenalConsciousness, 'UNKNOWN');
  assert.equal(realReport.workerVersion, '1.6.0');
  assert.equal(realReport.summary.existingNodes, ARCHITECTURE_NODES.length);
  assert.equal(realReport.summary.failedInvariants, 0);
  assert.equal(realReport.summary.passedInvariants, 9);
  assert.equal(SYSTEM_MESSAGE_CHANNELS.length, 5);

  // Falsification check 1: inject duplicated Python worker into lib/sandbox-bridge.ts -> must fail SSOT (0)
  const duplicatedFiles = {
    ...files,
    'lib/sandbox-bridge.ts': {
      ...files['lib/sandbox-bridge.ts'],
      content: `${files['lib/sandbox-bridge.ts'].content}\ndef detect_nvidia_smi(): pass\n`,
    },
  };
  const dupReport = evaluateArchitectureAudit({
    timestampIso: '2026-12-30T23:20:00.000Z',
    files: duplicatedFiles,
    declaredNeuralFmIds: NEURAL_FM_REGISTRY.map((m) => m.id),
    declaredProxyEndpoints: [...SANDBOX_PROXY_ENDPOINTS],
  });
  assert.equal(dupReport.selfModelValidity, '0');
  assert.equal(
    dupReport.invariants.find((i) => i.id === 'SSOT_WORKER_NO_DUPLICATE')?.status,
    '0'
  );

  // Falsification check 2: declare an unimplemented proxy endpoint -> must fail parity (0)
  const driftReport = evaluateArchitectureAudit({
    timestampIso: '2026-12-30T23:20:00.000Z',
    files,
    declaredNeuralFmIds: NEURAL_FM_REGISTRY.map((m) => m.id),
    declaredProxyEndpoints: [...SANDBOX_PROXY_ENDPOINTS, '/v1/nonexistent/ghost'],
  });
  assert.equal(driftReport.selfModelValidity, '0');
  assert.equal(
    driftReport.invariants.find((i) => i.id === 'PROXY_WORKER_ENDPOINT_PARITY')?.status,
    '0'
  );

  // Falsification check 3: chaining bleak into the PyTorch RUN layer -> must fail DOCKER_PIP_LAYER_IMMUTABILITY (0)
  const heavyDockerFiles = {
    ...files,
    'sandbox/Dockerfile.sandbox': {
      ...files['sandbox/Dockerfile.sandbox'],
      content: files['sandbox/Dockerfile.sandbox'].content!.replace(
        '"${PYTORCH_INDEX_URL}" torch',
        '"${PYTORCH_INDEX_URL}" torch bleak'
      ),
    },
  };
  const dockerFailReport = evaluateArchitectureAudit({
    timestampIso: '2026-12-30T23:20:00.000Z',
    files: heavyDockerFiles,
    declaredNeuralFmIds: NEURAL_FM_REGISTRY.map((m) => m.id),
    declaredProxyEndpoints: [...SANDBOX_PROXY_ENDPOINTS],
  });
  assert.equal(dockerFailReport.selfModelValidity, '0');
  assert.equal(
    dockerFailReport.invariants.find((i) => i.id === 'DOCKER_PIP_LAYER_IMMUTABILITY')?.status,
    '0'
  );
});

test('2x TI ADS131M08 silicon register consciousness enforces UNREAD guard, exact V_ref=1.2V scaling, and GAIN1/GAIN2 verification', () => {
  const unread = createUnreadAds131m08State();
  assert.equal(unread.status, 'UNREAD');
  assert.equal(unread.verified, false);
  assert.equal(unread.gain, null);
  assert.equal(unread.sps, null);

  // Missing even 1 register must stay strictly UNREAD
  const partial = decodeAds131m08Registers({
    r03ClockOsr: 0x001c,
    r04Gain1: 0x5555,
    r05Gain2: 0x5555,
    r08DcBlock: 0x0000,
    r09Mux0: null,
  });
  assert.equal(partial.status, 'UNREAD');
  assert.equal(partial.verified, false);

  // Valid 250 SPS (OSR=7 -> 0x001C) + 32x PGA (code 5 -> 0x5555)
  const verified250 = decodeAds131m08Registers({
    r03ClockOsr: 0x001c,
    r04Gain1: 0x5555,
    r05Gain2: 0x5555,
    r08DcBlock: 0x000f,
    r09Mux0: 0x0000,
  });
  assert.equal(verified250.status, 'VERIFIED');
  assert.equal(verified250.verified, true);
  assert.equal(verified250.sps, 250);
  assert.equal(verified250.gain, 32);
  assert.equal(verified250.dcBlock, 15);
  assert.equal(verified250.mux, 0);
  assert.ok(
    Math.abs(
      (verified250.uvScalePerLsb ?? 0) -
        (ADS131M08_VREF_VOLTS / 32 / 8388607) * 1e6
    ) < 1e-12
  );

  // Valid 500 SPS (OSR=6 -> 0x0018) + 128x PGA (code 7 -> 0x7777)
  const verified500 = decodeAds131m08Registers({
    r03ClockOsr: 0x0018,
    r04Gain1: 0x7777,
    r05Gain2: 0x7777,
    r08DcBlock: 0x0000,
    r09Mux0: 0x0001,
  });
  assert.equal(verified500.status, 'VERIFIED');
  assert.equal(verified500.sps, 500);
  assert.equal(verified500.gain, 128);
  assert.equal(verified500.mux, 1);

  // GAIN1 != GAIN2 -> MISMATCH
  const mismatch = decodeAds131m08Registers({
    r03ClockOsr: 0x001c,
    r04Gain1: 0x5555,
    r05Gain2: 0x3333,
    r08DcBlock: 0x0000,
    r09Mux0: 0x0000,
  });
  assert.equal(mismatch.status, 'MISMATCH');
  assert.equal(mismatch.verified, false);

  // SPI write builder & exact µV scaling
  const cmds = buildAds131m08WriteCommands({ gain: 32, sps: 500, mux: 0, dc: 15 });
  assert.ok(cmds.length >= 6);
  assert.ok(Math.abs(computeAds131m08UvScale(1) - (1.2 / 8388607) * 1e6) < 1e-12);
});

test('Per-sample causal ThousandBrainsWMCore DSP stays <= 4 ms/sample, attenuates 50 Hz mains, supports 1-Bit Sign-ciPLV and 500 SPS HighG unlock', () => {
  const dsp250 = new RealTimeEegDsp(256, 250);
  let lastTel = null;
  for (let n = 0; n < 200; n++) {
    const t = n / 250;
    const row = Array.from(
      { length: 16 },
      (_, ch) =>
        18 * Math.sin(2 * Math.PI * 10 * t + ch * 0.4) +
        60 * Math.sin(2 * Math.PI * 50 * t) // strong 50 Hz mains interference
    );
    lastTel = dsp250.stepSample(row, 1000 + n * 4);
  }
  assert.ok(lastTel !== null);
  assert.ok(lastTel.perSampleLatencyMs < 4.0);
  assert.equal(lastTel.withinNeurofeedbackBudget, true);
  assert.equal(lastTel.highGammaUnlocked, false);
  assert.ok(lastTel.hodgeGradPct + lastTel.hodgeCurlPct > 99);
  assert.ok(lastTel.l4ActiveThetaSlot >= 0 && lastTel.l4ActiveThetaSlot <= 15);
  assert.equal(lastTel.l3Object120.length, 120);

  // 50 Hz mains notch must keep channel RMS far below raw 60*0.707 = 42.4 uV mains component
  const snap250 = dsp250.computeSnapshot({ source: 'web_ble_live', controlMode: 'live' });
  assert.ok(snap250.channelRmsUv[0] < 24);

  // Toggle 1-Bit Sign-ciPLV and 500 SPS HighG unlock
  dsp250.setSignMatrixCiplv(true);
  dsp250.setSampleRate(500);
  const tel500 = dsp250.stepSample(new Array(16).fill(12), 2000);
  assert.equal(tel500.signMatrixCiplv, true);
  assert.equal(tel500.highGammaUnlocked, true);
  assert.equal(tel500.budgetTargetMs, 2.0);
});

test('ContinuousCoThinkEngine replaces PRNG with WM tensor, probes adequacy boundary regimes, and falsifies under Null-Shuffle', () => {
  const dsp = new RealTimeEegDsp(256, 250);
  for (let n = 0; n < 120; n++) {
    const t = n / 250;
    const row = Array.from(
      { length: 16 },
      (_, ch) =>
        22 * Math.sin(2 * Math.PI * 10 * t + ch * 0.45) +
        9 * Math.sin(2 * Math.PI * 72 * t + ch * 0.25)
    );
    dsp.stepSample(row, 1000 + n * 4);
  }
  const tel = dsp.computeSnapshot({ source: 'web_ble_live', controlMode: 'live' }).wmTelemetry;

  // 1. alpha = 0, s = 0 -> INDEPENDENT_LLM with 0% brain steering and ~100% adequacy
  const engIndep = new ContinuousCoThinkEngine();
  const indepStep = engIndep.emitToken({
    wm: tel,
    stochasticS: 0.0,
    mergeRadiusAlpha: 0.0,
    nullShuffleActive: false,
  });
  assert.equal(indepStep.mergingRegime, 'INDEPENDENT_LLM');
  assert.equal(indepStep.brainRedirected, false);
  assert.ok(indepStep.adequacyCoherencePct >= 95);

  // 2. s = 0 determinism: two engines with identical WM telemetry & alpha produce identical token
  const engA = new ContinuousCoThinkEngine();
  const engB = new ContinuousCoThinkEngine();
  const stepA = engA.emitToken({
    wm: tel,
    stochasticS: 0.0,
    mergeRadiusAlpha: 0.75,
    nullShuffleActive: false,
  });
  const stepB = engB.emitToken({
    wm: tel,
    stochasticS: 0.0,
    mergeRadiusAlpha: 0.75,
    nullShuffleActive: false,
  });
  assert.equal(stepA.chosenToken, stepB.chosenToken);
  assert.equal(stepA.mergingRegime, 'CO_THINKING_SWEET_SPOT');
  assert.ok(stepA.logitKlDivergence > 0);
  assert.ok(stepA.adequacyCoherencePct >= 50);

  // 3. Over-merged boundary alpha = 2.45, s = 0 -> OVER_MERGED_COLLAPSE
  const engCollapse = new ContinuousCoThinkEngine();
  let lastCollapse = null;
  for (let k = 0; k < 6; k++) {
    lastCollapse = engCollapse.emitToken({
      wm: tel,
      stochasticS: 0.0,
      mergeRadiusAlpha: 2.45,
      nullShuffleActive: false,
    });
  }
  assert.equal(lastCollapse?.mergingRegime, 'OVER_MERGED_COLLAPSE');

  // 4. Null-Shuffle [N] attenuates WM bias magnitude
  const livePrev = new ContinuousCoThinkEngine().previewLiveLogits({
    wm: tel,
    stochasticS: 0.0,
    mergeRadiusAlpha: 0.9,
    nullShuffleActive: false,
  });
  const nullPrev = new ContinuousCoThinkEngine().previewLiveLogits({
    wm: tel,
    stochasticS: 0.0,
    mergeRadiusAlpha: 0.9,
    nullShuffleActive: true,
  });
  const liveBiasSum = livePrev.reduce((s, c) => s + Math.abs(c.wmBias), 0);
  const nullBiasSum = nullPrev.reduce((s, c) => s + Math.abs(c.wmBias), 0);
  assert.ok(nullBiasSum < liveBiasSum);

  // 5. Frontier curve spans alpha [0..2.5] with decreasing adequacy at collapse end
  const curve = probeMergingBoundaryCurve(tel, 0.0, false);
  assert.ok(curve.length >= 9);
  assert.ok(curve[0].adequacyPct > curve[curve.length - 1].adequacyPct);
});

test('RiemannianMeaningEngine preserves hypersphere norm, enforces elastic OOD wall vs blind Euclidean shift, runs VirtualThalamus F_cd, and matches RTX 3060/5090 worker route', () => {
  // 1. Proxy allowlist & canonical PyTorch worker parity for /v1/agent/riemannian-thought
  assert.ok(SANDBOX_PROXY_ENDPOINTS.includes('/v1/agent/riemannian-thought'));
  const workerSource = readFileSync(
    path.join(process.cwd(), 'sandbox', 'cacf_sandbox_worker.py'),
    'utf8'
  );
  assert.ok(workerSource.includes('self.path == "/v1/agent/riemannian-thought"'));
  assert.ok(workerSource.includes('def run_riemannian_coconut_step'));

  // 2. Hardware profiles cover both RTX 3060 (12 GB) and RTX 5090 (32 GB)
  assert.equal(GPU_COCONUT_PROFILES.length, 3);
  const p3060 = GPU_COCONUT_PROFILES.find((p) => p.id === 'rtx_3060_12gb_fast');
  const p5090 = GPU_COCONUT_PROFILES.find((p) => p.id === 'rtx_5090_32gb_flagship');
  assert.ok(p3060 && p3060.totalLatentDims === 12288);
  assert.ok(p5090 && p5090.totalLatentDims === 28672);

  // 3. Generate realistic per-sample WM telemetry
  const dsp = new RealTimeEegDsp(256, 250);
  for (let n = 0; n < 140; n++) {
    const t = n / 250;
    const row = Array.from(
      { length: 16 },
      (_, ch) =>
        24 * Math.sin(2 * Math.PI * 10 * t + ch * 0.42) +
        11 * Math.sin(2 * Math.PI * 76 * t + ch * 0.21)
    );
    dsp.stepSample(row, 1000 + n * 4);
  }
  const snap = dsp.computeSnapshot({ source: 'web_ble_live', controlMode: 'live' });
  const tel = snap.wmTelemetry;

  // 4. Elastic Riemannian Wall preserves hypersphere norm === 8.0 and keeps energy lower than blind Euclidean at high radius
  const elasticEngine = new RiemannianMeaningEngine();
  const blindEngine = new RiemannianMeaningEngine();
  let lastElastic = null;
  let lastBlind = null;
  for (let k = 0; k < 28; k++) {
    lastElastic = elasticEngine.step({
      wm: tel,
      channelRmsUv: snap.channelRmsUv,
      wmRadius: 2.25,
      stochasticS: 0.0,
      nullShuffleActive: false,
      riemannianWallEnabled: true,
      dtSec: 0.05,
    });
    lastBlind = blindEngine.step({
      wm: tel,
      channelRmsUv: snap.channelRmsUv,
      wmRadius: 2.25,
      stochasticS: 0.0,
      nullShuffleActive: false,
      riemannianWallEnabled: false,
      dtSec: 0.05,
    });
  }
  assert.ok(lastElastic && lastBlind);
  assert.ok(Math.abs(lastElastic.latentNorm - 8.0) < 1e-3);
  assert.ok(lastElastic.helmholtzEnergy <= lastBlind.helmholtzEnergy);
  assert.ok(lastElastic.echoCancelledNorm > 0);
  assert.equal(lastElastic.filaments16.length, 16);
  assert.equal(lastElastic.bandAttributions.length, 4);
  for (const band of lastElastic.bandAttributions) {
    assert.ok(band.valleyFlowPct + band.cliffPressurePct >= 99 && band.valleyFlowPct + band.cliffPressurePct <= 101);
  }

  // 5. Null-Shuffle [N] must significantly attenuate total WM band push magnitude
  const liveEngine = new RiemannianMeaningEngine();
  const nullEngine = new RiemannianMeaningEngine();
  const liveFrame = liveEngine.step({
    wm: tel,
    channelRmsUv: snap.channelRmsUv,
    wmRadius: 1.4,
    stochasticS: 0.0,
    nullShuffleActive: false,
    riemannianWallEnabled: true,
    dtSec: 0.05,
  });
  const nullFrame = nullEngine.step({
    wm: tel,
    channelRmsUv: snap.channelRmsUv,
    wmRadius: 1.4,
    stochasticS: 0.0,
    nullShuffleActive: true,
    riemannianWallEnabled: true,
    dtSec: 0.05,
  });
  const livePushSum = liveFrame.bandAttributions.reduce((s, b) => s + b.pushMagnitude, 0);
  const nullPushSum = nullFrame.bandAttributions.reduce((s, b) => s + b.pushMagnitude, 0);
  assert.ok(nullPushSum < livePushSum);

  // 6. Energy relief grid matches requested resolution and contains finite Helmholtz energies
  const grid = sampleEnergySurfaceGrid(11);
  assert.equal(grid.gridSize, 11);
  assert.equal(grid.heights.length, 121);
  assert.ok(Number.isFinite(grid.heights[60]));
});

test('Separated HF model download vs local_files_only VRAM load and direct_ble_to_lsl.py discovery & Docker bundling invariants', () => {
  // 1. Proxy allowlist & HTTP method mapping for separated cache/download/load routes
  const cacheGet = validateProxyTarget('internal://local-sandbox', '/v1/models/cache-status', 'http://127.0.0.1:8765');
  assert.equal(cacheGet.allowed, true);
  assert.equal(cacheGet.method, 'GET');

  const dlPost = validateProxyTarget('internal://local-sandbox', '/v1/models/download', 'http://127.0.0.1:8765');
  assert.equal(dlPost.allowed, true);
  assert.equal(dlPost.method, 'POST');

  const loadPost = validateProxyTarget('internal://local-sandbox', '/v1/models/load', 'http://127.0.0.1:8765');
  assert.equal(loadPost.allowed, true);
  assert.equal(loadPost.method, 'POST');

  // 2. Python worker implements separated cache/download/load with local_files_only=True & multi-path BLE-LSL resolver
  const workerSrc = readFileSync(
    path.join(process.cwd(), 'sandbox', 'cacf_sandbox_worker.py'),
    'utf8'
  );
  assert.ok(workerSrc.includes('self.path == "/v1/models/cache-status"'));
  assert.ok(workerSrc.includes('self.path == "/v1/models/download"'));
  assert.ok(workerSrc.includes('self.path == "/v1/models/load"'));
  assert.ok(workerSrc.includes('def inspect_hf_model_cache'));
  assert.ok(workerSrc.includes('local_files_only: bool = True'));
  assert.ok(workerSrc.includes('model_not_cached_on_disk'));
  assert.ok(workerSrc.includes('def _resolve_ble_lsl_script'));

  // 3. Both Dockerfiles and generated Sandbox Kit copy direct_ble_to_lsl.py alongside cacf_sandbox_worker.py
  const sandboxDocker = readFileSync(
    path.join(process.cwd(), 'sandbox', 'Dockerfile.sandbox'),
    'utf8'
  );
  const runpodDocker = readFileSync(
    path.join(process.cwd(), 'Dockerfile.runpod'),
    'utf8'
  );
  assert.ok(sandboxDocker.includes('direct_ble_to_lsl.py'));
  assert.ok(runpodDocker.includes('sandbox/direct_ble_to_lsl.py'));

  const kit = buildSandboxKitFiles('http://localhost:3000', 'local_3060_12gb');
  const kitDocker = kit.find((f) => f.id === 'dockerfile')!.content;
  const kitBle = kit.find((f) => f.id === 'ble_bridge');
  assert.ok(kitDocker.includes('direct_ble_to_lsl.py'));
  assert.ok(kitDocker.includes('cacf_sandbox_worker.py'));
  assert.ok(kitBle && kitBle.filename === 'direct_ble_to_lsl.py');
});

test('Zero-key local autostart preferences, strict loopback guard, and seamless Blue-Green update policy engine', () => {
  // 1. Default autostart prefs enable zero-click local boot & LSL immediately
  assert.equal(DEFAULT_AUTOSTART_PREFS.autoStartEverything, true);
  assert.equal(DEFAULT_AUTOSTART_PREFS.autoConnectSandbox, true);
  assert.equal(DEFAULT_AUTOSTART_PREFS.autoStartLslAndBle, true);
  assert.equal(DEFAULT_AUTOSTART_PREFS.autoLoadCachedModelToVram, true);
  assert.equal(DEFAULT_AUTOSTART_PREFS.autoApplyLocalUpdates, true);
  assert.equal(DEFAULT_AUTOSTART_PREFS.autoUpdateFromGithub, false);

  const parsedCustom = parseAutostartPrefs(
    JSON.stringify({
      autoUpdateFromGithub: true,
      seamlessUpdatePolicy: 'blue_green_immediate',
      autoStartLslAndBle: false,
    })
  );
  assert.equal(parsedCustom.autoUpdateFromGithub, true);
  assert.equal(parsedCustom.seamlessUpdatePolicy, 'blue_green_immediate');
  assert.equal(parsedCustom.autoStartLslAndBle, false);
  assert.equal(parsedCustom.autoConnectSandbox, true);
  assert.deepEqual(parseAutostartPrefs('{corrupt'), DEFAULT_AUTOSTART_PREFS);

  // 2. Zero-key local dev rule: localhost / 127.0.0.1 / internal never require manual Bearer tokens
  assert.equal(isLoopbackSandboxUrl('http://localhost:8765'), true);
  assert.equal(isLoopbackSandboxUrl('http://127.0.0.1:8766'), true);
  assert.equal(isLoopbackSandboxUrl('internal://local-sandbox'), true);
  assert.equal(isLoopbackSandboxUrl('https://pod123-8765.proxy.runpod.net'), false);

  assert.equal(requiresManualBearerToken('http://localhost:8765', false), false);
  assert.equal(requiresManualBearerToken('http://127.0.0.1:8765', false), false);
  assert.equal(requiresManualBearerToken('internal://local-sandbox', false), false);
  assert.equal(requiresManualBearerToken('https://pod123-8765.proxy.runpod.net', false), true);
  assert.equal(requiresManualBearerToken('https://pod123-8765.proxy.runpod.net', true), false);

  // 3. Blue-Green worker standby port flip & strict loopback header guard
  assert.equal(getStandbyWorkerPort(BLUE_WORKER_PORT), GREEN_WORKER_PORT);
  assert.equal(getStandbyWorkerPort(GREEN_WORKER_PORT), BLUE_WORKER_PORT);

  assert.equal(isLocalDevRequestHeaders('localhost:3000', null), true);
  assert.equal(isLocalDevRequestHeaders('127.0.0.1:3000', null), true);
  assert.equal(isLocalDevRequestHeaders('localhost:3000', 'localhost:3000'), true);
  assert.equal(isLocalDevRequestHeaders('localhost:3000', 'ais-pre-abc.run.app'), false);
  assert.equal(isLocalDevRequestHeaders('example.com', null), false);
  assert.equal(isLocalDevRequestHeaders(null, null), false);

  // 4. Seamless update policy engine covers all 5 states
  assert.equal(
    decideSeamlessUpdateAction({
      workerDiskSha: 'aaaa1111bbbb2222',
      workerRunningSha: 'aaaa1111bbbb2222',
      gitBehindCount: 0,
      gitDirtyCount: 0,
      neurofeedbackStreaming: false,
      vramTightForDualLoad: false,
      autoApplyLocalUpdates: true,
      autoUpdateFromGithub: false,
      policy: 'defer_during_neurofeedback',
    }).action,
    'no_update'
  );

  // Local code changed while idle -> Blue-Green hot swap immediately
  assert.equal(
    decideSeamlessUpdateAction({
      workerDiskSha: 'cccc3333dddd4444',
      workerRunningSha: 'aaaa1111bbbb2222',
      gitBehindCount: 0,
      gitDirtyCount: 0,
      neurofeedbackStreaming: false,
      vramTightForDualLoad: true,
      autoApplyLocalUpdates: true,
      autoUpdateFromGithub: false,
      policy: 'defer_during_neurofeedback',
    }).action,
    'blue_green_hot_swap_worker'
  );

  // Local code changed during live neurofeedback + tight 12GB VRAM -> stage for pause
  assert.equal(
    decideSeamlessUpdateAction({
      workerDiskSha: 'cccc3333dddd4444',
      workerRunningSha: 'aaaa1111bbbb2222',
      gitBehindCount: 0,
      gitDirtyCount: 0,
      neurofeedbackStreaming: true,
      vramTightForDualLoad: true,
      autoApplyLocalUpdates: true,
      autoUpdateFromGithub: false,
      policy: 'defer_during_neurofeedback',
    }).action,
    'stage_for_neurofeedback_pause'
  );

  // GitHub behind + autoUpdateFromGithub + dirty local working tree -> protect user edits
  assert.equal(
    decideSeamlessUpdateAction({
      workerDiskSha: 'aaaa1111bbbb2222',
      workerRunningSha: 'aaaa1111bbbb2222',
      gitBehindCount: 2,
      gitDirtyCount: 1,
      neurofeedbackStreaming: false,
      vramTightForDualLoad: false,
      autoApplyLocalUpdates: true,
      autoUpdateFromGithub: true,
      policy: 'defer_during_neurofeedback',
    }).action,
    'manual_review_dirty_tree'
  );

  // GitHub behind + clean tree + idle -> pull_github_and_swap
  assert.equal(
    decideSeamlessUpdateAction({
      workerDiskSha: 'aaaa1111bbbb2222',
      workerRunningSha: 'aaaa1111bbbb2222',
      gitBehindCount: 2,
      gitDirtyCount: 0,
      neurofeedbackStreaming: false,
      vramTightForDualLoad: false,
      autoApplyLocalUpdates: true,
      autoUpdateFromGithub: true,
      policy: 'defer_during_neurofeedback',
    }).action,
    'pull_github_and_swap'
  );

  // 5. Blue-Green state handoff routes registered in SSRF proxy allowlist
  assert.equal(
    validateProxyTarget('internal://local-sandbox', '/v1/runtime/state', 'http://127.0.0.1:8765').method,
    'GET'
  );
  assert.equal(
    validateProxyTarget('internal://local-sandbox', '/v1/runtime/state-import', 'http://127.0.0.1:8766').method,
    'POST'
  );
});

test('Zero-dependency ZIP archive builder creates valid PK archives and blocks path traversal', () => {
  assert.equal(crc32(Buffer.from('123456789', 'utf8')), 0xcbf43926);

  const zip = buildZipArchive([
    { path: 'docker-compose.yml', content: 'services:\n  app:\n    image: alpine\n' },
    { path: 'sandbox/Dockerfile.sandbox', content: 'FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04\n' },
    { path: 'sandbox/cacf_sandbox_worker.py', content: '#!/usr/bin/env python3\nprint("ok")\n', executable: true },
  ]);

  // Standard ZIP Local File Header & End of Central Directory signatures
  assert.equal(zip.readUInt32LE(0), 0x04034b50);
  assert.ok(zip.includes(Buffer.from('docker-compose.yml', 'utf8')));
  assert.ok(zip.includes(Buffer.from('sandbox/Dockerfile.sandbox', 'utf8')));
  assert.ok(zip.includes(Buffer.from('sandbox/cacf_sandbox_worker.py', 'utf8')));
  assert.equal(zip.readUInt32LE(zip.length - 22), 0x06054b50);

  // Path traversal & absolute paths must throw
  assert.throws(() => buildZipArchive([{ path: '../secret.txt', content: 'x' }]));
  assert.throws(() => buildZipArchive([{ path: '/etc/passwd', content: 'x' }]));
});

test('Docker BlueZ D-Bus passthrough, non-blocking stderr drain, and continuous FreeEEG16 BLE discovery invariants', () => {
  const composeYml = readFileSync(path.join(process.cwd(), 'docker-compose.yml'), 'utf8');
  const workerPy = readFileSync(path.join(process.cwd(), 'sandbox', 'cacf_sandbox_worker.py'), 'utf8');
  const blePy = readFileSync(path.join(process.cwd(), 'sandbox', 'direct_ble_to_lsl.py'), 'utf8');

  // 1. docker-compose.yml mounts host BlueZ D-Bus socket & preserves hardening
  assert.ok(composeYml.includes('/run/dbus:/run/dbus'));
  assert.ok(composeYml.includes('DBUS_SYSTEM_BUS_ADDRESS=unix:path=/run/dbus/system_bus_socket'));
  assert.ok(composeYml.includes('apparmor=unconfined'));
  assert.ok(composeYml.includes('cap_drop:\n      - ALL'));
  assert.ok(composeYml.includes('no-new-privileges:true'));

  // 2. Worker performs Linux D-Bus preflight, drains stderr asynchronously (no 64KB pipe deadlock), and reports bridge_running on SPI UDP cmd
  assert.ok(workerPy.includes('def _check_linux_ble_dbus'));
  assert.ok(workerPy.includes('def _drain_ble_lsl_stderr'));
  assert.ok(workerPy.includes('"dbus_available": dbus_ok'));
  assert.ok(workerPy.includes('"bridge_running": bool(ble_status["running"])'));

  // 3. direct_ble_to_lsl.py verifies D-Bus before BleakScanner and continuously waits for FreeEEG16 power-on unless --once is passed
  assert.ok(blePy.includes('def check_ble_dbus_environment'));
  assert.ok(blePy.includes('[BLE-DBUS-ERROR]'));
  assert.ok(blePy.includes('while not target_devices:'));
  assert.ok(blePy.includes("add_argument('--once'"));

  // 4. Strict ban on simulation autostart & exact Web BLE 1-byte notify CMD_CHAR_UUID protocol
  const workbenchTsx = readFileSync(path.join(process.cwd(), 'components', 'FreeEegWorkbench.tsx'), 'utf8');
  assert.ok(!workbenchTsx.includes('createSeedDspSnapshot'));
  assert.ok(workbenchTsx.includes('useState<boolean>(false)'));
  assert.ok(workbenchTsx.includes('await cmdChar.startNotifications()'));
  assert.ok(workbenchTsx.includes('new Uint8Array([addr])'));
  assert.ok(!workbenchTsx.includes('0x80 | addr'));
  assert.ok(workbenchTsx.includes('writeValueWithoutResponse'));
});







