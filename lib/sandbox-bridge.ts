import { LccsEvaluation } from './model-hub';
import {
  isInternalSandboxSentinel,
  isProxyEligibleUrl,
  SandboxProxyEndpoint,
} from './sandbox-proxy';

export type SandboxConnectionState =
  | 'disconnected'
  | 'connecting'
  | 'connected'
  | 'error';

export type SandboxHardwareTargetId =
  | 'local_3060_12gb'
  | 'runpod_5090_32gb'
  | 'runpod_4090_24gb'
  | 'cpu_minimal';

export interface SandboxHardwareTarget {
  id: SandboxHardwareTargetId;
  shortLabelRu: string;
  gpuName: string;
  vramGb: number;
  isRemoteRunpod: boolean;
  defaultUrl: string;
  urlPlaceholder: string;
  typicalRttMs: string;
  bestRoleRu: string;
  cudaImage: string;
}

export const SANDBOX_HARDWARE_TARGETS: SandboxHardwareTarget[] = [
  {
    id: 'local_3060_12gb',
    shortLabelRu: 'RTX 3060 · 12 ГБ (Локально)',
    gpuName: 'NVIDIA RTX 3060 12GB',
    vramGb: 12,
    isRemoteRunpod: false,
    defaultUrl: 'http://localhost:8765',
    urlPlaceholder: 'http://localhost:8765',
    typicalRttMs: '< 2 мс (локально, без сети)',
    bestRoleRu:
      'Идеально для быстрого контура у участника: LSL / FreeEEG16, PRT-WM Core (16 мс), локальные SSM/EEG-энкодеры и WM Core.',
    cudaImage: 'nvidia/cuda:12.6.3-runtime-ubuntu24.04',
  },
  {
    id: 'runpod_5090_32gb',
    shortLabelRu: 'RunPod RTX 5090 · 32 ГБ',
    gpuName: 'NVIDIA RTX 5090 32GB (Blackwell)',
    vramGb: 32,
    isRemoteRunpod: true,
    defaultUrl: 'https://your-pod-id-8765.proxy.runpod.net',
    urlPlaceholder: 'https://<POD_ID>-8765.proxy.runpod.net',
    typicalRttMs: '25–65 мс (RunPod HTTPS proxy)',
    bestRoleRu:
      'Оптимально для реалтаймового инференса тяжёлых моделей: vLLM / FP8 General FM, UBM streaming-мост и мультиагентный runtime.',
    cudaImage: 'nvidia/cuda:12.8.0-runtime-ubuntu24.04',
  },
  {
    id: 'runpod_4090_24gb',
    shortLabelRu: 'RunPod RTX 4090 · 24 ГБ',
    gpuName: 'NVIDIA RTX 4090 24GB',
    vramGb: 24,
    isRemoteRunpod: true,
    defaultUrl: 'https://your-pod-id-8765.proxy.runpod.net',
    urlPlaceholder: 'https://<POD_ID>-8765.proxy.runpod.net',
    typicalRttMs: '25–65 мс (RunPod HTTPS proxy)',
    bestRoleRu:
      'Бюджетный облачный GPU-докер для OmniEEG, UBM-энкодера и быстрых квантованных LLM-агентов.',
    cudaImage: 'nvidia/cuda:12.6.3-runtime-ubuntu24.04',
  },
  {
    id: 'cpu_minimal',
    shortLabelRu: 'CPU / Без GPU',
    gpuName: 'CPU Only (Python 3 stdlib)',
    vramGb: 0,
    isRemoteRunpod: false,
    defaultUrl: 'http://localhost:8765',
    urlPlaceholder: 'http://localhost:8765',
    typicalRttMs: '< 2 мс (локально)',
    bestRoleRu:
      'Лёгкий старт за 5 секунд: проверка LSL, PRT 120 ciPLV и вызов облачных General FM без локальной видеокарты.',
    cudaImage: 'python:3.12-slim',
  },
];

export function getHardwareTargetById(
  id: SandboxHardwareTargetId
): SandboxHardwareTarget {
  return (
    SANDBOX_HARDWARE_TARGETS.find((t) => t.id === id) ??
    SANDBOX_HARDWARE_TARGETS[0]
  );
}

export interface LccsVramEstimate {
  neuralVramGb: number;
  generalFmVramGb: number;
  runtimeOverheadGb: number;
  totalVramGb: number;
  fitsTarget: boolean;
  adviceRu: string;
}

const NEURAL_VRAM_GB: Record<string, number> = {
  prt_wm_core: 0.4,
  neurolm_base: 3.4,
  reve_base: 2.6,
  labram_base: 1.4,
  cbramod: 1.2,
  eegpt_large: 1.6,
  meg_mamba: 2.2,
  omnieeg: 1.8,
  ubm_meta: 6.4,
  descartes_hemi: 13.5,
  behavioural_only: 0.0,
};

const GENERAL_FM_VRAM_GB: Record<string, number> = {
  qwen25_3b_embeds: 6.2,
  qwen25_7b_embeds: 15.2,
  llama31_8b_embeds: 16.5,
  qwen25_15b_embeds: 3.2,
  qwen25_05b_embeds: 1.1,
  frontier_conditions_bridge: 0.0,
  no_general_fm: 0.0,
  text_only_wrapper_forbidden: 0.0,
};

export function estimateLccsVramGb(
  lccs: LccsEvaluation,
  targetId: SandboxHardwareTargetId
): LccsVramEstimate {
  const target = getHardwareTargetById(targetId);
  const neuralVramGb = NEURAL_VRAM_GB[lccs.neuralFm.id] ?? 1.0;
  const generalFmVramGb = GENERAL_FM_VRAM_GB[lccs.generalFm.id] ?? 0.0;
  const runtimeOverheadGb = neuralVramGb + generalFmVramGb > 0 ? 0.8 : 0.2;
  const totalVramGb = Number(
    (neuralVramGb + generalFmVramGb + runtimeOverheadGb).toFixed(1)
  );

  const needsGpu = neuralVramGb >= 1.5 || generalFmVramGb >= 4.0;
  const fitsTarget =
    target.vramGb === 0 ? !needsGpu : totalVramGb <= target.vramGb * 0.92;

  let adviceRu = '';
  if (lccs.generalFm.embeddingCoupling === 'TEXT_ONLY_FORBIDDEN') {
    adviceRu =
      'Блокировка: text-only API / Ollama не принимают inputs_embeds. Выберите открытую PyTorch-модель (Qwen2.5-3B для 3060 12 ГБ или Qwen2.5-7B / Llama-3.1-8B для RunPod 4090/5090).';
  } else if (fitsTarget && !target.isRemoteRunpod && target.vramGb > 0) {
    adviceRu =
      'Оптимальная локальная посадка (12 ГБ): нулевой сетевой джиттер, прямая инъекция Z_neural → CrossModalProjector → inputs_embeds на вашей RTX 3060.';
  } else if (fitsTarget && target.isRemoteRunpod) {
    adviceRu =
      lccs.deadlineProfile.targetMs <= 30
        ? `Помещается в ${target.vramGb} ГБ на RunPod, но для FAST_CONTROL (≤25 мс) держите быстрый фазовый цикл локально, а pod используйте для 7B/8B inputs_embeds + REVE/NeuroLM.`
        : `Помещается в ${target.vramGb} ГБ на RunPod: хватает памяти под Neural FM + Qwen2.5-7B / Llama-3.1-8B (bf16 inputs_embeds + Q-Former).`;
  } else if (fitsTarget && target.vramGb === 0) {
    adviceRu =
      'Конфигурация запускается на CPU без GPU (PRT 120 ciPLV + Qwen2.5-0.5B inputs_embeds или чистый 140-D латентный контур).';
  } else if (target.id === 'local_3060_12gb') {
    adviceRu = `Не помещается в 12 ГБ (~${totalVramGb} ГБ): для локальной RTX 3060 выберите Qwen2.5-3B (~6.2 ГБ) либо перенесите стек на RunPod RTX 4090 (24 ГБ) / RTX 5090 (32 ГБ).`;
  } else {
    adviceRu = `Требуется ~${totalVramGb} ГБ VRAM (выше лимита профиля): выберите более компактную открытую модель (Qwen2.5-3B/7B) или RunPod RTX 5090 (32 ГБ).`;
  }

  return {
    neuralVramGb,
    generalFmVramGb,
    runtimeOverheadGb,
    totalVramGb,
    fitsTarget,
    adviceRu,
  };
}

export interface SandboxHealthResponse {
  status: 'ok';
  framework: string;
  worker_version: string;
  worker_code_sha256?: string;
  local_no_auth_mode?: boolean;
  hostname: string;
  runtime: {
    python: string;
    torch_available: boolean;
    transformers_available?: boolean;
    cuda_available: boolean;
    gpu_name?: string | null;
    vram_total_gb?: number | null;
    lsl_available: boolean;
    text_only_agents_forbidden?: boolean;
    embedding_coupling_protocol?: string;
    general_fm_upstream_configured: boolean;
    general_fm_model?: string | null;
    llm_hidden_dim?: number;
    soft_prompt_tokens?: number;
    neural_embedding_dim?: number;
    coupling_mode?: 'native_inputs_embeds' | 'latent_wm_core_only';
    provision_status?: string;
    recommended_model?: string;
    align_steps?: number;
    local_no_auth_mode?: boolean;
    worker_code_sha256?: string;
    worker_pid?: number;
    worker_port?: number;
  };
  deployed_lccs_id: string | null;
  eeg_live_source?: 'lsl_live' | 'web_ble_live' | 'none';
  eeg_coupled_valid?: '1' | '0' | 'UNMEASURABLE';
  ble_lsl_running?: boolean;
  ble_lsl_pid?: number | null;
  active_adapters: string[];
}

export interface SandboxProvisionStatusResponse {
  status: 'idle' | 'loading' | 'ready' | 'missing_torch' | 'error';
  progress_pct: number;
  selected_model: string | null;
  recommended_model: string;
  coupling_mode: 'native_inputs_embeds' | 'latent_wm_core_only';
  projector_type: 'mlp' | 'qformer';
  neural_fm_id: string;
  neural_embedding_dim: number;
  soft_prompt_tokens: number;
  llm_hidden_dim: number;
  projector_params: number;
  align_steps: number;
  last_align_loss: number | null;
  device: string;
  dtype: string | null;
  gpu_name: string | null;
  vram_total_gb: number | null;
  torch_available: boolean;
  transformers_available: boolean;
  text_only_agents_forbidden: boolean;
  allowed_models: string[];
  cache_dir?: string;
  already_loaded_in_vram?: boolean;
  detail_ru: string;
  updated_utc: string;
}

export interface SandboxModelCacheItem {
  model_id: string;
  hidden_dim: number;
  min_vram_gb: number;
  expected_gb: number;
  cached_on_disk: boolean;
  has_incomplete_blobs: boolean;
  disk_size_gb: number;
  snapshot_path: string | null;
  cache_root: string | null;
  loaded_in_vram: boolean;
  download_status: 'not_cached' | 'downloading' | 'cached' | 'error';
  download_progress_pct: number;
  detail_ru: string;
}

export interface SandboxModelsCacheStatusResponse {
  cache_dir: string;
  target_hub_dir: string;
  scanned_roots: string[];
  loaded_model_id: string | null;
  loaded_projector_type: 'mlp' | 'qformer' | null;
  provision_status: string;
  recommended_model: string;
  models: SandboxModelCacheItem[];
  updated_utc: string;
}

export interface SandboxProjectorAlignResponse {
  status: 'aligned';
  mode: 'pytorch_adamw_inputs_embeds' | 'latent_projector_no_llm_yet';
  model_id: string | null;
  target_regime: 'PROTECT' | 'UPDATE' | 'CHALLENGE' | 'HOLD';
  neural_embedding_dim: number;
  llm_hidden_dim: number;
  soft_prompt_tokens: number;
  loss_before: number;
  loss_after: number;
  cosine_sim_after: number;
  align_steps: number;
  step_latency_ms: number;
}

export interface SandboxEegLiveResponse {
  source: 'lsl_live' | 'web_ble_live' | 'none';
  control_mode: 'live' | 'null_shuffle' | 'yoked';
  is_live: boolean;
  age_ms: number | null;
  stream_name: string | null;
  sample_rate_hz: number;
  packet_drop_pct: number;
  signal_quality: number;
  channel_rms_uv: number[];
  bands: {
    theta: number;
    alpha: number;
    beta: number;
    gamma: number;
    thetaAlphaRatio: number;
    engagementIndex: number;
  };
  ci_plv_120: number[];
  mean_coherence: number;
  mean_delta: number;
  mean_residual: number;
  coupled_system_valid: '1' | '0' | 'UNMEASURABLE';
  per_sample_dsp?: boolean;
  per_sample_latency_ms?: number;
  hw_registers?: SandboxHwRegistersState;
}

export interface SandboxHwRegistersState {
  status: 'UNREAD' | 'VERIFIED' | 'MISMATCH';
  verified: boolean;
  chip: '2x TI ADS131M08';
  vref_volts: number;
  gain: number | null;
  sps: number | null;
  osr_code: number | null;
  dc_block: number | null;
  mux: number | null;
  mux_label: string;
  raw_regs: Record<string, string> | null;
  age_ms: number | null;
  source: 'shm_spi_readback' | 'none';
  detail_ru: string;
}

export interface SandboxBleLslStatusResponse {
  running: boolean;
  pid: number | null;
  adopted_across_reload?: boolean;
  script_exists: boolean;
  script_path?: string | null;
  expected_dir?: string;
  searched_paths?: string[];
  started_utc: string | null;
  last_error: string | null;
  last_log?: string | null;
  dbus_available?: boolean;
  dbus_socket_path?: string | null;
  hw_registers: SandboxHwRegistersState;
  lsl_attached: boolean;
  lsl_stream_name: string | null;
  sample_rate_hz: number;
  per_sample_latency_ms: number;
}

export interface SandboxCoThinkTokenResponse {
  status: 'ok';
  mode: 'pytorch_live_logits_wm_merge' | 'latent_wm_cothink_bus';
  llm_model: string | null;
  token: string;
  base_top_token: string;
  brain_redirected: boolean;
  stochasticity_s: number;
  merging_alpha: number;
  adequacy_coherence_pct: number;
  perplexity_ratio: number;
  logit_kl_divergence: number;
  brain_steered_pct: number;
  merging_regime:
    | 'INDEPENDENT_LLM'
    | 'CO_THINKING_SWEET_SPOT'
    | 'OVER_MERGED_COLLAPSE';
  latency_ms: number;
}

export interface SandboxRiemannianThoughtResponse {
  status: 'ok';
  mode: 'pytorch_coconut_riemannian_gpu' | 'latent_riemannian_surrogate';
  gpu_tier: 'rtx_5090_32gb' | 'rtx_3060_12gb' | 'cpu_fallback';
  llm_model: string | null;
  coconut_tokens_k: number;
  hidden_dim_d: number;
  total_latent_dims: number;
  latent_norm: number;
  helmholtz_energy: number;
  fisher_pullback: number;
  restoring_force_mag: number;
  voronoi_saddle_score: number;
  zone: 'VALLEY_FLOW' | 'VORONOI_SADDLE' | 'OOD_WALL_CONTACT';
  riemannian_wall_enabled: boolean;
  per_band_fisher: {
    slow_theta_alpha: number;
    fast_gamma_ripple: number;
  };
  top_attractors: Array<{ token: string; prob: number }>;
  latency_ms: number;
}

export interface SandboxAgentStepResponse {
  status: 'ok';
  timestamp_utc: string;
  eeg_source: string;
  wm_decision: {
    gate_mode: 'PROTECT' | 'UPDATE' | 'HOLD' | 'CHALLENGE';
    recommended_complexity_delta: -1 | 0 | 1;
    recommended_pacing_ms: number;
    overload_index: number;
    engagement_index: number;
    coupled_system_valid: '1' | '0' | 'UNMEASURABLE';
    fast_latency_ms: number;
    rationale_ru: string;
  };
  llm: {
    llm_mode:
      | 'native_inputs_embeds'
      | 'latent_wm_core_only'
      | 'inputs_embeds_error_fallback';
    coupling_mode?: 'native_inputs_embeds' | 'latent_projector_only';
    text_only_blocked?: boolean;
    llm_model: string | null;
    llm_latency_ms: number;
    neural_embedding_dim?: number;
    soft_prompt_tokens?: number;
    llm_hidden_dim?: number;
    combined_tensor_shape?: number[] | null;
    neural_z_norm?: number;
    projector_norm?: number | null;
    ablation_logit_l2?: number | null;
    align_steps?: number;
    regime_cosine_scores?: Record<string, number>;
    llm_reply_ru: string;
    llm_error: string | null;
  };
}

export async function callSandboxEndpoint(options: {
  normalizedBaseUrl: string;
  endpoint: SandboxProxyEndpoint;
  token?: string;
  payload?: unknown;
  serverProxyAvailable?: boolean;
  useServerProxy?: boolean;
}): Promise<Response> {
  const {
    normalizedBaseUrl,
    endpoint,
    token,
    payload,
    serverProxyAvailable = true,
    useServerProxy = true,
  } = options;

  const isInternal = isInternalSandboxSentinel(normalizedBaseUrl);
  const shouldProxy =
    isInternal ||
    (serverProxyAvailable &&
      useServerProxy &&
      isProxyEligibleUrl(normalizedBaseUrl));

  if (shouldProxy) {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    };
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
    return fetch('/api/sandbox/proxy', {
      method: 'POST',
      headers,
      body: JSON.stringify({
        baseUrl: normalizedBaseUrl,
        endpoint,
        payload,
      }),
    });
  }

  const method =
    endpoint === '/v1/health' ||
    endpoint === '/v1/eeg/live' ||
    endpoint === '/v1/ble-lsl/status' ||
    endpoint === '/v1/sandbox/provision/status' ||
    endpoint === '/v1/models/cache-status' ||
    endpoint === '/v1/runtime/state'
      ? 'GET'
      : 'POST';
  const headers: Record<string, string> = {};
  if (method === 'POST') {
    headers['Content-Type'] = 'application/json';
  }
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return fetch(`${normalizedBaseUrl}${endpoint}`, {
    method,
    headers,
    body: method === 'POST' ? JSON.stringify(payload ?? {}) : undefined,
  });
}

export interface SandboxDeployPayload {
  schema_version: 'cacf-lccs-v1';
  experiment_id: string;
  hardware_target: SandboxHardwareTargetId;
  neural_model_id: string;
  general_model_id: string;
  agent_id: string;
  environment_id: string;
  wm_core_enabled: boolean;
  deadline_profile_id: string;
  deadline_target_ms: number;
  control_condition: string;
  allow_upstream_general_fm: boolean;
}

export interface SandboxDeployResponse {
  status: 'deployed';
  deployed_lccs_id: string;
  loaded_components: {
    neural_adapter: string;
    neural_backend_mode: string;
    general_fm_mode: string;
    agent_runtime: string;
    wm_core_active: boolean;
  };
  security_posture: {
    non_root: boolean;
    declarative_only: boolean;
    arbitrary_shell_disabled: boolean;
  };
  timestamp_utc: string;
}

export interface SandboxProbeResponse {
  deployed_lccs_id: string;
  cycles: number;
  server_p50_ms: number;
  server_p95_ms: number;
  server_p99_ms: number;
  server_jitter_ms: number;
  neural_backend_mode: string;
  general_fm_mode: string;
  wm_core_active: boolean;
  coupled_system_valid: '1' | '0' | 'UNMEASURABLE';
  note: string;
}

export interface CombinedProbeReport {
  timestampIso: string;
  deployedLccsId: string;
  cycles: number;
  serverP50Ms: number;
  serverP95Ms: number;
  serverP99Ms: number;
  serverJitterMs: number;
  e2eP50Ms: number;
  e2eP95Ms: number;
  e2eP99Ms: number;
  e2eJitterMs: number;
  deadlineTargetMs: number;
  deadlineMet: boolean;
  neuralBackendMode: string;
  generalFmMode: string;
  coupledSystemValid: '1' | '0' | 'UNMEASURABLE';
  note: string;
}

export interface SandboxUrlValidation {
  valid: boolean;
  normalizedUrl: string;
  errorRu: string | null;
}

/**
 * Validates sandbox worker endpoint URLs:
 *  - Permits `https://` for remote GPU hosts / RunPod proxy URLs
 *  - Permits `http://` ONLY for local loopback (`localhost`, `127.0.0.1`)
 *  - Blocks `javascript:`, `file:`, `data:`, credentials in URL, or insecure remote HTTP
 */
export function validateSandboxUrl(rawInput: string): SandboxUrlValidation {
  const trimmed = rawInput.trim().replace(/\/+$/, '');
  if (!trimmed) {
    return {
      valid: false,
      normalizedUrl: '',
      errorRu:
        'Укажите адрес сэндбокса (http://localhost:8765 для локальной 3060, https://<POD_ID>-8765.proxy.runpod.net для RunPod или internal://local-sandbox внутри All-in-One пода).',
    };
  }

  if (trimmed === 'internal://local-sandbox') {
    return {
      valid: true,
      normalizedUrl: 'internal://local-sandbox',
      errorRu: null,
    };
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return {
      valid: false,
      normalizedUrl: '',
      errorRu:
        'Некорректный формат URL. Используйте http://localhost:8765 или https://<POD_ID>-8765.proxy.runpod.net.',
    };
  }

  if (parsed.username || parsed.password) {
    return {
      valid: false,
      normalizedUrl: '',
      errorRu:
        'Не передавайте логин/пароль в URL — используйте поле токена Bearer.',
    };
  }

  const isLoopback =
    parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1';

  if (parsed.protocol === 'https:') {
    return {
      valid: true,
      normalizedUrl: `${parsed.origin}${parsed.pathname}`.replace(/\/+$/, ''),
      errorRu: null,
    };
  }

  if (parsed.protocol === 'http:' && isLoopback) {
    return {
      valid: true,
      normalizedUrl: `${parsed.origin}${parsed.pathname}`.replace(/\/+$/, ''),
      errorRu: null,
    };
  }

  return {
    valid: false,
    normalizedUrl: '',
    errorRu:
      'Для удалённого сэндбокса (включая RunPod) требуется HTTPS. Протокол HTTP разрешён только для localhost / 127.0.0.1.',
  };
}

export function buildSandboxDeploymentPayload(
  lccs: LccsEvaluation,
  hardwareTarget: SandboxHardwareTargetId = 'local_3060_12gb'
): SandboxDeployPayload {
  return {
    schema_version: 'cacf-lccs-v1',
    experiment_id: `lccs_${lccs.neuralFm.id}_${lccs.agent.id}_${
      lccs.config.wmCoreEnabled ? 'wm_on' : 'wm_off'
    }`,
    hardware_target: hardwareTarget,
    neural_model_id: lccs.neuralFm.id,
    general_model_id: lccs.generalFm.id,
    agent_id: lccs.agent.id,
    environment_id: lccs.environment.id,
    wm_core_enabled: lccs.config.wmCoreEnabled,
    deadline_profile_id: lccs.deadlineProfile.id,
    deadline_target_ms: lccs.deadlineProfile.targetMs,
    control_condition: lccs.controlSpec.id,
    allow_upstream_general_fm: lccs.generalFm.id !== 'no_general_fm',
  };
}

export function summarizeLatencies(samplesMs: number[]): {
  p50: number;
  p95: number;
  p99: number;
  jitter: number;
} {
  if (samplesMs.length === 0) {
    return { p50: 0, p95: 0, p99: 0, jitter: 0 };
  }
  const sorted = [...samplesMs].sort((a, b) => a - b);
  const pick = (q: number) => {
    const idx = Math.min(
      sorted.length - 1,
      Math.max(0, Math.ceil(q * sorted.length) - 1)
    );
    return Number(sorted[idx].toFixed(1));
  };
  const mean = sorted.reduce((acc, v) => acc + v, 0) / sorted.length;
  const variance =
    sorted.reduce((acc, v) => acc + (v - mean) ** 2, 0) / sorted.length;
  return {
    p50: pick(0.5),
    p95: pick(0.95),
    p99: pick(0.99),
    jitter: Number(Math.sqrt(variance).toFixed(1)),
  };
}

export interface SandboxKitFile {
  id: 'setup' | 'compose' | 'dockerfile' | 'worker' | 'ble_bridge';
  filename: string;
  labelRu: string;
  content: string;
}

export interface CanonicalWorkerSource {
  source: string;
  version?: string;
  bleBridgeSource?: string;
}

export function buildSandboxKitFiles(
  allowedOrigin: string,
  hardwareTargetId: SandboxHardwareTargetId = 'local_3060_12gb',
  canonicalWorker?: CanonicalWorkerSource
): SandboxKitFile[] {
  let safeOrigin = 'http://localhost:3000';
  try {
    const parsed = new URL(allowedOrigin);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      safeOrigin = parsed.origin;
    }
  } catch {
    safeOrigin = 'http://localhost:3000';
  }

  const target = getHardwareTargetById(hardwareTargetId);
  const useCuda = target.vramGb > 0;
  const is5090 = target.id === 'runpod_5090_32gb';

  const dockerfile = useCuda
    ? `FROM ${target.cudaImage}

# Target profile: ${target.gpuName} (${target.vramGb} GB VRAM) — PyTorch + HF inputs_embeds (NO Ollama)
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_HOME=/workspace/hf_cache
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip && rm -rf /var/lib/apt/lists/*

# Separate cached layers: build once, never invalidate PyTorch when editing worker scripts
RUN pip3 install --no-cache-dir --break-system-packages --index-url ${is5090 ? 'https://download.pytorch.org/whl/cu128' : 'https://download.pytorch.org/whl/cu126'} torch
RUN pip3 install --no-cache-dir --break-system-packages transformers accelerate safetensors huggingface_hub
RUN pip3 install --no-cache-dir --break-system-packages pylsl bleak || true

RUN groupadd -g 10001 cacf && useradd -u 10001 -g cacf -m -s /usr/sbin/nologin cacf \\
    && mkdir -p /app /workspace/hf_cache && chown -R 10001:10001 /app /workspace

WORKDIR /app
COPY --chown=10001:10001 cacf_sandbox_worker.py direct_ble_to_lsl.py /app/
USER 10001:10001

EXPOSE 8765
CMD ["python3", "/app/cacf_sandbox_worker.py"]
`
    : `FROM python:3.12-slim

# CPU PyTorch + HF inputs_embeds profile
ENV PYTHONUNBUFFERED=1 HF_HOME=/workspace/hf_cache

RUN pip3 install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
RUN pip3 install --no-cache-dir transformers accelerate safetensors huggingface_hub
RUN pip3 install --no-cache-dir pylsl bleak || true

RUN groupadd -g 10001 cacf && useradd -u 10001 -g cacf -m -s /usr/sbin/nologin cacf \\
    && mkdir -p /app /workspace/hf_cache && chown -R 10001:10001 /app /workspace

WORKDIR /app
COPY --chown=10001:10001 cacf_sandbox_worker.py direct_ble_to_lsl.py /app/
USER 10001:10001

EXPOSE 8765
CMD ["python3", "/app/cacf_sandbox_worker.py"]
`;

  const compose = target.isRemoteRunpod
    ? `# RunPod All-in-One GPU Configuration (${target.gpuName} · PyTorch inputs_embeds, NO Ollama)
# 1. Deploy Dockerfile.runpod image on RunPod -> Expose HTTP Ports: 3000, 8765
# 2. Open https://<POD_ID>-3000.proxy.runpod.net (auto-auths same-pod sandbox with zero token copy/paste!)
# 3. Click "Авторазвернуть PyTorch + inputs_embeds" in the UI to load Qwen2.5-7B + CrossModalProjector/Q-Former.
services:
  cacf-runpod-sandbox:
    build:
      context: .
      dockerfile: Dockerfile.sandbox
    container_name: cacf-runpod-worker
    ports:
      - "127.0.0.1:8765:8765"
    environment:
      - CACF_SANDBOX_HOST=0.0.0.0
      - CACF_SANDBOX_PORT=8765
      - CACF_ALLOWED_ORIGIN=${safeOrigin}
      - CACF_AUTO_LOAD_CACHED_MODEL=1
      - HF_HOME=/workspace/hf_cache
    volumes:
      - hf_models_cache:/workspace/hf_cache
    read_only: true
    cap_drop:
      - ALL
    security_opt:
      - no-new-privileges:true
    pids_limit: 256
    mem_limit: 24g
    tmpfs:
      - /tmp:rw,noexec,nosuid,size=512m
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

volumes:
  hf_models_cache:
`
    : `services:
  cacf-sandbox:
    build:
      context: .
      dockerfile: Dockerfile.sandbox
    container_name: cacf-sandbox-worker
    ports:
      - "127.0.0.1:8765:8765"
    environment:
      - CACF_SANDBOX_HOST=0.0.0.0
      - CACF_SANDBOX_PORT=8765
      - CACF_ALLOWED_ORIGIN=${safeOrigin}
      - CACF_DEV_NO_AUTH=1
      - CACF_AUTO_START_BLE_LSL=1
      - CACF_AUTO_LOAD_CACHED_MODEL=1
      - HF_HOME=/workspace/hf_cache
      - DBUS_SYSTEM_BUS_ADDRESS=unix:path=/run/dbus/system_bus_socket
    volumes:
      - ./sandbox:/app:ro
      - hf_models_cache:/workspace/hf_cache
      - /run/dbus:/run/dbus
    read_only: true
    cap_drop:
      - ALL
    security_opt:
      - no-new-privileges:true
      - apparmor=unconfined
    pids_limit: 256
    mem_limit: ${useCuda ? '12g' : '6g'}
    tmpfs:
      - /tmp:rw,noexec,nosuid,size=512m${
        useCuda
          ? `
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]`
          : ''
      }
    restart: unless-stopped

  # Optional HTTPS tunnel for connecting from inside AI Studio iframe:
  # Run: docker compose --profile tunnel up --build
  cacf-https-tunnel:
    image: cloudflare/cloudflared:latest
    container_name: cacf-https-tunnel
    profiles: ["tunnel"]
    command: ["tunnel", "--no-autoupdate", "--url", "http://cacf-sandbox:8765"]
    depends_on:
      - cacf-sandbox
    read_only: true
    cap_drop:
      - ALL
    security_opt:
      - no-new-privileges:true
    tmpfs:
      - /tmp:rw,noexec,nosuid,size=32m
    restart: unless-stopped

volumes:
  hf_models_cache:
`;

  const workerVersion = canonicalWorker?.version?.trim() || '1.6.0';
  const workerContent =
    canonicalWorker?.source ??
    `# Единственный источник истины: sandbox/cacf_sandbox_worker.py\n# Загружается напрямую с сервера через GET /api/sandbox/worker (без дублирования в TS).\n`;

  const setup = target.isRemoteRunpod
    ? `#!/usr/bin/env bash
# RunPod All-in-One GPU Launch (${target.gpuName} · PyTorch + HF inputs_embeds, NO Ollama)
# Expose HTTP Ports 3000 & 8765 -> open https://<POD_ID>-3000.proxy.runpod.net
set -euo pipefail
git clone https://github.com/neuroidss/neurocultivation.git /workspace/cacf || true
cd /workspace/cacf
bash scripts/runpod-all-in-one.sh
`
    : `#!/usr/bin/env bash
# Local All-in-One Launch (${target.gpuName} · PyTorch + HF inputs_embeds, NO Ollama)
# Starts BOTH frontend (http://localhost:3000) and GPU sandbox with auto-auth!
set -euo pipefail
docker compose up --build
`;

  const bleBridgeContent =
    canonicalWorker?.bleBridgeSource ??
    `# Единственный источник истины: sandbox/direct_ble_to_lsl.py\n# Загружается напрямую с сервера через GET /api/sandbox/ble-bridge (положите рядом с cacf_sandbox_worker.py).\n`;

  return [
    {
      id: 'setup',
      filename: target.isRemoteRunpod
        ? `runpod-${target.id}-start.sh`
        : `setup-${target.id}.sh`,
      labelRu: target.isRemoteRunpod
        ? 'RunPod старт (start.sh)'
        : '1-клик запуск (docker compose)',
      content: setup,
    },
    {
      id: 'compose',
      filename: target.isRemoteRunpod
        ? 'runpod-template.yml'
        : 'docker-compose.yml',
      labelRu: target.isRemoteRunpod
        ? 'RunPod конфиг (.yml)'
        : 'docker-compose.yml',
      content: compose,
    },
    {
      id: 'dockerfile',
      filename: 'Dockerfile',
      labelRu: useCuda
        ? `Dockerfile (${is5090 ? 'CUDA 12.8' : 'CUDA 12.6'} + PyTorch)`
        : 'Dockerfile (CPU PyTorch)',
      content: dockerfile,
    },
    {
      id: 'worker',
      filename: 'cacf_sandbox_worker.py',
      labelRu: `cacf_sandbox_worker.py (v${workerVersion})`,
      content: workerContent,
    },
    {
      id: 'ble_bridge',
      filename: 'direct_ble_to_lsl.py',
      labelRu: 'direct_ble_to_lsl.py (ADS131M08)',
      content: bleBridgeContent,
    },
  ];
}
