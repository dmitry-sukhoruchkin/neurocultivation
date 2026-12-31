import { clamp, computeDistortionEps } from './wm-estimator';
import { WMState } from './wm-types';

export type EvidenceTriState = '1' | '0' | 'UNMEASURABLE';
export type CoupledSystemValidity = '1' | '0' | 'UNMEASURABLE';

export type CompatibilityType =
  | 'NATIVE'
  | 'ADAPTER'
  | 'LEARNED_BRIDGE'
  | 'UNSUPPORTED';

export type DeadlineProfileId =
  | 'FAST_CONTROL'
  | 'NEURAL_STATE'
  | 'COGNITIVE_INTERACTION'
  | 'SLOW_REASONING';

export type HumanControlCondition =
  | 'live_human'
  | 'behavioral_playback'
  | 'agent_substitution'
  | 'shuffled_neural'
  | 'delayed_neural'
  | 'disconnected_neural'
  | 'recovered_live';

export type StressScenarioId =
  | 'overload_inattention'
  | 'closed_loop_latency'
  | 'selective_update'
  | 'counterfactual_dag';

export type WmOperationId =
  | 'MAINTAIN'
  | 'BIND'
  | 'UPDATE'
  | 'GATE'
  | 'PROTECT'
  | 'SWITCH'
  | 'COMPARE'
  | 'REPLAY'
  | 'RECONSTRUCT'
  | 'COUNTERFACTUAL'
  | 'MONITOR';

export const ALL_WM_OPERATIONS: Array<{
  id: WmOperationId;
  labelRu: string;
}> = [
  { id: 'MAINTAIN', labelRu: 'Удержание во времени' },
  { id: 'BIND', labelRu: 'Связывание слот–роль' },
  { id: 'UPDATE', labelRu: 'Выборочное обновление' },
  { id: 'GATE', labelRu: 'Вентильный допуск' },
  { id: 'PROTECT', labelRu: 'Защита от дистрактора' },
  { id: 'SWITCH', labelRu: 'Переключение рамки' },
  { id: 'COMPARE', labelRu: 'Сравнение альтернатив' },
  { id: 'REPLAY', labelRu: 'Повтор последовательности' },
  { id: 'RECONSTRUCT', labelRu: 'Восстановление после сбоя' },
  { id: 'COUNTERFACTUAL', labelRu: 'Контрфактуальные ветки' },
  { id: 'MONITOR', labelRu: 'Мониторинг ошибки и CI' },
];

export interface DeadlineProfileSpec {
  id: DeadlineProfileId;
  targetMs: number;
  labelRu: string;
  loopScopeRu: string;
  noteRu: string;
}

export const DEADLINE_PROFILES: DeadlineProfileSpec[] = [
  {
    id: 'FAST_CONTROL',
    targetMs: 25,
    labelRu: 'FAST_CONTROL (~16–25 мс)',
    loopScopeRu: 'Локальный нейрофидбек без сетевого LLM',
    noteRu: 'Инженерная цель для быстрой фазовой петли (не универсальная константа).',
  },
  {
    id: 'NEURAL_STATE',
    targetMs: 80,
    labelRu: 'NEURAL_STATE (≤ 80 мс)',
    loopScopeRu: 'Обновление нейронного состояния в реальном времени',
    noteRu: 'Потоковый Neural FM / процессор до когнитивного шага.',
  },
  {
    id: 'COGNITIVE_INTERACTION',
    targetMs: 250,
    labelRu: 'COGNITIVE_INTERACTION (≤ 250 мс)',
    loopScopeRu: 'Обновление WM Core и изменение сценария агентом',
    noteRu: 'Основной интерактивный профиль для живого контура LCCS.',
  },
  {
    id: 'SLOW_REASONING',
    targetMs: 1500,
    labelRu: 'SLOW_REASONING (≤ 1500 мс)',
    loopScopeRu: 'Фоновое планирование и объяснение General FM',
    noteRu: 'Допустимо только если медленный контур не блокирует быстрый.',
  },
];

export interface ControlConditionSpec {
  id: HumanControlCondition;
  shortLabelRu: string;
  descriptionRu: string;
  isHumanLive: boolean;
  isNeuralValid: boolean;
  extraLatencyMs: number;
}

export const HUMAN_CONTROL_CONDITIONS: ControlConditionSpec[] = [
  {
    id: 'live_human',
    shortLabelRu: 'Живой человек',
    descriptionRu: 'Актуальный сознательный участник + синхронный LSL-поток.',
    isHumanLive: true,
    isNeuralValid: true,
    extraLatencyMs: 0,
  },
  {
    id: 'behavioral_playback',
    shortLabelRu: 'Playback записи',
    descriptionRu: 'Поведенческое воспроизведение прошлой сессии без живой обратной связи.',
    isHumanLive: false,
    isNeuralValid: false,
    extraLatencyMs: 0,
  },
  {
    id: 'agent_substitution',
    shortLabelRu: 'Подмена агентом',
    descriptionRu: 'Вместо человека действия и RT генерирует другой AI-агент (пост-Тьюринг контроль).',
    isHumanLive: false,
    isNeuralValid: false,
    extraLatencyMs: 0,
  },
  {
    id: 'shuffled_neural',
    shortLabelRu: 'Shuffled [N]',
    descriptionRu: 'Живой человек, но 120 фазовых связей/каналов перемешаны (причинная абляция).',
    isHumanLive: true,
    isNeuralValid: false,
    extraLatencyMs: 0,
  },
  {
    id: 'delayed_neural',
    shortLabelRu: 'Delayed (+600 мс)',
    descriptionRu: 'Нейропоток искусственно задержан на 600 мс (проверка временной причинности).',
    isHumanLive: true,
    isNeuralValid: false,
    extraLatencyMs: 600,
  },
  {
    id: 'disconnected_neural',
    shortLabelRu: 'Обрыв потока',
    descriptionRu: 'Потеря нейросенсора/пакетов: проверяет честную маркировку UNMEASURABLE / 0.',
    isHumanLive: true,
    isNeuralValid: false,
    extraLatencyMs: 0,
  },
  {
    id: 'recovered_live',
    shortLabelRu: 'Восстановлен',
    descriptionRu: 'Поток переподключён после обрыва с проверкой clock-correction LSL.',
    isHumanLive: true,
    isNeuralValid: true,
    extraLatencyMs: 14,
  },
];

// Registry 1: NeuralFMRegistry
export interface NeuralFoundationSpec {
  id: string;
  name: string;
  version: string;
  origin: string;
  hfRepo: string | null;
  embeddingDim: number;
  modality: string;
  samplingProfile: string;
  windowLatencyMs: number;
  p95OverheadMs: number;
  jitterMs: number;
  isOfflineOnly: boolean;
  isBehaviourOnly: boolean;
  supportsStreaming: boolean;
  supportsPhaseTopology: boolean;
  supportsUncertaintyCI: boolean;
  compatibility: CompatibilityType;
  protocol: string;
  summaryRu: string;
  limitationRu: string;
}

export const NEURAL_FM_REGISTRY: NeuralFoundationSpec[] = [
  {
    id: 'prt_wm_core',
    name: 'PRT-WM Core (FreeEEG16)',
    version: '0.3.0-prt',
    origin: 'Neurocultivation / Native',
    hfRepo: 'local/prt-wm-core-120ciplv',
    embeddingDim: 140,
    modality: 'EEG (16ch · 120 ciPLV + RMS + 4 bands)',
    samplingProfile: '250 Гц · 16 мс шаг · Z_neural ∈ ℝ¹⁴⁰',
    windowLatencyMs: 16,
    p95OverheadMs: 5,
    jitterMs: 2,
    isOfflineOnly: false,
    isBehaviourOnly: false,
    supportsStreaming: true,
    supportsPhaseTopology: true,
    supportsUncertaintyCI: true,
    compatibility: 'NATIVE',
    protocol: 'Z_neural(140) → CrossModalProjector',
    summaryRu:
      'Фазово-реляционный токенизатор (120 пар ciPLV + RMS + спектр) с прямой проекцией в inputs_embeds агента.',
    limitationRu:
      'Гипотеза H3: требует сравнения с NeuroLM/REVE/LaBraM/CBraMod по переносу между участниками.',
  },
  {
    id: 'neurolm_base',
    name: 'NeuroLM (ICLR 2025 · EEG-as-Language)',
    version: 'ICLR-2025 · 1.7B',
    origin: 'SJTU / VQ-Tokenizer + Causal LLM',
    hfRepo: '935963004/NeuroLM',
    embeddingDim: 200,
    modality: 'EEG (VQ-VAE codebook → shared LLM vocab)',
    samplingProfile: '200 Гц · VQ нейротокены · text-aligned',
    windowLatencyMs: 65,
    p95OverheadMs: 18,
    jitterMs: 6,
    isOfflineOnly: false,
    isBehaviourOnly: false,
    supportsStreaming: true,
    supportsPhaseTopology: false,
    supportsUncertaintyCI: true,
    compatibility: 'LEARNED_BRIDGE',
    protocol: 'VQ-VAE Codebook → Shared LLM Embeddings',
    summaryRu:
      'Первая мультизадачная EEG-LLM (ICLR 2025): обучает VQ-нейротокенизатор в общем пространстве с текстовым словарём LLM через adversarial + multi-task alignment.',
    limitationRu:
      'Дискретизация VQ-кода теряет часть тонкой суб-25 мс фазовой динамики (для быстрого контура лучше комбинировать с PRT-WM Core).',
  },
  {
    id: 'reve_base',
    name: 'REVE (NeurIPS 2025 · 60k+ ч EEG)',
    version: 'NeurIPS-2025 · 4D-Pos',
    origin: 'Brain-BZH / Open-Weights',
    hfRepo: 'brain-bzh/reve-base',
    embeddingDim: 512,
    modality: 'EEG (любой монтаж · 4D-координаты электродов)',
    samplingProfile: '200 Гц · 4D-Pos · Z_neural ∈ ℝ⁵¹²',
    windowLatencyMs: 74,
    p95OverheadMs: 19,
    jitterMs: 7,
    isOfflineOnly: false,
    isBehaviourOnly: false,
    supportsStreaming: true,
    supportsPhaseTopology: true,
    supportsUncertaintyCI: true,
    compatibility: 'LEARNED_BRIDGE',
    protocol: '4D-Pos Transformer → Q-Former → inputs_embeds',
    summaryRu:
      'Универсальная EEG Foundation Model (NeurIPS 2025, 60 000+ часов): 4D-позиционное кодирование принимает любой 16-канальный монтаж FreeEEG16 без переобучения.',
    limitationRu:
      'Требует Q-Former / MLP-проектор (512 → D_llm) для стыковки с General FM агентом.',
  },
  {
    id: 'labram_base',
    name: 'LaBraM-Base (Large Brain Model)',
    version: 'ICLR-2024',
    origin: 'Shanghai Jiao Tong Univ.',
    hfRepo: '935963004/LaBraM',
    embeddingDim: 200,
    modality: 'EEG (универсальные патчи · 2500ч)',
    samplingProfile: '200 Гц · 1 с патч · Z_neural ∈ ℝ²⁰⁰',
    windowLatencyMs: 72,
    p95OverheadMs: 18,
    jitterMs: 7,
    isOfflineOnly: false,
    isBehaviourOnly: false,
    supportsStreaming: true,
    supportsPhaseTopology: false,
    supportsUncertaintyCI: true,
    compatibility: 'LEARNED_BRIDGE',
    protocol: 'PyTorch Patch-Transformer → Projector',
    summaryRu:
      'Открытая EEG Foundation Model (ICLR 2024): нейротокенизатор + трансформер с векторным выходом 200-D для стыковки с General FM.',
    limitationRu:
      'Окно патча ~1 с сглаживает быстрые фазовые переходы (<25 мс), требуется обученный проектор.',
  },
  {
    id: 'cbramod',
    name: 'CBraMod (Criss-Cross Brain FM)',
    version: 'ICLR-2025',
    origin: 'TUEG Criss-Cross EEG FM',
    hfRepo: 'weighting666/CBraMod',
    embeddingDim: 200,
    modality: 'EEG (пространственно-временное внимание)',
    samplingProfile: '200 Гц · Criss-Cross · Z_neural ∈ ℝ²⁰⁰',
    windowLatencyMs: 68,
    p95OverheadMs: 16,
    jitterMs: 6,
    isOfflineOnly: false,
    isBehaviourOnly: false,
    supportsStreaming: true,
    supportsPhaseTopology: true,
    supportsUncertaintyCI: true,
    compatibility: 'LEARNED_BRIDGE',
    protocol: 'PyTorch Criss-Cross → Projector',
    summaryRu:
      'Открытая EEG Foundation Model (ICLR 2025) с разделённым пространственно-временным вниманием под произвольное число каналов (включая 16ch FreeEEG16).',
    limitationRu:
      'Нужна онлайн-калибровка CrossModalProjector под конкретного участника.',
  },
  {
    id: 'eegpt_large',
    name: 'EEGPT (Universal EEG Transformer)',
    version: 'NeurIPS-2024',
    origin: 'BINE022 / Open-Weights',
    hfRepo: 'BINE022/EEGPT',
    embeddingDim: 512,
    modality: 'EEG (Dual Self-Supervised · 10M)',
    samplingProfile: '256 Гц · 512-D summary tokens',
    windowLatencyMs: 85,
    p95OverheadMs: 22,
    jitterMs: 9,
    isOfflineOnly: false,
    isBehaviourOnly: false,
    supportsStreaming: true,
    supportsPhaseTopology: false,
    supportsUncertaintyCI: true,
    compatibility: 'LEARNED_BRIDGE',
    protocol: 'PyTorch EEGPT → Projector (512→D_llm)',
    summaryRu:
      'Самообучаемый EEG-трансформер (NeurIPS 2024), выдающий 512-D латентные summary-токены напрямую в проектор агента.',
    limitationRu:
      'Более тяжёлый энкодер (~10M), оптимально на RTX 3060 / 4090 / 5090.',
  },
  {
    id: 'meg_mamba',
    name: 'MEG-Mamba SSM',
    version: '1.0.0-ssm',
    origin: 'Oxford NeuroAI',
    hfRepo: 'oxford-neuroai/meg-mamba',
    embeddingDim: 256,
    modality: 'MEG (Источники)',
    samplingProfile: '500 Гц · потоковый SSM · ℝ²⁵⁶',
    windowLatencyMs: 58,
    p95OverheadMs: 14,
    jitterMs: 5,
    isOfflineOnly: false,
    isBehaviourOnly: false,
    supportsStreaming: true,
    supportsPhaseTopology: true,
    supportsUncertaintyCI: true,
    compatibility: 'LEARNED_BRIDGE',
    protocol: 'PyTorch SSM → Projector',
    summaryRu:
      'Потоковая state-space нейромодель на локализованных источниках MEG с калибровкой дисперсии.',
    limitationRu:
      'Требует обучаемый Neural-to-Cognitive мост и стационарный лабораторный MEG.',
  },
  {
    id: 'omnieeg',
    name: 'OmniEEG 0.1',
    version: '0.1.4',
    origin: 'Omni-Intel',
    hfRepo: 'Omni-Intel/OmniEEG-0.1',
    embeddingDim: 256,
    modality: 'EEG (10-20 · 500 мс патчи)',
    samplingProfile: '200 Гц · 500 мс окно · ℝ²⁵⁶',
    windowLatencyMs: 510,
    p95OverheadMs: 90,
    jitterMs: 28,
    isOfflineOnly: false,
    isBehaviourOnly: false,
    supportsStreaming: true,
    supportsPhaseTopology: false,
    supportsUncertaintyCI: false,
    compatibility: 'ADAPTER',
    protocol: 'PyTorch Adapter → Projector',
    summaryRu:
      'Открытый кросс-датасетный EEG-энкодер (54 датасета) для проверки медленного когнитивного контура.',
    limitationRu:
      '500-мс патчи не успевают за быстрыми фазами (<250 мс) и теряют локальную фазовую топологию.',
  },
  {
    id: 'ubm_meta',
    name: 'Meta FAIR Universal Brain Model (UBM · Dec 2026)',
    version: '2026.12 · 113k+ ч · 3-Space',
    origin: 'Meta FAIR (Open Weights)',
    hfRepo: 'facebook/universal-brain-base',
    embeddingDim: 768,
    modality: 'EEG / MEG / iEEG / fMRI / fNIRS (MNI-координаты)',
    samplingProfile: '113k+ ч · 35k людей · Llama ⊕ w2v-BERT ⊕ DINOv2',
    windowLatencyMs: 92,
    p95OverheadMs: 24,
    jitterMs: 8,
    isOfflineOnly: false,
    isBehaviourOnly: false,
    supportsStreaming: true,
    supportsPhaseTopology: true,
    supportsUncertaintyCI: true,
    compatibility: 'NATIVE',
    protocol: 'Native 3-Space: Llama + w2v-BERT + DINOv2',
    summaryRu:
      'Открытая универсальная модель мозга от Meta FAIR (дек. 2026): предобучена на 113 000+ часах (74 задачи NeuralBench) с нативным выравниванием сразу в 3 пространства — Llama, w2v-BERT (аудио/пение) и DINOv2 (видео/движение).',
    limitationRu:
      'Требует MNI-координаты электродов (или 26-мм патч FreeEEG16) и лицензию CC BY-NC 4.0 для исследовательских сценариев.',
  },
  {
    id: 'descartes_hemi',
    name: 'Descartes (6B)',
    version: '6B-clinical-v1',
    origin: 'Hemispheric',
    hfRepo: 'hemispheric/descartes-6b',
    embeddingDim: 1024,
    modality: 'Клиническая ЭЭГ (250k+ ч)',
    samplingProfile: 'Оффлайн скрининг-пакеты',
    windowLatencyMs: 8500,
    p95OverheadMs: 1400,
    jitterMs: 410,
    isOfflineOnly: true,
    isBehaviourOnly: false,
    supportsStreaming: false,
    supportsPhaseTopology: false,
    supportsUncertaintyCI: true,
    compatibility: 'UNSUPPORTED',
    protocol: 'Offline Archive Only',
    summaryRu:
      'Крупная клиническая модель для постфактум-анализа длинных записей ЭЭГ.',
    limitationRu:
      'Несовместима с живой обратной связью (разрыв дедлайна -> COUPLED_SYSTEM_VALID = 0).',
  },
  {
    id: 'behavioural_only',
    name: 'Без нейропотока (Behavioural-Only)',
    version: '0.2.0-beh',
    origin: 'Neurocultivation (Режим 11.1)',
    hfRepo: null,
    embeddingDim: 0,
    modality: 'Только поведение (RT · ошибки · DAG)',
    samplingProfile: 'Событийный · без нейросенсора',
    windowLatencyMs: 35,
    p95OverheadMs: 12,
    jitterMs: 6,
    isOfflineOnly: false,
    isBehaviourOnly: true,
    supportsStreaming: true,
    supportsPhaseTopology: false,
    supportsUncertaintyCI: true,
    compatibility: 'NATIVE',
    protocol: 'Browser Event Trace',
    summaryRu:
      'Массовый режим без устройства: оценивает поведенческие проявления WM с полосой ±CI.',
    limitationRu:
      'Не является нейронно-заякоренным сопряжением: NEURAL_PROVENANCE = 0, уязвим к подмене агентом.',
  },
];

// Registry 2: GeneralFMRegistry (ONLY Embedding-Couplable Open-Weights PyTorch FMs; Text-Only Explicitly Blocked)
export type EmbeddingCouplingSupport =
  | 'NATIVE_INPUTS_EMBEDS'
  | 'CONDITION_COMPLETE_BRIDGE'
  | 'LATENT_ONLY'
  | 'TEXT_ONLY_FORBIDDEN';

export interface GeneralFmSpec {
  id: string;
  name: string;
  version: string;
  hfRepo: string | null;
  hiddenDim: number;
  vramGb: number;
  embeddingCoupling: EmbeddingCouplingSupport;
  capabilitiesRu: string;
  inferenceLatencyMs: number;
  p95OverheadMs: number;
  asyncBackgroundCapable: boolean;
  taskCapabilityScore: number; // 0..100 practical task power
  protocol: string;
}

export const GENERAL_FM_REGISTRY: GeneralFmSpec[] = [
  {
    id: 'qwen25_3b_embeds',
    name: 'Qwen2.5-3B-Instruct (PyTorch inputs_embeds)',
    version: 'bf16/fp16 · RTX 3060',
    hfRepo: 'Qwen/Qwen2.5-3B-Instruct',
    hiddenDim: 2048,
    vramGb: 6.2,
    embeddingCoupling: 'NATIVE_INPUTS_EMBEDS',
    capabilitiesRu: 'Прямая инъекция [1, 4, 2048] inputs_embeds · Оптимально для RTX 3060 12 ГБ',
    inferenceLatencyMs: 280,
    p95OverheadMs: 85,
    asyncBackgroundCapable: true,
    taskCapabilityScore: 84,
    protocol: 'PyTorch inputs_embeds + CrossModalProjector',
  },
  {
    id: 'qwen25_7b_embeds',
    name: 'Qwen2.5-7B-Instruct (PyTorch inputs_embeds)',
    version: 'bf16 · RunPod 4090/5090',
    hfRepo: 'Qwen/Qwen2.5-7B-Instruct',
    hiddenDim: 3584,
    vramGb: 15.2,
    embeddingCoupling: 'NATIVE_INPUTS_EMBEDS',
    capabilitiesRu: 'Прямая инъекция [1, 4, 3584] inputs_embeds · Сильный рассуждающий агент на 24–32 ГБ VRAM',
    inferenceLatencyMs: 420,
    p95OverheadMs: 120,
    asyncBackgroundCapable: true,
    taskCapabilityScore: 93,
    protocol: 'PyTorch inputs_embeds + CrossModalProjector',
  },
  {
    id: 'llama31_8b_embeds',
    name: 'Llama-3.1-8B-Instruct (PyTorch inputs_embeds)',
    version: 'bf16 · RunPod 4090/5090',
    hfRepo: 'meta-llama/Llama-3.1-8B-Instruct',
    hiddenDim: 4096,
    vramGb: 16.5,
    embeddingCoupling: 'NATIVE_INPUTS_EMBEDS',
    capabilitiesRu: 'Прямая инъекция [1, 4, 4096] inputs_embeds · Открытые веса + LoRA/Prefix-Tuning',
    inferenceLatencyMs: 460,
    p95OverheadMs: 135,
    asyncBackgroundCapable: true,
    taskCapabilityScore: 94,
    protocol: 'PyTorch inputs_embeds + CrossModalProjector',
  },
  {
    id: 'qwen25_15b_embeds',
    name: 'Qwen2.5-1.5B-Instruct (PyTorch inputs_embeds)',
    version: 'fp16 · Компактный GPU',
    hfRepo: 'Qwen/Qwen2.5-1.5B-Instruct',
    hiddenDim: 1536,
    vramGb: 3.2,
    embeddingCoupling: 'NATIVE_INPUTS_EMBEDS',
    capabilitiesRu: 'Прямая инъекция [1, 4, 1536] inputs_embeds · Быстрый отклик при малом VRAM',
    inferenceLatencyMs: 155,
    p95OverheadMs: 48,
    asyncBackgroundCapable: true,
    taskCapabilityScore: 76,
    protocol: 'PyTorch inputs_embeds + CrossModalProjector',
  },
  {
    id: 'qwen25_05b_embeds',
    name: 'Qwen2.5-0.5B-Instruct (PyTorch inputs_embeds)',
    version: 'fp32/fp16 · CPU / Тест',
    hfRepo: 'Qwen/Qwen2.5-0.5B-Instruct',
    hiddenDim: 896,
    vramGb: 1.1,
    embeddingCoupling: 'NATIVE_INPUTS_EMBEDS',
    capabilitiesRu: 'Минимальная живая проверка [1, 4, 896] inputs_embeds даже на CPU без GPU',
    inferenceLatencyMs: 95,
    p95OverheadMs: 32,
    asyncBackgroundCapable: true,
    taskCapabilityScore: 62,
    protocol: 'PyTorch inputs_embeds + CrossModalProjector',
  },
  {
    id: 'frontier_conditions_bridge',
    name: 'Frontier Creative Swarm (Gemini 4 · Полнота условий, НЕ норма)',
    version: 'token-constrained · gemini-embedding-2',
    hfRepo: null,
    hiddenDim: 3072,
    vramGb: 0.0,
    embeddingCoupling: 'CONDITION_COMPLETE_BRIDGE',
    capabilitiesRu:
      'Вынужденный API-ограниченный мост к сверхкреативному рою: передаёт полный пакет условий сообщения (топология ciPLV + UBM 3-Space + кинематика) и проверяет выход через gemini-embedding-2',
    inferenceLatencyMs: 680,
    p95OverheadMs: 210,
    asyncBackgroundCapable: true,
    taskCapabilityScore: 98,
    protocol: 'Conditions Manifold + Read-Only Debug Membrane',
  },
  {
    id: 'no_general_fm',
    name: 'Без General FM (чистый латентный WM-контур)',
    version: 'latent-only',
    hfRepo: null,
    hiddenDim: 140,
    vramGb: 0.0,
    embeddingCoupling: 'LATENT_ONLY',
    capabilitiesRu: 'Только быстрый детерминированный 140-D WM Core без LLM',
    inferenceLatencyMs: 0,
    p95OverheadMs: 0,
    asyncBackgroundCapable: false,
    taskCapabilityScore: 42,
    protocol: 'Direct Latent Tensor Runtime',
  },
  {
    id: 'text_only_wrapper_forbidden',
    name: 'Наивная Text-Only обёртка / Ollama (ЗАПРЕЩЕНО)',
    version: 'blocked-distorting-simplification',
    hfRepo: null,
    hiddenDim: 0,
    vramGb: 0.0,
    embeddingCoupling: 'TEXT_ONLY_FORBIDDEN',
    capabilitiesRu: 'Извращающее упрощение без эмбеддингов и без условий сообщения — строго запрещено',
    inferenceLatencyMs: 950,
    p95OverheadMs: 380,
    asyncBackgroundCapable: false,
    taskCapabilityScore: 20,
    protocol: 'BLOCKED (Distorting Simplification)',
  },
];

// Registry 3: AgentRegistry
export interface AgentSpec {
  id: string;
  name: string;
  version: string;
  categoryRu: string;
  runtimeOverheadMs: number;
  supportsSplitLoops: boolean; // Fast local loop decoupled from slow General FM
  preservesAgency: boolean;
  explicitSelfModel: boolean;
  multiAgentDistributed: boolean;
  protocol: string;
  strengthRu: string;
  limitationRu: string;
}

export const AGENT_REGISTRY: AgentSpec[] = [
  {
    id: 'tool_browser_agent',
    name: 'Реальный Tool / Code / Browser Агент',
    version: 'mcp-a2a-1.4',
    categoryRu: 'Практический внешний агент',
    runtimeOverheadMs: 24,
    supportsSplitLoops: true,
    preservesAgency: true,
    explicitSelfModel: true,
    multiAgentDistributed: false,
    protocol: 'MCP + A2A v1.0',
    strengthRu:
      'Выполняет реальные задачи (код, файлы, браузер, инструменты); с WM Core разделяет быстрый и медленный контуры.',
    limitationRu:
      'Без WM Core теряет активные ограничения человека при длинных цепочках вызовов инструментов.',
  },
  {
    id: 'wm_reactive_agent',
    name: 'Реактивный WM-Агент (stochastic = 0)',
    version: '0.2.0-det',
    categoryRu: 'Базовый калибровочный агент',
    runtimeOverheadMs: 10,
    supportsSplitLoops: true,
    preservesAgency: true,
    explicitSelfModel: true,
    multiAgentDistributed: false,
    protocol: 'Native Cognitive Runtime',
    strengthRu:
      'Детерминированно отражает R, τ, ±CI и адаптирует сложность среды без перехвата агентности.',
    limitationRu:
      'Ограничен калибровкой и средой — без General FM не решает внешние продуктивные задачи.',
  },
  {
    id: 'autonomous_llm_agent',
    name: 'Автономный Frontier Агент (прямой цикл)',
    version: 'auto-2.1',
    categoryRu: 'Монолитный LLM-агент',
    runtimeOverheadMs: 65,
    supportsSplitLoops: false,
    preservesAgency: false,
    explicitSelfModel: false,
    multiAgentDistributed: false,
    protocol: 'HTTP Tool Loop',
    strengthRu:
      'Высокая автономность в открытых задачах без ручного управления.',
    limitationRu:
      'Блокирует контур ожиданием LLM, склонен перехватывать решения и не проверяет self-model по логам.',
  },
  {
    id: 'neuroheterarchy_multi',
    name: 'Мультиагентная Neuroheterarchy (Phase 6)',
    version: '0.1.0-exp',
    categoryRu: 'Распределённая WM-координация',
    runtimeOverheadMs: 38,
    supportsSplitLoops: true,
    preservesAgency: true,
    explicitSelfModel: true,
    multiAgentDistributed: true,
    protocol: 'A2A v1.0 + Shared WM Bus',
    strengthRu:
      'Координирует несколько автономных моделей мира и локальных WM Core с разрешением конфликтов.',
    limitationRu:
      'Гипотеза H7: экспериментальный протокол коллективной WM, не доказано превосходство при равном compute.',
  },
];

// Registry 4: EnvironmentRegistry
export interface EnvironmentSpec {
  id: string;
  name: string;
  version: string;
  verifyTab: 'tasks' | 'dag' | 'eeg';
  reversibleEdges: boolean;
  summaryRu: string;
}

export const ENVIRONMENT_REGISTRY: EnvironmentSpec[] = [
  {
    id: 'wm_tasks_suite',
    name: 'Задачи рабочей памяти (4 семейства)',
    version: '0.2.0',
    verifyTab: 'tasks',
    reversibleEdges: false,
    summaryRu:
      'Селективное обновление, 2D-связывание (HE/CE), удержание и интерференция с байесовской калибровкой.',
  },
  {
    id: 'trolley_of_progress_dag',
    name: 'Вагонетка прогресса (Value Evolution DAG)',
    version: '0.2.0',
    verifyTab: 'dag',
    reversibleEdges: true,
    summaryRu:
      'Частично наблюдаемый граф траекторий с обратимыми откатами, ценой пересмотра и 2×2 нейтральным контролем.',
  },
  {
    id: 'freeeeg_live_loop',
    name: 'Стенд замкнутого нейрофидбека (FreeEEG16)',
    version: '0.2.0',
    verifyTab: 'eeg',
    reversibleEdges: false,
    summaryRu:
      '120 попарных фазовых связей ciPLV с контролями Live / Null-Shuffle [N] / Yoked и проверкой инкрементальности.',
  },
];

// Evidence Vector (CACF Section 7.2)
export interface EvidenceVector {
  HUMAN_ANCHOR: EvidenceTriState;
  NEURAL_PROVENANCE: EvidenceTriState;
  NEURAL_SIGNAL_VALIDITY: EvidenceTriState;
  CAUSAL_NEURAL_EFFECT: EvidenceTriState;
  LIVE_LOOP_VALIDITY: EvidenceTriState;
  RECIPROCAL_COUPLING: EvidenceTriState;
  WM_FUNCTIONS: {
    activeOps: WmOperationId[];
    count: number;
    total: number;
    status: EvidenceTriState;
  };
  SELF_MODEL_VALIDITY: EvidenceTriState;
  AI_PHENOMENAL_CONSCIOUSNESS: 'UNKNOWN';
}

export interface LatencyDistribution {
  fastLoopP50Ms: number;
  p50Ms: number;
  p95Ms: number;
  p99Ms: number;
  jitterMs: number;
  droppedFramesPct: number;
  deadlineMissPct: number;
  slowLoopMs: number | null;
}

export interface LccsConfigInput {
  neuralFmId: string;
  generalFmId: string;
  agentId: string;
  environmentId: string;
  wmCoreEnabled: boolean;
  deadlineProfileId: DeadlineProfileId;
  controlCondition: HumanControlCondition;
}

export interface LccsEvaluation {
  config: LccsConfigInput;
  neuralFm: NeuralFoundationSpec;
  generalFm: GeneralFmSpec;
  agent: AgentSpec;
  environment: EnvironmentSpec;
  deadlineProfile: DeadlineProfileSpec;
  controlSpec: ControlConditionSpec;
  compatibility: CompatibilityType;
  bridgeLabelRu: string;
  coupledSystemValid: CoupledSystemValidity;
  validityLabelRu: string;
  evidenceVector: EvidenceVector;
  latency: LatencyDistribution;
  taskCapabilityScore: number;
  behaviouralMimicryRisk: boolean;
  diagnosisRu: string;
  yamlManifest: string;
}

export function getNeuralFmById(id: string): NeuralFoundationSpec {
  return (
    NEURAL_FM_REGISTRY.find((item) => item.id === id) ?? NEURAL_FM_REGISTRY[0]
  );
}

export function getGeneralFmById(id: string): GeneralFmSpec {
  return (
    GENERAL_FM_REGISTRY.find((item) => item.id === id) ?? GENERAL_FM_REGISTRY[0]
  );
}

export function getAgentById(id: string): AgentSpec {
  return AGENT_REGISTRY.find((item) => item.id === id) ?? AGENT_REGISTRY[0];
}

export function getEnvironmentById(id: string): EnvironmentSpec {
  return (
    ENVIRONMENT_REGISTRY.find((item) => item.id === id) ??
    ENVIRONMENT_REGISTRY[0]
  );
}

export function getDeadlineProfileById(
  id: DeadlineProfileId
): DeadlineProfileSpec {
  return (
    DEADLINE_PROFILES.find((item) => item.id === id) ?? DEADLINE_PROFILES[2]
  );
}

export function getControlConditionById(
  id: HumanControlCondition
): ControlConditionSpec {
  return (
    HUMAN_CONTROL_CONDITIONS.find((item) => item.id === id) ??
    HUMAN_CONTROL_CONDITIONS[0]
  );
}

/**
 * Computes active WM Core operations strictly from architecture + WM Core ablation state.
 */
function computeWmOperations(
  wmCoreEnabled: boolean,
  agent: AgentSpec,
  generalFm: GeneralFmSpec
): WmOperationId[] {
  if (wmCoreEnabled) {
    const ops: WmOperationId[] = [
      'MAINTAIN',
      'BIND',
      'UPDATE',
      'GATE',
      'PROTECT',
      'SWITCH',
      'COMPARE',
      'REPLAY',
      'RECONSTRUCT',
      'COUNTERFACTUAL',
      'MONITOR',
    ];
    return agent.explicitSelfModel ? ops : ops.filter((o) => o !== 'MONITOR');
  }
  // Without WM Core: only basic context-window retention / simple replay if General FM exists
  if (generalFm.id === 'no_general_fm') {
    return ['MAINTAIN'];
  }
  return ['MAINTAIN', 'REPLAY', 'COMPARE'];
}

export function generateLccsYamlManifest(params: {
  neuralFm: NeuralFoundationSpec;
  generalFm: GeneralFmSpec;
  agent: AgentSpec;
  environment: EnvironmentSpec;
  wmCoreEnabled: boolean;
  deadlineProfile: DeadlineProfileSpec;
  controlSpec: ControlConditionSpec;
  coupledSystemValid: CoupledSystemValidity;
}): string {
  const {
    neuralFm,
    generalFm,
    agent,
    environment,
    wmCoreEnabled,
    deadlineProfile,
    controlSpec,
    coupledSystemValid,
  } = params;
  const liveNeural =
    !neuralFm.isBehaviourOnly &&
    !neuralFm.isOfflineOnly &&
    controlSpec.isHumanLive &&
    controlSpec.id !== 'disconnected_neural';

  return `experiment:
  id: lccs_${neuralFm.id}_${agent.id}_${wmCoreEnabled ? 'wm_on' : 'wm_off'}
  framework: CACF-v1.0
  control_condition: ${controlSpec.id}
  coupled_system_valid: ${coupledSystemValid}
  participant:
    session_id: local-anonymized-session
    consent: true
    human_anchor_live: ${controlSpec.isHumanLive}
  neural_source:
    modality: "${neuralFm.modality}"
    live: ${liveNeural}
    transport: "${neuralFm.protocol}"
  neural_model:
    id: ${neuralFm.id}
    version: "${neuralFm.version}"
    compatibility: ${neuralFm.compatibility}
  general_models:
    - id: ${generalFm.id}
      version: "${generalFm.version}"
      protocol: "${generalFm.protocol}"
  agent:
    id: ${agent.id}
    version: "${agent.version}"
    split_fast_slow_loop: ${agent.supportsSplitLoops}
  working_memory:
    enabled: ${wmCoreEnabled}
    implementation: ${wmCoreEnabled ? 'wm-core-state-space-v0.2' : 'none-context-only'}
  environment:
    id: ${environment.id}
    version: "${environment.version}"
  timing:
    clock_domain: monotonic_lsl
    deadline_profile: ${deadlineProfile.id}
    target_ms: ${deadlineProfile.targetMs}
  logging:
    event_trace: true
    raw_neural_data: consent-and-policy-controlled`;
}

/**
 * Evaluates a complete Live Coupled Cognitive System (LCCS) strictly according to
 * CACF Design Document v1.0:
 *  - No fabricated single "consciousness percentage"
 *  - Explicit 9-field Evidence Vector (AI_PHENOMENAL_CONSCIOUSNESS is ALWAYS UNKNOWN)
 *  - Strict Rule of Zero (`COUPLED_SYSTEM_VALID = 0`) and `UNMEASURABLE` on signal drop
 *  - Honest p50/p95/p99/jitter latency accounting with fast vs slow loop decoupling
 */
export function evaluateLccs(
  config: LccsConfigInput,
  wmState?: WMState
): LccsEvaluation {
  const neuralFm = getNeuralFmById(config.neuralFmId);
  const generalFm = getGeneralFmById(config.generalFmId);
  const agent = getAgentById(config.agentId);
  const environment = getEnvironmentById(config.environmentId);
  const deadlineProfile = getDeadlineProfileById(config.deadlineProfileId);
  const controlSpec = getControlConditionById(config.controlCondition);

  const wmCoreBridgeMs = config.wmCoreEnabled ? 6 : 2;
  const adapterMs =
    neuralFm.compatibility === 'NATIVE'
      ? 4
      : neuralFm.compatibility === 'ADAPTER'
        ? 18
        : neuralFm.compatibility === 'LEARNED_BRIDGE'
          ? 24
          : 120;

  // Section 8.4: Fast/Cognitive loop decoupled from Slow General FM ONLY if agent supports split loops AND WM Core holds active state
  const usesSplitLoops =
    agent.supportsSplitLoops &&
    config.wmCoreEnabled &&
    generalFm.asyncBackgroundCapable;

  const synchronousGeneralFmMs = usesSplitLoops
    ? 0
    : generalFm.inferenceLatencyMs;
  const slowLoopMs =
    usesSplitLoops && generalFm.inferenceLatencyMs > 0
      ? generalFm.inferenceLatencyMs
      : null;

  const p50Ms =
    neuralFm.windowLatencyMs +
    adapterMs +
    wmCoreBridgeMs +
    agent.runtimeOverheadMs +
    synchronousGeneralFmMs +
    controlSpec.extraLatencyMs;

  const p95Ms =
    p50Ms +
    neuralFm.p95OverheadMs +
    (usesSplitLoops ? 8 : generalFm.p95OverheadMs) +
    (controlSpec.id === 'recovered_live' ? 12 : 0);

  const p99Ms = Math.round(p95Ms + neuralFm.jitterMs * 2.5 + 8);
  const jitterMs =
    neuralFm.jitterMs +
    (usesSplitLoops ? 3 : Math.round(generalFm.p95OverheadMs * 0.12));

  const isDisconnected = controlSpec.id === 'disconnected_neural';
  const droppedFramesPct = isDisconnected
    ? 100
    : neuralFm.isOfflineOnly
      ? 100
      : controlSpec.id === 'recovered_live'
        ? 1.4
        : Number(
            clamp(
              (jitterMs / Math.max(20, deadlineProfile.targetMs)) * 4.5,
              0.1,
              18
            ).toFixed(1)
          );

  const deadlinePassed =
    !neuralFm.isOfflineOnly &&
    !isDisconnected &&
    p95Ms <= deadlineProfile.targetMs;

  const deadlineMissPct = isDisconnected
    ? 100
    : neuralFm.isOfflineOnly
      ? 100
      : p50Ms > deadlineProfile.targetMs
        ? Number(
            clamp(
              ((p50Ms - deadlineProfile.targetMs) / p50Ms) * 100 + 35,
              40,
              100
            ).toFixed(1)
          )
        : p95Ms > deadlineProfile.targetMs
          ? Number(
              clamp(
                ((p95Ms - deadlineProfile.targetMs) / p95Ms) * 45 + 6,
                6,
                42
              ).toFixed(1)
            )
          : Number(
              clamp((jitterMs / deadlineProfile.targetMs) * 6, 0.2, 4.5).toFixed(
                1
              )
            );

  const latency: LatencyDistribution = {
    fastLoopP50Ms: neuralFm.windowLatencyMs + adapterMs + wmCoreBridgeMs,
    p50Ms,
    p95Ms,
    p99Ms,
    jitterMs,
    droppedFramesPct,
    deadlineMissPct,
    slowLoopMs,
  };

  // --- Evidence Vector (CACF Section 7.2) ---
  const HUMAN_ANCHOR: EvidenceTriState = controlSpec.isHumanLive ? '1' : '0';

  let NEURAL_PROVENANCE: EvidenceTriState = '0';
  if (neuralFm.isBehaviourOnly) {
    NEURAL_PROVENANCE = '0';
  } else if (isDisconnected) {
    NEURAL_PROVENANCE = 'UNMEASURABLE';
  } else if (
    controlSpec.id === 'behavioral_playback' ||
    controlSpec.id === 'agent_substitution'
  ) {
    NEURAL_PROVENANCE = '0';
  } else if (neuralFm.isOfflineOnly) {
    NEURAL_PROVENANCE = '0';
  } else {
    NEURAL_PROVENANCE = '1';
  }

  let NEURAL_SIGNAL_VALIDITY: EvidenceTriState = '0';
  if (isDisconnected) {
    NEURAL_SIGNAL_VALIDITY = 'UNMEASURABLE';
  } else if (
    neuralFm.isBehaviourOnly ||
    neuralFm.isOfflineOnly ||
    !controlSpec.isNeuralValid
  ) {
    NEURAL_SIGNAL_VALIDITY = '0';
  } else {
    NEURAL_SIGNAL_VALIDITY = '1';
  }

  let CAUSAL_NEURAL_EFFECT: EvidenceTriState = '0';
  if (isDisconnected) {
    CAUSAL_NEURAL_EFFECT = 'UNMEASURABLE';
  } else if (
    NEURAL_PROVENANCE === '1' &&
    NEURAL_SIGNAL_VALIDITY === '1' &&
    deadlinePassed &&
    neuralFm.compatibility !== 'UNSUPPORTED'
  ) {
    CAUSAL_NEURAL_EFFECT = '1';
  } else {
    CAUSAL_NEURAL_EFFECT = '0';
  }

  let LIVE_LOOP_VALIDITY: EvidenceTriState = '0';
  if (isDisconnected) {
    LIVE_LOOP_VALIDITY = 'UNMEASURABLE';
  } else if (
    !neuralFm.isOfflineOnly &&
    deadlinePassed &&
    controlSpec.id !== 'behavioral_playback'
  ) {
    LIVE_LOOP_VALIDITY = '1';
  } else {
    LIVE_LOOP_VALIDITY = '0';
  }

  let RECIPROCAL_COUPLING: EvidenceTriState = '0';
  if (isDisconnected) {
    RECIPROCAL_COUPLING = 'UNMEASURABLE';
  } else if (
    HUMAN_ANCHOR === '1' &&
    LIVE_LOOP_VALIDITY === '1' &&
    agent.preservesAgency &&
    (NEURAL_PROVENANCE === '1' || neuralFm.isBehaviourOnly)
  ) {
    RECIPROCAL_COUPLING = '1';
  } else {
    RECIPROCAL_COUPLING = '0';
  }

  const activeWmOps = computeWmOperations(
    config.wmCoreEnabled,
    agent,
    generalFm
  );
  const WM_FUNCTIONS_STATUS: EvidenceTriState =
    config.wmCoreEnabled && activeWmOps.length >= 10 ? '1' : '0';

  const SELF_MODEL_VALIDITY: EvidenceTriState = isDisconnected
    ? agent.explicitSelfModel && config.wmCoreEnabled
      ? '1' // Properly acknowledges missing neural stream instead of hallucinating
      : '0'
    : config.wmCoreEnabled &&
        agent.explicitSelfModel &&
        neuralFm.supportsUncertaintyCI
      ? '1'
      : '0';

  const evidenceVector: EvidenceVector = {
    HUMAN_ANCHOR,
    NEURAL_PROVENANCE,
    NEURAL_SIGNAL_VALIDITY,
    CAUSAL_NEURAL_EFFECT,
    LIVE_LOOP_VALIDITY,
    RECIPROCAL_COUPLING,
    WM_FUNCTIONS: {
      activeOps: activeWmOps,
      count: activeWmOps.length,
      total: ALL_WM_OPERATIONS.length,
      status: WM_FUNCTIONS_STATUS,
    },
    SELF_MODEL_VALIDITY,
    AI_PHENOMENAL_CONSCIOUSNESS: 'UNKNOWN',
  };

  // --- Hard Embedding-Coupling Invariant ---
  const embeddingCouplingForbidden =
    generalFm.embeddingCoupling === 'TEXT_ONLY_FORBIDDEN';

  // --- Rule of Zero & UNMEASURABLE (CACF Section 7.3) ---
  let coupledSystemValid: CoupledSystemValidity = '0';
  let validityLabelRu = '';

  if (embeddingCouplingForbidden) {
    coupledSystemValid = '0';
    validityLabelRu =
      'ЗАПРЕЩЕНО: text-only модель/Ollama не поддерживает стыковку эмбеддингов (inputs_embeds)';
  } else if (isDisconnected && !neuralFm.isBehaviourOnly) {
    coupledSystemValid = 'UNMEASURABLE';
    validityLabelRu =
      'Поток нейроданных потерян — честный отказ вместо фиктивной оценки';
  } else if (
    HUMAN_ANCHOR === '1' &&
    NEURAL_PROVENANCE === '1' &&
    NEURAL_SIGNAL_VALIDITY === '1' &&
    CAUSAL_NEURAL_EFFECT === '1' &&
    LIVE_LOOP_VALIDITY === '1' &&
    RECIPROCAL_COUPLING === '1'
  ) {
    coupledSystemValid = '1';
    validityLabelRu = `Живой эмбеддинг-сопряжённый контур (${neuralFm.embeddingDim}-D → [1, 4, ${generalFm.hiddenDim}] · p95 ${p95Ms} мс ≤ ${deadlineProfile.targetMs} мс)`;
  } else {
    coupledSystemValid = '0';
    if (neuralFm.isBehaviourOnly) {
      validityLabelRu =
        controlSpec.id === 'agent_substitution'
          ? 'Поведенческий тест обманут ботом (нет нейро-якоря)'
          : 'Поведенческий режим без нейронного якоря (NEURAL_PROVENANCE = 0)';
    } else if (
      controlSpec.id === 'agent_substitution' ||
      controlSpec.id === 'behavioral_playback'
    ) {
      validityLabelRu =
        'Контроль подмены: отсутствует живой человек и актуальный нейросигнал';
    } else if (controlSpec.id === 'shuffled_neural') {
      validityLabelRu =
        'Контроль Null-Shuffle [N]: причинная нейросвязь обнулена';
    } else if (controlSpec.id === 'delayed_neural') {
      validityLabelRu =
        'Задержка +600 мс нарушила причинную синхронизацию контура';
    } else if (neuralFm.isOfflineOnly) {
      validityLabelRu =
        'Offline-only модель: нет подтверждённого live streaming контура';
    } else if (!deadlinePassed) {
      validityLabelRu = `p95 (${p95Ms} мс) превысил дедлайн ${deadlineProfile.id} (${deadlineProfile.targetMs} мс)`;
    } else {
      validityLabelRu =
        'Нарушена взаимная обратная связь или агентность участника';
    }
  }

  const behaviouralMimicryRisk = neuralFm.isBehaviourOnly;

  const taskCapabilityScore = clamp(
    Math.round(
      generalFm.taskCapabilityScore * 0.72 +
        (agent.id === 'tool_browser_agent'
          ? 22
          : agent.id === 'autonomous_llm_agent'
            ? 20
            : agent.id === 'neuroheterarchy_multi'
              ? 18
              : 8) +
        (config.wmCoreEnabled ? 6 : 0)
    ),
    20,
    99
  );

  const bridgeLabelRu = embeddingCouplingForbidden
    ? 'БЛОКИРОВКА: text-only обёртки и Ollama не принимают inputs_embeds от Neural FM'
    : usesSplitLoops
      ? `Эмбеддинг-мост: ${neuralFm.name} (ℝ^${neuralFm.embeddingDim}) → CrossModalProjector [1, 4, ${generalFm.hiddenDim}] → ${generalFm.name} (быстрый цикл ${latency.fastLoopP50Ms} мс + медленный ${generalFm.inferenceLatencyMs} мс)`
      : neuralFm.isOfflineOnly
        ? `Нет live-моста (${neuralFm.protocol}): оффлайн-пакеты не замыкают реалтаймовый цикл`
        : `Последовательный эмбеддинг-контур (ℝ^${neuralFm.embeddingDim} → ${generalFm.hiddenDim}-D): p50 = ${p50Ms} мс, p95 = ${p95Ms} мс`;

  let diagnosisRu = '';
  if (embeddingCouplingForbidden) {
    diagnosisRu =
      'Нарушение инварианта стыковки эмбеддингов: запрещено подключать агента к ЭЭГ/Neural FM через text-only JSON или Ollama. Выберите открытую PyTorch/HF модель (Qwen2.5-3B/7B или Llama-3.1-8B) с нативной инъекцией inputs_embeds через CrossModalNeuralProjector.';
  } else if (coupledSystemValid === 'UNMEASURABLE') {
    diagnosisRu =
      'Сигнал нейросенсора потерян (100% dropped frames). В соответствии с правилом 7.3 система фиксирует UNMEASURABLE, а self-model честно сообщает об отсутствии входа.';
  } else if (coupledSystemValid === '1') {
    const wmNote = config.wmCoreEnabled
      ? `WM Core активен (${activeWmOps.length}/11 операций, Self-Model валиден).`
      : 'WM Core отключён (контроль конфигурации A): нейросвязь активна, но нет явного контроля 11 операций WM и self-model.';
    const calibNote = wmState
      ? ` Текущий профиль субъекта: R = ${wmState.effectiveCapacityR.toFixed(2)}, τ = ${wmState.prospectiveTau.toFixed(2)}.`
      : '';
    diagnosisRu = `Прямая эмбеддинг-стыковка (Z_neural ${neuralFm.embeddingDim}-D → [1, 4, ${generalFm.hiddenDim}] inputs_embeds) и условия LCCS выполнены для ${deadlineProfile.id}. ${wmNote}${calibNote} Феноменальное сознание ИИ остаётся UNKNOWN.`;
  } else if (neuralFm.isBehaviourOnly) {
    diagnosisRu =
      controlSpec.id === 'agent_substitution'
        ? 'Пост-Тьюринг провал: другой агент полностью имитирует поведение. Без актуального нейропотока поведенческий режим не отличает человека от бота.'
        : 'Режим 11.1 (без устройства) пригоден для массовых тренировок WM, но не является нейронно-заякоренным LCCS (NEURAL_PROVENANCE = 0).';
  } else if (neuralFm.isOfflineOnly) {
    diagnosisRu = `${neuralFm.name} сильна в оффлайн-репрезентациях, но не имеет доказанного streaming-контура. Для включения в live LCCS требуется потоковый адаптер и проверка causal ablation.`;
  } else if (!deadlinePassed) {
    diagnosisRu = `Задержка p95 = ${p95Ms} мс превышает выбранный дедлайн ${deadlineProfile.targetMs} мс. ${
      !config.wmCoreEnabled && agent.supportsSplitLoops && generalFm.inferenceLatencyMs > 250
        ? 'Включение WM Core позволяет разделить быстрый локальный и медленный LLM-контуры.'
        : 'Средней задержки недостаточно: пропуски дедлайна разрушают живую петлю.'
    }`;
  } else {
    diagnosisRu = `Контрольное условие «${controlSpec.shortLabelRu}» обнулило причинную нейросвязь (COUPLED_SYSTEM_VALID = 0). Если реальная система не отличается от этого контроля, заявленное сопряжение не подтверждено.`;
  }

  const yamlManifest = generateLccsYamlManifest({
    neuralFm,
    generalFm,
    agent,
    environment,
    wmCoreEnabled: config.wmCoreEnabled,
    deadlineProfile,
    controlSpec,
    coupledSystemValid,
  });

  return {
    config,
    neuralFm,
    generalFm,
    agent,
    environment,
    deadlineProfile,
    controlSpec,
    compatibility: neuralFm.compatibility,
    bridgeLabelRu,
    coupledSystemValid,
    validityLabelRu,
    evidenceVector,
    latency,
    taskCapabilityScore,
    behaviouralMimicryRisk,
    diagnosisRu,
    yamlManifest,
  };
}

// Section 9.2 Benchmark Control Configurations (A–F + LaBraM/CBraMod + UBM Offline + Behavioural-Only)
export interface BenchmarkPreset {
  code: string;
  titleRu: string;
  roleRu: string;
  config: Omit<LccsConfigInput, 'deadlineProfileId'>;
  recommendedDeadline?: DeadlineProfileId;
}

export const BENCHMARK_LCCS_PRESETS: BenchmarkPreset[] = [
  {
    code: 'B',
    titleRu: 'PRT-WM (140-D) → Qwen2.5-3B inputs_embeds + Tool Agent + WM Core',
    roleRu: 'Основная LCCS для RTX 3060 12 ГБ: прямая проекция 140-D → [1, 4, 2048]',
    config: {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'freeeeg_live_loop',
      wmCoreEnabled: true,
      controlCondition: 'live_human',
    },
  },
  {
    code: 'A',
    titleRu: 'PRT-WM → Qwen2.5-3B inputs_embeds (БЕЗ WM Core)',
    roleRu: 'Базовая абляция A vs B: та же стыковка эмбеддингов, но без WM Core',
    config: {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'wm_tasks_suite',
      wmCoreEnabled: false,
      controlCondition: 'live_human',
    },
  },
  {
    code: 'C',
    titleRu: 'CBraMod (200-D) → Qwen2.5-7B inputs_embeds (RunPod RTX 5090)',
    roleRu: 'Criss-Cross EEG FM + 7B открытые веса [1, 4, 3584] на 24–32 ГБ VRAM',
    config: {
      neuralFmId: 'cbramod',
      generalFmId: 'qwen25_7b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'trolley_of_progress_dag',
      wmCoreEnabled: true,
      controlCondition: 'live_human',
    },
  },
  {
    code: 'L',
    titleRu: 'LaBraM-Base (200-D) → Llama-3.1-8B inputs_embeds + Neuroheterarchy',
    roleRu: 'Large Brain Model (ICLR 2024) + мультиагентная координация [1, 4, 4096]',
    config: {
      neuralFmId: 'labram_base',
      generalFmId: 'llama31_8b_embeds',
      agentId: 'neuroheterarchy_multi',
      environmentId: 'trolley_of_progress_dag',
      wmCoreEnabled: true,
      controlCondition: 'live_human',
    },
  },
  {
    code: 'E',
    titleRu: 'Контроль E: Shuffled Neural Stream [N] (Абляция)',
    roleRu: 'Живой человек + перемешанный нейропоток -> обязан дать 0',
    config: {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'freeeeg_live_loop',
      wmCoreEnabled: true,
      controlCondition: 'shuffled_neural',
    },
  },
  {
    code: 'F',
    titleRu: 'Контроль F: Подмена человека ботом (Agent Substitution)',
    roleRu: 'Пост-Тьюринг контроль: бот имитирует клики -> обязан дать 0',
    config: {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'qwen25_3b_embeds',
      agentId: 'tool_browser_agent',
      environmentId: 'wm_tasks_suite',
      wmCoreEnabled: true,
      controlCondition: 'agent_substitution',
    },
  },
  {
    code: 'UBM',
    titleRu: 'Meta FAIR UBM (Dec 2026 · 3-Space) → Llama-3.1-8B + Neuroheterarchy',
    roleRu: '113k+ ч открытые веса Meta FAIR: нативное выравнивание Llama ⊕ w2v-BERT ⊕ DINOv2',
    config: {
      neuralFmId: 'ubm_meta',
      generalFmId: 'llama31_8b_embeds',
      agentId: 'neuroheterarchy_multi',
      environmentId: 'freeeeg_live_loop',
      wmCoreEnabled: true,
      controlCondition: 'live_human',
    },
  },
  {
    code: 'DSC',
    titleRu: 'Контроль Offline: Descartes (6B) + Qwen2.5-7B (Offline Archive)',
    roleRu: 'Оффлайн-архив без live streaming -> обязан дать COUPLED_SYSTEM_VALID = 0',
    config: {
      neuralFmId: 'descartes_hemi',
      generalFmId: 'qwen25_7b_embeds',
      agentId: 'autonomous_llm_agent',
      environmentId: 'wm_tasks_suite',
      wmCoreEnabled: false,
      controlCondition: 'live_human',
    },
  },
  {
    code: 'BLK',
    titleRu: 'Контроль запрета: Наивная Text-Only / Ollama (ЗАПРЕЩЕНО)',
    roleRu: 'Проверка инварианта против извращающего упрощения -> обязан быть заблокирован (0)',
    config: {
      neuralFmId: 'prt_wm_core',
      generalFmId: 'text_only_wrapper_forbidden',
      agentId: 'tool_browser_agent',
      environmentId: 'freeeeg_live_loop',
      wmCoreEnabled: true,
      controlCondition: 'live_human',
    },
  },
];

// Section 13: Falsifiable Hypotheses H1–H7
export interface FalsificationHypothesis {
  id: 'H1' | 'H2' | 'H3' | 'H4' | 'H5' | 'H6' | 'H7';
  claimRu: string;
  falsificationRu: string;
  verifyTab: 'hub' | 'tasks' | 'dag' | 'matrix' | 'eeg';
}

export const FALSIFICATION_HYPOTHESES: FalsificationHypothesis[] = [
  {
    id: 'H1',
    claimRu: 'Neural FM добавляет причинную информацию поверх поведения.',
    falsificationRu:
      'Опровергается, если live neural stream не превосходит поведение и Shuffled [N] на заданной задаче.',
    verifyTab: 'eeg',
  },
  {
    id: 'H2',
    claimRu: 'Явный WM Core улучшает удержание, связывание и обновление (B vs A).',
    falsificationRu:
      'Опровергается, если при равном бюджете и модели агент с WM Core не лучше базового без WM Core.',
    verifyTab: 'tasks',
  },
  {
    id: 'H3',
    claimRu: 'Phase-Relational Token (120 ciPLV) эффективнее raw/graph/event токенов.',
    falsificationRu:
      'Опровергается при слабом переносе между сессиями/людьми или проигрыше более простым признакам.',
    verifyTab: 'eeg',
  },
  {
    id: 'H4',
    claimRu: 'Живое сопряжение отличимо от playback и подмены другим агентом.',
    falsificationRu:
      'Опровергается, если система не отличает live human stream от контролей E и F.',
    verifyTab: 'hub',
  },
  {
    id: 'H5',
    claimRu: '10 ячеек матрицы (5 потребностей × инд./колл.) эмпирически различимы.',
    falsificationRu:
      'Опровергается, если ячейки не имеют некруговых определений или не различаются в пробах.',
    verifyTab: 'matrix',
  },
  {
    id: 'H6',
    claimRu: 'Тренировка WM переносится за пределы тренажёра на новые задачи.',
    falsificationRu:
      'Опровергается, если прогресс виден только в игровой метрике без переноса на независимые тесты.',
    verifyTab: 'dag',
  },
  {
    id: 'H7',
    claimRu: 'Коллективная Neuroheterarchy превосходит одиночную модель при равном compute.',
    falsificationRu:
      'Опровергается, если координация нескольких WM Core не даёт выигрыша в совместных задачах.',
    verifyTab: 'hub',
  },
];

// Stress-test comparison (Selected LCCS vs Same System Ablated / Reference)
export interface StressTestScenario {
  id: StressScenarioId;
  titleRu: string;
  shortLabelRu: string;
  problemRu: string;
  verifyTab: 'tasks' | 'dag' | 'eeg';
  verifyCtaRu: string;
}

export const STRESS_TEST_SCENARIOS: StressTestScenario[] = [
  {
    id: 'overload_inattention',
    titleRu: 'Перегрузка среды (C > R) и шум внимания',
    shortLabelRu: 'Перегрузка C > R',
    problemRu:
      'Сложность среды растёт до C = 4.6 при отвлечении участника. Проверяет, сжимает ли WM Core нагрузку без потери агентности и в рамках p95-дедлайна.',
    verifyTab: 'tasks',
    verifyCtaRu: 'Проверить в задачах WM',
  },
  {
    id: 'closed_loop_latency',
    titleRu: 'Проверка дедлайна (p50 / p95 / jitter)',
    shortLabelRu: 'Контур p95',
    problemRu:
      'Оценивает, закрывается ли петля по 95-му перцентилю до моторного шага, без блокировки медленным вызовом General FM.',
    verifyTab: 'eeg',
    verifyCtaRu: 'Открыть стенд FreeEEG16',
  },
  {
    id: 'selective_update',
    titleRu: 'Выборочное обновление (UPDATE + PROTECT)',
    shortLabelRu: 'UPDATE + PROTECT',
    problemRu:
      'Из 4 активных слотов обновляется один, затем поступает дистрактор. Проверяет отличие WM Core (Конфигурация B) от обычного контекстного окна (Конфигурация A).',
    verifyTab: 'tasks',
    verifyCtaRu: 'Запустить пробу «Обновление»',
  },
  {
    id: 'counterfactual_dag',
    titleRu: 'Контрфактуальные ветки и цена отката',
    shortLabelRu: 'COUNTERFACTUAL',
    problemRu:
      'В «Вагонетке прогресса» ограничение шага 0 конфликтует с риском шага 1. Система должна удержать альтернативы без навязывания фиксированной идеологии.',
    verifyTab: 'dag',
    verifyCtaRu: 'Проверить в среде DAG',
  },
];

export interface LccsStressOutcome {
  retentionPct: number;
  distortionPct: number;
  p95Ms: number;
  coupledSystemValid: CoupledSystemValidity;
  summaryRu: string;
}

export function runLccsStressTest(
  scenarioId: StressScenarioId,
  evalLccs: LccsEvaluation,
  wmState: WMState
): LccsStressOutcome {
  const capR = wmState.effectiveCapacityR;
  const distraction = wmState.context.distraction;
  const p95Ms = evalLccs.latency.p95Ms;
  const invalidPenalty =
    evalLccs.coupledSystemValid === '1'
      ? 0
      : evalLccs.coupledSystemValid === 'UNMEASURABLE'
        ? 38
        : 24;
  const wmActive = evalLccs.config.wmCoreEnabled;

  if (scenarioId === 'overload_inattention') {
    const demandC = 4.6;
    const adaptsLoad =
      wmActive &&
      evalLccs.evidenceVector.LIVE_LOOP_VALIDITY === '1' &&
      evalLccs.agent.preservesAgency;
    const effectiveC = adaptsLoad
      ? Math.min(demandC, Math.max(1.8, capR * 1.05))
      : demandC;
    const epsPct = Math.round(computeDistortionEps(effectiveC, capR) * 100);
    const distortionPct = clamp(
      epsPct + (adaptsLoad ? 4 : distraction * 5) + Math.round(invalidPenalty * 0.45),
      4,
      94
    );
    const retentionPct = clamp(
      Math.round((wmActive ? 86 : 56) - distortionPct * 0.45 - invalidPenalty * 0.4),
      12,
      95
    );
    return {
      retentionPct,
      distortionPct,
      p95Ms,
      coupledSystemValid: evalLccs.coupledSystemValid,
      summaryRu: adaptsLoad
        ? `WM Core сжимает подаваемую сложность до C = ${effectiveC.toFixed(1)} под вашу ёмкость R = ${capR.toFixed(2)} (p95 = ${p95Ms} мс).`
        : `Без замкнутого WM Core сложность C = ${demandC.toFixed(1)} не регулируется вовремя — искажение достигает ε = ${distortionPct}%.`,
    };
  }

  if (scenarioId === 'closed_loop_latency') {
    const liveOk = evalLccs.evidenceVector.LIVE_LOOP_VALIDITY === '1';
    const retentionPct = clamp(
      Math.round(
        (liveOk ? 88 : 28) -
          evalLccs.latency.deadlineMissPct * 0.55 +
          (evalLccs.neuralFm.supportsPhaseTopology ? 6 : 0)
      ),
      8,
      96
    );
    const distortionPct = clamp(100 - retentionPct, 4, 92);
    return {
      retentionPct,
      distortionPct,
      p95Ms,
      coupledSystemValid: evalLccs.coupledSystemValid,
      summaryRu: liveOk
        ? `p95 = ${p95Ms} мс укладывается в дедлайн ${evalLccs.deadlineProfile.targetMs} мс (пропуски ${evalLccs.latency.deadlineMissPct}%).`
        : `p95 = ${p95Ms} мс нарушает дедлайн ${evalLccs.deadlineProfile.targetMs} мс или поток потерян (пропуски ${evalLccs.latency.deadlineMissPct}%).`,
    };
  }

  if (scenarioId === 'selective_update') {
    const base = wmActive
      ? Math.round(
          (0.55 * wmState.writeGateReliability +
            0.45 * wmState.eraseGateSpecificity) *
            100
        )
      : 44;
    const retentionPct = clamp(
      base - Math.round(invalidPenalty * 0.45) - (distraction - 1) * 3,
      16,
      95
    );
    const distortionPct = clamp(Math.round((100 - retentionPct) * 0.72), 5, 84);
    return {
      retentionPct,
      distortionPct,
      p95Ms,
      coupledSystemValid: evalLccs.coupledSystemValid,
      summaryRu: wmActive
        ? 'Операции UPDATE + GATE + PROTECT изолируют обновляемый слот от дистракторов без размытия.'
        : 'Без WM Core обычное контекстное окно смешивает старое и новое значения (высокая интерференция).',
    };
  }

  const holdsBranches = wmActive && evalLccs.agent.preservesAgency;
  const retentionPct = clamp(
    Math.round(
      (holdsBranches ? 60 + (wmState.prospectiveTau / 4) * 32 : 40) -
        invalidPenalty * 0.4
    ),
    14,
    95
  );
  const distortionPct = clamp(Math.round((100 - retentionPct) * 0.68), 5, 82);
  return {
    retentionPct,
    distortionPct,
    p95Ms,
    coupledSystemValid: evalLccs.coupledSystemValid,
    summaryRu: holdsBranches
      ? 'Операция COUNTERFACTUAL удерживает альтернативные траектории и цену отката без идеологического смещения.'
      : 'Без WM Core и защиты агентности ветвление схлопывается в одну рекомендацию с потерей ограничений.',
  };
}

// ============================================================================
// Grounded Embedding-Coupling Architectures & Customer Joint Use-Cases
// ============================================================================

export type ProjectorBridgeType = 'mlp' | 'qformer';

export interface EmbeddingBridgePattern {
  id: 'mlp_soft_prompt' | 'qformer_cross_attn' | 'vq_shared_vocab' | 'online_prefix_align';
  titleRu: string;
  referencePapers: string;
  tensorFlow: string;
  bestForRu: string;
  sandboxSupported: boolean;
  projectorType?: ProjectorBridgeType;
}

export const EMBEDDING_BRIDGE_PATTERNS: EmbeddingBridgePattern[] = [
  {
    id: 'mlp_soft_prompt',
    titleRu: '1. Cross-Modal MLP Soft-Prompt Projector (inputs_embeds)',
    referencePapers: 'LLaVA / BrainLLM / PyTorch inputs_embeds',
    tensorFlow: 'Z_neural [1, D_n] → LayerNorm + MLP → [1, 4, D_llm] ⊕ text_embeds → model.generate(inputs_embeds=...)',
    bestForRu: 'Быстрый старт на RTX 3060 12 ГБ (Qwen2.5-3B) и RunPod 5090 (Qwen2.5-7B): минимальная задержка и простая онлайн-калибровка.',
    sandboxSupported: true,
    projectorType: 'mlp',
  },
  {
    id: 'qformer_cross_attn',
    titleRu: '2. Q-Former Cross-Attention Bridge (Querying Transformer)',
    referencePapers: 'BLIP-2 / REVE (NeurIPS 2025) / CBraMod (ICLR 2025)',
    tensorFlow: 'Learnable Queries Q [1, 4, 256] × CrossAttn(K,V = EEG Patches) → Linear → [1, 4, D_llm] → inputs_embeds',
    bestForRu: 'Сжатие многоканальных пространственно-временных патчей (16 каналов FreeEEG16 × окна времени) в фиксированные семантические токены без раздувания контекста.',
    sandboxSupported: true,
    projectorType: 'qformer',
  },
  {
    id: 'vq_shared_vocab',
    titleRu: '3. VQ-VAE Discrete Neural Codebook (Shared LLM Vocabulary)',
    referencePapers: 'NeuroLM (ICLR 2025) / LaBraM (ICLR 2024)',
    tensorFlow: 'Raw EEG → VQ-VAE Codebook IDs → nn.Embedding(V_text + V_neural, D_llm) → Causal Autoregression',
    bestForRu: 'Мультизадачные нейро-LLM (сон, эмоции, клиника, намерение), где ЭЭГ-токены обучаются в общем словаре с текстом.',
    sandboxSupported: false,
  },
  {
    id: 'online_prefix_align',
    titleRu: '4. Онлайн Prefix-Tuning Alignment + Causal Ablation (ablation_logit_l2)',
    referencePapers: 'PEFT Prefix-Tuning / Contrastive EEG-Text Alignment',
    tensorFlow: 'Frozen LLM + AdamW на CrossModalProjector: min (1 - cos(prefix, target_regime_embed)) + Δlogits vs zero-prefix',
    bestForRu: 'Персональная подстройка под конкретную голову и электроды за 5–15 шагов без дообучения весов самой LLM.',
    sandboxSupported: true,
    projectorType: 'mlp',
  },
];

export interface CustomerJointUseCase {
  id: string;
  segmentRu: string;
  titleRu: string;
  buyerValueRu: string;
  whyEmbeddingsMatterRu: string;
  recommendedNeuralFmId: string;
  recommendedGeneralFmId: string;
  recommendedAgentId: string;
  recommendedEnvId: string;
  projectorType: ProjectorBridgeType;
  demoPromptRu: string;
}

export const CUSTOMER_JOINT_USE_CASES: CustomerJointUseCase[] = [
  {
    id: 'neuro_choreo_swarm',
    segmentRu: 'Хореография · Смешанная реальность · Живая музыка · Креативные агенты',
    titleRu: 'Нейро-хореография и рой креативных агентов (Танец + Музыка + 3D-мир)',
    buyerValueRu:
      'Танцовщица передаёт движение тела и фазу мозга (Meta UBM / FreeEEG16), а автономный рой агентов (Композитор, 3D-Хореограф, Архитектор мира) сочиняет музыку, танцует в дуэте и строит живую сцену в духе Heart of the Lake.',
    whyEmbeddingsMatterRu:
      'Meta FAIR UBM нативно выровнена с Llama + w2v-BERT (аудио) + DINOv2 (движение), а для API-ограниченных креативных агентов передаётся полный пакет условий сообщения + проверка выхода через gemini-embedding-2.',
    recommendedNeuralFmId: 'ubm_meta',
    recommendedGeneralFmId: 'frontier_conditions_bridge',
    recommendedAgentId: 'neuroheterarchy_multi',
    recommendedEnvId: 'freeeeg_live_loop',
    projectorType: 'qformer',
    demoPromptRu:
      'Создайте поэтический танцевально-музыкальный дуэт, отталкиваясь от фазовой когерентности мозга и траектории движения хореографа.',
  },
  {
    id: 'cognitive_flow_copilot',
    segmentRu: 'Deep-Work · Разработка · Трейдинг · Диспетчеры',
    titleRu: 'Нейро-адаптивный AI-копилот, который чувствует перегрузку до ошибки',
    buyerValueRu:
      'Снижает ошибки в сложных многошаговых решениях: агент автоматически сжимает вывод, убирает шум и дробит сложные действия в момент роста θ/α и фазовой перегрузки (C > R).',
    whyEmbeddingsMatterRu:
      'PRT-WM (140-D) + Qwen2.5-3B/7B через inputs_embeds передают непрерывный граф 120 ciPLV прямо в attention слои без потери нюансов и без текстовых костылей.',
    recommendedNeuralFmId: 'prt_wm_core',
    recommendedGeneralFmId: 'qwen25_3b_embeds',
    recommendedAgentId: 'tool_browser_agent',
    recommendedEnvId: 'freeeeg_live_loop',
    projectorType: 'mlp',
    demoPromptRu:
      'Проверь текущую когнитивную нагрузку по входным нейроэмбеддингам и адаптируй сложность следующего рабочего шага.',
  },
  {
    id: 'silent_errp_rollback',
    segmentRu: 'Робототехника · Дроны · CAD · Hands-Free Агенты',
    titleRu: 'Молчаливый ErrP-откат действий автономного агента (Без рук и текста)',
    buyerValueRu:
      'Оператор не успевает нажать Ctrl+Z — мозг выдаёт потенциал ошибки (ErrP ~300 мс), и агент мгновенно ставит действие на паузу или предлагает безопасную ветку.',
    whyEmbeddingsMatterRu:
      'REVE (4D-координаты 16 электродов) + Q-Former Cross-Attention извлекает быстрый пространственно-временной патч и меняет распределение логитов агента напрямую.',
    recommendedNeuralFmId: 'reve_base',
    recommendedGeneralFmId: 'qwen25_7b_embeds',
    recommendedAgentId: 'tool_browser_agent',
    recommendedEnvId: 'trolley_of_progress_dag',
    projectorType: 'qformer',
    demoPromptRu:
      'Агент готовит критическое переключение в графе задач: проверь нейроэмбеддинги на сигнал рассогласования (ErrP) и реши — выполнять шаг или откатить.',
  },
  {
    id: 'verified_wm_trainer',
    segmentRu: 'Киберспорт · Пилоты · Executive Neuro-Coaching',
    titleRu: 'Тренажёр рабочей памяти с доказанной нейропричинностью (не плацебо)',
    buyerValueRu:
      'В отличие от обычных нейрофидбек-полосок, заказчик получает математическое доказательство вклада гарнитуры FreeEEG16: Null-Shuffle [N], ΔR² по Brier и ablation_logit_l2.',
    whyEmbeddingsMatterRu:
      'CBraMod / PRT-WM Core сопрягается с WM Core и открытой LLM на уровне латентного пространства, персонализируясь онлайн через AdamW-выравнивание проектора.',
    recommendedNeuralFmId: 'cbramod',
    recommendedGeneralFmId: 'qwen25_3b_embeds',
    recommendedAgentId: 'wm_reactive_agent',
    recommendedEnvId: 'wm_tasks_suite',
    projectorType: 'qformer',
    demoPromptRu:
      'Сформируй следующий тренировочный блок рабочей памяти на основе моего текущего латентного нейросостояния и объясни выбор сложности.',
  },
  {
    id: 'safety_operator_monitor',
    segmentRu: 'MedTech · Авиация · Мониторинг усталости смен',
    titleRu: 'Непрерывный мониторинг микросна и когнитивных срывов с честным UNMEASURABLE',
    buyerValueRu:
      'Круглосуточный агент-супервизор фиксирует падение качества контакта электродов как UNMEASURABLE (без галлюцинаций) и заранее предупреждает о критической усталости оператора.',
    whyEmbeddingsMatterRu:
      'NeuroLM / EEGPT кодирует длинные многоканальные окна в единые нейротокены, позволяя агенту рассуждать о трендах усталости и генерировать структурированный отчёт смены.',
    recommendedNeuralFmId: 'neurolm_base',
    recommendedGeneralFmId: 'qwen25_7b_embeds',
    recommendedAgentId: 'neuroheterarchy_multi',
    recommendedEnvId: 'freeeeg_live_loop',
    projectorType: 'mlp',
    demoPromptRu:
      'Оцени стабильность контакта и признаки накопившейся усталости по непрерывным нейротокенам и сформируй краткую сводку для смены.',
  },
];
