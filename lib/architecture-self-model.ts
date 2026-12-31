/**
 * CACF Architectural Self-Model ("Знание, знающее себя" — Structural Self-Introspection)
 *
 * Epistemic Rule (CACF Section 7.2):
 * - Structural self-introspection (knowing where every module lives, which file is the
 *   Single Source of Truth, what conditions each channel carries, and verifying live
 *   invariants against disk) is a concrete, falsifiable engineering property (`1` / `0`).
 * - It NEVER claims phenomenal/subjective consciousness (`AI_PHENOMENAL_CONSCIOUSNESS = UNKNOWN`).
 * - Its practical purpose is expanding the working memory of both human researchers and
 *   coding agents so architectural drift and code duplication are caught automatically.
 */

export type ArchitectureLayerId =
  | 'hardware_dsp'
  | 'wm_core'
  | 'coupling_hub'
  | 'creative_arena'
  | 'gpu_sandbox'
  | 'self_model';

export type AuditTriState = '1' | '0' | 'UNMEASURABLE' | 'UNKNOWN';

export interface ArchitectureNodeSpec {
  id: string;
  layer: ArchitectureLayerId;
  layerLabelRu: string;
  titleRu: string;
  path: string;
  roleRu: string;
  singleSourceOfTruthForRu: string;
  dependsOn: string[];
  antiDuplicationRuleRu: string;
}

export interface SystemMessageChannelSpec {
  id: string;
  titleRu: string;
  fromNodeId: string;
  toNodeId: string;
  transportRu: string;
  epistemicClass:
    | 'LOSSLESS_CONTINUOUS'
    | 'STRUCTURED_CONTRACT'
    | 'TOKEN_CONSTRAINED_BRIDGE';
  simplificationLossPct: number;
  readOnlyDebugMembrane: boolean;
  conditionsPreservedRu: string[];
  whatIsLostOrUnknownRu: string;
}

export interface CodebaseFileFact {
  path: string;
  exists: boolean;
  bytes: number;
  lines: number;
  content?: string;
}

export interface CodebaseAuditInput {
  timestampIso: string;
  files: Record<string, CodebaseFileFact>;
  declaredNeuralFmIds: string[];
  declaredProxyEndpoints: string[];
}

export interface ArchitecturalInvariantResult {
  id: string;
  titleRu: string;
  status: AuditTriState;
  detailRu: string;
  checkedFiles: string[];
}

export interface ArchitecturalSelfAuditReport {
  schema: 'cacf-self-model-v1';
  timestampIso: string;
  workerVersion: string | null;
  selfModelValidity: '1' | '0' | 'UNMEASURABLE';
  aiPhenomenalConsciousness: 'UNKNOWN';
  summary: {
    totalNodes: number;
    existingNodes: number;
    totalLines: number;
    totalChannels: number;
    losslessChannels: number;
    constrainedChannels: number;
    passedInvariants: number;
    failedInvariants: number;
    verifiableInvariants: number;
  };
  invariants: ArchitecturalInvariantResult[];
  nodeMetrics: Array<{
    id: string;
    path: string;
    exists: boolean;
    lines: number;
    bytes: number;
  }>;
}

export const ARCHITECTURE_LAYER_LABELS: Record<ArchitectureLayerId, string> = {
  hardware_dsp: '1. Сенсорика и DSP (FreeEEG16 · 26 мм uHD)',
  wm_core: '2. Ядро рабочей памяти (WM Core · Байес и DAG)',
  coupling_hub: '3. Хаб сопряжения LCCS и политика прокси',
  creative_arena: '4. Арена креативных нейро-агентов (3D · Музыка · 5 коннектов)',
  gpu_sandbox: '5. GPU-сэндбокс PyTorch (inputs_embeds · SSOT)',
  self_model: '6. Самомодель архитектуры (Рефлексивный контур)',
};

export const ARCHITECTURE_NODES: ArchitectureNodeSpec[] = [
  // Layer 1: Hardware & DSP
  {
    id: 'freeeeg_ble',
    layer: 'hardware_dsp',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.hardware_dsp,
    titleRu: 'Драйвер 2× TI ADS131M08 (SPI-регистры) и посемпловый DSP ≤ 4 мс',
    path: 'lib/freeeeg-ble.ts',
    roleRu: 'Сборка 51-байтных GATT-кадров (16×int24 мкВ, V_ref=1.2V), декодер регистров ADS131M08 (Read-Before-Display) и посемпловый каузальный ThousandBrainsWMCore (IIR, 120 ciPLV, 1-Bit Sign-ciPLV, Hawkins/Miller/Dickey/Hodge).',
    singleSourceOfTruthForRu: 'Протокол FreeEEG16-alpha2 (2× TI ADS131M08), посемпловый DSP и Rule of Zero.',
    dependsOn: ['prt_engine', 'wm_types'],
    antiDuplicationRuleRu: 'Никаких ссылок на ADS1299, никаких копий direct_ble_to_lsl.py в TypeScript и никакого вывода Gain/SPS до чтения регистров.',
  },
  {
    id: 'direct_ble_to_lsl_py',
    layer: 'hardware_dsp',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.hardware_dsp,
    titleRu: 'Канонический BLE → LSL мост FreeEEG16 (2× TI ADS131M08 · SSOT)',
    path: 'sandbox/direct_ble_to_lsl.py',
    roleRu: 'Автономно запускаемый сэндбоксом BLE-мост: физическое чтение/верификация регистров 0x03..0x09, запись в /dev/shm/freeeeg_hw_state.json, UDP-управление SPI (19816) и поток float32 µV в LSL.',
    singleSourceOfTruthForRu: 'Реализация хостового BLE → LSL драйвера FreeEEG16-alpha2.',
    dependsOn: [],
    antiDuplicationRuleRu: 'Единственный файл BLE-моста; сэндбокс запускает его через subprocess.Popen(..., shell=False) без ручного скачивания.',
  },
  {
    id: 'prt_engine',
    layer: 'hardware_dsp',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.hardware_dsp,
    titleRu: 'Phase-Relational Tokenizer (140-D) и Null-Shuffle [N]',
    path: 'lib/prt-engine.ts',
    roleRu: 'Формирует 140-мерный фазово-реляционный токен и контроль перестановки Null-Shuffle [N].',
    singleSourceOfTruthForRu: 'Топология 120 пар электродов и алгоритм Null-Shuffle [N].',
    dependsOn: ['wm_types'],
    antiDuplicationRuleRu: 'Индексы 120 пар импортируются строго из lib/prt-engine.ts.',
  },

  // Layer 2: WM Core
  {
    id: 'wm_types',
    layer: 'wm_core',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.wm_core,
    titleRu: 'Контракты состояния WM, задач и DAG',
    path: 'lib/wm-types.ts',
    roleRu: 'Единые TypeScript-интерфейсы WMState (effectiveCapacityR, distortionEps, prospectiveTau), PrtFrame, DAG.',
    singleSourceOfTruthForRu: 'Схема данных состояния рабочей памяти и наблюдений.',
    dependsOn: [],
    antiDuplicationRuleRu: 'Новые поля WMState добавляются только здесь — запрещено угадывать имена полей в модулях.',
  },
  {
    id: 'wm_estimator',
    layer: 'wm_core',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.wm_core,
    titleRu: 'Байесовский оценщик WM и Rational Inattention',
    path: 'lib/wm-estimator.ts',
    roleRu: 'Апостериорная оценка 7 измерений WM с ±CI, расчёт ε = relu(C − R) / C и адаптивный контроллер.',
    singleSourceOfTruthForRu: 'Формула искажения перегрузки и байесовского обновления ёмкости.',
    dependsOn: ['wm_types'],
    antiDuplicationRuleRu: 'Все адаптивные решения опираются на distortionEps из этого модуля.',
  },
  {
    id: 'task_engine',
    layer: 'wm_core',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.wm_core,
    titleRu: 'Движок 4 семейств когнитивных задач WM',
    path: 'lib/task-engine.ts',
    roleRu: 'Генерация и оценка проб удержания, выборочного обновления, 2D-связывания (HE vs CE) и помехоустойчивости.',
    singleSourceOfTruthForRu: 'Поведенческие пробы и классификация ошибок рабочей памяти.',
    dependsOn: ['wm_types'],
    antiDuplicationRuleRu: 'Логика оценки проб отделена от React-интерфейса для юнит-тестирования.',
  },
  {
    id: 'dag_scenarios',
    layer: 'wm_core',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.wm_core,
    titleRu: 'Среда Value Evolution DAG и матрица 5×2',
    path: 'lib/dag-scenarios.ts',
    roleRu: 'Ветвящиеся сценарии с отложенными последствиями, стоимостью отката и матрицей потребностей 5×2.',
    singleSourceOfTruthForRu: 'Граф сценариев DAG и 10 ячеек потребностей (инд./колл.).',
    dependsOn: ['wm_types'],
    antiDuplicationRuleRu: 'Сценарии и ячейки матрицы определяются единым реестром.',
  },

  // Layer 3: Coupling Hub & Proxy Policy
  {
    id: 'model_hub',
    layer: 'coupling_hub',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.coupling_hub,
    titleRu: 'Реестры LCCS и 9-польный Evidence Vector',
    path: 'lib/model-hub.ts',
    roleRu: 'Реестры 11 Neural FM (включая Meta FAIR UBM), 8 General FM, агентов, сред, пресетов A–F и запрета Text-Only.',
    singleSourceOfTruthForRu: 'Список моделей, политика блокировки text-only и расчёт COUPLED_SYSTEM_VALID.',
    dependsOn: ['wm_types'],
    antiDuplicationRuleRu: 'ID моделей Neural FM обязаны совпадать 1-в-1 с NEURAL_FM_SPECS в Python-воркере.',
  },
  {
    id: 'sandbox_proxy_policy',
    layer: 'coupling_hub',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.coupling_hub,
    titleRu: 'Политика SSRF и маршрутов сэндбокса',
    path: 'lib/sandbox-proxy.ts',
    roleRu: 'Белый список маршрутов /v1/*, проверка HTTPS-туннелей RunPod/Cloudflare и internal://local-sandbox.',
    singleSourceOfTruthForRu: 'Allowlist маршрутов и хостов между браузером, Next.js и GPU-воркером.',
    dependsOn: [],
    antiDuplicationRuleRu: 'Каждый маршрут в ALLOWED_ENDPOINTS обязан существовать в sandbox/cacf_sandbox_worker.py.',
  },
  {
    id: 'sandbox_bridge',
    layer: 'coupling_hub',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.coupling_hub,
    titleRu: 'Бюджеты VRAM и генератор конфигов Docker/RunPod',
    path: 'lib/sandbox-bridge.ts',
    roleRu: 'Оценка VRAM для RTX 3060 / 5090, генерация compose/Dockerfile и приём канонического воркера извне.',
    singleSourceOfTruthForRu: 'Аппаратные профили GPU и шаблоны Docker/RunPod.',
    dependsOn: ['model_hub', 'sandbox_proxy_policy'],
    antiDuplicationRuleRu: 'Строгий запрет встраивать копию Python-воркера строкой в TypeScript.',
  },
  {
    id: 'autostart_prefs',
    layer: 'coupling_hub',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.coupling_hub,
    titleRu: 'Настройки автозапуска и правило нулевого ключа для localhost',
    path: 'lib/autostart-prefs.ts',
    roleRu: 'Персистентные настройки автоподключения, автостарта BLE→LSL, автозагрузки кэша и определения loopback без Bearer-ключа.',
    singleSourceOfTruthForRu: 'Политика автозапуска по умолчанию и правило requiresManualBearerToken.',
    dependsOn: [],
    antiDuplicationRuleRu: 'Все UI-панели проверяют необходимость Bearer-ключа только через requiresManualBearerToken.',
  },
  {
    id: 'seamless_update',
    layer: 'coupling_hub',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.coupling_hub,
    titleRu: 'Движок политики бесшовных Blue-Green обновлений (8765 ↔ 8766)',
    path: 'lib/seamless-update.ts',
    roleRu: 'Определяет резервный порт воркера, проверяет строгий локальный хост и решает, когда делать своп сразу, а когда отложить во время живого нейрофидбека.',
    singleSourceOfTruthForRu: 'Правила Blue-Green свопа и защиты локальных эндпоинтов.',
    dependsOn: [],
    antiDuplicationRuleRu: 'Чистая логика без побочных эффектов — покрывается юнит-тестами.',
  },

  // Layer 4: Creative Arena
  {
    id: 'creative_arena_engine',
    layer: 'creative_arena',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.creative_arena,
    titleRu: 'Движок 5 коннектов и Conditions-of-Utterance',
    path: 'lib/creative-arena.ts',
    roleRu: '5 коннектов, проекция в 3 пространства Meta UBM, упаковка полноты условий сообщения и мягкое ограничение WM Core A/B.',
    singleSourceOfTruthForRu: 'Спецификация 5 коннектов, пакет cacf-conditions-manifold-v1 и валидация мутаций сцены.',
    dependsOn: ['wm_types'],
    antiDuplicationRuleRu: 'Все каналы обязаны явно указывать simplificationLossPct и readOnlyDebugMembrane = true.',
  },
  {
    id: 'cothink_engine',
    layer: 'creative_arena',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.creative_arena,
    titleRu: 'Непрерывный движок со-мышления (WM Gumbel-Merge + Граница адекватности)',
    path: 'lib/cothink-engine.ts',
    roleRu: 'Заменяет PRNG-стохастику в генерации токенов живым тензором WM (L3_object_120, fast_burst_120, Dickey 89.5 Гц, Hodge) и измеряет границу адекватности (D_KL, Perplexity, Redirect %).',
    singleSourceOfTruthForRu: 'Формула непрерывного мерджинга мозг×LLM и классификация режимов границы адекватности.',
    dependsOn: ['freeeeg_ble'],
    antiDuplicationRuleRu: 'Полный запрет пошагового режима — генерация идёт непрерывным потоком токен-за-токеном.',
  },
  {
    id: 'riemannian_meaning',
    layer: 'creative_arena',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.creative_arena,
    titleRu: 'Риманов рельеф границы смысла и COCONUT-мысли (RTX 3060 / 5090)',
    path: 'lib/riemannian-meaning.ts',
    roleRu: 'Нормосохраняющее геодезическое руление на гиперсфере (GeoSteer), энергия Гельмгольца E(H_t), направленный Фишер-пуллбэк D_KL, упругая стена смысла OOD, VirtualThalamus (F_cd) и 16 причинных нитей коры.',
    singleSourceOfTruthForRu: 'Математика границы смысла, профили RTX 3060/5090 (Qwen2.5-1.5B/3B/7B) и акустический bow-edge нейрофидбек.',
    dependsOn: ['freeeeg_ble'],
    antiDuplicationRuleRu: 'Никакой редукции 16ch/120 ciPLV до 1D-числа и никакой имитации весов PyTorch на клиенте.',
  },
  {
    id: 'arena_api_route',
    layer: 'creative_arena',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.creative_arena,
    titleRu: 'Серверный рой Gemini 4 Helium + gemini-embedding-2',
    path: 'app/api/arena/step/route.ts',
    roleRu: 'Вызывает Gemini 4 по полному пакету условий сообщения и проверяет косинусную непрерывность выхода в 3072-D.',
    singleSourceOfTruthForRu: 'Серверный мост к проприетарному креативному рою (TOKEN_CONSTRAINED_BRIDGE).',
    dependsOn: ['creative_arena_engine'],
    antiDuplicationRuleRu: 'Ключ GEMINI_API_KEY используется только на сервере; ошибки API не маскируются под успех.',
  },

  // Layer 5: GPU Sandbox (SSOT)
  {
    id: 'sandbox_worker_py',
    layer: 'gpu_sandbox',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.gpu_sandbox,
    titleRu: 'Канонический GPU-воркер PyTorch (SSOT)',
    path: 'sandbox/cacf_sandbox_worker.py',
    roleRu: 'Единственный источник истины Python-воркера: inputs_embeds, онлайн-AdamW, ablation_logit_l2, /v1/arena/latent-step.',
    singleSourceOfTruthForRu: 'Исполняемый код GPU-воркера и константа WORKER_VERSION.',
    dependsOn: [],
    antiDuplicationRuleRu: 'Никаких встроенных копий воркера в других файлах; версия задаётся одной константой WORKER_VERSION.',
  },
  {
    id: 'worker_api_stream',
    layer: 'gpu_sandbox',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.gpu_sandbox,
    titleRu: 'Серверный поток канонического воркера',
    path: 'app/api/sandbox/worker/route.ts',
    roleRu: 'Читает sandbox/cacf_sandbox_worker.py напрямую с диска и отдаёт в UI/на скачивание байт-в-байт.',
    singleSourceOfTruthForRu: 'Доставка исходника воркера во фронтенд без дублирования.',
    dependsOn: ['sandbox_worker_py'],
    antiDuplicationRuleRu: 'Читает только канонический файл с диска, не кэширует устаревшую копию.',
  },
  {
    id: 'ble_bridge_api_stream',
    layer: 'gpu_sandbox',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.gpu_sandbox,
    titleRu: 'Серверный поток канонического BLE → LSL моста (SSOT)',
    path: 'app/api/sandbox/ble-bridge/route.ts',
    roleRu: 'Читает sandbox/direct_ble_to_lsl.py напрямую с диска и отдаёт в Sandbox Kit и кнопку помощи рядом с воркером байт-в-байт.',
    singleSourceOfTruthForRu: 'Доставка исходника direct_ble_to_lsl.py без дублирования в TypeScript.',
    dependsOn: ['direct_ble_to_lsl_py'],
    antiDuplicationRuleRu: 'Читает только канонический sandbox/direct_ble_to_lsl.py с диска.',
  },
  {
    id: 'sandbox_proxy_route',
    layer: 'gpu_sandbox',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.gpu_sandbox,
    titleRu: 'Серверный SSRF-прокси к GPU-сэндбоксу',
    path: 'app/api/sandbox/proxy/route.ts',
    roleRu: 'Проксирует allowlist-запросы к RunPod/Cloudflare/локальному поду с серверной авто-авторизацией и атомарным следованием за Blue-Green портом.',
    singleSourceOfTruthForRu: 'Защищённый серверный транспорт браузер → сэндбокс.',
    dependsOn: ['sandbox_proxy_policy', 'local_runtime_supervisor'],
    antiDuplicationRuleRu: 'Вся валидация URL делегируется исключительно lib/sandbox-proxy.ts.',
  },
  {
    id: 'local_runtime_supervisor',
    layer: 'gpu_sandbox',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.gpu_sandbox,
    titleRu: 'Супервизор локального GPU-воркера, Blue-Green свопа и GitHub',
    path: 'lib/local-runtime-supervisor.ts',
    roleRu: 'Автоподъём Python-воркера, переключение 8765↔8766 с передачей состояния без потери BLE→LSL и безопасная проверка/обновление через git pull --ff-only.',
    singleSourceOfTruthForRu: 'Управление жизненным циклом локального воркера и Git-синхронизацией.',
    dependsOn: ['seamless_update'],
    antiDuplicationRuleRu: 'Все вызовы git и python3 выполняются строго с shell: false и без пользовательской интерполяции.',
  },
  {
    id: 'system_runtime_api',
    layer: 'gpu_sandbox',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.gpu_sandbox,
    titleRu: 'API статуса и автоподъёма локального воркера',
    path: 'app/api/system/runtime/route.ts',
    roleRu: 'Возвращает активный слот воркера, SHA256 кода и состояние BLE→LSL; поднимает/переключает воркер строго на localhost.',
    singleSourceOfTruthForRu: 'Серверный интерфейс управления локальным рантаймом.',
    dependsOn: ['local_runtime_supervisor', 'seamless_update'],
    antiDuplicationRuleRu: 'POST-действия строго заблокированы (403) для не-localhost хостов.',
  },
  {
    id: 'system_updates_api',
    layer: 'gpu_sandbox',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.gpu_sandbox,
    titleRu: 'API проверки и бесшовного применения обновлений (Локально + GitHub)',
    path: 'app/api/system/updates/route.ts',
    roleRu: 'Проверяет локальные изменения воркера и коммиты GitHub, запускает безопасный ff-only pull и Blue-Green своп.',
    singleSourceOfTruthForRu: 'Серверный контроллер обновлений из интерфейса.',
    dependsOn: ['local_runtime_supervisor', 'seamless_update'],
    antiDuplicationRuleRu: 'Мутации (pull/swap) доступны только с localhost.',
  },
  {
    id: 'dev_unified_script',
    layer: 'gpu_sandbox',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.gpu_sandbox,
    titleRu: 'Единый лаунчер фронтенда и GPU-воркера (npm run dev:all)',
    path: 'scripts/dev-unified.mjs',
    roleRu: 'Запускает Next.js (:3000) и Python GPU-воркер (:8765) одной командой и автоматически делает Blue-Green своп при правке воркера на диске.',
    singleSourceOfTruthForRu: 'Единая точка локального запуска без ручного рестарта двух сервисов.',
    dependsOn: ['sandbox_worker_py'],
    antiDuplicationRuleRu: 'Следит только за sandbox/cacf_sandbox_worker.py и передаёт управление живому супервизору.',
  },

  // Layer 6: Self-Model
  {
    id: 'architecture_self_model',
    layer: 'self_model',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.self_model,
    titleRu: 'Самомодель архитектуры и проверяемые инварианты',
    path: 'lib/architecture-self-model.ts',
    roleRu: 'Машиночитаемая карта модулей, всех условий сообщения каналов и чистый верификатор инвариантов.',
    singleSourceOfTruthForRu: 'Топология системы, реестр условий сообщения и правила самоаудита.',
    dependsOn: ['model_hub', 'sandbox_proxy_policy', 'creative_arena_engine'],
    antiDuplicationRuleRu: 'Реестр проверяется живым чтением диска — любая потеря файла или дрейф даёт статус 0.',
  },
  {
    id: 'architecture_self_audit_api',
    layer: 'self_model',
    layerLabelRu: ARCHITECTURE_LAYER_LABELS.self_model,
    titleRu: 'Живой серверный самоаудитор кодовой базы',
    path: 'app/api/architecture/self-audit/route.ts',
    roleRu: 'Читает реальные файлы проекта на диске и прогоняет 7 инвариантов (SSOT, паритет моделей/маршрутов, версии).',
    singleSourceOfTruthForRu: 'Актуальное эмпирическое состояние целостности архитектуры.',
    dependsOn: ['architecture_self_model', 'model_hub', 'sandbox_proxy_policy'],
    antiDuplicationRuleRu: 'Никаких захардкоженных «зелёных галочек» — каждый вердикт вычисляется по живым файлам.',
  },
];

export const SYSTEM_MESSAGE_CHANNELS: SystemMessageChannelSpec[] = [
  {
    id: 'ch_ble_to_dsp',
    titleRu: '1. Гарнитура FreeEEG16-alpha2 → Браузерный DSP и PRT',
    fromNodeId: 'freeeeg_ble',
    toNodeId: 'prt_engine',
    transportRu: 'Web BLE GATT (51 Б/кадр · 500 SPS · 16×int24 мкВ)',
    epistemicClass: 'LOSSLESS_CONTINUOUS',
    simplificationLossPct: 0.0,
    readOnlyDebugMembrane: true,
    conditionsPreservedRu: [
      'Сырые 16 каналов в мкВ (26 мм uHD патч, режим Найквиста)',
      'Счётчик кадров, процент потерь пакетов и детектор отключения',
      'Источник сигнала (web_ble_live vs synthetic_test) для Rule of Zero',
    ],
    whatIsLostOrUnknownRu:
      'Вне зоны 26-мм патча активность остальной коры не наблюдается (UNMEASURABLE при потере контакта).',
  },
  {
    id: 'ch_dsp_to_gpu_sandbox',
    titleRu: '2. Браузер / LSL → PyTorch GPU-сэндбокс (Непрерывные тензоры)',
    fromNodeId: 'freeeeg_ble',
    toNodeId: 'sandbox_worker_py',
    transportRu: 'HTTP JSON Tensor / Proxy → PyTorch CrossModalProjector / Q-Former → inputs_embeds',
    epistemicClass: 'LOSSLESS_CONTINUOUS',
    simplificationLossPct: 0.0,
    readOnlyDebugMembrane: true,
    conditionsPreservedRu: [
      'Полный 140-D вектор (120 ciPLV + RMS + 4 диапазона) или 768-D 3-Space Meta UBM',
      'Метка происхождения (is_live, source) и режим контроля (live / null_shuffle / yoked)',
      'Эмпирическая абляция ablation_logit_l2 прямо в forward pass LLM',
    ],
    whatIsLostOrUnknownRu:
      'Проекция сжимает неизученные скрытые состояния за пределами окна 1 с; при отключённом PyTorch GPU работает латентный контур без весов LLM.',
  },
  {
    id: 'ch_arena_to_frontier',
    titleRu: '3. Арена агентов → Frontier Creative Swarm (Полнота условий, НЕ норма)',
    fromNodeId: 'creative_arena_engine',
    toNodeId: 'arena_api_route',
    transportRu: 'Next.js Server API → Gemini 4 Helium (JSON Schema) + gemini-embedding-2 (3072-D)',
    epistemicClass: 'TOKEN_CONSTRAINED_BRIDGE',
    simplificationLossPct: 34.0,
    readOnlyDebugMembrane: true,
    conditionsPreservedRu: [
      'Полный пакет cacf-conditions-manifold-v1 (топология ciPLV, 3 пространства Meta UBM, кинематика тела)',
      'Нелинейный контекст WM Core (R, τ, ε, arousal, distraction, A/B статус плагина)',
      'Явный маркер simplificationLossPct = 34% и пост-проверка выхода через gemini-embedding-2',
    ],
    whatIsLostOrUnknownRu:
      'Проприетарный API не принимает сырой inputs_embeds — поэтому канал явно помечен как TOKEN_CONSTRAINED_BRIDGE (НЕ норма), а текстовый лог агентов заперт за Read-Only Debug Membrane и никогда не возвращается в нейрорасчёты.',
  },
  {
    id: 'ch_worker_ssot_stream',
    titleRu: '4. Канонический воркер на диске → UI и скачивание конфигов',
    fromNodeId: 'sandbox_worker_py',
    toNodeId: 'worker_api_stream',
    transportRu: 'Server fs.readFile → GET /api/sandbox/worker (байт-в-байт)',
    epistemicClass: 'STRUCTURED_CONTRACT',
    simplificationLossPct: 0.0,
    readOnlyDebugMembrane: true,
    conditionsPreservedRu: [
      '100% байтовое совпадение с sandbox/cacf_sandbox_worker.py',
      'Автоматически распарсенная константа WORKER_VERSION без ручного копирования',
    ],
    whatIsLostOrUnknownRu:
      'При полностью статическом экспорте (GitHub Pages без Node-сервера) клиент показывает указатель на репозиторий вместо динамического потока.',
  },
  {
    id: 'ch_self_audit_loop',
    titleRu: '5. Живая файловая система → Самомодель архитектуры',
    fromNodeId: 'architecture_self_audit_api',
    toNodeId: 'architecture_self_model',
    transportRu: 'Server fs.readFile → evaluateArchitectureAudit() → cacf-self-model-v1',
    epistemicClass: 'STRUCTURED_CONTRACT',
    simplificationLossPct: 0.0,
    readOnlyDebugMembrane: true,
    conditionsPreservedRu: [
      'Реальное наличие и размер всех 16 канонических модулей на диске',
      'Паритет ID моделей (TS ↔ Python), паритет маршрутов (Proxy ↔ Worker), отсутствие дубликатов SSOT',
      'Честная граница: SELF_MODEL_VALIDITY проверяется эмпирически, а AI_PHENOMENAL_CONSCIOUSNESS фиксируется как UNKNOWN',
    ],
    whatIsLostOrUnknownRu:
      'Статический и файловый аудит не видит внешние незакоммиченные процессы пользователя и состояние удалённого RunPod-пода до живого health-пинга.',
  },
];

/**
 * Extracts `WORKER_VERSION = "x.y.z"` from sandbox/cacf_sandbox_worker.py.
 */
export function extractWorkerVersion(workerSource: string): string | null {
  const m =
    workerSource.match(/^WORKER_VERSION\s*=\s*"([^"]+)"/m) ??
    workerSource.match(/"worker_version"\s*:\s*"([^"]+)"/);
  return m?.[1] ?? null;
}

/**
 * Extracts keys of NEURAL_FM_SPECS = { "id": ... } from sandbox/cacf_sandbox_worker.py.
 */
export function extractPythonNeuralFmIds(workerSource: string): string[] {
  const blockMatch = workerSource.match(/NEURAL_FM_SPECS\s*=\s*\{([\s\S]*?)\n\}/);
  if (!blockMatch) return [];
  const ids: string[] = [];
  const re = /^\s*"([a-z0-9_]+)"\s*:/gm;
  let m: RegExpExecArray | null;
  while ((m = re.exec(blockMatch[1])) !== null) {
    ids.push(m[1]);
  }
  return ids;
}

/**
 * Extracts handled `/v1/...` routes (`self.path == "/v1/..."`) from sandbox/cacf_sandbox_worker.py.
 */
export function extractPythonWorkerRoutes(workerSource: string): string[] {
  const routes = new Set<string>();
  const re = /self\.path\s*==\s*"(\/v1\/[^"]+)"/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(workerSource)) !== null) {
    routes.add(m[1]);
  }
  return Array.from(routes).sort();
}

/**
 * Pure, deterministic architectural self-audit engine.
 * Evaluates 7 falsifiable invariants directly against real codebase file facts.
 */
export function evaluateArchitectureAudit(
  input: CodebaseAuditInput
): ArchitecturalSelfAuditReport {
  const workerFact = input.files['sandbox/cacf_sandbox_worker.py'];
  const bridgeFact = input.files['lib/sandbox-bridge.ts'];
  const modelHubFact = input.files['lib/model-hub.ts'];
  const creativeArenaFact = input.files['lib/creative-arena.ts'];
  const arenaApiFact = input.files['app/api/arena/step/route.ts'];
  const workerSource = workerFact?.content ?? '';
  const bridgeSource = bridgeFact?.content ?? '';

  const workerVersion = workerSource ? extractWorkerVersion(workerSource) : null;
  const majorMinor = workerVersion ? workerVersion.split('.').slice(0, 2).join('.') : null;

  const invariants: ArchitecturalInvariantResult[] = [];

  // 1. SSOT_WORKER_NO_DUPLICATE
  if (!workerFact?.exists || !bridgeFact?.exists) {
    invariants.push({
      id: 'SSOT_WORKER_NO_DUPLICATE',
      titleRu: 'Единый источник истины GPU-воркера (без дубликатов)',
      status: 'UNMEASURABLE',
      detailRu: 'Не удалось прочитать sandbox/cacf_sandbox_worker.py или lib/sandbox-bridge.ts.',
      checkedFiles: ['sandbox/cacf_sandbox_worker.py', 'lib/sandbox-bridge.ts'],
    });
  } else {
    const hasConst = Boolean(workerVersion);
    const hasStaleV15 = workerSource.includes('v1.5');
    const bridgeDuplicatesPython =
      bridgeSource.includes('def detect_nvidia_smi') ||
      bridgeSource.includes('def verify_bearer');
    const ok = hasConst && !hasStaleV15 && !bridgeDuplicatesPython;
    invariants.push({
      id: 'SSOT_WORKER_NO_DUPLICATE',
      titleRu: 'Единый источник истины GPU-воркера (без дубликатов)',
      status: ok ? '1' : '0',
      detailRu: ok
        ? `WORKER_VERSION = "${workerVersion}", устаревших строк v1.5 нет, дубликат Python в lib/sandbox-bridge.ts отсутствует.`
        : `Нарушение SSOT: const=${String(hasConst)}, staleV15=${String(hasStaleV15)}, bridgeDuplicate=${String(bridgeDuplicatesPython)}.`,
      checkedFiles: ['sandbox/cacf_sandbox_worker.py', 'lib/sandbox-bridge.ts'],
    });
  }

  // 2. VERSION_PARITY_ACROSS_INFRA
  const infraPaths = [
    'docker-compose.yml',
    'Dockerfile.runpod',
    'scripts/runpod-all-in-one.sh',
    'README.md',
  ];
  if (!majorMinor) {
    invariants.push({
      id: 'VERSION_PARITY_ACROSS_INFRA',
      titleRu: 'Синхронизация версий воркера и Docker/RunPod-инфраструктуры',
      status: 'UNMEASURABLE',
      detailRu: 'Версия воркера не определена.',
      checkedFiles: infraPaths,
    });
  } else {
    const drifted: string[] = [];
    for (const p of infraPaths) {
      const f = input.files[p];
      if (!f?.exists || !f.content) {
        drifted.push(`${p} (нет файла)`);
      } else if (!f.content.includes(`v${majorMinor}`)) {
        drifted.push(`${p} (нет v${majorMinor})`);
      }
    }
    invariants.push({
      id: 'VERSION_PARITY_ACROSS_INFRA',
      titleRu: 'Синхронизация версий воркера и Docker/RunPod-инфраструктуры',
      status: drifted.length === 0 ? '1' : '0',
      detailRu:
        drifted.length === 0
          ? `Все 4 инфраструктурных файла синхронизированы с веткой v${majorMinor} (воркер v${workerVersion}).`
          : `Обнаружен дрейф версий: ${drifted.join(', ')}.`,
      checkedFiles: ['sandbox/cacf_sandbox_worker.py', ...infraPaths],
    });
  }

  // 3. PROXY_WORKER_ENDPOINT_PARITY
  if (!workerSource) {
    invariants.push({
      id: 'PROXY_WORKER_ENDPOINT_PARITY',
      titleRu: 'Паритет маршрутов (SSRF-прокси ↔ Python-воркер)',
      status: 'UNMEASURABLE',
      detailRu: 'Исходник воркера недоступен.',
      checkedFiles: ['lib/sandbox-proxy.ts', 'sandbox/cacf_sandbox_worker.py'],
    });
  } else {
    const pyRoutes = new Set(extractPythonWorkerRoutes(workerSource));
    const missingInPy = input.declaredProxyEndpoints.filter((ep) => !pyRoutes.has(ep));
    invariants.push({
      id: 'PROXY_WORKER_ENDPOINT_PARITY',
      titleRu: 'Паритет маршрутов (SSRF-прокси ↔ Python-воркер)',
      status: missingInPy.length === 0 ? '1' : '0',
      detailRu:
        missingInPy.length === 0
          ? `Все ${input.declaredProxyEndpoints.length} маршрутов allowlist-прокси реализованы в Python-воркере.`
          : `Отсутствуют в Python-воркере: ${missingInPy.join(', ')}.`,
      checkedFiles: ['lib/sandbox-proxy.ts', 'sandbox/cacf_sandbox_worker.py'],
    });
  }

  // 4. NEURAL_FM_REGISTRY_PARITY
  if (!workerSource) {
    invariants.push({
      id: 'NEURAL_FM_REGISTRY_PARITY',
      titleRu: 'Паритет реестра Neural FM (TypeScript ↔ Python)',
      status: 'UNMEASURABLE',
      detailRu: 'Исходник воркера недоступен.',
      checkedFiles: ['lib/model-hub.ts', 'sandbox/cacf_sandbox_worker.py'],
    });
  } else {
    const pyIds = new Set(extractPythonNeuralFmIds(workerSource));
    const missingInPy = input.declaredNeuralFmIds.filter((id) => !pyIds.has(id));
    const extraInPy = Array.from(pyIds).filter(
      (id) => !input.declaredNeuralFmIds.includes(id)
    );
    const ok = missingInPy.length === 0 && extraInPy.length === 0;
    invariants.push({
      id: 'NEURAL_FM_REGISTRY_PARITY',
      titleRu: 'Паритет реестра Neural FM (TypeScript ↔ Python)',
      status: ok ? '1' : '0',
      detailRu: ok
        ? `Полное совпадение 1-в-1: ${input.declaredNeuralFmIds.length} моделей в TS-реестре и NEURAL_FM_SPECS.`
        : `Расхождение реестров: нет в Python=[${missingInPy.join(', ')}], лишние в Python=[${extraInPy.join(', ')}].`,
      checkedFiles: ['lib/model-hub.ts', 'sandbox/cacf_sandbox_worker.py'],
    });
  }

  // 5. ANTI_SIMPLIFICATION_GUARD
  const hubContent = modelHubFact?.content ?? '';
  const arenaContent = creativeArenaFact?.content ?? '';
  const arenaApiContent = arenaApiFact?.content ?? '';
  if (!hubContent || !arenaContent || !arenaApiContent || !workerSource) {
    invariants.push({
      id: 'ANTI_SIMPLIFICATION_GUARD',
      titleRu: 'Инвариант против извращающего упрощения и Read-Only Debug Membrane',
      status: 'UNMEASURABLE',
      detailRu: 'Не удалось прочитать один из модулей защиты от текстового схлопывания.',
      checkedFiles: [
        'lib/model-hub.ts',
        'lib/creative-arena.ts',
        'app/api/arena/step/route.ts',
        'sandbox/cacf_sandbox_worker.py',
      ],
    });
  } else {
    const checks = [
      hubContent.includes('TEXT_ONLY_FORBIDDEN'),
      workerSource.includes('text_only_wrapper_forbidden'),
      arenaContent.includes('NO_NORMALIZATION_OF_TOKEN_COLLAPSE'),
      arenaContent.includes('readOnlyDebugMembrane: true'),
      arenaApiContent.includes('gemini-embedding-2'),
    ];
    const ok = checks.every(Boolean);
    invariants.push({
      id: 'ANTI_SIMPLIFICATION_GUARD',
      titleRu: 'Инвариант против извращающего упрощения и Read-Only Debug Membrane',
      status: ok ? '1' : '0',
      detailRu: ok
        ? 'Text-Only блокируется в TS и Python, API-мост явно помечен как НЕ норма (Δ=34%), дебаг заперт за Read-Only Membrane, выход проверяется через gemini-embedding-2.'
        : 'Один из барьеров против текстового схлопывания отсутствует или ослаблен.',
      checkedFiles: [
        'lib/model-hub.ts',
        'lib/creative-arena.ts',
        'app/api/arena/step/route.ts',
        'sandbox/cacf_sandbox_worker.py',
      ],
    });
  }

  // 6. SELF_MODEL_FILE_COMPLETENESS
  const nodeMetrics = ARCHITECTURE_NODES.map((node) => {
    const f = input.files[node.path];
    return {
      id: node.id,
      path: node.path,
      exists: Boolean(f?.exists && f.bytes > 0),
      lines: f?.lines ?? 0,
      bytes: f?.bytes ?? 0,
    };
  });
  const missingNodes = nodeMetrics.filter((n) => !n.exists);
  invariants.push({
    id: 'SELF_MODEL_FILE_COMPLETENESS',
    titleRu: 'Полнота карты архитектуры (все узлы физически на диске)',
    status: missingNodes.length === 0 ? '1' : '0',
    detailRu:
      missingNodes.length === 0
        ? `Все ${nodeMetrics.length} канонических узлов самомодели существуют и непусты на диске.`
        : `Отсутствуют объявленные узлы: ${missingNodes.map((n) => n.path).join(', ')}.`,
    checkedFiles: ARCHITECTURE_NODES.map((n) => n.path),
  });

  // 7. HARDWARE_ADS131M08_REGISTER_CONSCIOUSNESS
  const freeEegFact = input.files['lib/freeeeg-ble.ts'];
  const bleBridgePyFact = input.files['sandbox/direct_ble_to_lsl.py'];
  const freeEegUiFact = input.files['components/FreeEegWorkbench.tsx'];
  if (!freeEegFact?.content || !bleBridgePyFact?.content || !freeEegUiFact?.content) {
    invariants.push({
      id: 'HARDWARE_ADS131M08_REGISTER_CONSCIOUSNESS',
      titleRu: 'Осознание чипа 2× TI ADS131M08 и запрет вывода несчитанных регистров',
      status: 'UNMEASURABLE',
      detailRu: 'Не удалось прочитать файлы драйвера FreeEEG16 для проверки инварианта ADS131M08.',
      checkedFiles: [
        'lib/freeeeg-ble.ts',
        'sandbox/direct_ble_to_lsl.py',
        'components/FreeEegWorkbench.tsx',
      ],
    });
  } else {
    const combinedHw = `${freeEegFact.content}\n${bleBridgePyFact.content}\n${freeEegUiFact.content}`;
    const hasNoAds1299 = !/ADS1299|Ads1299|ads1299/.test(combinedHw);
    const hasAds131m08 =
      freeEegFact.content.includes('ADS131M08') &&
      freeEegFact.content.includes('decodeAds131m08Registers') &&
      freeEegFact.content.includes('createUnreadAds131m08State');
    const noDuplicatedBlePyInTs = !freeEegFact.content.includes('buildDirectBleToLslScript');
    const hasShmBridge = bleBridgePyFact.content.includes('/dev/shm/freeeeg_hw_state.json');
    const ok = hasNoAds1299 && hasAds131m08 && noDuplicatedBlePyInTs && hasShmBridge;
    invariants.push({
      id: 'HARDWARE_ADS131M08_REGISTER_CONSCIOUSNESS',
      titleRu: 'Осознание чипа 2× TI ADS131M08 и запрет вывода несчитанных регистров',
      status: ok ? '1' : '0',
      detailRu: ok
        ? 'Упоминаний ADS1299 нет, активен 2× TI ADS131M08 (V_ref=1.2V) с SPI-чтением 0x03..0x09 (UNREAD до верификации) и SSOT-мостом sandbox/direct_ble_to_lsl.py.'
        : `Нарушение аппаратного инварианта: noAds1299=${String(hasNoAds1299)}, hasAds131m08=${String(hasAds131m08)}, noDupTs=${String(noDuplicatedBlePyInTs)}, hasShm=${String(hasShmBridge)}.`,
      checkedFiles: [
        'lib/freeeeg-ble.ts',
        'sandbox/direct_ble_to_lsl.py',
        'components/FreeEegWorkbench.tsx',
      ],
    });
  }

  // 8. CONTINUOUS_REALTIME_NO_TURN_BASED_GUARD
  const cothinkFact = input.files['lib/cothink-engine.ts'];
  const arenaUiFact = input.files['components/CreativeArenaWorkbench.tsx'];
  if (!freeEegFact?.content || !cothinkFact?.content || !arenaUiFact?.content || !freeEegUiFact?.content) {
    invariants.push({
      id: 'CONTINUOUS_REALTIME_NO_TURN_BASED_GUARD',
      titleRu: 'Непрерывный посемпловый нейрофидбек (≤ 4 мс) и запрет пошагового режима',
      status: 'UNMEASURABLE',
      detailRu: 'Не удалось прочитать модули посемплового DSP и непрерывного со-мышления.',
      checkedFiles: [
        'lib/freeeeg-ble.ts',
        'lib/cothink-engine.ts',
        'components/CreativeArenaWorkbench.tsx',
        'components/FreeEegWorkbench.tsx',
      ],
    });
  } else {
    const hasPerSample = freeEegFact.content.includes('stepSample(');
    const hasCoThink = cothinkFact.content.includes('class ContinuousCoThinkEngine');
    const noTurnBasedButton = !arenaUiFact.content.includes('Шаг роя агентов');
    const noBatch256Label = !freeEegUiFact.content.includes('Окно 256 отсчётов');
    const ok = hasPerSample && hasCoThink && noTurnBasedButton && noBatch256Label;
    invariants.push({
      id: 'CONTINUOUS_REALTIME_NO_TURN_BASED_GUARD',
      titleRu: 'Непрерывный посемпловый нейрофидбек (≤ 4 мс) и запрет пошагового режима',
      status: ok ? '1' : '0',
      detailRu: ok
        ? 'Активен посемпловый каузальный DSP (stepSample), непрерывный поток со-мышления (ContinuousCoThinkEngine) и полностью удалены пошаговые кнопки и пакетные окна.'
        : `Нарушение непрерывности: perSample=${String(hasPerSample)}, cothink=${String(hasCoThink)}, noTurnBtn=${String(noTurnBasedButton)}, noBatch256=${String(noBatch256Label)}.`,
      checkedFiles: [
        'lib/freeeeg-ble.ts',
        'lib/cothink-engine.ts',
        'components/CreativeArenaWorkbench.tsx',
        'components/FreeEegWorkbench.tsx',
      ],
    });
  }

  // 9. DOCKER_PIP_LAYER_IMMUTABILITY (Isolated PyTorch layer + ZIP-safe Dockerfile.frontend & Dockerfile.sandbox names)
  const sandboxDockerFact = input.files['sandbox/Dockerfile.sandbox'];
  const composeFact = input.files['docker-compose.yml'];
  if (!sandboxDockerFact?.content || !composeFact?.content) {
    invariants.push({
      id: 'DOCKER_PIP_LAYER_IMMUTABILITY',
      titleRu: 'Сборка Docker с изолированным слоем PyTorch и архивными именами Dockerfile.*',
      status: 'UNMEASURABLE',
      detailRu: 'Не удалось прочитать sandbox/Dockerfile.sandbox или docker-compose.yml.',
      checkedFiles: ['sandbox/Dockerfile.sandbox', 'docker-compose.yml'],
    });
  } else {
    const joined = sandboxDockerFact.content.replace(/\\\r?\n/g, ' ');
    const runLines = joined
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => /^RUN\s+/i.test(l));
    const torchRunLines = runLines.filter((l) => /\btorch\b/.test(l));
    const torchIsolated =
      torchRunLines.length > 0 &&
      torchRunLines.every(
        (l) => !/\bbleak\b/.test(l) && !/\bpylsl\b/.test(l) && !/\btransformers\b/.test(l)
      );
    const fromIdx = sandboxDockerFact.content.indexOf('FROM ');
    const argIdx = sandboxDockerFact.content.indexOf('ARG PYTORCH_INDEX_URL');
    const argAfterFrom = fromIdx >= 0 && argIdx > fromIdx;
    const composeNamesOk =
      composeFact.content.includes('dockerfile: Dockerfile.frontend') &&
      composeFact.content.includes('dockerfile: Dockerfile.sandbox') &&
      composeFact.content.includes('hf_models_cache:/workspace/hf_cache');
    const ok = torchIsolated && argAfterFrom && composeNamesOk;
    invariants.push({
      id: 'DOCKER_PIP_LAYER_IMMUTABILITY',
      titleRu: 'Сборка Docker с изолированным слоем PyTorch и архивными именами Dockerfile.*',
      status: ok ? '1' : '0',
      detailRu: ok
        ? 'docker-compose.yml собирает Dockerfile.frontend и sandbox/Dockerfile.sandbox (оба пакуются в ZIP AI Studio), ARG PYTORCH_INDEX_URL объявлен после FROM, а слой torch изолирован от transformers/pylsl/bleak и COPY.'
        : `Нарушение инварианта Docker: torchIsolated=${String(torchIsolated)}, argAfterFrom=${String(argAfterFrom)}, composeNamesOk=${String(composeNamesOk)}.`,
      checkedFiles: ['sandbox/Dockerfile.sandbox', 'docker-compose.yml'],
    });
  }

  // 10. PHENOMENAL_CONSCIOUSNESS_BOUNDARY (Always honestly UNKNOWN per CACF 7.2)
  invariants.push({
    id: 'PHENOMENAL_CONSCIOUSNESS_BOUNDARY',
    titleRu: 'Граница эпистемической честности (AI_PHENOMENAL_CONSCIOUSNESS)',
    status: 'UNKNOWN',
    detailRu:
      'Структурный самоаудит и рабочая память кода (SELF_MODEL_VALIDITY = 1) НЕ означают субъективного феноменального сознания ИИ — статус честно фиксируется как UNKNOWN.',
    checkedFiles: ['lib/architecture-self-model.ts', 'lib/model-hub.ts'],
  });

  const verifiable = invariants.filter((i) => i.status !== 'UNKNOWN');
  const passed = verifiable.filter((i) => i.status === '1').length;
  const failed = verifiable.filter((i) => i.status === '0').length;
  const unmeasurable = verifiable.filter((i) => i.status === 'UNMEASURABLE').length;

  const selfModelValidity: '1' | '0' | 'UNMEASURABLE' =
    failed > 0 ? '0' : unmeasurable > 0 ? 'UNMEASURABLE' : '1';

  const totalLines = nodeMetrics.reduce((acc, n) => acc + n.lines, 0);
  const losslessChannels = SYSTEM_MESSAGE_CHANNELS.filter(
    (c) => c.simplificationLossPct === 0
  ).length;
  const constrainedChannels = SYSTEM_MESSAGE_CHANNELS.length - losslessChannels;

  return {
    schema: 'cacf-self-model-v1',
    timestampIso: input.timestampIso,
    workerVersion,
    selfModelValidity,
    aiPhenomenalConsciousness: 'UNKNOWN',
    summary: {
      totalNodes: nodeMetrics.length,
      existingNodes: nodeMetrics.length - missingNodes.length,
      totalLines,
      totalChannels: SYSTEM_MESSAGE_CHANNELS.length,
      losslessChannels,
      constrainedChannels,
      passedInvariants: passed,
      failedInvariants: failed,
      verifiableInvariants: verifiable.length,
    },
    invariants,
    nodeMetrics,
  };
}
