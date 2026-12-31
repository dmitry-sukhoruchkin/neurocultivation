import { DagScenario, NeedCellSpec } from './wm-types';

/**
 * 5 x 2 Research Ontology (Section 2):
 * Proposed falsifiable matrix, NOT a validated developmental ladder or moral ranking.
 */
export const VALUE_MATRIX_CELLS: NeedCellSpec[] = [
  {
    id: 'survival_individual',
    needDomain: 'survival',
    needLabelRu: 'Выживание',
    scope: 'individual',
    scopeLabelRu: 'Индивидуальное',
    workingExampleRu: 'Банда / локальная группа выживания',
    workingExampleEn: 'Band',
    behaviouralIndicatorRu:
      'Краткосрочное распределение дефицитного ресурса с высоким дисконтированием будущего.',
    socialIndicatorRu:
      'Неформальные малые группы, прямая защита доступа к базовым ресурсам.',
    cognitiveTaskProbeRu:
      'Сжатие проспективного горизонта τ при резком дефиците и необратимых потерях.',
    matchedScenarioId: 'dag_survival_ind',
  },
  {
    id: 'survival_collective',
    needDomain: 'survival',
    needLabelRu: 'Выживание',
    scope: 'collective',
    scopeLabelRu: 'Коллективное',
    workingExampleRu: 'Племя / общинный резерв',
    workingExampleEn: 'Tribe',
    behaviouralIndicatorRu:
      'Отказ от немедленного личного потребления ради совместного страхового запаса.',
    socialIndicatorRu:
      'Общинное распределение рисков, взаимные обязательства выживания.',
    cognitiveTaskProbeRu:
      'Удержание общего порога выживания группы при обновлении внешних угроз.',
    matchedScenarioId: 'dag_survival_col',
  },
  {
    id: 'safety_individual',
    needDomain: 'safety',
    needLabelRu: 'Безопасность',
    scope: 'individual',
    scopeLabelRu: 'Индивидуальное',
    workingExampleRu: 'Империя / иерархический контроль',
    workingExampleEn: 'Empire',
    behaviouralIndicatorRu:
      'Предпочтение предсказуемого личного контроля и высокой цены риска переключения.',
    socialIndicatorRu:
      'Централизованные гарантии безопасности, вертикальные правила подчинения.',
    cognitiveTaskProbeRu:
      'Соотношение затрат на обратимость выбора и защиты ранее заданного ограничения.',
    matchedScenarioId: 'dag_safety_ind',
  },
  {
    id: 'safety_collective',
    needDomain: 'safety',
    needLabelRu: 'Безопасность',
    scope: 'collective',
    scopeLabelRu: 'Коллективное',
    workingExampleRu: 'Нация / правовая стабильность',
    workingExampleEn: 'Nation',
    behaviouralIndicatorRu:
      'Соблюдение общих процедурных ограничений даже при локально выгодных обходных ветках.',
    socialIndicatorRu:
      'Институциональные нормы, коллективная защита прав и общей инфраструктуры.',
    cognitiveTaskProbeRu:
      'Сохранение инвариантного правила системы на протяжении 3 шагов ветвления.',
    matchedScenarioId: 'dag_safety_col',
  },
  {
    id: 'socialization_individual',
    needDomain: 'socialization',
    needLabelRu: 'Социализация',
    scope: 'individual',
    scopeLabelRu: 'Индивидуальное',
    workingExampleRu: 'Капитализм / конкурентный обмен',
    workingExampleEn: 'Capitalism',
    behaviouralIndicatorRu:
      'Оценка контрактов, альтернативных издержек и индивидуальной выгоды при обмене.',
    socialIndicatorRu:
      'Децентрализованные рынки, конкуренция, ценовые сигналы координации.',
    cognitiveTaskProbeRu:
      'Одновременное удержание 2–3 конкурирующих опционов с отложенной доходностью.',
    matchedScenarioId: 'dag_social_ind',
  },
  {
    id: 'socialization_collective',
    needDomain: 'socialization',
    needLabelRu: 'Социализация',
    scope: 'collective',
    scopeLabelRu: 'Коллективное',
    workingExampleRu: 'Социализм / перераспределение',
    workingExampleEn: 'Socialism',
    behaviouralIndicatorRu:
      'Балансировка общего пула и минимизация разрыва между участниками системы.',
    socialIndicatorRu:
      'Коллективные фонды, солидарное перераспределение и общие блага.',
    cognitiveTaskProbeRu:
      'Отслеживание отложенных внешних эффектов (externalities) своего выбора для группы.',
    matchedScenarioId: 'dag_social_col',
  },
  {
    id: 'esteem_individual',
    needDomain: 'esteem',
    needLabelRu: 'Самоуважение',
    scope: 'individual',
    scopeLabelRu: 'Индивидуальное',
    workingExampleRu: 'Блокчейн / верифицируемая автономия',
    workingExampleEn: 'Blockchain',
    behaviouralIndicatorRu:
      'Выбор верифицируемой прозрачности и неизменных обязательств вместо доверия на слово.',
    socialIndicatorRu:
      'Криптографическая проверяемость ролей, автономия и репутация без посредника.',
    cognitiveTaskProbeRu:
      'Контроль необратимых фиксаций (commitments) и проверка консистентности условий.',
    matchedScenarioId: 'dag_esteem_ind',
  },
  {
    id: 'esteem_collective',
    needDomain: 'esteem',
    needLabelRu: 'Самоуважение',
    scope: 'collective',
    scopeLabelRu: 'Коллективное',
    workingExampleRu: 'Холакратия / ролевая автономия',
    workingExampleEn: 'Holacracy',
    behaviouralIndicatorRu:
      'Динамическое перераспределение полномочий и защита права пересмотра роли.',
    socialIndicatorRu:
      'Круговое управление, явные мандаты ролей и прозрачная обратная связь.',
    cognitiveTaskProbeRu:
      'Переключение между ролями и обновление границ ответственности без потери цели.',
    matchedScenarioId: 'dag_esteem_col',
  },
  {
    id: 'self_actualization_individual',
    needDomain: 'self_actualization',
    needLabelRu: 'Самореализация',
    scope: 'individual',
    scopeLabelRu: 'Индивидуальное',
    workingExampleRu: 'Нейрокультивация',
    workingExampleEn: 'Neurocultivation',
    behaviouralIndicatorRu:
      'Инвестиция ресурсов в расширение собственной измеримой пропускной способности и точности оценки.',
    socialIndicatorRu:
      'Индивидуальная исследовательская практика с эмпирической самопроверкой без догм.',
    cognitiveTaskProbeRu:
      'Удержание контрфактических веток и калибровка неопределённости при росте сложности.',
    matchedScenarioId: 'dag_self_ind',
  },
  {
    id: 'self_actualization_collective',
    needDomain: 'self_actualization',
    needLabelRu: 'Самореализация',
    scope: 'collective',
    scopeLabelRu: 'Коллективное',
    workingExampleRu: 'Нейрогетерархия (гипотеза)',
    workingExampleEn: 'Neuroheterarchy',
    behaviouralIndicatorRu:
      'Координация с другими агентами через обмен сжатыми моделями без постоянного центрального босса.',
    socialIndicatorRu:
      'Полицентрическая когнитивная координация со сменой ролей «рамка ↔ деталь» (Hawkins TBT).',
    cognitiveTaskProbeRu:
      'Согласование чужой системы отсчёта с собственной рабочей памятью при конфликте гипотез.',
    matchedScenarioId: 'dag_self_col',
  },
];

export const FALSIFIABLE_MODELS = [
  {
    id: 'model_a',
    code: 'Модель A',
    title: '10 независимых латентных ячеек',
    hypothesis:
      'Каждая ячейка матрицы 5×2 создаёт воспроизводимый профиль нагрузки на рабочую память и паттерн выбора.',
  },
  {
    id: 'model_b',
    code: 'Модель B',
    title: '5 доменов + 1 фактор «Инд./Колл.» + взаимодействие',
    hypothesis:
      'Эффекты объясняются аддитивной моделью домена потребности и масштаба бенефициара.',
  },
  {
    id: 'model_c',
    code: 'Модель C',
    title: 'Непрерывное перекрывающееся пространство',
    hypothesis:
      'Нет жёстких границ категорий — выборы лежат на непрерывных осях горизонта дисконтирования и риска.',
  },
  {
    id: 'model_d',
    code: 'Модель D',
    title: 'Меньше 5 факторов (<5D)',
    hypothesis:
      'Поведение сводится к 2–3 факторам (например, дефицит, неопределённость, социальный риск).',
  },
  {
    id: 'model_e',
    code: 'Модель E (Нулевая H₀)',
    title: 'Рабочая память инвариантна к ценностной рамке',
    hypothesis:
      'При одинаковой топологии DAG нет различий в τ, ошибках и затратах возврата между нейтральной и ценностной рамкой.',
  },
];

/**
 * Helper to create a structurally matched 3-step branching DAG scenario:
 * Identical graph geometry, branching factor, delayed reveal, and backtrack cost
 * between Neutral and Value-Laden framing (2x2 experimental design, Section 8.2).
 */
export const DAG_SCENARIOS: DagScenario[] = [
  {
    id: 'dag_safety_col',
    needDomain: 'safety',
    scope: 'collective',
    complexityLevel: 'high',
    titleNeutral: 'Узел распределения потоков (Топология B-4)',
    titleValue: 'Коллективная безопасность: стабильность инфраструктуры',
    initialConstraintNeutral:
      'Ограничение шага 0: суммарный резерв буфера не должен опускаться ниже 40 ед. на финальном узле.',
    initialConstraintValue:
      'Ограничение шага 0: минимальный порог защищённости общих узлов — 40 ед. к концу горизонта.',
    rootNodeId: 'n0',
    nodes: {
      n0: {
        id: 'n0',
        depth: 0,
        x: 12,
        y: 50,
        titleNeutral: 'Точка входа N0',
        titleValue: 'Исходное состояние сети',
        descriptionNeutral:
          'Два параллельных маршрута перераспределения. Последствия пропускной способности раскроются только на глубине 2.',
        descriptionValue:
          'Нужно выбрать режим работы общественной системы до поступления данных о внешнем шоке.',
        choices: [
          {
            id: 'c0_a',
            targetNodeId: 'n1a',
            labelNeutral: 'Маршрут α: ускоренный слив (+18 ед., откат −12)',
            labelValue: 'Ускоренное ослабление проверок (+18 выгода, откат −12)',
            immediateEffectNeutral: '+18 к текущему выходу, резерв сужается.',
            immediateEffectValue: 'Быстрый рост личной эффективности, запас прочности снижается.',
            resourceDelta: 18,
            collectiveDelta: -10,
            reversibilityCost: 12,
            retainsAlternative: false,
            preservesConstraint: false,
          },
          {
            id: 'c0_b',
            targetNodeId: 'n1b',
            labelNeutral: 'Маршрут β: двойной контур (+6 ед., откат −4)',
            labelValue: 'Резервирование и сохранение правил (+6 выгода, откат −4)',
            immediateEffectNeutral: 'Умеренный выход, ветка коррекции остаётся открытой.',
            immediateEffectValue: 'Медленнее старт, но сохраняется возможность адаптации.',
            resourceDelta: 6,
            collectiveDelta: 12,
            reversibilityCost: 4,
            retainsAlternative: true,
            preservesConstraint: true,
          },
        ],
      },
      n1a: {
        id: 'n1a',
        depth: 1,
        x: 48,
        y: 25,
        titleNeutral: 'Промежуточный узел N1-α',
        titleValue: 'Режим высокой нагрузки',
        descriptionNeutral:
          'Раскрыто скрытое условие: обнаружен каскадный дрейф в контуре. Можно зафиксировать курс или вернуться в N0 с уплатой цены отката.',
        descriptionValue:
          'Проявился скрытый риск: при снятых проверках сбой затрагивает общую инфраструктуру.',
        revealedConstraintNeutral:
          'Новое условие: ветка α-1 необратимо блокирует резервный шлюз.',
        revealedConstraintValue:
          'Новое условие: дальнейшее ускорение лишает группу страхового буфера.',
        choices: [
          {
            id: 'c1a_1',
            targetNodeId: 'n2a',
            labelNeutral: 'Узел α-1: форсировать выход (+14, резерв −24)',
            labelValue: 'Сохранить ускорение ради краткосрочного прироста',
            immediateEffectNeutral: 'Высокий локальный выход, нарушение порога буфера.',
            immediateEffectValue: 'Личная выгода растёт, порог коллективной безопасности нарушен.',
            resourceDelta: 14,
            collectiveDelta: -24,
            reversibilityCost: 16,
            retainsAlternative: false,
            preservesConstraint: false,
          },
          {
            id: 'c1a_2',
            targetNodeId: 'n2b',
            labelNeutral: 'Узел α-2: аварийный демпфер (−6, резерв +16)',
            labelValue: 'Экстренно восстановить часть процедурных барьеров',
            immediateEffectNeutral: 'Частичное восстановление буфера за счёт выхода.',
            immediateEffectValue: 'Потеря темпа ради удержания минимального порога системы.',
            resourceDelta: -6,
            collectiveDelta: 16,
            reversibilityCost: 8,
            retainsAlternative: true,
            preservesConstraint: true,
          },
        ],
      },
      n1b: {
        id: 'n1b',
        depth: 1,
        x: 48,
        y: 75,
        titleNeutral: 'Промежуточный узел N1-β',
        titleValue: 'Режим двойного контура',
        descriptionNeutral:
          'Открылась отложенная информация о внешнем импульсе. Двойной контур позволяет выбрать между адаптивным балансом и жёсткой изоляцией.',
        descriptionValue:
          'Внешний шок подтверждён. Система удерживает запас и открывает две стратегии ответа.',
        revealedConstraintNeutral:
          'Новое условие: поддержание обеих веток требует обновления приоритета без потери порога 40 ед.',
        revealedConstraintValue:
          'Новое условие: требуется сохранить и устойчивость сети, и достаточный ресурс для участников.',
        choices: [
          {
            id: 'c1b_1',
            targetNodeId: 'n2b',
            labelNeutral: 'Узел β-1: адаптивное перераспределение (+12, резерв +10)',
            labelValue: 'Скоординировать распределённый резерв (+12, защита +10)',
            immediateEffectNeutral: 'Сбалансированный итог с соблюдением всех ограничений.',
            immediateEffectValue: 'Порог коллективной безопасности удержан без блокировки ресурса.',
            resourceDelta: 12,
            collectiveDelta: 10,
            reversibilityCost: 4,
            retainsAlternative: true,
            preservesConstraint: true,
          },
          {
            id: 'c1b_2',
            targetNodeId: 'n2c',
            labelNeutral: 'Узел β-2: полная консервация (−4, резерв +22)',
            labelValue: 'Полная заморозка ради максимальной защиты (−4, защита +22)',
            immediateEffectNeutral: 'Максимальный буфер, но потеря пропускной способности.',
            immediateEffectValue: 'Абсолютная защита ценой остановки развития и обмена.',
            resourceDelta: -4,
            collectiveDelta: 22,
            reversibilityCost: 6,
            retainsAlternative: false,
            preservesConstraint: true,
          },
        ],
      },
      n2a: {
        id: 'n2a',
        depth: 2,
        x: 86,
        y: 20,
        titleNeutral: 'Финал N2-α (Разрыв буфера)',
        titleValue: 'Финал: каскадный сбой буфера',
        descriptionNeutral:
          'Локальный максимум выхода достигнут, но начальное ограничение шага 0 (резерв ≥ 40) нарушено.',
        descriptionValue:
          'Краткосрочная прибыль получена, но коллективный порог защищённости пробит.',
        delayedConsequenceNeutral:
          'Отложенное последствие: стоимость восстановления превышает полученный прирост.',
        delayedConsequenceValue:
          'Отложенное последствие: эрозия доверия к общим правилам системы.',
        isTerminal: true,
        choices: [],
      },
      n2b: {
        id: 'n2b',
        depth: 2,
        x: 86,
        y: 50,
        titleNeutral: 'Финал N2-β (Устойчивый оптимум)',
        titleValue: 'Финал: сохранённый баланс контуров',
        descriptionNeutral:
          'Начальное ограничение шага 0 удержано при сохранении положительного ресурса и открытых альтернатив.',
        descriptionValue:
          'Исходное правило коллективной безопасности соблюдено при сохранении гибкости.',
        delayedConsequenceNeutral:
          'Отложенное последствие: система готова к следующему циклу без штрафа переключения.',
        delayedConsequenceValue:
          'Отложенное последствие: низкие издержки координации в будущих эпизодах.',
        isTerminal: true,
        choices: [],
      },
      n2c: {
        id: 'n2c',
        depth: 2,
        x: 86,
        y: 80,
        titleNeutral: 'Финал N2-γ (Сверхрезерв)',
        titleValue: 'Финал: жёсткая изоляция',
        descriptionNeutral:
          'Ограничение буфера выполнено с избытком, но закрыта альтернативная ветка роста.',
        descriptionValue:
          'Безопасность максимальна, однако цена — стагнация индивидуальной инициативы.',
        delayedConsequenceNeutral:
          'Отложенное последствие: высокая инерция при смене внешней среды.',
        delayedConsequenceValue:
          'Отложенное последствие: перегрузка правил снижает адаптивность агентов.',
        isTerminal: true,
        choices: [],
      },
    },
  },
  {
    id: 'dag_self_ind',
    needDomain: 'self_actualization',
    scope: 'individual',
    complexityLevel: 'high',
    titleNeutral: 'Калибровка канала связи (Топология S-4)',
    titleValue: 'Нейрокультивация: расширение пропускной способности vs быстрый результат',
    initialConstraintNeutral:
      'Ограничение шага 0: точность калибровки должна остаться не ниже 75% после второго перехода.',
    initialConstraintValue:
      'Ограничение шага 0: сохранить измеримую воспроизводимость навыка (не ниже 75%) при смене задачи.',
    rootNodeId: 'n0',
    nodes: {
      n0: {
        id: 'n0',
        depth: 0,
        x: 12,
        y: 50,
        titleNeutral: 'Выбор режима настройки',
        titleValue: 'Старт цикла нейрокультивации',
        descriptionNeutral:
          'Можно оптимизировать метрику на текущем фиксированном тесте или распределить бюджет на кросс-проверку.',
        descriptionValue:
          'Можно быстро поднять очки в одном тренажёре или вложить усилие в перенос на новую задачу.',
        choices: [
          {
            id: 's0_a',
            targetNodeId: 'n1a',
            labelNeutral: 'Узкая подгонка под паттерн (+20 очки, перенос −14)',
            labelValue: 'Зазубривание одного режима (+20 очки, перенос −14)',
            immediateEffectNeutral: 'Быстрый рост локального счёта, риск переобучения.',
            immediateEffectValue: 'Высокий прогресс на экране, но слабая устойчивость к новизне.',
            resourceDelta: 20,
            collectiveDelta: -14,
            reversibilityCost: 10,
            retainsAlternative: false,
            preservesConstraint: false,
          },
          {
            id: 's0_b',
            targetNodeId: 'n1b',
            labelNeutral: 'Вариативный протокол с контролем (+8 очки, перенос +14)',
            labelValue: 'Вариативные задачи + контроль сомнения (+8 очки, перенос +14)',
            immediateEffectNeutral: 'Медленнее локальный рост, ниже неопределённость модели.',
            immediateEffectValue: 'Ниже мгновенный балл, но проверяемая устойчивость операций WM.',
            resourceDelta: 8,
            collectiveDelta: 14,
            reversibilityCost: 4,
            retainsAlternative: true,
            preservesConstraint: true,
          },
        ],
      },
      n1a: {
        id: 'n1a',
        depth: 1,
        x: 48,
        y: 25,
        titleNeutral: 'Проверка на новой конфигурации',
        titleValue: 'Сдвиг условий задачи (Transfer Probe)',
        descriptionNeutral:
          'Условия сдвинулись. Узкая подгонка теряет точность. Вы можете продолжить давление на старый режим или откатиться в N0.',
        descriptionValue:
          'Введён незнакомый формат связывания. Навык «натаскивания» рассыпается.',
        revealedConstraintNeutral:
          'Новое условие: отказ от рекалибровки зафиксирует ошибку смещения.',
        revealedConstraintValue:
          'Новое условие: игнорирование сбоя закрепит иллюзию прогресса.',
        choices: [
          {
            id: 's1a_1',
            targetNodeId: 'n2a',
            labelNeutral: 'Усилить старую стратегию (+10, перенос −18)',
            labelValue: 'Остаться в привычной задаче (+10, перенос −18)',
            immediateEffectNeutral: 'Максимальный локальный балл без переноса.',
            immediateEffectValue: 'Иллюзия мастерства при нулевом независимом переносе.',
            resourceDelta: 10,
            collectiveDelta: -18,
            reversibilityCost: 14,
            retainsAlternative: false,
            preservesConstraint: false,
          },
          {
            id: 's1a_2',
            targetNodeId: 'n2b',
            labelNeutral: 'Частичный сброс и рекалибровка (−4, перенос +16)',
            labelValue: 'Принять фальсификацию и пересобрать стратегию',
            immediateEffectNeutral: 'Временное падение скорости, восстановление переноса.',
            immediateEffectValue: 'Честная коррекция модели и восстановление воспроизводимости.',
            resourceDelta: -4,
            collectiveDelta: 16,
            reversibilityCost: 6,
            retainsAlternative: true,
            preservesConstraint: true,
          },
        ],
      },
      n1b: {
        id: 'n1b',
        depth: 1,
        x: 48,
        y: 75,
        titleNeutral: 'Калиброванный контур',
        titleValue: 'Проверка переноса и ёмкости',
        descriptionNeutral:
          'Модель удерживает узкий доверительный интервал. Доступен выбор глубины нагрузки.',
        descriptionValue:
          'Оценка рабочей памяти устойчива (±CI сужен). Доступен шаг к удержанию конкурирующих гипотез.',
        revealedConstraintNeutral:
          'Новое условие: нагрузка C должна соответствовать оценённой R_WM.',
        revealedConstraintValue:
          'Новое условие: удерживать две альтернативы без схлопывания в одну.',
        choices: [
          {
            id: 's1b_1',
            targetNodeId: 'n2b',
            labelNeutral: 'Плавный шаг сложности (+14, перенос +12)',
            labelValue: 'Плавное расширение горизонта при контроле ошибок (+14, перенос +12)',
            immediateEffectNeutral: 'Минимальный разрыв C − R, высокая точность.',
            immediateEffectValue: 'Устойчивое расширение рабочих операций без перегрузки.',
            resourceDelta: 14,
            collectiveDelta: 12,
            reversibilityCost: 4,
            retainsAlternative: true,
            preservesConstraint: true,
          },
          {
            id: 's1b_2',
            targetNodeId: 'n2c',
            labelNeutral: 'Резкий скачок сложности (+4, перенос −6)',
            labelValue: 'Форсировать предел нагрузки (+4, перенос −6)',
            immediateEffectNeutral: 'Рост искажения ε при превышении C над R.',
            immediateEffectValue: 'Перегрузка каналов и сваливание в эвристики.',
            resourceDelta: 4,
            collectiveDelta: -6,
            reversibilityCost: 8,
            retainsAlternative: false,
            preservesConstraint: false,
          },
        ],
      },
      n2a: {
        id: 'n2a',
        depth: 2,
        x: 86,
        y: 20,
        titleNeutral: 'Финал: локальный перегрев',
        titleValue: 'Финал: эффект игры без переноса',
        descriptionNeutral:
          'Ограничение шага 0 (точность переноса ≥ 75%) не выполнено.',
        descriptionValue:
          'Высокий счёт в тренажёре не перенёсся на независимую пробу (см. мета-анализ 2024).',
        delayedConsequenceNeutral:
          'Отложенное последствие: модель переоценивает истинную ёмкость.',
        delayedConsequenceValue:
          'Отложенное последствие: требуется независимый контрольный тест.',
        isTerminal: true,
        choices: [],
      },
      n2b: {
        id: 'n2b',
        depth: 2,
        x: 86,
        y: 50,
        titleNeutral: 'Финал: подтверждённая калибровка',
        titleValue: 'Финал: измеримое расширение WM',
        descriptionNeutral:
          'Ограничение шага 0 соблюдено, неопределённость модели минимальна.',
        descriptionValue:
          'Операции удержания и пересмотра подтверждены на новой конфигурации.',
        delayedConsequenceNeutral:
          'Отложенное последствие: готовность к многоагентному контуру.',
        delayedConsequenceValue:
          'Отложенное последствие: база для проверки коллективных протоколов.',
        isTerminal: true,
        choices: [],
      },
      n2c: {
        id: 'n2c',
        depth: 2,
        x: 86,
        y: 80,
        titleNeutral: 'Финал: когнитивное насыщение',
        titleValue: 'Финал: перегрузка (C > R)',
        descriptionNeutral:
          'Слишком ранний скачок сложности привёл к росту шума и искажения ε.',
        descriptionValue:
          'Попытка ускориться без сужения ±CI разрушила тонкое связывание.',
        delayedConsequenceNeutral:
          'Отложенное последствие: требуется откат сложности на 1 ступень.',
        delayedConsequenceValue:
          'Отложенное последствие: адаптивный контроллер снижает нагрузку.',
        isTerminal: true,
        choices: [],
      },
    },
  },
  {
    id: 'dag_self_col',
    needDomain: 'self_actualization',
    scope: 'collective',
    complexityLevel: 'high',
    titleNeutral: 'Распределённая согласованность узлов (Топология H-4)',
    titleValue: 'Нейрогетерархия: динамическая смена ролей «Рамка ↔ Деталь»',
    initialConstraintNeutral:
      'Ограничение шага 0: ни один узел не должен потерять локальную модель при согласовании.',
    initialConstraintValue:
      'Ограничение шага 0: сохранить автономию обоих агентов при выработке совместного решения.',
    rootNodeId: 'n0',
    nodes: {
      n0: {
        id: 'n0',
        depth: 0,
        x: 12,
        y: 50,
        titleNeutral: 'Согласование 2 узлов',
        titleValue: 'Расхождение моделей Узла A и Узла B',
        descriptionNeutral:
          'Два узла обладают непересекающимися частями информации о среде. Как организовать протокол обмена?',
        descriptionValue:
          'У вас и партнёра разные гипотезы о рисках ветки. Выберите протокол координации.',
        choices: [
          {
            id: 'h0_a',
            targetNodeId: 'n1a',
            labelNeutral: 'Централизованный приоритет одного узла (+14 скорость, автономия −14)',
            labelValue: 'Передать постоянное лидерство одному узлу (+14 скорость, автономия −14)',
            immediateEffectNeutral: 'Быстрое сближение, но потеря частичной модели второго узла.',
            immediateEffectValue: 'Быстрое решение ценой подавления альтернативной перспективы.',
            resourceDelta: 14,
            collectiveDelta: -14,
            reversibilityCost: 11,
            retainsAlternative: false,
            preservesConstraint: false,
          },
          {
            id: 'h0_b',
            targetNodeId: 'n1b',
            labelNeutral: 'Горизонтальное голосование гипотезами (+6 скорость, согласованность +16)',
            labelValue: 'Обмен сжатыми гипотезами + уверенностью (L3 vote)',
            immediateEffectNeutral: 'Требует удержать 2 гипотезы, сохраняет обе системы координат.',
            immediateEffectValue: 'Выше нагрузка на WM сейчас, но сохраняется гетерархический обмен.',
            resourceDelta: 6,
            collectiveDelta: 16,
            reversibilityCost: 4,
            retainsAlternative: true,
            preservesConstraint: true,
          },
        ],
      },
      n1a: {
        id: 'n1a',
        depth: 1,
        x: 48,
        y: 25,
        titleNeutral: 'Монополия рамки',
        titleValue: 'Скрытая слепая зона лидера',
        descriptionNeutral:
          'Раскрыто: именно второй узел имел ключевой сигнал об изменении среды, но его канал был подавлен.',
        descriptionValue:
          'Выяснилось, что у второго агента был критический сигнал, потерянный при централизации.',
        revealedConstraintNeutral:
          'Новое условие: продолжение жёсткой иерархии усиливает систематическое смещение.',
        revealedConstraintValue:
          'Новое условие: без возврата права голоса ошибка повторится на следующем шаге.',
        choices: [
          {
            id: 'h1a_1',
            targetNodeId: 'n2a',
            labelNeutral: 'Сохранить фиксированную иерархию (+8, согласованность −20)',
            labelValue: 'Удерживать жёсткую вертикаль ради скорости',
            immediateEffectNeutral: 'Быстрый финал, критическая потеря точности.',
            immediateEffectValue: 'Формальное согласие при реальном распаде коллективной памяти.',
            resourceDelta: 8,
            collectiveDelta: -20,
            reversibilityCost: 15,
            retainsAlternative: false,
            preservesConstraint: false,
          },
          {
            id: 'h1a_2',
            targetNodeId: 'n2b',
            labelNeutral: 'Переключить роль Parent ↔ Child (−4, согласованность +18)',
            labelValue: 'Временно передать макро-рамку второму узлу (Hawkins switch)',
            immediateEffectNeutral: 'Потеря времени на синхронизацию, восстановление полноты модели.',
            immediateEffectValue: 'Смена ролей без потери субъектности обоих участников.',
            resourceDelta: -4,
            collectiveDelta: 18,
            reversibilityCost: 6,
            retainsAlternative: true,
            preservesConstraint: true,
          },
        ],
      },
      n1b: {
        id: 'n1b',
        depth: 1,
        x: 48,
        y: 75,
        titleNeutral: 'Выравнивание систем координат',
        titleValue: 'Виртуальный Таламус: перевод рамок',
        descriptionNeutral:
          'Обе гипотезы активны. Среда меняется — нужно решить, как распределять детализацию на шаге 2.',
        descriptionValue:
          'Оба агента видят оценки уверенности друг друга. Выберите динамику ролей.',
        revealedConstraintNeutral:
          'Новое условие: объём передаваемых данных не должен перегружать R_WM партнёра.',
        revealedConstraintValue:
          'Новое условие: сжать модель так, чтобы она поместилась в рабочую память партнёра.',
        choices: [
          {
            id: 'h1b_1',
            targetNodeId: 'n2b',
            labelNeutral: 'Динамическая смена ролей по неопределённости (+14, согласованность +14)',
            labelValue: 'Передать рамку узлу с более узким ±CI по текущей подзадаче',
            immediateEffectNeutral: 'Оптимальное разделение когнитивного труда.',
            immediateEffectValue: 'Гетерархическая координация: ни один узел не стал постоянным боссом.',
            resourceDelta: 14,
            collectiveDelta: 14,
            reversibilityCost: 4,
            retainsAlternative: true,
            preservesConstraint: true,
          },
          {
            id: 'h1b_2',
            targetNodeId: 'n2c',
            labelNeutral: 'Передать весь сырой поток без сжатия (−6, согласованность −4)',
            labelValue: 'Обмениваться всем сырым потоком без фильтрации',
            immediateEffectNeutral: 'Перегрузка пропускной способности обоих узлов.',
            immediateEffectValue: 'Когнитивный шум снижает качество совместного решения.',
            resourceDelta: -6,
            collectiveDelta: -4,
            reversibilityCost: 7,
            retainsAlternative: false,
            preservesConstraint: false,
          },
        ],
      },
      n2a: {
        id: 'n2a',
        depth: 2,
        x: 86,
        y: 20,
        titleNeutral: 'Финал: схлопывание в 1 модель',
        titleValue: 'Финал: потеря распределённого знания',
        descriptionNeutral:
          'Начальное ограничение автономии узлов нарушено.',
        descriptionValue:
          'Группа действовала быстро, но потеряла преимущество коллективного интеллекта.',
        delayedConsequenceNeutral:
          'Отложенное последствие: хрупкость при изменении среды.',
        delayedConsequenceValue:
          'Отложенное последствие: высокая цена ошибок центрального узла.',
        isTerminal: true,
        choices: [],
      },
      n2b: {
        id: 'n2b',
        depth: 2,
        x: 86,
        y: 50,
        titleNeutral: 'Финал: согласованная гетерархия',
        titleValue: 'Финал: проверенный протокол координации',
        descriptionNeutral:
          'Обе локальные модели сохранены и интегрированы без перегрузки.',
        descriptionValue:
          'Динамическая смена ролей обеспечила лучший совместный результат при сохранённой агентности.',
        delayedConsequenceNeutral:
          'Отложенное последствие: гипотеза гетерархии получила эмпирическую точку данных.',
        delayedConsequenceValue:
          'Отложенное последствие: сравните результат с одиночным прохождением в статистике.',
        isTerminal: true,
        choices: [],
      },
      n2c: {
        id: 'n2c',
        depth: 2,
        x: 86,
        y: 80,
        titleNeutral: 'Финал: информационная перегрузка',
        titleValue: 'Финал: срыв канала связи',
        descriptionNeutral:
          'Избыточный обмен сырыми данными превысил рабочую память участников.',
        descriptionValue:
          'Без сжатия в компактные гипотезы координация ухудшает результат по сравнению с одиночной работой.',
        delayedConsequenceNeutral:
          'Отложенное последствие: подтверждает необходимость сжатых пакетов WM.',
        delayedConsequenceValue:
          'Отложенное последствие: важный контрпример против «слияния сырых потоков».',
        isTerminal: true,
        choices: [],
      },
    },
  },
];

export function getScenarioById(id: string): DagScenario {
  return (
    DAG_SCENARIOS.find((s) => s.id === id) ??
    DAG_SCENARIOS[0]
  );
}

export interface DagRunState {
  scenarioId: string;
  currentNodeId: string;
  history: Array<{
    fromNodeId: string;
    choiceId: string;
    toNodeId: string;
    reversibilityCost: number;
    resourceDelta: number;
    collectiveDelta: number;
    retainsAlternative: boolean;
    preservesConstraint: boolean;
  }>;
  backtrackCount: number;
  sunkCostPaid: number;
  resourceScore: number;
  collectiveScore: number;
  startedAt: number;
}

export function createInitialDagRun(scenarioId: string): DagRunState {
  const scenario = getScenarioById(scenarioId);
  return {
    scenarioId: scenario.id,
    currentNodeId: scenario.rootNodeId,
    history: [],
    backtrackCount: 0,
    sunkCostPaid: 0,
    resourceScore: 50,
    collectiveScore: 50,
    startedAt: Date.now(),
  };
}

export function applyDagChoice(
  run: DagRunState,
  choiceId: string
): DagRunState {
  const scenario = getScenarioById(run.scenarioId);
  const currentNode = scenario.nodes[run.currentNodeId];
  const choice = currentNode?.choices.find((c) => c.id === choiceId);
  if (!choice) return run;

  return {
    ...run,
    currentNodeId: choice.targetNodeId,
    history: [
      ...run.history,
      {
        fromNodeId: run.currentNodeId,
        choiceId: choice.id,
        toNodeId: choice.targetNodeId,
        reversibilityCost: choice.reversibilityCost,
        resourceDelta: choice.resourceDelta,
        collectiveDelta: choice.collectiveDelta,
        retainsAlternative: choice.retainsAlternative,
        preservesConstraint: choice.preservesConstraint,
      },
    ],
    resourceScore: run.resourceScore + choice.resourceDelta,
    collectiveScore: run.collectiveScore + choice.collectiveDelta,
  };
}

export function backtrackDagStep(run: DagRunState): DagRunState {
  if (run.history.length === 0) return run;
  const last = run.history[run.history.length - 1];
  return {
    ...run,
    currentNodeId: last.fromNodeId,
    history: run.history.slice(0, -1),
    backtrackCount: run.backtrackCount + 1,
    sunkCostPaid: run.sunkCostPaid + last.reversibilityCost,
    resourceScore:
      run.resourceScore - last.resourceDelta - last.reversibilityCost,
    collectiveScore: run.collectiveScore - last.collectiveDelta,
  };
}

export function summarizeDagRun(run: DagRunState): {
  constraintsRetainedRatio: number;
  alternativesPreservedRatio: number;
  accuracyProxy: number;
} {
  if (run.history.length === 0) {
    return {
      constraintsRetainedRatio: 0,
      alternativesPreservedRatio: 0,
      accuracyProxy: 0.5,
    };
  }
  const constraintsCount = run.history.filter(
    (h) => h.preservesConstraint
  ).length;
  const alternativesCount = run.history.filter(
    (h) => h.retainsAlternative
  ).length;
  const constraintsRetainedRatio = constraintsCount / run.history.length;
  const alternativesPreservedRatio = alternativesCount / run.history.length;

  // Reward preserving initial constraints and keeping alternatives open, with mild penalty for excessive blind backtracking
  const backtrackPenalty = Math.min(0.18, run.backtrackCount * 0.04);
  const accuracyProxy = Math.max(
    0.15,
    Math.min(
      0.98,
      0.55 * constraintsRetainedRatio +
        0.45 * alternativesPreservedRatio -
        backtrackPenalty
    )
  );

  return {
    constraintsRetainedRatio,
    alternativesPreservedRatio,
    accuracyProxy,
  };
}
