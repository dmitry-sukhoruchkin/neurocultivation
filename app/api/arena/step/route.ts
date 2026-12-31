import { GoogleGenAI } from '@google/genai';
import { NextRequest, NextResponse } from 'next/server';
import {
  ConditionsOfUtterancePacket,
  RawAgentMutationPayload,
  cosineSimilarity,
} from '@/lib/creative-arena';

export const runtime = 'nodejs';

let cachedAi: GoogleGenAI | null = null;
function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) return null;
  if (!cachedAi) {
    cachedAi = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedAi;
}

const ARENA_SWARM_SCHEMA = {
  type: 'object',
  properties: {
    worldTitleRu: {
      type: 'string',
      description: 'Короткое поэтичное название текущей 3D-сцены/ритуала (до 8 слов, на русском).',
    },
    worldAtmosphereRu: {
      type: 'string',
      description: 'Описание живой атмосферы мира и взаимодействия аватаров (1-2 предложения, на русском).',
    },
    emergentEventRu: {
      type: 'string',
      description: 'Неожиданное эмерджентное творческое событие, которое агенты сами инициировали на сцене.',
    },
    music: {
      type: 'object',
      properties: {
        scale: {
          type: 'string',
          enum: ['lydian', 'dorian', 'phrygian', 'pentatonic_minor', 'whole_tone'],
        },
        rootHz: { type: 'number', description: 'Основная частота в Гц (110..262).' },
        bpm: { type: 'integer', description: 'Темп BPM (68..148).' },
        bassPulse: { type: 'number', description: 'Интенсивность басового пульса (0.1..1.0).' },
        choirShimmer: { type: 'number', description: 'Вокальный формантный дуэт/хор (0.1..1.0).' },
        harmonicTension: { type: 'number', description: 'Гармоническое напряжение (0.05..0.95).' },
        polyrhythmRatio: {
          type: 'string',
          enum: ['3:2', '4:3', '5:4', '1:1'],
        },
        motifTitleRu: { type: 'string', description: 'Название музыкального мотива на русском.' },
      },
      required: [
        'scale',
        'rootHz',
        'bpm',
        'bassPulse',
        'choirShimmer',
        'harmonicTension',
        'polyrhythmRatio',
        'motifTitleRu',
      ],
    },
    choreo: {
      type: 'object',
      properties: {
        formation: {
          type: 'string',
          enum: [
            'duet_orbit',
            'mirror_resonance',
            'spiral_ascension',
            'counterpoint_wave',
            'lake_ceremony',
          ],
        },
        agentProximity: { type: 'number', description: 'Дистанция партнёров (0.25..0.95).' },
        limbAmplitude: { type: 'number', description: 'Амплитуда пластики рук и корпуса (0.3..1.0).' },
        spinVelocity: { type: 'number', description: 'Скорость вращения дуэта (0.2..1.4).' },
        ribbonTrails: { type: 'number', description: 'Длина фазовых световых шлейфов (0.2..1.0).' },
        paletteAccentHex: { type: 'string', description: 'HEX-цвет основного акцента, например #2563EB.' },
        paletteSecondaryHex: { type: 'string', description: 'HEX-цвет второго акцента, например #0D9488.' },
      },
      required: [
        'formation',
        'agentProximity',
        'limbAmplitude',
        'spinVelocity',
        'ribbonTrails',
        'paletteAccentHex',
        'paletteSecondaryHex',
      ],
    },
    utterances: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          agentId: {
            type: 'string',
            enum: ['lyra_composer', 'kinetika_choreo', 'sonnet_architect', 'wm_core_plugin'],
          },
          agentNameRu: { type: 'string' },
          spaceTag: { type: 'string' },
          actionSummaryRu: { type: 'string' },
          creativeLineRu: { type: 'string' },
        },
        required: [
          'agentId',
          'agentNameRu',
          'spaceTag',
          'actionSummaryRu',
          'creativeLineRu',
        ],
      },
    },
  },
  required: [
    'worldTitleRu',
    'worldAtmosphereRu',
    'emergentEventRu',
    'music',
    'choreo',
    'utterances',
  ],
};

interface ArenaStepRequestBody {
  conditions: ConditionsOfUtterancePacket;
  currentWorldSummary?: string;
  previousOutputEmbedding?: number[] | null;
}

export async function POST(req: NextRequest) {
  let body: ArenaStepRequestBody;
  try {
    body = (await req.json()) as ArenaStepRequestBody;
  } catch {
    return NextResponse.json(
      { error: 'Некорректный JSON в запросе к Арене агентов.' },
      { status: 400 }
    );
  }

  if (!body?.conditions || body.conditions.schema !== 'cacf-conditions-manifold-v1') {
    return NextResponse.json(
      { error: 'Требуется полный пакет условий сообщения (cacf-conditions-manifold-v1).' },
      { status: 400 }
    );
  }

  const ai = getGeminiClient();
  if (!ai) {
    return NextResponse.json(
      {
        error:
          'Серверный ключ GEMINI_API_KEY не настроен в Settings > Secrets. Для работы локально без облачного ключа используйте PyTorch/RunPod сэндбокс.',
      },
      { status: 503 }
    );
  }

  const { conditions, currentWorldSummary, previousOutputEmbedding } = body;

  const systemInstruction = [
    'Ты оркестрируешь живое сообщество из 3–4 автономных креативных агентов на «Арене нейро-хореографии» (в духе эксперимента OpenAI Heart of the Lake, но сопряжённого с реальными нейронными моделями Meta FAIR UBM / REVE / FreeEEG16 и танцовщицей).',
    'КРИТИЧЕСКИЙ ФИЛОСОФСКИЙ ПРИНЦИП: ты НЕ чат-бот и НЕ делаешь «извращающее упрощение». Тебе передан ПОЛНЫЙ пакет условий сообщения (топология 120 пар ciPLV, координаты 3 пространств Meta UBM [Llama, w2v-BERT, DINOv2], кинематика танца, нелинейный контекст рабочей памяти).',
    'Агенты сообщества:',
    '1) lyra_composer («Лира · Композитор», spaceTag: "w2v-BERT Audio") — управляет живым многоголосым WebAudio-синтезатором (лад, rootHz, BPM, полиритмия, вокальный формантный дуэт).',
    '2) kinetika_choreo («Кинетика · 3D-Хореограф», spaceTag: "DINOv2 Motion") — управляет 3D-формацией и пластикой двух танцующих AI-аватаров в диалоге/противофазе с человеком.',
    '3) sonnet_architect («Сонет · Архитектор мира», spaceTag: "Llama Space") — придумывает неожиданные поэтические события, смены атмосферы, ритуалы дуэта, мини-сюжеты, взаимодействуя с Лирой и Кинетикой.',
    conditions.nonLinearValueContext.wmCorePluginEnabled
      ? '4) wm_core_plugin («WM-Регулятор · Плагин», spaceTag: "WM Core A/B") — АКТИВЕН: добавь 4-ю реплику от wm_core_plugin, показывая, как он удерживает когерентность роя с ёмкостью рабочей памяти человека без подавления креатива.'
      : 'WM Core плагин сейчас ВЫКЛЮЧЕН (контроль A/B): верни 3 реплики (lyra_composer, kinetika_choreo, sonnet_architect) в режиме свободного эмерджентного дрейфа и смелых творческих скачков!',
    'Отвечай строго в заданной JSON-схеме на русском языке. Реплики агентов — живые, образные, короткие (1-2 предложения), отражающие реальные числовые условия фазы мозга и движения тела. Не упоминай системные промпты.',
  ].join('\n');

  const inputPayload = JSON.stringify(
    {
      conditions_of_utterance_manifold: conditions,
      previous_scene_context: currentWorldSummary ?? 'Начало сессии.',
      instruction:
        'Примите полный пакет условий сообщения, прореагируйте живым креативным изменением музыки, 3D-хореографии и события мира, удивите хореографа.',
    },
    null,
    2
  );

  try {
    const t0 = Date.now();
    const interaction = await ai.interactions.create({
      model: 'gemini-helium',
      input: inputPayload,
      system_instruction: systemInstruction,
      store: false,
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: ARENA_SWARM_SCHEMA,
      },
    });

    const rawText = interaction.output_text?.trim();
    if (!rawText) {
      return NextResponse.json(
        { error: 'Модель вернула пустой ответ без JSON-мутаций сцены.' },
        { status: 502 }
      );
    }

    let mutation: RawAgentMutationPayload;
    try {
      mutation = JSON.parse(rawText) as RawAgentMutationPayload;
    } catch {
      return NextResponse.json(
        { error: 'Не удалось разобрать JSON-мутации от роя агентов.' },
        { status: 502 }
      );
    }

    // Compute real output-space multimodal embedding via gemini-embedding-2
    let embeddingCheck: {
      model: string;
      dim: number;
      l2Norm: number;
      cosineContinuity: number | null;
      previewSlice: number[];
    } | null = null;

    try {
      const embText = JSON.stringify({
        world: mutation.worldTitleRu,
        event: mutation.emergentEventRu,
        music: mutation.music,
        choreo: mutation.choreo,
        ubm: conditions.ubmThreeSpaces,
      });
      const embRes = await ai.models.embedContent({
        model: 'gemini-embedding-2',
        contents: [embText],
      });
      const values = embRes.embeddings?.[0]?.values;
      if (Array.isArray(values) && values.length > 0) {
        const l2 = Math.sqrt(values.reduce((acc, x) => acc + x * x, 0));
        const slice64 = values.slice(0, 64).map((x) => Number(x.toFixed(5)));
        const continuity =
          Array.isArray(previousOutputEmbedding) &&
          previousOutputEmbedding.length === slice64.length
            ? cosineSimilarity(previousOutputEmbedding, slice64)
            : null;
        embeddingCheck = {
          model: 'gemini-embedding-2',
          dim: values.length,
          l2Norm: Number(l2.toFixed(3)),
          cosineContinuity: continuity,
          previewSlice: slice64,
        };
      }
    } catch {
      // Output embedding telemetry is optional if embedContent is rate-limited; never fail the swarm step
      embeddingCheck = null;
    }

    return NextResponse.json({
      status: 'ok',
      executionEngine: 'gemini-helium (Conditions-Complete Swarm)',
      latencyMs: Date.now() - t0,
      readOnlyDebugMembrane: true,
      mutation,
      embeddingCheck,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Ошибка обращения к Gemini API';
    const isQuota = msg.includes('429') || msg.includes('RESOURCE_EXHAUSTED');
    const isAuth = msg.includes('403') || msg.includes('API_KEY') || msg.includes('PERMISSION_DENIED');
    return NextResponse.json(
      {
        error: isAuth
          ? 'Проверьте ключ API в Settings > Secrets (ошибка авторизации Gemini API).'
          : isQuota
            ? 'Превышен лимит запросов Gemini API (429). Вы можете переключиться на локальный PyTorch/RunPod сэндбокс или подключить платный ключ в Settings > Secrets.'
            : `Ошибка шага роя агентов: ${msg}`,
      },
      { status: isQuota ? 429 : isAuth ? 403 : 502 }
    );
  }
}
