import { createSeededRng, classifyResponseError } from './wm-estimator';
import { ErrorCategory, TaskFamily } from './wm-types';

export const SYMBOL_POOL = ['A', 'K', 'M', 'R', 'T', 'V', 'X', 'Z', 'E', 'N'];
export const SLOT_LABELS = ['Слот 1', 'Слот 2', 'Слот 3', 'Слот 4'];

export interface MaintenanceTrial {
  family: 'maintenance';
  seed: number;
  difficulty: number;
  gridSize: number; // 4x4 grid (16 cells)
  targets: number[]; // indices in 0..15 to remember in order
  encodeMs: number;
  delayMs: number;
}

export interface UpdatingStep {
  slotIndex: number;
  operation: 'write' | 'clear';
  newSymbol: string; // empty string if clear
}

export interface UpdatingTrial {
  family: 'updating';
  seed: number;
  difficulty: number;
  initialSlots: string[]; // 3 or 4 slots
  updates: UpdatingStep[]; // 1..3 selective updates
  finalSlots: string[];
  probeSlotIndex: number;
  wasProbeUpdated: boolean;
  options: string[];
}

export interface Binding2DCell {
  chunk: number; // 0 or 1 (2 chunks: A / B)
  rank: number; // 0..2 (position within chunk)
  symbol: string;
}

export interface Binding2DTrial {
  family: 'binding2d';
  seed: number;
  difficulty: number;
  ranksPerChunk: number; // 2 or 3
  cells: Binding2DCell[];
  probeChunk: number;
  probeRank: number;
  expectedSymbol: string;
  options: string[];
}

export interface InterferenceTrial {
  family: 'interference';
  seed: number;
  difficulty: number;
  memoryTargets: string[]; // 2..4 symbols in order
  distractorPrompt: string;
  distractorAnswer: number;
  distractorOptions: number[];
  probeIndex: number; // 0-based position in sequence
  expectedSymbol: string;
  recallOptions: string[];
}

export type ActiveTaskTrial =
  | MaintenanceTrial
  | UpdatingTrial
  | Binding2DTrial
  | InterferenceTrial;

export interface TaskEvaluationResult {
  accuracy: number;
  errorCategory: ErrorCategory;
  hierarchicalError?: boolean;
  continuousError?: boolean;
  note: string;
}

function pickUnique<T>(pool: T[], count: number, rng: () => number): T[] {
  const copy = [...pool];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy.slice(0, count);
}

export function generateTaskTrial(
  family: TaskFamily,
  difficulty: number,
  seed: number
): ActiveTaskTrial {
  const rng = createSeededRng(seed);
  const diff = Math.max(1, Math.min(5, Math.round(difficulty)));

  if (family === 'maintenance') {
    const count = Math.min(6, 2 + diff); // 3..6 targets
    const allCells = Array.from({ length: 16 }, (_, i) => i);
    const targets = pickUnique(allCells, count, rng);
    return {
      family: 'maintenance',
      seed,
      difficulty: diff,
      gridSize: 4,
      targets,
      encodeMs: 1800 + count * 350,
      delayMs: 900 + diff * 250,
    };
  }

  if (family === 'updating') {
    const slotCount = diff >= 3 ? 4 : 3;
    const initialSlots = pickUnique(SYMBOL_POOL, slotCount, rng);
    const finalSlots = [...initialSlots];
    const updateCount = Math.min(3, Math.max(1, Math.ceil(diff / 2)));
    const updates: UpdatingStep[] = [];
    const updatedIndices = new Set<number>();

    for (let u = 0; u < updateCount; u++) {
      const slotIndex = Math.floor(rng() * slotCount);
      const usedNow = new Set(finalSlots.filter(Boolean));
      const candidates = SYMBOL_POOL.filter((s) => !usedNow.has(s));
      const newSymbol =
        candidates[Math.floor(rng() * candidates.length)] ?? 'Q';
      finalSlots[slotIndex] = newSymbol;
      updatedIndices.add(slotIndex);
      updates.push({
        slotIndex,
        operation: 'write',
        newSymbol,
      });
    }

    // Half the time probe an updated slot (write gate), half the time an untouched slot (erase specificity)
    const untouched = Array.from({ length: slotCount }, (_, i) => i).filter(
      (i) => !updatedIndices.has(i)
    );
    const probeUpdated = rng() < 0.55 || untouched.length === 0;
    const updatedList = Array.from(updatedIndices);
    const probeSlotIndex = probeUpdated
      ? updatedList[Math.floor(rng() * updatedList.length)]
      : untouched[Math.floor(rng() * untouched.length)];

    const expected = finalSlots[probeSlotIndex];
    const distractors = pickUnique(
      SYMBOL_POOL.filter((s) => s !== expected),
      5,
      rng
    );
    // Ensure initial value of probed slot or other slot values appear as diagnostic foils
    const foils = new Set<string>([expected]);
    const oldVal = initialSlots[probeSlotIndex];
    if (oldVal && oldVal !== expected) foils.add(oldVal);
    finalSlots.forEach((s) => {
      if (foils.size < 6 && s) foils.add(s);
    });
    distractors.forEach((d) => {
      if (foils.size < 6) foils.add(d);
    });
    const options = pickUnique(Array.from(foils), foils.size, rng);

    return {
      family: 'updating',
      seed,
      difficulty: diff,
      initialSlots,
      updates,
      finalSlots,
      probeSlotIndex,
      wasProbeUpdated: updatedIndices.has(probeSlotIndex),
      options,
    };
  }

  if (family === 'binding2d') {
    const ranksPerChunk = diff >= 3 ? 3 : 2;
    const total = 2 * ranksPerChunk;
    const symbols = pickUnique(SYMBOL_POOL, total, rng);
    const cells: Binding2DCell[] = [];
    for (let c = 0; c < 2; c++) {
      for (let r = 0; r < ranksPerChunk; r++) {
        cells.push({
          chunk: c,
          rank: r,
          symbol: symbols[c * ranksPerChunk + r],
        });
      }
    }
    const probeChunk = Math.floor(rng() * 2);
    const probeRank = Math.floor(rng() * ranksPerChunk);
    const expectedCell = cells.find(
      (x) => x.chunk === probeChunk && x.rank === probeRank
    )!;
    const extra = SYMBOL_POOL.filter((s) => !symbols.includes(s)).slice(0, 2);
    const options = pickUnique([...symbols, ...extra], Math.min(6, symbols.length + extra.length), rng);
    if (!options.includes(expectedCell.symbol)) {
      options[0] = expectedCell.symbol;
    }

    return {
      family: 'binding2d',
      seed,
      difficulty: diff,
      ranksPerChunk,
      cells,
      probeChunk,
      probeRank,
      expectedSymbol: expectedCell.symbol,
      options,
    };
  }

  // interference
  const len = Math.min(5, 2 + Math.ceil(diff * 0.6));
  const memoryTargets = pickUnique(SYMBOL_POOL, len, rng);
  const a = 4 + Math.floor(rng() * (6 + diff * 3));
  const b = 3 + Math.floor(rng() * (5 + diff * 2));
  const isAdd = rng() > 0.35;
  const distractorAnswer = isAdd ? a + b : Math.max(1, a - b);
  const distractorPrompt = isAdd ? `${a} + ${b} = ?` : `${a} − ${b} = ?`;
  const wrong1 = distractorAnswer + (rng() > 0.5 ? 2 : -2);
  const wrong2 = distractorAnswer + (rng() > 0.5 ? 1 : -1);
  const distractorOptions = pickUnique(
    Array.from(new Set([distractorAnswer, Math.max(1, wrong1), Math.max(1, wrong2), distractorAnswer + 3])).slice(0, 3),
    3,
    rng
  );
  if (!distractorOptions.includes(distractorAnswer)) {
    distractorOptions[0] = distractorAnswer;
  }

  const probeIndex = Math.floor(rng() * memoryTargets.length);
  const expectedSymbol = memoryTargets[probeIndex];
  const extras = pickUnique(
    SYMBOL_POOL.filter((s) => !memoryTargets.includes(s)),
    2,
    rng
  );
  const recallOptions = pickUnique([...memoryTargets, ...extras], Math.min(6, memoryTargets.length + extras.length), rng);
  if (!recallOptions.includes(expectedSymbol)) {
    recallOptions[0] = expectedSymbol;
  }

  return {
    family: 'interference',
    seed,
    difficulty: diff,
    memoryTargets,
    distractorPrompt,
    distractorAnswer,
    distractorOptions,
    probeIndex,
    expectedSymbol,
    recallOptions,
  };
}

export function evaluateMaintenanceResponse(
  trial: MaintenanceTrial,
  selectedIndices: number[]
): TaskEvaluationResult {
  if (selectedIndices.length === 0) {
    return {
      accuracy: 0,
      errorCategory: 'omission',
      note: 'Пропуск ответа (omission).',
    };
  }
  const targetSet = new Set(trial.targets);
  let exactHits = 0;
  let neighborHits = 0;

  selectedIndices.forEach((idx) => {
    if (targetSet.has(idx)) {
      exactHits++;
    } else {
      const r = Math.floor(idx / 4);
      const c = idx % 4;
      const isAdj = trial.targets.some((t) => {
        const tr = Math.floor(t / 4);
        const tc = t % 4;
        return Math.abs(tr - r) + Math.abs(tc - c) === 1;
      });
      if (isAdj) neighborHits++;
    }
  });

  const accuracy = exactHits / trial.targets.length;
  if (exactHits === trial.targets.length && selectedIndices.length === trial.targets.length) {
    return {
      accuracy: 1,
      errorCategory: 'exact',
      note: `Точное воспроизведение ${exactHits}/${trial.targets.length} позиций.`,
    };
  }
  if (neighborHits > 0) {
    return {
      accuracy,
      errorCategory: 'neighbor',
      note: `Точность ${exactHits}/${trial.targets.length}; зафиксировано смещение к соседним ячейкам (интерференция).`,
    };
  }
  return {
    accuracy,
    errorCategory: 'far',
    note: `Точность ${exactHits}/${trial.targets.length}; часть целей не удержана (write-gate miss).`,
  };
}

export function evaluateUpdatingResponse(
  trial: UpdatingTrial,
  selectedSymbol: string | null
): TaskEvaluationResult {
  const expected = trial.finalSlots[trial.probeSlotIndex];
  const otherSlots = trial.finalSlots.filter(
    (_, i) => i !== trial.probeSlotIndex
  );
  const oldSymbol = trial.initialSlots[trial.probeSlotIndex];

  const errorCategory = classifyResponseError({
    expectedValue: expected,
    observedValue: selectedSymbol,
    otherActiveValues: otherSlots,
    neighborValues: oldSymbol !== expected ? [oldSymbol] : [],
  });

  if (errorCategory === 'exact') {
    return {
      accuracy: 1,
      errorCategory: 'exact',
      note: trial.wasProbeUpdated
        ? 'Успешная селективная перезапись (write_gate).'
        : 'Нетронутый слот успешно защищён от перезаписи (erase_gate specificity).',
    };
  }

  if (selectedSymbol === oldSymbol && trial.wasProbeUpdated) {
    return {
      accuracy: 0,
      errorCategory: 'neighbor',
      note: 'Выбрано устаревшее значение слота — обновление не вытеснило прежний след.',
    };
  }

  if (errorCategory === 'swap') {
    return {
      accuracy: 0,
      errorCategory: 'swap',
      note: 'Ошибка перестановки слотов (swap error): элемент верен, но перепутан адрес слота.',
    };
  }

  return {
    accuracy: 0,
    errorCategory,
    note: 'Промах вне активного набора (far / omission).',
  };
}

export function evaluateBinding2DResponse(
  trial: Binding2DTrial,
  selectedSymbol: string | null
): TaskEvaluationResult {
  if (!selectedSymbol) {
    return {
      accuracy: 0,
      errorCategory: 'omission',
      note: 'Пропуск ответа.',
    };
  }
  if (selectedSymbol === trial.expectedSymbol) {
    return {
      accuracy: 1,
      errorCategory: 'exact',
      note: 'Точное 2D-связывание «чанк × ранг».',
    };
  }

  // Fan et al. (2024): distinguish Hierarchical Error (same rank, other chunk)
  // vs Continuous Error (same chunk, adjacent rank)
  const chosenCell = trial.cells.find((c) => c.symbol === selectedSymbol);
  if (chosenCell) {
    const isHierarchicalError =
      chosenCell.chunk !== trial.probeChunk &&
      chosenCell.rank === trial.probeRank;
    const isContinuousError =
      chosenCell.chunk === trial.probeChunk &&
      Math.abs(chosenCell.rank - trial.probeRank) === 1;

    if (isHierarchicalError) {
      return {
        accuracy: 0,
        errorCategory: 'swap',
        hierarchicalError: true,
        continuousError: false,
        note: 'Hierarchical Error (HE): сохранена координата ранга, но перепутан чанк — признак 2D-факторизации.',
      };
    }
    if (isContinuousError) {
      return {
        accuracy: 0,
        errorCategory: 'neighbor',
        hierarchicalError: false,
        continuousError: true,
        note: 'Continuous Error (CE): смещение к соседу внутри чанка — признак сжатия к 1D-цепи.',
      };
    }
    return {
      accuracy: 0,
      errorCategory: 'swap',
      note: 'Ошибка перестановки между чанками и рангами.',
    };
  }

  return {
    accuracy: 0,
    errorCategory: 'far',
    note: 'Выбран символ вне набора пробы (far error).',
  };
}

export function evaluateInterferenceResponse(
  trial: InterferenceTrial,
  distractorCorrect: boolean,
  selectedSymbol: string | null
): TaskEvaluationResult {
  const expected = trial.expectedSymbol;
  const others = trial.memoryTargets.filter((_, i) => i !== trial.probeIndex);
  const neighbors: string[] = [];
  if (trial.probeIndex > 0) neighbors.push(trial.memoryTargets[trial.probeIndex - 1]);
  if (trial.probeIndex < trial.memoryTargets.length - 1) {
    neighbors.push(trial.memoryTargets[trial.probeIndex + 1]);
  }

  const errorCategory = classifyResponseError({
    expectedValue: expected,
    observedValue: selectedSymbol,
    otherActiveValues: others,
    neighborValues: neighbors,
  });

  if (errorCategory === 'exact') {
    return {
      accuracy: distractorCorrect ? 1.0 : 0.75,
      errorCategory: 'exact',
      note: distractorCorrect
        ? 'Целевой символ удержан после дистрактора при верном выполнении задачи-помехи.'
        : 'Целевой символ удержан, но допущена ошибка в дистракторе.',
    };
  }

  return {
    accuracy: 0,
    errorCategory,
    note:
      errorCategory === 'swap'
        ? 'Порядок нарушен после помехи (swap error).'
        : errorCategory === 'neighbor'
          ? 'Сдвиг на соседнюю позицию после помехи (neighbor error).'
          : 'Потеря целевого следа под интерференцией (far error).',
  };
}
