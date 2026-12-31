import { SeamlessUpdatePolicy } from './autostart-prefs';

export const BLUE_WORKER_PORT = 8765;
export const GREEN_WORKER_PORT = 8766;

export function getStandbyWorkerPort(activePort: number): number {
  return activePort === BLUE_WORKER_PORT ? GREEN_WORKER_PORT : BLUE_WORKER_PORT;
}

const LOOPBACK_HOST_RE = /^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/i;

/**
 * Strict loopback guard for local-only developer runtime/update mutations:
 * allows POST mutations ONLY when accessed directly on localhost/127.0.0.1
 * and never via an external public reverse proxy (e.g. *.run.app).
 */
export function isLocalDevRequestHeaders(
  hostHeader: string | null,
  forwardedHostHeader: string | null
): boolean {
  const effectiveHost = (forwardedHostHeader || hostHeader || '')
    .split(',')[0]
    .trim();
  if (!effectiveHost) return false;
  if (!LOOPBACK_HOST_RE.test(effectiveHost)) return false;
  if (hostHeader && !LOOPBACK_HOST_RE.test(hostHeader.trim())) return false;
  return true;
}

export type SeamlessUpdateAction =
  | 'no_update'
  | 'blue_green_hot_swap_worker'
  | 'pull_github_and_swap'
  | 'stage_for_neurofeedback_pause'
  | 'manual_review_dirty_tree';

export interface SeamlessUpdateDecisionInput {
  workerDiskSha: string | null;
  workerRunningSha: string | null;
  gitBehindCount: number;
  gitDirtyCount: number;
  neurofeedbackStreaming: boolean;
  vramTightForDualLoad: boolean;
  autoApplyLocalUpdates: boolean;
  autoUpdateFromGithub: boolean;
  policy: SeamlessUpdatePolicy;
}

export interface SeamlessUpdateDecision {
  action: SeamlessUpdateAction;
  hasLocalWorkerUpdate: boolean;
  hasRemoteGithubUpdate: boolean;
  canZeroDropSwap: boolean;
  reasonRu: string;
}

/**
 * Pure service-architecture decision engine for zero-drop updates during live neurofeedback:
 * 1. Hardware BLE->LSL runs in its own session with /dev/shm PID adoption (0 ms hardware drop).
 * 2. Local worker code changes use Blue-Green port swap (8765 <-> 8766) with state handoff.
 * 3. When live neurofeedback is active AND VRAM cannot hold dual LLM weights (e.g. 12GB 3060),
 *    updates are staged cleanly and applied on pause unless operator requests immediate swap.
 */
export function decideSeamlessUpdateAction(
  input: SeamlessUpdateDecisionInput
): SeamlessUpdateDecision {
  const hasLocalWorkerUpdate = Boolean(
    input.workerDiskSha &&
      input.workerRunningSha &&
      input.workerDiskSha !== input.workerRunningSha
  );
  const hasRemoteGithubUpdate = input.gitBehindCount > 0;
  const canZeroDropSwap = !input.vramTightForDualLoad;

  if (!hasLocalWorkerUpdate && !hasRemoteGithubUpdate) {
    return {
      action: 'no_update',
      hasLocalWorkerUpdate: false,
      hasRemoteGithubUpdate: false,
      canZeroDropSwap,
      reasonRu: 'Фронтенд и GPU-воркер синхронизированы с диском и репозиторием.',
    };
  }

  if (hasRemoteGithubUpdate && input.autoUpdateFromGithub) {
    if (input.gitDirtyCount > 0) {
      return {
        action: 'manual_review_dirty_tree',
        hasLocalWorkerUpdate,
        hasRemoteGithubUpdate,
        canZeroDropSwap,
        reasonRu:
          'На GitHub есть новые коммиты, но в локальной папке есть незакоммиченные правки — автообновление поставлено на паузу, чтобы не затереть вашу работу.',
      };
    }
    if (
      input.neurofeedbackStreaming &&
      input.policy === 'defer_during_neurofeedback'
    ) {
      return {
        action: 'stage_for_neurofeedback_pause',
        hasLocalWorkerUpdate,
        hasRemoteGithubUpdate,
        canZeroDropSwap,
        reasonRu:
          'Обновление с GitHub найдено и отложено до паузы нейрофидбека, чтобы не сбить живой поток 250/500 Гц.',
      };
    }
    return {
      action: 'pull_github_and_swap',
      hasLocalWorkerUpdate,
      hasRemoteGithubUpdate,
      canZeroDropSwap,
      reasonRu:
        'Готово бесшовное обновление с GitHub (git pull --ff-only) + Blue-Green переключение воркера (BLE→LSL остаётся активным).',
    };
  }

  if (hasLocalWorkerUpdate && input.autoApplyLocalUpdates) {
    if (
      input.neurofeedbackStreaming &&
      input.vramTightForDualLoad &&
      input.policy === 'defer_during_neurofeedback'
    ) {
      return {
        action: 'stage_for_neurofeedback_pause',
        hasLocalWorkerUpdate,
        hasRemoteGithubUpdate,
        canZeroDropSwap: false,
        reasonRu:
          'Локальный файл GPU-воркера изменился, но идёт активный нейрофидбек с загруженной моделью в VRAM — переключение подготовлено и выполнится автоматически на паузе.',
      };
    }
    return {
      action: 'blue_green_hot_swap_worker',
      hasLocalWorkerUpdate,
      hasRemoteGithubUpdate,
      canZeroDropSwap,
      reasonRu:
        'Локальный код GPU-воркера обновился — выполняем бесшовный Blue-Green своп (8765 ↔ 8766) с переносом состояния и сохранением BLE→LSL.',
    };
  }

  return {
    action: 'stage_for_neurofeedback_pause',
    hasLocalWorkerUpdate,
    hasRemoteGithubUpdate,
    canZeroDropSwap,
    reasonRu: hasRemoteGithubUpdate
      ? `Доступно обновление на GitHub (+${input.gitBehindCount} комм.) — нажмите «Обновить» или включите автообновление.`
      : 'Локальный код воркера отличается от запущенного процесса — нажмите «Бесшовный перезапуск воркера».',
  };
}
