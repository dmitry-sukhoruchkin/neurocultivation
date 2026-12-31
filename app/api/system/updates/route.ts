import { NextRequest, NextResponse } from 'next/server';
import {
  decideSeamlessUpdateAction,
  isLocalDevRequestHeaders,
} from '@/lib/seamless-update';
import {
  discoverActiveWorker,
  getWorkerDiskSha256,
  inspectGitUpdates,
  performBlueGreenWorkerSwap,
  pullFromGithubSafe,
} from '@/lib/local-runtime-supervisor';
import { SeamlessUpdatePolicy } from '@/lib/autostart-prefs';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function GET(req: NextRequest) {
  const isLocalDev = isLocalDevRequestHeaders(
    req.headers.get('host'),
    req.headers.get('x-forwarded-host')
  );
  const wantFetch =
    isLocalDev && req.nextUrl.searchParams.get('fetch') === '1';

  const [workerDiskSha, activeWorker, git] = await Promise.all([
    getWorkerDiskSha256(),
    isLocalDev ? discoverActiveWorker() : Promise.resolve(null),
    isLocalDev
      ? inspectGitUpdates({ fetchRemote: wantFetch })
      : Promise.resolve({
          gitAvailable: false,
          branch: null,
          localHeadShort: null,
          localHeadSubject: null,
          remoteOriginSafe: null,
          dirtyFilesCount: 0,
          behindCount: 0,
          aheadCount: 0,
          remoteHeadLine: null,
          remoteChecked: false,
          remoteError:
            'Проверка локальных и GitHub-обновлений активна только при локальном запуске (localhost).',
          checkedAtIso: new Date().toISOString(),
        }),
  ]);

  const decision = decideSeamlessUpdateAction({
    workerDiskSha,
    workerRunningSha: activeWorker?.workerCodeSha256 ?? null,
    gitBehindCount: git.behindCount,
    gitDirtyCount: git.dirtyFilesCount,
    neurofeedbackStreaming: activeWorker?.eegLiveSource !== 'none',
    vramTightForDualLoad: Boolean(
      activeWorker?.loadedModelId &&
        (activeWorker.vramTotalGb ?? 12) <= 16
    ),
    autoApplyLocalUpdates: true,
    autoUpdateFromGithub: false,
    policy: 'defer_during_neurofeedback',
  });

  return NextResponse.json({
    isLocalDev,
    workerDiskSha256: workerDiskSha,
    workerRunningSha256: activeWorker?.workerCodeSha256 ?? null,
    workerReachable: Boolean(activeWorker?.reachable),
    workerPort: activeWorker?.port ?? null,
    git,
    decision,
    checkedAtIso: new Date().toISOString(),
  });
}

export async function POST(req: NextRequest) {
  const isLocalDev = isLocalDevRequestHeaders(
    req.headers.get('host'),
    req.headers.get('x-forwarded-host')
  );
  if (!isLocalDev) {
    return NextResponse.json(
      {
        error: 'local_only_endpoint',
        detailRu:
          'Обновление из GitHub и локальная перезагрузка воркера разрешены только в локальной dev-среде (localhost).',
      },
      { status: 403 }
    );
  }

  let body: {
    action?: unknown;
    neurofeedbackStreaming?: unknown;
    policy?: unknown;
  };
  try {
    body = (await req.json()) as {
      action?: unknown;
      neurofeedbackStreaming?: unknown;
      policy?: unknown;
    };
  } catch {
    return NextResponse.json(
      { error: 'invalid_json', detailRu: 'Некорректное JSON-тело запроса.' },
      { status: 400 }
    );
  }

  const action = typeof body.action === 'string' ? body.action.trim() : '';
  const policy: SeamlessUpdatePolicy =
    body.policy === 'blue_green_immediate'
      ? 'blue_green_immediate'
      : 'defer_during_neurofeedback';

  if (action === 'check_all') {
    const [workerDiskSha, activeWorker, git] = await Promise.all([
      getWorkerDiskSha256(),
      discoverActiveWorker(),
      inspectGitUpdates({ fetchRemote: true }),
    ]);
    const decision = decideSeamlessUpdateAction({
      workerDiskSha,
      workerRunningSha: activeWorker.workerCodeSha256,
      gitBehindCount: git.behindCount,
      gitDirtyCount: git.dirtyFilesCount,
      neurofeedbackStreaming:
        typeof body.neurofeedbackStreaming === 'boolean'
          ? body.neurofeedbackStreaming
          : activeWorker.eegLiveSource !== 'none',
      vramTightForDualLoad: Boolean(
        activeWorker.loadedModelId && (activeWorker.vramTotalGb ?? 12) <= 16
      ),
      autoApplyLocalUpdates: true,
      autoUpdateFromGithub: false,
      policy,
    });
    return NextResponse.json({
      ok: true,
      action,
      workerDiskSha256: workerDiskSha,
      workerRunningSha256: activeWorker.workerCodeSha256,
      workerReachable: activeWorker.reachable,
      workerPort: activeWorker.port,
      git,
      decision,
    });
  }

  if (action === 'pull_github') {
    const pull = await pullFromGithubSafe();
    let swapResult = null;
    if (pull.ok && pull.updated && pull.workerChanged) {
      swapResult = await performBlueGreenWorkerSwap();
    }
    const [workerDiskSha, activeWorker, git] = await Promise.all([
      getWorkerDiskSha256(),
      discoverActiveWorker(),
      inspectGitUpdates({ fetchRemote: false }),
    ]);
    return NextResponse.json(
      {
        ok: pull.ok,
        action,
        pull,
        swap: swapResult?.swap ?? null,
        workerDiskSha256: workerDiskSha,
        workerRunningSha256: activeWorker.workerCodeSha256,
        workerReachable: activeWorker.reachable,
        workerPort: activeWorker.port,
        git,
        detailRu: swapResult?.swap
          ? `${pull.detailRu} ${swapResult.swap.detailRu}`
          : pull.detailRu,
      },
      { status: pull.ok ? 200 : 409 }
    );
  }

  if (action === 'apply_local_worker_reload') {
    const swapResult = await performBlueGreenWorkerSwap();
    const [workerDiskSha, git] = await Promise.all([
      getWorkerDiskSha256(),
      inspectGitUpdates({ fetchRemote: false }),
    ]);
    return NextResponse.json(
      {
        ok: swapResult.ok,
        action,
        swap: swapResult.swap,
        workerDiskSha256: workerDiskSha,
        workerRunningSha256: swapResult.active.workerCodeSha256,
        workerReachable: swapResult.active.reachable,
        workerPort: swapResult.active.port,
        git,
        detailRu:
          swapResult.swap?.detailRu ??
          swapResult.errorRu ??
          'Локальный воркер обновлён.',
      },
      { status: swapResult.ok ? 200 : 502 }
    );
  }

  return NextResponse.json(
    {
      error: 'unsupported_action',
      detailRu:
        'Допустимые действия: check_all, pull_github, apply_local_worker_reload.',
    },
    { status: 400 }
  );
}
