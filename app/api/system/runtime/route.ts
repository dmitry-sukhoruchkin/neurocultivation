import { NextRequest, NextResponse } from 'next/server';
import { isLocalDevRequestHeaders } from '@/lib/seamless-update';
import {
  discoverActiveWorker,
  ensureLocalWorkerRunning,
  getSupervisorMeta,
  getWorkerDiskSha256,
  performBlueGreenWorkerSwap,
} from '@/lib/local-runtime-supervisor';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function GET(req: NextRequest) {
  const isLocalDev = isLocalDevRequestHeaders(
    req.headers.get('host'),
    req.headers.get('x-forwarded-host')
  );
  const [workerDiskSha, activeWorker] = await Promise.all([
    getWorkerDiskSha256(),
    isLocalDev ? discoverActiveWorker() : Promise.resolve(null),
  ]);
  const meta = getSupervisorMeta();
  const workerNeedsReload = Boolean(
    isLocalDev &&
      workerDiskSha &&
      activeWorker?.reachable &&
      activeWorker.workerCodeSha256 &&
      activeWorker.workerCodeSha256 !== workerDiskSha
  );

  return NextResponse.json({
    isLocalDev,
    frontendRuntime: process.env.NODE_ENV || 'development',
    workerDiskSha256: workerDiskSha,
    workerNeedsReload,
    activeWorker,
    supervisor: isLocalDev ? meta : null,
    timestampIso: new Date().toISOString(),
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
          'Автозапуск и Blue-Green перезагрузка локального воркера доступны только на localhost / 127.0.0.1.',
      },
      { status: 403 }
    );
  }

  let body: { action?: unknown };
  try {
    body = (await req.json()) as { action?: unknown };
  } catch {
    return NextResponse.json(
      { error: 'invalid_json', detailRu: 'Некорректное JSON-тело запроса.' },
      { status: 400 }
    );
  }

  const action = typeof body.action === 'string' ? body.action.trim() : '';

  if (action === 'ensure_worker') {
    const active = await ensureLocalWorkerRunning();
    const diskSha = await getWorkerDiskSha256();
    return NextResponse.json(
      {
        ok: active.reachable,
        action,
        activeWorker: active,
        workerDiskSha256: diskSha,
        supervisor: getSupervisorMeta(),
        detailRu: active.reachable
          ? `Локальный GPU-воркер активен на порту ${active.port} (без ключа, PID ${active.workerPid ?? '—'}).`
          : 'Не удалось автоматически поднять sandbox/cacf_sandbox_worker.py (проверьте наличие python3).',
      },
      { status: active.reachable ? 200 : 503 }
    );
  }

  if (action === 'blue_green_reload') {
    const result = await performBlueGreenWorkerSwap();
    const diskSha = await getWorkerDiskSha256();
    return NextResponse.json(
      {
        ok: result.ok,
        action,
        swap: result.swap,
        activeWorker: result.active,
        workerDiskSha256: diskSha,
        supervisor: getSupervisorMeta(),
        detailRu:
          result.swap?.detailRu ??
          result.errorRu ??
          'Воркер запущен с актуальной версией кода.',
      },
      { status: result.ok ? 200 : 502 }
    );
  }

  return NextResponse.json(
    {
      error: 'unsupported_action',
      detailRu: 'Допустимые действия: ensure_worker, blue_green_reload.',
    },
    { status: 400 }
  );
}
