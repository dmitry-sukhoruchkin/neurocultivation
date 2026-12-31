import { NextRequest, NextResponse } from 'next/server';
import {
  isInternalSandboxSentinel,
  validateProxyTarget,
} from '@/lib/sandbox-proxy';
import { isLocalDevRequestHeaders } from '@/lib/seamless-update';
import {
  discoverActiveWorker,
  getEffectiveLocalSandboxUrl,
} from '@/lib/local-runtime-supervisor';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const MAX_BODY_BYTES = 65536;
const UPSTREAM_TIMEOUT_MS = 20000;

export async function GET(req: NextRequest) {
  const envConfigured = Boolean(
    process.env.CACF_LOCAL_SANDBOX_URL &&
      process.env.CACF_LOCAL_SANDBOX_URL.trim().length > 0
  );
  const envTokenConfigured =
    envConfigured &&
    Boolean(
      process.env.CACF_LOCAL_SANDBOX_TOKEN &&
        process.env.CACF_LOCAL_SANDBOX_TOKEN.trim().length > 0
    );

  const isLocalDev = isLocalDevRequestHeaders(
    req.headers.get('host'),
    req.headers.get('x-forwarded-host')
  );

  if (envConfigured) {
    return NextResponse.json({
      proxyAvailable: true,
      localSandboxConfigured: true,
      localAutoAuthConfigured: envTokenConfigured,
      localDevZeroKeyMode: isLocalDev && !envTokenConfigured,
      isLocalDevHost: isLocalDev,
    });
  }

  if (isLocalDev) {
    const active = await discoverActiveWorker();
    return NextResponse.json({
      proxyAvailable: true,
      localSandboxConfigured: true,
      localAutoAuthConfigured: true,
      localDevZeroKeyMode: true,
      isLocalDevHost: true,
      localWorkerReachable: active.reachable,
      activeWorkerPort: active.port,
    });
  }

  return NextResponse.json({
    proxyAvailable: true,
    localSandboxConfigured: false,
    localAutoAuthConfigured: false,
    localDevZeroKeyMode: false,
    isLocalDevHost: false,
  });
}

export async function POST(req: NextRequest) {
  const contentLength = Number(req.headers.get('content-length') || '0');
  if (contentLength > MAX_BODY_BYTES) {
    return NextResponse.json(
      { error: 'payload_too_large', detail: 'Request exceeds 64 KB limit.' },
      { status: 413 }
    );
  }

  let body: {
    baseUrl?: unknown;
    endpoint?: unknown;
    payload?: unknown;
  };
  try {
    body = (await req.json()) as {
      baseUrl?: unknown;
      endpoint?: unknown;
      payload?: unknown;
    };
  } catch {
    return NextResponse.json(
      { error: 'invalid_json', detail: 'Некорректное тело запроса.' },
      { status: 400 }
    );
  }

  const baseUrl = typeof body.baseUrl === 'string' ? body.baseUrl : '';
  const endpoint = typeof body.endpoint === 'string' ? body.endpoint : '';
  const isLocalDev = isLocalDevRequestHeaders(
    req.headers.get('host'),
    req.headers.get('x-forwarded-host')
  );
  const configuredLocalUrl =
    process.env.CACF_LOCAL_SANDBOX_URL?.trim() ||
    (isLocalDev ? getEffectiveLocalSandboxUrl() : '');

  const check = validateProxyTarget(baseUrl, endpoint, configuredLocalUrl);

  if (!check.allowed) {
    return NextResponse.json(
      { error: 'blocked_target', detail: check.errorRu },
      { status: 400 }
    );
  }

  const upstreamHeaders: Record<string, string> = {
    Accept: 'application/json',
  };
  const authHeader = req.headers.get('authorization');
  if (authHeader && authHeader.startsWith('Bearer ')) {
    upstreamHeaders.Authorization = authHeader;
  } else if (
    isInternalSandboxSentinel(baseUrl) &&
    process.env.CACF_LOCAL_SANDBOX_TOKEN?.trim()
  ) {
    // Co-located pod / Docker Compose auto-auth: secret stays strictly server-side
    upstreamHeaders.Authorization = `Bearer ${process.env.CACF_LOCAL_SANDBOX_TOKEN.trim()}`;
  }

  const init: RequestInit = {
    method: check.method,
    headers: upstreamHeaders,
    redirect: 'manual',
    signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
  };

  if (check.method === 'POST') {
    upstreamHeaders['Content-Type'] = 'application/json';
    const serialized = JSON.stringify(body.payload ?? {});
    if (serialized.length > MAX_BODY_BYTES) {
      return NextResponse.json(
        { error: 'payload_too_large', detail: 'Payload exceeds 64 KB limit.' },
        { status: 413 }
      );
    }
    init.body = serialized;
  }

  try {
    const upstreamRes = await fetch(check.targetUrl, init);

    if (upstreamRes.status >= 300 && upstreamRes.status < 400) {
      return NextResponse.json(
        {
          error: 'upstream_redirect_blocked',
          detail:
            'Удалённый узел вернул редирект (3xx). Проверьте, что порт 8765 открыт и адрес туннеля актуален.',
        },
        { status: 502 }
      );
    }

    const text = await upstreamRes.text();
    let parsedJson: unknown = null;
    try {
      parsedJson = JSON.parse(text);
    } catch {
      parsedJson = null;
    }

    if (parsedJson !== null && typeof parsedJson === 'object') {
      return NextResponse.json(parsedJson, { status: upstreamRes.status });
    }

    return NextResponse.json(
      {
        error: 'non_json_upstream',
        upstream_status: upstreamRes.status,
        detail: `Узел вернул HTTP ${upstreamRes.status} (не JSON). Проверьте, запущен ли cacf-sandbox-worker внутри туннеля/RunPod.`,
      },
      { status: upstreamRes.status >= 400 ? upstreamRes.status : 502 }
    );
  } catch (err) {
    const msg =
      err instanceof Error ? err.message : 'Upstream connection failed';
    return NextResponse.json(
      {
        error: 'upstream_unreachable',
        detail: `Серверный прокси не смог связаться с сэндбоксом: ${msg}`,
      },
      { status: 502 }
    );
  }
}
