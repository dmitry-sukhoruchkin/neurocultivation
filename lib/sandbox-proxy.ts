export type SandboxProxyEndpoint =
  | '/v1/health'
  | '/v1/eeg/live'
  | '/v1/eeg/ingest'
  | '/v1/agent/step'
  | '/v1/agent/cothink-token'
  | '/v1/agent/riemannian-thought'
  | '/v1/ble-lsl/start'
  | '/v1/ble-lsl/stop'
  | '/v1/ble-lsl/status'
  | '/v1/ble-lsl/hw-cmd'
  | '/v1/lccs/deploy'
  | '/v1/lccs/run-probe'
  | '/v1/sandbox/provision'
  | '/v1/sandbox/provision/status'
  | '/v1/models/cache-status'
  | '/v1/models/download'
  | '/v1/models/load'
  | '/v1/runtime/state'
  | '/v1/runtime/state-import'
  | '/v1/projector/align'
  | '/v1/arena/latent-step';

export const INTERNAL_LOCAL_SANDBOX_SENTINEL = 'internal://local-sandbox';

export const SANDBOX_PROXY_ENDPOINTS: readonly SandboxProxyEndpoint[] = [
  '/v1/health',
  '/v1/eeg/live',
  '/v1/eeg/ingest',
  '/v1/agent/step',
  '/v1/agent/cothink-token',
  '/v1/agent/riemannian-thought',
  '/v1/ble-lsl/start',
  '/v1/ble-lsl/stop',
  '/v1/ble-lsl/status',
  '/v1/ble-lsl/hw-cmd',
  '/v1/lccs/deploy',
  '/v1/lccs/run-probe',
  '/v1/sandbox/provision',
  '/v1/sandbox/provision/status',
  '/v1/models/cache-status',
  '/v1/models/download',
  '/v1/models/load',
  '/v1/runtime/state',
  '/v1/runtime/state-import',
  '/v1/projector/align',
  '/v1/arena/latent-step',
];

const ALLOWED_ENDPOINTS = new Set<SandboxProxyEndpoint>(SANDBOX_PROXY_ENDPOINTS);

const GET_ENDPOINTS = new Set<SandboxProxyEndpoint>([
  '/v1/health',
  '/v1/eeg/live',
  '/v1/ble-lsl/status',
  '/v1/sandbox/provision/status',
  '/v1/models/cache-status',
  '/v1/runtime/state',
]);

const ALLOWED_HTTPS_HOST_SUFFIXES = [
  '.trycloudflare.com',
  '.proxy.runpod.net',
  '.ngrok-free.app',
  '.ngrok.app',
  '.ngrok.io',
  '.ts.net',
];

export interface ProxyTargetCheck {
  allowed: boolean;
  targetUrl: string;
  method: 'GET' | 'POST';
  errorRu: string | null;
}

export function isInternalSandboxSentinel(rawBaseUrl: string): boolean {
  return rawBaseUrl.trim() === INTERNAL_LOCAL_SANDBOX_SENTINEL;
}

export function isProxyEligibleUrl(rawBaseUrl: string): boolean {
  if (isInternalSandboxSentinel(rawBaseUrl)) return true;
  try {
    const parsed = new URL(rawBaseUrl.trim());
    if (parsed.protocol !== 'https:') return false;
    const host = parsed.hostname.toLowerCase();
    return ALLOWED_HTTPS_HOST_SUFFIXES.some(
      (suffix) => host.endsWith(suffix) && host.length > suffix.length
    );
  } catch {
    return false;
  }
}

/**
 * Strictly validates server-side proxy destinations to prevent SSRF:
 * - Supports explicit operator-configured co-located sandbox ONLY via `internal://local-sandbox`
 *   when `configuredLocalSandboxUrl` is set in server environment (`CACF_LOCAL_SANDBOX_URL`)
 * - Otherwise: HTTPS only, default port 443 only, no credentials, no IP literals,
 *   no localhost/internal domains, and hostname must match an explicit trusted GPU/tunnel suffix
 * - Endpoint path must be one of the allowlisted CACF routes
 */
export function validateProxyTarget(
  rawBaseUrl: string,
  rawEndpoint: string,
  configuredLocalSandboxUrl?: string
): ProxyTargetCheck {
  const endpoint = rawEndpoint as SandboxProxyEndpoint;
  if (!ALLOWED_ENDPOINTS.has(endpoint)) {
    return {
      allowed: false,
      targetUrl: '',
      method: 'GET',
      errorRu: 'Недопустимый маршрут сэндбокса для серверного прокси.',
    };
  }

  const method: 'GET' | 'POST' = GET_ENDPOINTS.has(endpoint) ? 'GET' : 'POST';
  const trimmed = (rawBaseUrl || '').trim().replace(/\/+$/, '');

  if (trimmed === INTERNAL_LOCAL_SANDBOX_SENTINEL) {
    const envTarget = (configuredLocalSandboxUrl || '').trim().replace(/\/+$/, '');
    if (!envTarget) {
      return {
        allowed: false,
        targetUrl: '',
        method,
        errorRu:
          'Внутренний сэндбокс пода не настроен (переменная CACF_LOCAL_SANDBOX_URL пуста).',
      };
    }
    try {
      const envParsed = new URL(envTarget);
      if (envParsed.protocol !== 'http:' && envParsed.protocol !== 'https:') {
        throw new Error('bad protocol');
      }
      return {
        allowed: true,
        targetUrl: `${envParsed.origin}${endpoint}`,
        method,
        errorRu: null,
      };
    } catch {
      return {
        allowed: false,
        targetUrl: '',
        method,
        errorRu: 'Некорректное значение серверной переменной CACF_LOCAL_SANDBOX_URL.',
      };
    }
  }

  if (!trimmed) {
    return {
      allowed: false,
      targetUrl: '',
      method,
      errorRu: 'Пустой URL сэндбокса.',
    };
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return {
      allowed: false,
      targetUrl: '',
      method,
      errorRu: 'Некорректный формат URL сэндбокса.',
    };
  }

  if (parsed.protocol !== 'https:') {
    return {
      allowed: false,
      targetUrl: '',
      method,
      errorRu: 'Серверный прокси разрешает только HTTPS-адреса.',
    };
  }

  if (parsed.username || parsed.password) {
    return {
      allowed: false,
      targetUrl: '',
      method,
      errorRu: 'Учётные данные в URL запрещены.',
    };
  }

  if (parsed.port && parsed.port !== '443') {
    return {
      allowed: false,
      targetUrl: '',
      method,
      errorRu: 'Серверный прокси разрешает только стандартный HTTPS-порт 443.',
    };
  }

  const host = parsed.hostname.toLowerCase();
  const isIpLike = /^[\d.:[\]]+$/.test(host);
  if (
    isIpLike ||
    host === 'localhost' ||
    host.endsWith('.local') ||
    host.endsWith('.internal')
  ) {
    return {
      allowed: false,
      targetUrl: '',
      method,
      errorRu: 'Внутренние и локальные адреса не проксируются сервером.',
    };
  }

  const matchesAllowlist = ALLOWED_HTTPS_HOST_SUFFIXES.some(
    (suffix) => host.endsWith(suffix) && host.length > suffix.length
  );
  if (!matchesAllowlist) {
    return {
      allowed: false,
      targetUrl: '',
      method,
      errorRu:
        'Домен не входит в список доверенных прокси-хостов (*.trycloudflare.com, *.proxy.runpod.net, *.ngrok-free.app, *.ts.net).',
    };
  }

  if (parsed.pathname && parsed.pathname !== '/') {
    return {
      allowed: false,
      targetUrl: '',
      method,
      errorRu: 'Укажите корневой адрес туннеля/RunPod без подпути.',
    };
  }

  return {
    allowed: true,
    targetUrl: `${parsed.origin}${endpoint}`,
    method,
    errorRu: null,
  };
}
