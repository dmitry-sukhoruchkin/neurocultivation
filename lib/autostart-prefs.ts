/**
 * Persistent user defaults for zero-click local startup, auto-LSL streaming,
 * and seamless local/GitHub updates.
 *
 * Strictly stores operational booleans/modes only — NEVER stores tokens or secrets.
 */

export type SeamlessUpdatePolicy =
  | 'defer_during_neurofeedback'
  | 'blue_green_immediate';

export interface AutostartPreferences {
  /** Master switch: launch & connect everything automatically on load */
  autoStartEverything: boolean;
  /** Auto-boot local Python GPU worker (if offline) and connect immediately */
  autoConnectSandbox: boolean;
  /** Immediately enter live LSL polling and auto-start BLE->LSL bridge without clicks */
  autoStartLslAndBle: boolean;
  /** Automatically load an already-cached HuggingFace model into VRAM (local_files_only=True, 0 network) */
  autoLoadCachedModelToVram: boolean;
  /** Automatically detect local changes to worker/code and Blue-Green hot-reload */
  autoApplyLocalUpdates: boolean;
  /** Opt-in: periodically check GitHub remote and pull fast-forward updates automatically */
  autoUpdateFromGithub: boolean;
  /** Policy when live 250/500 Hz neurofeedback is actively streaming */
  seamlessUpdatePolicy: SeamlessUpdatePolicy;
}

export const AUTOSTART_STORAGE_KEY = 'cacf_autostart_prefs_v1';

export const DEFAULT_AUTOSTART_PREFS: AutostartPreferences = {
  autoStartEverything: true,
  autoConnectSandbox: true,
  autoStartLslAndBle: true,
  autoLoadCachedModelToVram: true,
  autoApplyLocalUpdates: true,
  autoUpdateFromGithub: false,
  seamlessUpdatePolicy: 'defer_during_neurofeedback',
};

export function parseAutostartPrefs(raw: string | null): AutostartPreferences {
  if (!raw) return { ...DEFAULT_AUTOSTART_PREFS };
  try {
    const parsed = JSON.parse(raw) as Partial<AutostartPreferences>;
    if (!parsed || typeof parsed !== 'object') {
      return { ...DEFAULT_AUTOSTART_PREFS };
    }
    const policy: SeamlessUpdatePolicy =
      parsed.seamlessUpdatePolicy === 'blue_green_immediate'
        ? 'blue_green_immediate'
        : 'defer_during_neurofeedback';
    return {
      autoStartEverything:
        typeof parsed.autoStartEverything === 'boolean'
          ? parsed.autoStartEverything
          : DEFAULT_AUTOSTART_PREFS.autoStartEverything,
      autoConnectSandbox:
        typeof parsed.autoConnectSandbox === 'boolean'
          ? parsed.autoConnectSandbox
          : DEFAULT_AUTOSTART_PREFS.autoConnectSandbox,
      autoStartLslAndBle:
        typeof parsed.autoStartLslAndBle === 'boolean'
          ? parsed.autoStartLslAndBle
          : DEFAULT_AUTOSTART_PREFS.autoStartLslAndBle,
      autoLoadCachedModelToVram:
        typeof parsed.autoLoadCachedModelToVram === 'boolean'
          ? parsed.autoLoadCachedModelToVram
          : DEFAULT_AUTOSTART_PREFS.autoLoadCachedModelToVram,
      autoApplyLocalUpdates:
        typeof parsed.autoApplyLocalUpdates === 'boolean'
          ? parsed.autoApplyLocalUpdates
          : DEFAULT_AUTOSTART_PREFS.autoApplyLocalUpdates,
      autoUpdateFromGithub:
        typeof parsed.autoUpdateFromGithub === 'boolean'
          ? parsed.autoUpdateFromGithub
          : DEFAULT_AUTOSTART_PREFS.autoUpdateFromGithub,
      seamlessUpdatePolicy: policy,
    };
  } catch {
    return { ...DEFAULT_AUTOSTART_PREFS };
  }
}

export function loadAutostartPrefs(): AutostartPreferences {
  if (typeof window === 'undefined') return { ...DEFAULT_AUTOSTART_PREFS };
  try {
    return parseAutostartPrefs(window.localStorage.getItem(AUTOSTART_STORAGE_KEY));
  } catch {
    return { ...DEFAULT_AUTOSTART_PREFS };
  }
}

export function saveAutostartPrefs(prefs: AutostartPreferences): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(AUTOSTART_STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // ignore storage quota errors
  }
}

/**
 * True when sandbox URL targets the local machine (loopback) or co-located internal pod.
 * In local dev mode, zero-key loopback auth is used — the user is NEVER forced to paste a token.
 */
export function isLoopbackSandboxUrl(rawUrl: string): boolean {
  const trimmed = (rawUrl || '').trim();
  if (!trimmed) return false;
  if (trimmed === 'internal://local-sandbox') return true;
  try {
    const parsed = new URL(trimmed);
    const host = parsed.hostname.toLowerCase();
    return (
      parsed.protocol === 'http:' &&
      (host === 'localhost' || host === '127.0.0.1' || host === '[::1]')
    );
  } catch {
    return false;
  }
}

/**
 * Manual Bearer token is ONLY required for remote HTTPS endpoints (RunPod / Cloudflare Tunnel)
 * when server-side co-located auto-auth is not active. Localhost & co-located pods NEVER ask for keys.
 */
export function requiresManualBearerToken(
  rawUrl: string,
  canAutoAuth: boolean
): boolean {
  if (canAutoAuth) return false;
  if (isLoopbackSandboxUrl(rawUrl)) return false;
  return true;
}
