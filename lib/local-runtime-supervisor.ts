import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { ChildProcess, execFile, spawn } from 'node:child_process';
import { promisify } from 'node:util';
import {
  BLUE_WORKER_PORT,
  getStandbyWorkerPort,
  GREEN_WORKER_PORT,
} from './seamless-update';

const execFileAsync = promisify(execFile);

export interface WorkerProbeSnapshot {
  reachable: boolean;
  port: number;
  workerVersion: string | null;
  workerCodeSha256: string | null;
  workerPid: number | null;
  localNoAuthMode: boolean;
  bleLslRunning: boolean;
  bleLslPid: number | null;
  eegLiveSource: string;
  loadedModelId: string | null;
  vramTotalGb: number | null;
}

export interface SeamlessSwapRecord {
  swappedAtIso: string;
  fromPort: number;
  toPort: number;
  prevSha: string | null;
  nextSha: string | null;
  bleLslPreserved: boolean;
  detailRu: string;
}

export interface GitUpdateStatus {
  gitAvailable: boolean;
  branch: string | null;
  localHeadShort: string | null;
  localHeadSubject: string | null;
  remoteOriginSafe: string | null;
  dirtyFilesCount: number;
  behindCount: number;
  aheadCount: number;
  remoteHeadLine: string | null;
  remoteChecked: boolean;
  remoteError: string | null;
  checkedAtIso: string;
}

interface SupervisorState {
  activePort: number;
  managedChildren: Map<number, ChildProcess>;
  lastSwap: SeamlessSwapRecord | null;
  bootLock: Promise<WorkerProbeSnapshot> | null;
}

declare global {
  var __cacfRuntimeSupervisor: SupervisorState | undefined;
}

function getSupervisor(): SupervisorState {
  if (!globalThis.__cacfRuntimeSupervisor) {
    globalThis.__cacfRuntimeSupervisor = {
      activePort: BLUE_WORKER_PORT,
      managedChildren: new Map<number, ChildProcess>(),
      lastSwap: null,
      bootLock: null,
    };
  }
  return globalThis.__cacfRuntimeSupervisor;
}

function resolveConfinedWorkerPath(): string | null {
  const root = path.resolve(process.cwd());
  const candidate = path.resolve(root, 'sandbox', 'cacf_sandbox_worker.py');
  if (!candidate.startsWith(root + path.sep)) {
    return null;
  }
  return candidate;
}

export async function getWorkerDiskSha256(): Promise<string | null> {
  const workerPath = resolveConfinedWorkerPath();
  if (!workerPath) return null;
  try {
    const buf = await fs.readFile(workerPath);
    return crypto.createHash('sha256').update(buf).digest('hex').slice(0, 16);
  } catch {
    return null;
  }
}

async function probeWorkerUrl(
  baseUrl: string,
  port: number,
  bearerToken?: string
): Promise<WorkerProbeSnapshot> {
  const empty: WorkerProbeSnapshot = {
    reachable: false,
    port,
    workerVersion: null,
    workerCodeSha256: null,
    workerPid: null,
    localNoAuthMode: false,
    bleLslRunning: false,
    bleLslPid: null,
    eegLiveSource: 'none',
    loadedModelId: null,
    vramTotalGb: null,
  };
  try {
    const cleanBase = baseUrl.replace(/\/+$/, '');
    const headers: Record<string, string> = { Accept: 'application/json' };
    if (bearerToken) {
      headers.Authorization = `Bearer ${bearerToken}`;
    }
    const res = await fetch(`${cleanBase}/v1/health`, {
      method: 'GET',
      headers,
      signal: AbortSignal.timeout(1500),
    });
    if (!res.ok) return empty;
    const data = (await res.json()) as {
      status?: string;
      worker_version?: string;
      worker_code_sha256?: string;
      local_no_auth_mode?: boolean;
      ble_lsl_running?: boolean;
      ble_lsl_pid?: number | null;
      eeg_live_source?: string;
      runtime?: {
        worker_code_sha256?: string;
        worker_pid?: number;
        local_no_auth_mode?: boolean;
        general_fm_model?: string | null;
        vram_total_gb?: number | null;
      };
    };
    if (data.status !== 'ok') return empty;
    return {
      reachable: true,
      port,
      workerVersion: data.worker_version ?? null,
      workerCodeSha256:
        data.worker_code_sha256 ?? data.runtime?.worker_code_sha256 ?? null,
      workerPid: data.runtime?.worker_pid ?? null,
      localNoAuthMode: Boolean(
        data.local_no_auth_mode ?? data.runtime?.local_no_auth_mode ?? false
      ),
      bleLslRunning: Boolean(data.ble_lsl_running),
      bleLslPid: data.ble_lsl_pid ?? null,
      eegLiveSource: data.eeg_live_source ?? 'none',
      loadedModelId: data.runtime?.general_fm_model ?? null,
      vramTotalGb: data.runtime?.vram_total_gb ?? null,
    };
  } catch {
    return empty;
  }
}

export async function probeWorkerPort(port: number): Promise<WorkerProbeSnapshot> {
  return probeWorkerUrl(`http://127.0.0.1:${port}`, port);
}

/**
 * Returns the active loopback worker URL for server-side proxy routing (`internal://local-sandbox`).
 * Respects explicit CACF_LOCAL_SANDBOX_URL (Docker Compose / RunPod), otherwise tracks our
 * Blue-Green active slot (`127.0.0.1:8765` <-> `127.0.0.1:8766`).
 */
export function getEffectiveLocalSandboxUrl(): string {
  const envUrl = process.env.CACF_LOCAL_SANDBOX_URL?.trim();
  if (envUrl) return envUrl;
  const sup = getSupervisor();
  return `http://127.0.0.1:${sup.activePort}`;
}

export function getSupervisorMeta() {
  const sup = getSupervisor();
  return {
    activePort: sup.activePort,
    standbyPort: getStandbyWorkerPort(sup.activePort),
    managedPorts: Array.from(sup.managedChildren.keys()),
    lastSwap: sup.lastSwap,
  };
}

export async function discoverActiveWorker(): Promise<WorkerProbeSnapshot> {
  const envUrl = process.env.CACF_LOCAL_SANDBOX_URL?.trim();
  if (envUrl) {
    let parsedPort = BLUE_WORKER_PORT;
    try {
      const u = new URL(envUrl);
      if (u.port) parsedPort = Number(u.port) || BLUE_WORKER_PORT;
    } catch {
      // keep default
    }
    const envToken = process.env.CACF_LOCAL_SANDBOX_TOKEN?.trim() || undefined;
    const coLocated = await probeWorkerUrl(envUrl, parsedPort, envToken);
    if (coLocated.reachable) return coLocated;
  }

  const sup = getSupervisor();
  const primary = await probeWorkerPort(sup.activePort);
  if (primary.reachable) return primary;

  const altPort = getStandbyWorkerPort(sup.activePort);
  const alt = await probeWorkerPort(altPort);
  if (alt.reachable) {
    sup.activePort = altPort;
    return alt;
  }
  return primary;
}

function spawnWorkerOnPort(port: number): ChildProcess {
  const workerPath = resolveConfinedWorkerPath();
  if (!workerPath) {
    throw new Error('Канонический файл sandbox/cacf_sandbox_worker.py не найден.');
  }
  const sup = getSupervisor();
  const pythonBin = process.env.CACF_PYTHON_BIN?.trim() || 'python3';
  const child = spawn(pythonBin, [workerPath], {
    cwd: process.cwd(),
    shell: false,
    stdio: 'ignore',
    detached: false,
    env: {
      ...process.env,
      CACF_SANDBOX_HOST: '127.0.0.1',
      CACF_SANDBOX_PORT: String(port),
      CACF_DEV_NO_AUTH: '1',
      CACF_AUTO_START_BLE_LSL: process.env.CACF_AUTO_START_BLE_LSL ?? '1',
      CACF_AUTO_LOAD_CACHED_MODEL: process.env.CACF_AUTO_LOAD_CACHED_MODEL ?? '1',
    },
  });
  sup.managedChildren.set(port, child);
  child.once('exit', () => {
    if (sup.managedChildren.get(port) === child) {
      sup.managedChildren.delete(port);
    }
  });
  return child;
}

async function waitForPortHealthy(
  port: number,
  timeoutMs = 7000
): Promise<WorkerProbeSnapshot> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const snap = await probeWorkerPort(port);
    if (snap.reachable) return snap;
    await new Promise((r) => setTimeout(r, 250));
  }
  return probeWorkerPort(port);
}

/**
 * Ensures a local Python GPU worker is running on loopback (zero-key local dev mode).
 * Idempotent: if a worker is already healthy on 8765 or 8766, adopts it immediately.
 */
export async function ensureLocalWorkerRunning(): Promise<WorkerProbeSnapshot> {
  const sup = getSupervisor();
  const existing = await discoverActiveWorker();
  if (existing.reachable) return existing;

  if (sup.bootLock) return sup.bootLock;

  sup.bootLock = (async () => {
    try {
      const targetPort = BLUE_WORKER_PORT;
      spawnWorkerOnPort(targetPort);
      const healthy = await waitForPortHealthy(targetPort, 7500);
      if (healthy.reachable) {
        sup.activePort = targetPort;
      }
      return healthy;
    } finally {
      sup.bootLock = null;
    }
  })();

  return sup.bootLock;
}

/**
 * Zero-Drop Blue-Green Rolling Worker Swap (8765 <-> 8766):
 * 1. Reads live state from active slot (LCCS, Neural FM, BLE-LSL PID).
 * 2. Boots the updated worker on standby slot while active slot keeps serving live EEG.
 * 3. Transfers state to standby slot (which adopts /dev/shm BLE-LSL PID with 0 ms drop).
 * 4. Atomically flips activePort pointer.
 * 5. Gracefully drains old slot after 2.5 s (leaving direct_ble_to_lsl.py running!).
 */
export async function performBlueGreenWorkerSwap(): Promise<{
  ok: boolean;
  swap: SeamlessSwapRecord | null;
  active: WorkerProbeSnapshot;
  errorRu?: string;
}> {
  const sup = getSupervisor();
  const current = await discoverActiveWorker();

  if (!current.reachable) {
    const booted = await ensureLocalWorkerRunning();
    return {
      ok: booted.reachable,
      swap: null,
      active: booted,
      errorRu: booted.reachable
        ? undefined
        : 'Не удалось запустить локальный Python-воркер.',
    };
  }

  const fromPort = current.port;
  const toPort = getStandbyWorkerPort(fromPort);

  // 1. Export declarative state from active slot before spawning standby
  let handoffState: Record<string, unknown> | null = null;
  try {
    const stRes = await fetch(`http://127.0.0.1:${fromPort}/v1/runtime/state`, {
      method: 'GET',
      signal: AbortSignal.timeout(2000),
    });
    if (stRes.ok) {
      handoffState = (await stRes.json()) as Record<string, unknown>;
    }
  } catch {
    handoffState = null;
  }

  // 2. Spawn fresh updated worker on standby port
  try {
    spawnWorkerOnPort(toPort);
  } catch (err) {
    return {
      ok: false,
      swap: null,
      active: current,
      errorRu: err instanceof Error ? err.message : 'Ошибка запуска standby-воркера',
    };
  }

  // 3. Wait until standby slot is healthy
  const standbyHealth = await waitForPortHealthy(toPort, 8000);
  if (!standbyHealth.reachable) {
    const failedProc = sup.managedChildren.get(toPort);
    if (failedProc) {
      try {
        failedProc.kill('SIGTERM');
      } catch {
        // ignore
      }
      sup.managedChildren.delete(toPort);
    }
    return {
      ok: false,
      swap: null,
      active: current,
      errorRu: `Standby-воркер на порту ${toPort} не ответил /v1/health — активный слот ${fromPort} сохранён без сбоя.`,
    };
  }

  // 4. Transfer state & verify BLE-LSL PID adoption on standby slot
  let blePreserved = standbyHealth.bleLslRunning;
  if (handoffState) {
    try {
      const impRes = await fetch(
        `http://127.0.0.1:${toPort}/v1/runtime/state-import`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(handoffState),
          signal: AbortSignal.timeout(2500),
        }
      );
      if (impRes.ok) {
        const imp = (await impRes.json()) as { ble_lsl_pid?: number | null };
        if (imp.ble_lsl_pid) blePreserved = true;
      }
    } catch {
      // non-fatal; standby still serves normally
    }
  }

  // 5. Atomic proxy cutover to standby slot
  sup.activePort = toPort;

  // 6. Graceful drain of old worker after 2.5s (NEVER kills direct_ble_to_lsl.py session)
  const oldChild = sup.managedChildren.get(fromPort);
  const oldPid = current.workerPid;
  setTimeout(() => {
    try {
      if (oldChild && !oldChild.killed) {
        oldChild.kill('SIGTERM');
      } else if (oldPid && oldPid > 1 && oldPid !== standbyHealth.workerPid) {
        process.kill(oldPid, 'SIGTERM');
      }
    } catch {
      // already exited or external process
    }
    sup.managedChildren.delete(fromPort);
  }, 2500);

  const swapRecord: SeamlessSwapRecord = {
    swappedAtIso: new Date().toISOString(),
    fromPort,
    toPort,
    prevSha: current.workerCodeSha256,
    nextSha: standbyHealth.workerCodeSha256,
    bleLslPreserved: blePreserved || !current.bleLslRunning,
    detailRu: `Бесшовный Blue-Green своп выполнен: порт ${fromPort} → ${toPort} (SHA ${current.workerCodeSha256 ?? '—'} → ${standbyHealth.workerCodeSha256 ?? '—'}).`,
  };
  sup.lastSwap = swapRecord;

  return {
    ok: true,
    swap: swapRecord,
    active: standbyHealth,
  };
}

function sanitizeRemoteUrl(raw: string): string {
  try {
    const u = new URL(raw.trim());
    u.username = '';
    u.password = '';
    return u.toString().replace(/\/+$/, '');
  } catch {
    return raw.trim().replace(/\/\/[^@]+@/, '//');
  }
}

async function runGitSafe(
  args: string[],
  timeoutMs = 8000
): Promise<{ ok: boolean; stdout: string; stderr: string }> {
  try {
    const { stdout, stderr } = await execFileAsync('git', args, {
      cwd: process.cwd(),
      timeout: timeoutMs,
      maxBuffer: 1024 * 512,
    });
    return { ok: true, stdout: stdout.trim(), stderr: stderr.trim() };
  } catch (err) {
    const e = err as { stdout?: string; stderr?: string; message?: string };
    return {
      ok: false,
      stdout: (e.stdout ?? '').trim(),
      stderr: (e.stderr ?? e.message ?? 'git error').trim(),
    };
  }
}

export async function inspectGitUpdates(options?: {
  fetchRemote?: boolean;
}): Promise<GitUpdateStatus> {
  const checkedAtIso = new Date().toISOString();
  const inside = await runGitSafe(['rev-parse', '--is-inside-work-tree']);
  if (!inside.ok || inside.stdout !== 'true') {
    return {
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
      remoteError: 'Текущая директория не является git-репозиторием (для обновлений с GitHub клонируйте проект через git clone).',
      checkedAtIso,
    };
  }

  const [branchRes, headRes, subjRes, statusRes, originRes] = await Promise.all([
    runGitSafe(['rev-parse', '--abbrev-ref', 'HEAD']),
    runGitSafe(['rev-parse', '--short', 'HEAD']),
    runGitSafe(['log', '-1', '--pretty=%s']),
    runGitSafe(['status', '--porcelain']),
    runGitSafe(['remote', 'get-url', 'origin']),
  ]);

  const branch = branchRes.ok ? branchRes.stdout : null;
  const dirtyLines = statusRes.ok && statusRes.stdout
    ? statusRes.stdout.split('\n').filter((l) => l.trim().length > 0)
    : [];

  let remoteChecked = false;
  let remoteError: string | null = null;
  let behindCount = 0;
  let aheadCount = 0;
  let remoteHeadLine: string | null = null;

  if (options?.fetchRemote && originRes.ok) {
    const fetchRes = await runGitSafe(['fetch', '--quiet', 'origin'], 12000);
    if (!fetchRes.ok) {
      remoteError = `Не удалось связаться с GitHub: ${fetchRes.stderr.slice(0, 140)}`;
    } else {
      remoteChecked = true;
    }
  }

  if (originRes.ok && branch && branch !== 'HEAD') {
    const upstreamRef = `origin/${branch}`;
    const countsRes = await runGitSafe([
      'rev-list',
      '--left-right',
      '--count',
      `HEAD...${upstreamRef}`,
    ]);
    if (countsRes.ok && countsRes.stdout) {
      const parts = countsRes.stdout.split(/\s+/);
      if (parts.length >= 2) {
        aheadCount = Number.parseInt(parts[0], 10) || 0;
        behindCount = Number.parseInt(parts[1], 10) || 0;
      }
      const remoteLog = await runGitSafe([
        'log',
        '-1',
        '--pretty=%h %s',
        upstreamRef,
      ]);
      if (remoteLog.ok && remoteLog.stdout) {
        remoteHeadLine = remoteLog.stdout;
      }
    }
  }

  return {
    gitAvailable: true,
    branch,
    localHeadShort: headRes.ok ? headRes.stdout : null,
    localHeadSubject: subjRes.ok ? subjRes.stdout : null,
    remoteOriginSafe: originRes.ok ? sanitizeRemoteUrl(originRes.stdout) : null,
    dirtyFilesCount: dirtyLines.length,
    behindCount,
    aheadCount,
    remoteHeadLine,
    remoteChecked,
    remoteError,
    checkedAtIso,
  };
}

export async function pullFromGithubSafe(): Promise<{
  ok: boolean;
  updated: boolean;
  prevHead: string | null;
  newHead: string | null;
  packageJsonChanged: boolean;
  workerChanged: boolean;
  detailRu: string;
}> {
  const before = await inspectGitUpdates({ fetchRemote: true });
  if (!before.gitAvailable) {
    return {
      ok: false,
      updated: false,
      prevHead: null,
      newHead: null,
      packageJsonChanged: false,
      workerChanged: false,
      detailRu:
        before.remoteError || 'Git-репозиторий не найден в текущей папке.',
    };
  }
  if (before.remoteError) {
    return {
      ok: false,
      updated: false,
      prevHead: before.localHeadShort,
      newHead: before.localHeadShort,
      packageJsonChanged: false,
      workerChanged: false,
      detailRu: before.remoteError,
    };
  }
  if (before.behindCount === 0) {
    return {
      ok: true,
      updated: false,
      prevHead: before.localHeadShort,
      newHead: before.localHeadShort,
      packageJsonChanged: false,
      workerChanged: false,
      detailRu: 'У вас уже установлена последняя версия с GitHub.',
    };
  }

  // Block pull if tracked files have uncommitted edits to avoid overwriting user work
  const trackedDirty = await runGitSafe([
    'status',
    '--porcelain',
    '--untracked-files=no',
  ]);
  if (trackedDirty.ok && trackedDirty.stdout.length > 0) {
    return {
      ok: false,
      updated: false,
      prevHead: before.localHeadShort,
      newHead: before.localHeadShort,
      packageJsonChanged: false,
      workerChanged: false,
      detailRu:
        'Есть незакоммиченные изменения в локальных файлах — сохраните их (git stash / commit) перед обновлением с GitHub.',
    };
  }

  const prevFullHead = (await runGitSafe(['rev-parse', 'HEAD'])).stdout;
  const pullRes = await runGitSafe(['pull', '--ff-only'], 20000);
  if (!pullRes.ok) {
    return {
      ok: false,
      updated: false,
      prevHead: before.localHeadShort,
      newHead: before.localHeadShort,
      packageJsonChanged: false,
      workerChanged: false,
      detailRu: `Fast-forward pull не выполнен: ${pullRes.stderr.slice(0, 180)}`,
    };
  }

  const newHeadShort = (await runGitSafe(['rev-parse', '--short', 'HEAD']))
    .stdout;
  const diffFiles = await runGitSafe([
    'diff',
    '--name-only',
    `${prevFullHead}..HEAD`,
  ]);
  const changed = diffFiles.ok
    ? diffFiles.stdout.split('\n').map((s) => s.trim())
    : [];
  const packageJsonChanged = changed.includes('package.json');
  const workerChanged = changed.includes('sandbox/cacf_sandbox_worker.py');

  return {
    ok: true,
    updated: true,
    prevHead: before.localHeadShort,
    newHead: newHeadShort || before.localHeadShort,
    packageJsonChanged,
    workerChanged,
    detailRu: packageJsonChanged
      ? `Обновлено с GitHub (${before.localHeadShort} → ${newHeadShort}). Изменился package.json — выполните npm install при следующем запуске.`
      : `Обновлено с GitHub (${before.localHeadShort} → ${newHeadShort}). Фронтенд подхватит изменения автоматически.`,
  };
}
