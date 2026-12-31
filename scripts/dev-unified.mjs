#!/usr/bin/env node
/**
 * Unified Zero-Key Local Dev Launcher (Frontend + GPU Sandbox Worker + Auto Hot-Reload)
 *
 * Usage:
 *   npm run dev:all        # Starts Next.js dev (hot-reloading UI) + Python GPU worker (zero keys, auto-LSL)
 *   npm run start:all      # Starts production Next.js + Python GPU worker
 *
 * Features:
 * - Zero manual Bearer keys on localhost (CACF_DEV_NO_AUTH=1, strict loopback + Origin guard).
 * - Automatically starts BLE -> LSL (if direct_ble_to_lsl.py + pylsl exist) and loads cached HF weights
 *   from disk (local_files_only=True, 0 network bytes).
 * - Watches sandbox/cacf_sandbox_worker.py for local changes (including after git pull) and triggers
 *   zero-drop Blue-Green swap (8765 <-> 8766) via /api/system/updates while preserving BLE -> LSL!
 */

import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';

const rootDir = process.cwd();
const isProd = process.argv.includes('--prod');
const pythonBin = process.env.CACF_PYTHON_BIN || 'python3';
const workerScript = path.resolve(rootDir, 'sandbox', 'cacf_sandbox_worker.py');
const frontendPort = process.env.PORT || '3000';

console.log('================================================================');
console.log('Neurocultivation Unified Local Stack (Zero-Key + Auto-Reload)');
console.log(`Frontend URL : http://localhost:${frontendPort} (${isProd ? 'production' : 'dev hot-reload'})`);
console.log('GPU Worker   : http://127.0.0.1:8765 (Blue-Green 8765 <-> 8766)');
console.log('Local Auth   : ZERO-KEY LOOPBACK MODE (remote still requires Bearer)');
console.log('Auto-Start   : BLE -> LSL + local cached HF model (0 bytes network)');
console.log('================================================================');

const workerEnv = {
  ...process.env,
  CACF_SANDBOX_HOST: '127.0.0.1',
  CACF_SANDBOX_PORT: '8765',
  CACF_DEV_NO_AUTH: '1',
  CACF_AUTO_START_BLE_LSL: process.env.CACF_AUTO_START_BLE_LSL ?? '1',
  CACF_AUTO_LOAD_CACHED_MODEL: process.env.CACF_AUTO_LOAD_CACHED_MODEL ?? '1',
};

const frontendEnv = {
  ...process.env,
  PORT: frontendPort,
  CACF_AUTO_START_BLE_LSL: process.env.CACF_AUTO_START_BLE_LSL ?? '1',
  CACF_AUTO_LOAD_CACHED_MODEL: process.env.CACF_AUTO_LOAD_CACHED_MODEL ?? '1',
};

const workerProc = fs.existsSync(workerScript)
  ? spawn(pythonBin, [workerScript], {
      cwd: rootDir,
      env: workerEnv,
      stdio: 'inherit',
      shell: false,
    })
  : null;

const nextCmd = process.platform === 'win32' ? 'npm.cmd' : 'npm';
const nextArgs = isProd ? ['run', 'start'] : ['run', 'dev'];
const frontendProc = spawn(nextCmd, nextArgs, {
  cwd: rootDir,
  env: frontendEnv,
  stdio: 'inherit',
  shell: false,
});

// Watch sandbox/cacf_sandbox_worker.py and trigger Blue-Green reload automatically on change
let reloadTimer = null;
let lastMtimeMs = fs.existsSync(workerScript)
  ? fs.statSync(workerScript).mtimeMs
  : 0;

if (fs.existsSync(workerScript)) {
  fs.watch(path.dirname(workerScript), (_event, filename) => {
    if (filename !== 'cacf_sandbox_worker.py') return;
    clearTimeout(reloadTimer);
    reloadTimer = setTimeout(async () => {
      try {
        const st = fs.statSync(workerScript);
        if (st.mtimeMs === lastMtimeMs) return;
        lastMtimeMs = st.mtimeMs;
        console.log('[dev-unified] Обнаружено изменение cacf_sandbox_worker.py → Blue-Green своп...');
        const res = await fetch(
          `http://127.0.0.1:${frontendPort}/api/system/updates`,
          {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              Host: `127.0.0.1:${frontendPort}`,
            },
            body: JSON.stringify({ action: 'apply_local_worker_reload' }),
          }
        );
        const data = await res.json().catch(() => ({}));
        console.log('[dev-unified]', data.detailRu || `HTTP ${res.status}`);
      } catch (err) {
        console.warn('[dev-unified] Ожидание готовности фронтенда для свопа:', err.message);
      }
    }, 600);
  });
}

function shutdown(signal) {
  console.log(`\n[dev-unified] Остановка (${signal})...`);
  try {
    if (workerProc && !workerProc.killed) workerProc.kill('SIGTERM');
  } catch {
    // ignore
  }
  try {
    if (frontendProc && !frontendProc.killed) frontendProc.kill('SIGTERM');
  } catch {
    // ignore
  }
  process.exit(0);
}

process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));

frontendProc.on('exit', (code) => {
  try {
    if (workerProc && !workerProc.killed) workerProc.kill('SIGTERM');
  } catch {
    // ignore
  }
  process.exit(code ?? 0);
});
