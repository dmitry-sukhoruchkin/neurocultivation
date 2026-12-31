import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { NextResponse } from 'next/server';
import {
  ARCHITECTURE_NODES,
  CodebaseFileFact,
  evaluateArchitectureAudit,
} from '@/lib/architecture-self-model';
import { NEURAL_FM_REGISTRY } from '@/lib/model-hub';
import { SANDBOX_PROXY_ENDPOINTS } from '@/lib/sandbox-proxy';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const INFRA_AUDIT_FILES = [
  'docker-compose.yml',
  'Dockerfile.runpod',
  'sandbox/Dockerfile.sandbox',
  'scripts/runpod-all-in-one.sh',
  'README.md',
];

const EXTRA_UI_AUDIT_FILES = [
  'components/FreeEegWorkbench.tsx',
  'components/CreativeArenaWorkbench.tsx',
];

const DECLARED_PROXY_ENDPOINTS = [...SANDBOX_PROXY_ENDPOINTS];

const CONTENT_REQUIRED_FILES = new Set<string>([
  'sandbox/cacf_sandbox_worker.py',
  'sandbox/direct_ble_to_lsl.py',
  'lib/sandbox-bridge.ts',
  'lib/model-hub.ts',
  'lib/creative-arena.ts',
  'lib/freeeeg-ble.ts',
  'lib/cothink-engine.ts',
  'app/api/arena/step/route.ts',
  ...EXTRA_UI_AUDIT_FILES,
  ...INFRA_AUDIT_FILES,
]);

export async function GET() {
  const root = process.cwd();
  const pathsToInspect = Array.from(
    new Set<string>([
      ...ARCHITECTURE_NODES.map((n) => n.path),
      ...EXTRA_UI_AUDIT_FILES,
      ...INFRA_AUDIT_FILES,
    ])
  );

  const files: Record<string, CodebaseFileFact> = {};

  await Promise.all(
    pathsToInspect.map(async (relPath) => {
      const absPath = path.join(root, relPath);
      try {
        const content = await readFile(absPath, 'utf8');
        files[relPath] = {
          path: relPath,
          exists: true,
          bytes: Buffer.byteLength(content, 'utf8'),
          lines: content.split('\n').length,
          ...(CONTENT_REQUIRED_FILES.has(relPath) ? { content } : {}),
        };
      } catch {
        files[relPath] = {
          path: relPath,
          exists: false,
          bytes: 0,
          lines: 0,
        };
      }
    })
  );

  const report = evaluateArchitectureAudit({
    timestampIso: new Date().toISOString(),
    files,
    declaredNeuralFmIds: NEURAL_FM_REGISTRY.map((m) => m.id),
    declaredProxyEndpoints: DECLARED_PROXY_ENDPOINTS,
  });

  return NextResponse.json(report, {
    headers: { 'Cache-Control': 'no-store' },
  });
}
