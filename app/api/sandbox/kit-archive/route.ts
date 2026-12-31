import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { NextResponse } from 'next/server';
import { buildZipArchive, ZipEntryInput } from '@/lib/zip-builder';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

/**
 * Strict allowlist of canonical Docker + Sandbox files bundled into
 * cacf-docker-sandbox-kit.zip (no user-controlled paths, no secrets).
 */
const SANDBOX_KIT_ARCHIVE_MANIFEST: ReadonlyArray<{
  relPath: string;
  executable?: boolean;
}> = [
  { relPath: 'docker-compose.yml' },
  { relPath: 'Dockerfile.frontend' },
  { relPath: 'Dockerfile.runpod' },
  { relPath: 'sandbox/Dockerfile.sandbox' },
  { relPath: 'sandbox/cacf_sandbox_worker.py', executable: true },
  { relPath: 'sandbox/direct_ble_to_lsl.py', executable: true },
  { relPath: 'scripts/dev-unified.mjs', executable: true },
  { relPath: 'scripts/runpod-all-in-one.sh', executable: true },
];

export async function GET() {
  const root = process.cwd();
  const entries: ZipEntryInput[] = [];

  for (const item of SANDBOX_KIT_ARCHIVE_MANIFEST) {
    const absPath = path.join(root, item.relPath);
    try {
      const content = await readFile(absPath);
      entries.push({
        path: item.relPath,
        content,
        executable: item.executable,
      });
    } catch {
      return NextResponse.json(
        {
          error: 'kit_file_missing',
          detail: `Required sandbox kit file missing: ${item.relPath}`,
        },
        { status: 500 }
      );
    }
  }

  const zipBuf = buildZipArchive(entries);

  return new NextResponse(new Uint8Array(zipBuf), {
    status: 200,
    headers: {
      'Content-Type': 'application/zip',
      'Content-Disposition': 'attachment; filename="cacf-docker-sandbox-kit.zip"',
      'Content-Length': String(zipBuf.length),
      'Cache-Control': 'no-store',
    },
  });
}
