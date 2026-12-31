import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { NextRequest, NextResponse } from 'next/server';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const WORKER_PATH = path.join(process.cwd(), 'sandbox', 'cacf_sandbox_worker.py');

export async function GET(req: NextRequest) {
  try {
    const source = await readFile(WORKER_PATH, 'utf8');
    const versionMatch =
      source.match(/^WORKER_VERSION\s*=\s*"([^"]+)"/m) ??
      source.match(/"worker_version"\s*:\s*"([^"]+)"/);
    const version = versionMatch?.[1] ?? '1.6.0';

    if (req.nextUrl.searchParams.get('raw') === '1') {
      return new NextResponse(source, {
        status: 200,
        headers: {
          'Content-Type': 'text/x-python; charset=utf-8',
          'Content-Disposition': 'attachment; filename="cacf_sandbox_worker.py"',
          'Cache-Control': 'no-store',
        },
      });
    }

    return NextResponse.json(
      {
        filename: 'cacf_sandbox_worker.py',
        version,
        sourcePath: 'sandbox/cacf_sandbox_worker.py',
        source,
      },
      { headers: { 'Cache-Control': 'no-store' } }
    );
  } catch (err) {
    const detail = err instanceof Error ? err.message : 'Unable to read worker source';
    return NextResponse.json(
      {
        error: 'worker_source_unavailable',
        detail,
      },
      { status: 500 }
    );
  }
}
