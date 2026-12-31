import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { NextRequest, NextResponse } from 'next/server';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const BLE_BRIDGE_PATH = path.join(process.cwd(), 'sandbox', 'direct_ble_to_lsl.py');

export async function GET(req: NextRequest) {
  try {
    const source = await readFile(BLE_BRIDGE_PATH, 'utf8');

    if (req.nextUrl.searchParams.get('raw') === '1') {
      return new NextResponse(source, {
        status: 200,
        headers: {
          'Content-Type': 'text/x-python; charset=utf-8',
          'Content-Disposition': 'attachment; filename="direct_ble_to_lsl.py"',
          'Cache-Control': 'no-store',
        },
      });
    }

    return NextResponse.json(
      {
        filename: 'direct_ble_to_lsl.py',
        sourcePath: 'sandbox/direct_ble_to_lsl.py',
        source,
      },
      { headers: { 'Cache-Control': 'no-store' } }
    );
  } catch (err) {
    const detail = err instanceof Error ? err.message : 'Unable to read BLE bridge source';
    return NextResponse.json(
      {
        error: 'ble_bridge_source_unavailable',
        detail,
      },
      { status: 500 }
    );
  }
}
