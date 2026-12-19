import { NextRequest, NextResponse } from 'next/server';

// Resolve compliance/agentic backend base URL from env with :8001 default
const COMPLIANCE_BASE_URL = (
  process.env.COMPLIANCE_API_BASE_URL ||
  process.env.NEXT_PUBLIC_COMPLIANCE_API_URL ||
  'http://127.0.0.1:8001'
).replace(/\/+$/, '');

export async function POST(req: NextRequest) {
  try {
    // Parse and validate incoming prompt from the agentic UI
    const body = (await req.json()) as { prompt?: unknown };
    const prompt = typeof body.prompt === 'string' ? body.prompt.trim() : '';

    if (!prompt) {
      return NextResponse.json(
        { error: 'Prompt is required and must be a non-empty string.' },
        { status: 400 }
      );
    }

    // Forward to Django Ninja single-agent endpoint mounted under /api/agentic/graph/run
    const targetUrl = `${COMPLIANCE_BASE_URL}/api/agentic/graph/run`;
    const upstream = await fetch(targetUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt }),
    });

    const rawText = await upstream.text();
    let parsed: unknown = null;
    try {
      parsed = rawText ? JSON.parse(rawText) : {};
    } catch {
      parsed = { detail: rawText };
    }

    if (!upstream.ok) {
      return NextResponse.json(
        {
          error:
            typeof parsed === 'object' && parsed !== null && 'error' in parsed
              ? String((parsed as { error: unknown }).error)
              : `Backend agentic error (${upstream.status})`,
          details: parsed,
        },
        { status: upstream.status }
      );
    }

    return NextResponse.json(parsed, { status: 200 });
  } catch (err) {
    const message =
      err instanceof Error ? err.message : 'Unable to reach single-agent backend.';
    return NextResponse.json({ error: message }, { status: 502 });
  }
}