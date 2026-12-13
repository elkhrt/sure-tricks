export interface Env {
  GEMINI_API_KEY: string;
  GEMINI_MODEL?: string;
  ALLOWED_ORIGINS?: string;
  EXPLAIN_LIMIT_PER_10M?: string;
  SCAN_LIMIT_PER_10M?: string;
}

const MAX_EXPLAIN_BYTES = 24 * 1024; // 24 KB
const MAX_SCAN_BYTES = 3 * 1024 * 1024; // 3 MB
const RATE_WINDOW_SECS = 600; // 10 minutes

function getAllowedOrigins(env: Env): Set<string> {
  const raw =
    env.ALLOWED_ORIGINS ||
    'https://elkhrt.github.io,http://localhost:5173,http://localhost:5174,capacitor://localhost,http://localhost,https://localhost';
  return new Set(
    raw
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean),
  );
}

function corsHeaders(origin: string | null, allowed: Set<string>): Record<string, string> {
  const allowOrigin = origin && allowed.has(origin) ? origin : 'https://elkhrt.github.io';
  return {
    'Access-Control-Allow-Origin': allowOrigin,
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Access-Control-Max-Age': '86400',
    Vary: 'Origin',
  };
}

function jsonResponse(
  body: unknown,
  status: number,
  headers: Record<string, string>,
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      ...headers,
    },
  });
}

async function checkRateLimit(
  ip: string,
  bucket: 'explain' | 'scan',
  limit: number,
): Promise<{ allowed: boolean; remaining: number }> {
  const cache = caches.default;
  const windowId = Math.floor(Date.now() / (RATE_WINDOW_SECS * 1000));
  const key = new Request(`https://rate.sure-tricks.internal/${bucket}/${encodeURIComponent(ip)}/${windowId}`);
  const hit = await cache.match(key);
  let count = 0;
  if (hit) {
    const parsed = Number(await hit.text());
    if (Number.isFinite(parsed)) count = parsed;
  }
  if (count >= limit) {
    return { allowed: false, remaining: 0 };
  }
  const next = count + 1;
  await cache.put(
    key,
    new Response(String(next), {
      headers: { 'Cache-Control': `public, max-age=${RATE_WINDOW_SECS}` },
    }),
  );
  return { allowed: true, remaining: Math.max(0, limit - next) };
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const origin = request.headers.get('Origin');
    const allowedOrigins = getAllowedOrigins(env);
    const cors = corsHeaders(origin, allowedOrigins);

    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: cors });
    }

    if (url.pathname === '/health' && request.method === 'GET') {
      return jsonResponse(
        {
          ok: true,
          service: 'sure-tricks-ai-proxy',
          configured: Boolean(env.GEMINI_API_KEY),
          model: env.GEMINI_MODEL || 'gemini-3.5-flash-lite',
        },
        200,
        cors,
      );
    }

    // Reject disallowed browser origins on POST endpoints
    if (origin && !allowedOrigins.has(origin)) {
      return jsonResponse({ error: 'Origin not allowed.' }, 403, cors);
    }

    if (request.method !== 'POST') {
      return jsonResponse({ error: 'Method not allowed.' }, 405, cors);
    }

    if (!env.GEMINI_API_KEY) {
      return jsonResponse(
        { error: 'Proxy Gemini API key is not configured on the Worker.' },
        503,
        cors,
      );
    }

    const isExplain = url.pathname === '/explain';
    const isScan = url.pathname === '/scan';
    if (!isExplain && !isScan) {
      return jsonResponse({ error: 'Not found. Use POST /explain or POST /scan.' }, 404, cors);
    }

    const contentLength = Number(request.headers.get('Content-Length') || '0');
    const maxBytes = isExplain ? MAX_EXPLAIN_BYTES : MAX_SCAN_BYTES;
    if (contentLength > maxBytes) {
      return jsonResponse({ error: 'Request payload too large.' }, 413, cors);
    }

    const ip = request.headers.get('CF-Connecting-IP') || 'unknown';
    const limit = isExplain
      ? Number(env.EXPLAIN_LIMIT_PER_10M || '30')
      : Number(env.SCAN_LIMIT_PER_10M || '15');

    const rl = await checkRateLimit(ip, isExplain ? 'explain' : 'scan', limit);
    if (!rl.allowed) {
      console.log(JSON.stringify({ event: 'rate_limited', path: url.pathname, ip }));
      return jsonResponse(
        {
          error:
            'Rate limit reached for the free built-in AI quota. Wait a few minutes or add your own API key in AI Settings.',
        },
        429,
        cors,
      );
    }

    let bodyText: string;
    try {
      bodyText = await request.text();
      if (bodyText.length > maxBytes) {
        return jsonResponse({ error: 'Request payload too large.' }, 413, cors);
      }
    } catch {
      return jsonResponse({ error: 'Failed to read request body.' }, 400, cors);
    }

    let payload: Record<string, unknown>;
    try {
      payload = JSON.parse(bodyText) as Record<string, unknown>;
    } catch {
      return jsonResponse({ error: 'Invalid JSON body.' }, 400, cors);
    }

    const model = (env.GEMINI_MODEL || 'gemini-3.5-flash-lite').trim();
    const geminiUrl = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(env.GEMINI_API_KEY)}`;

    let geminiBody: Record<string, unknown>;
    if (isExplain) {
      const prompt = typeof payload.prompt === 'string' ? payload.prompt.trim() : '';
      if (!prompt || prompt.length > 16000) {
        return jsonResponse({ error: 'Invalid or missing prompt.' }, 400, cors);
      }
      geminiBody = {
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: {
          temperature: 0.25,
          maxOutputTokens: 512,
          responseMimeType: 'application/json',
        },
      };
    } else {
      // /scan accepts the exact Gemini generateContent payload shape (or structured fields)
      if (payload.contents && payload.generationConfig) {
        geminiBody = {
          ...(payload.systemInstruction ? { systemInstruction: payload.systemInstruction } : {}),
          contents: payload.contents,
          generationConfig: {
            ...(payload.generationConfig as Record<string, unknown>),
            temperature: 0.1,
            responseMimeType: 'application/json',
          },
        };
      } else {
        return jsonResponse({ error: 'Invalid scan payload.' }, 400, cors);
      }
    }

    const startMs = Date.now();
    let upstream: Response;
    try {
      upstream = await fetch(geminiUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(geminiBody),
      });
    } catch (err) {
      console.error(
        JSON.stringify({
          event: 'upstream_error',
          path: url.pathname,
          message: err instanceof Error ? err.message : String(err),
        }),
      );
      return jsonResponse({ error: 'Could not reach Gemini API.' }, 502, cors);
    }

    const upstreamText = await upstream.text();
    console.log(
      JSON.stringify({
        event: 'proxy_complete',
        path: url.pathname,
        status: upstream.status,
        elapsedMs: Date.now() - startMs,
        remaining: rl.remaining,
      }),
    );

    return new Response(upstreamText, {
      status: upstream.status,
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'X-RateLimit-Remaining': String(rl.remaining),
        ...cors,
      },
    });
  },
};
