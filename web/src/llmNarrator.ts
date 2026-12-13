export type AiProvider = 'gemini' | 'openai' | 'anthropic' | 'custom';

/**
 * Optional built-in Cloudflare Worker proxy URL (set via VITE_AI_PROXY_URL at build time).
 * When configured, AI Explain and Scan Deal work out of the box with zero user API key,
 * while users can still override with their own key in AI Settings.
 */
export const BUILTIN_AI_PROXY_URL = (
  (import.meta.env?.VITE_AI_PROXY_URL as string | undefined) || ''
)
  .trim()
  .replace(/\/+$/, '');

export function hasBuiltinAiProxy(): boolean {
  return Boolean(BUILTIN_AI_PROXY_URL);
}

export interface AiConfig {
  provider: AiProvider;
  apiKey: string;
  model: string;
  baseUrl?: string;
  autoExplain: boolean;
}

export interface ProviderPreset {
  id: AiProvider;
  label: string;
  shortLabel: string;
  defaultModel: string;
  models: string[];
  keyPlaceholder: string;
  keyHelpUrl?: string;
  keyHelpLabel?: string;
  requiresKey: boolean;
}

export const AI_PROVIDER_PRESETS: Record<AiProvider, ProviderPreset> = {
  gemini: {
    id: 'gemini',
    label: 'Google Gemini',
    shortLabel: 'Gemini',
    defaultModel: 'gemini-3.5-flash-lite',
    models: ['gemini-3.5-flash-lite', 'gemini-2.5-pro'],
    keyPlaceholder: 'AIza...',
    keyHelpUrl: 'https://aistudio.google.com/apikey',
    keyHelpLabel: 'Get a Gemini key (free tier)',
    requiresKey: true,
  },
  openai: {
    id: 'openai',
    label: 'OpenAI',
    shortLabel: 'OpenAI',
    defaultModel: 'gpt-4.1-mini',
    models: ['gpt-4.1-mini', 'gpt-4o-mini', 'gpt-4.1'],
    keyPlaceholder: 'sk-...',
    keyHelpUrl: 'https://platform.openai.com/api-keys',
    keyHelpLabel: 'OpenAI API keys',
    requiresKey: true,
  },
  anthropic: {
    id: 'anthropic',
    label: 'Anthropic Claude',
    shortLabel: 'Claude',
    defaultModel: 'claude-sonnet-4-20250514',
    models: ['claude-sonnet-4-20250514', 'claude-3-5-haiku-latest'],
    keyPlaceholder: 'sk-ant-...',
    keyHelpUrl: 'https://console.anthropic.com/settings/keys',
    keyHelpLabel: 'Anthropic Console',
    requiresKey: true,
  },
  custom: {
    id: 'custom',
    label: 'OpenAI-Compatible',
    shortLabel: 'Custom',
    defaultModel: 'llama3.1',
    models: [],
    keyPlaceholder: 'API key (optional for local Ollama)',
    requiresKey: false,
  },
};

const CONFIG_STORAGE_KEY = 'sure_tricks_ai_config_v1';
const LEGACY_GEMINI_KEY = 'sure_tricks_gemini_key';

export function getDefaultAiConfig(): AiConfig {
  return {
    provider: 'gemini',
    apiKey: '',
    model: AI_PROVIDER_PRESETS.gemini.defaultModel,
    baseUrl: '',
    autoExplain: false,
  };
}

export function loadAiConfig(): AiConfig {
  const fallback = getDefaultAiConfig();
  try {
    const raw = localStorage.getItem(CONFIG_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<AiConfig>;
      const provider: AiProvider =
        parsed.provider && parsed.provider in AI_PROVIDER_PRESETS ? parsed.provider : 'gemini';
      const preset = AI_PROVIDER_PRESETS[provider];
      return {
        provider,
        apiKey: typeof parsed.apiKey === 'string' ? parsed.apiKey : '',
        model:
          typeof parsed.model === 'string' && parsed.model.trim()
            ? parsed.model.trim()
            : preset.defaultModel,
        baseUrl: typeof parsed.baseUrl === 'string' ? parsed.baseUrl : '',
        autoExplain: Boolean(parsed.autoExplain),
      };
    }
    // Migrate legacy Gemini key if present
    const legacyKey = localStorage.getItem(LEGACY_GEMINI_KEY) || '';
    if (legacyKey) {
      return { ...fallback, apiKey: legacyKey };
    }
  } catch {
    // Ignore storage errors
  }
  return fallback;
}

export function saveAiConfig(config: AiConfig): void {
  const clean: AiConfig = {
    provider: config.provider,
    apiKey: config.apiKey.trim(),
    model: config.model.trim() || AI_PROVIDER_PRESETS[config.provider].defaultModel,
    baseUrl: config.baseUrl?.trim() || '',
    autoExplain: Boolean(config.autoExplain),
  };
  try {
    localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(clean));
    // Keep legacy Gemini key synced so Scan Deal shares it automatically
    if (clean.provider === 'gemini') {
      if (clean.apiKey) {
        localStorage.setItem(LEGACY_GEMINI_KEY, clean.apiKey);
      } else {
        localStorage.removeItem(LEGACY_GEMINI_KEY);
      }
    }
  } catch {
    // Ignore storage errors
  }
}

export function clearAiKey(): AiConfig {
  const current = loadAiConfig();
  const cleared: AiConfig = { ...current, apiKey: '', autoExplain: false };
  saveAiConfig(cleared);
  try {
    localStorage.removeItem(LEGACY_GEMINI_KEY);
  } catch {
    // Ignore
  }
  return cleared;
}

export function isAiConfigured(config: AiConfig): boolean {
  if (config.provider === 'custom') {
    if (config.baseUrl?.trim() && config.model.trim()) return true;
  } else if (config.apiKey.trim()) {
    return true;
  }
  return hasBuiltinAiProxy();
}

export function isUsingBuiltinProxy(config: AiConfig): boolean {
  if (config.provider === 'custom') {
    return !(config.baseUrl?.trim() && config.model.trim()) && hasBuiltinAiProxy();
  }
  return !config.apiKey.trim() && hasBuiltinAiProxy();
}

export interface LiveExplainInput {
  title: string;
  contract: string;
  target: number;
  trump: string;
  north: string;
  south: string;
  playedCards: string[];
  ddWinPct: number;
  bestLine: {
    probPct: number;
    leads: string[];
    clauses: string[];
    failClauses?: string[];
  };
  altLines: {
    probPct: number;
    leads: string[];
    clauses: string[];
    failClauses?: string[];
    gainsOverBestPct?: number;
    givesUpVsBestPct?: number;
  }[];
}

export interface LiveAiExplanation {
  bestSummary: string;
  whyNot100: string;
  altComparison: string;
  altSummaries?: string[];
}

const explanationCache = new Map<string, LiveAiExplanation>();

function buildCacheKey(input: LiveExplainInput, config: AiConfig): string {
  return JSON.stringify({
    p: config.provider,
    m: config.model,
    t: input.target,
    tr: input.trump,
    n: input.north,
    s: input.south,
    pl: input.playedCards,
    b: [input.bestLine.probPct, input.bestLine.leads.slice(0, 3)],
    a: input.altLines.slice(0, 2).map((x) => [x.probPct, x.leads.slice(0, 3)]),
  });
}

function buildExplainPrompt(input: LiveExplainInput): string {
  const bestLeads = input.bestLine.leads.slice(0, 3).join(', ') || '(optimal)';
  const failBlock =
    input.bestLine.failClauses && input.bestLine.failClauses.length > 0
      ? `Layouts where Best FAILS (${(100 - input.bestLine.probPct).toFixed(1)}%):\n  - ${input.bestLine.failClauses.slice(0, 6).join('\n  - ')}`
      : '';
  const altBlock = input.altLines
    .slice(0, 2)
    .map((a, i) => {
      const diff =
        a.gainsOverBestPct !== undefined && a.givesUpVsBestPct !== undefined
          ? ` [gains +${a.gainsOverBestPct.toFixed(1)}% over Best, gives up -${a.givesUpVsBestPct.toFixed(1)}%]`
          : '';
      return `Alt #${i + 1} (${a.leads.slice(0, 3).join(', ')}, ${a.probPct.toFixed(1)}%${diff}): wins on [${a.clauses.slice(0, 4).join('; ')}]`;
    })
    .join('\n');

  return [
    'You are a world-class bridge coach explaining exact single-dummy solver output in crisp, natural bridge English for a phone/web UI.',
    'Return ONLY valid JSON with keys: "bestSummary", "whyNot100", "altComparison", "altSummaries" (array of 1 ultra-tight string per Alt line, matching altLines order).',
    'Style rules:',
    '- Ultra-tight bridge phrasing (<= 18 words per line), e.g. "Draws trumps — wins all 2-1 spades; fails on 3-0 spades with West 5-6 clubs."',
    '- For each entry in altSummaries, contrast directly against Best using "Gains X; gives up Y" (no raw boolean formulas, no "and/or/not (...)", no arrows ->).',
    '- Refer to play sequences by significant trick plays separated by commas (e.g. "♣A, ♣K" or "♥6 (discarding ♠Q), ♥K").',
    '- Matter-of-fact tone; no exclamation marks.',
    '- bestSummary: 1 short sentence summarizing what Best plays for.',
    '- whyNot100: 1 short sentence explaining the exact failing layouts (or "100% guaranteed against every layout" if 100%).',
    '- altComparison: 1 short sentence contrasting Best against the Alt line(s) (or empty string if no alt).',
    '',
    `Deal: ${input.title} (${input.contract}, target ${input.target} tricks, trump ${input.trump})`,
    `North: ${input.north} | South: ${input.south}`,
    input.playedCards.length > 0 ? `Played so far: ${input.playedCards.join(' ')}` : '',
    `Best line: ${bestLeads} — SD ${input.bestLine.probPct.toFixed(1)}% vs DD ${input.ddWinPct.toFixed(1)}%`,
    `Winning clauses:\n  - ${input.bestLine.clauses.slice(0, 6).join('\n  - ')}`,
    failBlock,
    altBlock,
  ]
    .filter(Boolean)
    .join('\n');
}

function parseJsonResponse(raw: string): LiveAiExplanation {
  const cleaned = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  const parsed = JSON.parse(cleaned) as Partial<LiveAiExplanation>;
  return {
    bestSummary: parsed.bestSummary || '',
    whyNot100: parsed.whyNot100 || '',
    altComparison: parsed.altComparison || '',
    altSummaries: Array.isArray(parsed.altSummaries)
      ? parsed.altSummaries.map((s) => String(s || ''))
      : [],
  };
}

async function callGemini(prompt: string, config: AiConfig): Promise<string> {
  const model = config.model.trim() || AI_PROVIDER_PRESETS.gemini.defaultModel;
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(config.apiKey.trim())}`;
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      contents: [{ parts: [{ text: prompt }] }],
      generationConfig: {
        temperature: 0.25,
        responseMimeType: 'application/json',
      },
    }),
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Gemini error (${res.status}): ${errText.slice(0, 140)}`);
  }
  const data = await res.json();
  const raw = data?.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!raw) throw new Error('Empty response from Gemini.');
  return raw;
}

async function callOpenAiCompatible(
  prompt: string,
  config: AiConfig,
  endpointBase: string,
  label: string,
): Promise<string> {
  const model = config.model.trim() || AI_PROVIDER_PRESETS[config.provider].defaultModel;
  const base = endpointBase.replace(/\/+$/, '');
  const url = base.endsWith('/chat/completions') ? base : `${base}/chat/completions`;
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (config.apiKey.trim()) {
    headers.Authorization = `Bearer ${config.apiKey.trim()}`;
  }
  const res = await fetch(url, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      model,
      temperature: 0.25,
      response_format: { type: 'json_object' },
      messages: [
        { role: 'system', content: 'Return ONLY valid JSON.' },
        { role: 'user', content: prompt },
      ],
    }),
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`${label} error (${res.status}): ${errText.slice(0, 140)}`);
  }
  const data = await res.json();
  const raw = data?.choices?.[0]?.message?.content;
  if (!raw) throw new Error(`Empty response from ${label}.`);
  return raw;
}

async function callAnthropic(prompt: string, config: AiConfig): Promise<string> {
  const model = config.model.trim() || AI_PROVIDER_PRESETS.anthropic.defaultModel;
  const res = await fetch('https://api.anthropic.com/v1/messages', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-api-key': config.apiKey.trim(),
      'anthropic-version': '2023-06-01',
      'anthropic-dangerous-direct-browser-access': 'true',
    },
    body: JSON.stringify({
      model,
      max_tokens: 512,
      temperature: 0.25,
      messages: [{ role: 'user', content: prompt }],
    }),
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Anthropic error (${res.status}): ${errText.slice(0, 140)}`);
  }
  const data = await res.json();
  const raw = data?.content?.[0]?.text;
  if (!raw) throw new Error('Empty response from Anthropic.');
  return raw;
}

async function callBuiltinProxy(prompt: string): Promise<string> {
  const res = await fetch(`${BUILTIN_AI_PROXY_URL}/explain`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt }),
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Built-in AI error (${res.status}): ${errText.slice(0, 140)}`);
  }
  const data = await res.json();
  const raw = data?.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!raw) throw new Error('Empty response from built-in AI.');
  return raw;
}

export async function explainPositionWithAi(
  input: LiveExplainInput,
  config: AiConfig,
): Promise<LiveAiExplanation> {
  if (!isAiConfigured(config)) {
    throw new Error('Configure an AI provider in AI Settings first.');
  }
  const useProxy = isUsingBuiltinProxy(config);
  const cacheKey = buildCacheKey(input, useProxy ? { ...config, provider: 'gemini', model: 'builtin-proxy' } : config);
  const cached = explanationCache.get(cacheKey);
  if (cached) return cached;

  const prompt = buildExplainPrompt(input);
  let rawText: string;
  if (useProxy) {
    rawText = await callBuiltinProxy(prompt);
  } else if (config.provider === 'gemini') {
    rawText = await callGemini(prompt, config);
  } else if (config.provider === 'openai') {
    rawText = await callOpenAiCompatible(prompt, config, 'https://api.openai.com/v1', 'OpenAI');
  } else if (config.provider === 'anthropic') {
    rawText = await callAnthropic(prompt, config);
  } else {
    const baseUrl = config.baseUrl?.trim();
    if (!baseUrl) {
      throw new Error('Enter a Base URL for your custom OpenAI-compatible endpoint.');
    }
    rawText = await callOpenAiCompatible(prompt, config, baseUrl, 'Custom AI');
  }

  const parsed = parseJsonResponse(rawText);
  explanationCache.set(cacheKey, parsed);
  return parsed;
}
