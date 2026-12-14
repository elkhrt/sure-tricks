import type { PlayerName, ShowcaseAuction, SuitName, TrumpName } from './types';
import { RANKS, SUITS, rankValue } from './bridge';

export interface ScannedDeal {
  north: string; // PBN S.H.D.C, e.g. "AK92.A2.." (always rotated so Dummy = North)
  south: string; // PBN S.H.D.C (always rotated so Declarer = South)
  oppCards?: string; // only for partial endgames with fewer than 13 cards per hand
  trump: TrumpName;
  lead: PlayerName;
  /** Optional opening lead card (e.g. "S4"), played immediately by the opening leader */
  openingLead?: string;
  pinnedEast: string[]; // e.g. ["HA"]
  pinnedWest: string[]; // e.g. ["SK"]
  notes: string;
  /** Detected contract string, e.g. "4♠", "3NT", "6♣x" */
  contract?: string;
  /** Contract trick target (level + 6, e.g. 10 for 4♠) */
  target?: number;
  /** Rotated auction (dealer rotated so South = Declarer) */
  auction?: ShowcaseAuction | null;
  /** Original compass seat of declarer in the source diagram before rotating to South */
  originalDeclarer?: PlayerName;
  /** Original compass hands extracted from the image (allows switching declarer to any seat) */
  rawHands?: Partial<Record<PlayerName, string>>;
  /** Original compass lead before rotation */
  rawLead?: PlayerName;
  /** Original pinned cards by compass seat before rotation */
  rawPins?: Partial<Record<PlayerName, string[]>>;
  /** Original unrotated auction before seat rotation */
  rawAuction?: ShowcaseAuction | null;
}

export function parseContractTarget(contract?: string): number | undefined {
  if (!contract) return undefined;
  const m = contract.trim().match(/^([1-7])/);
  return m ? Number(m[1]) + 6 : undefined;
}

export function sanitizeContract(raw: unknown): string | undefined {
  if (typeof raw !== 'string') return undefined;
  let s = raw.trim().toUpperCase().replace(/\s+/g, '');
  if (!s) return undefined;
  s = s
    .replace(/NOTRUMP|NO-TRUMP/g, 'NT')
    .replace(/SPADES?|♠/g, '♠')
    .replace(/HEARTS?|♥/g, '♥')
    .replace(/DIAMONDS?|♦/g, '♦')
    .replace(/CLUBS?|♣/g, '♣');
  const m = s.match(/^([1-7])(NT|S|H|D|C|♠|♥|♦|♣)(XX|X)?$/);
  if (!m) return undefined;
  const strainMap: Record<string, string> = {
    S: '♠',
    H: '♥',
    D: '♦',
    C: '♣',
    NT: 'NT',
    '♠': '♠',
    '♥': '♥',
    '♦': '♦',
    '♣': '♣',
  };
  const dbl = m[3] ? m[3].toLowerCase() : '';
  return `${m[1]}${strainMap[m[2]]}${dbl}`;
}

export function sanitizeBid(raw: string): string | null {
  let s = raw.trim();
  if (!s) return null;
  const up = s.toUpperCase().replace(/\s+/g, '');
  if (up === 'P' || up === 'PASS' || up === '-') return 'Pass';
  if (up === 'X' || up === 'DBL' || up === 'DOUBLE') return 'X';
  if (up === 'XX' || up === 'RDBL' || up === 'REDOUBLE') return 'XX';
  const m = up.match(/^([1-7])(NT|N|S|H|D|C|♠|♥|♦|♣)$/);
  if (!m) return null;
  const map: Record<string, string> = {
    NT: 'NT',
    N: 'NT',
    S: '♠',
    H: '♥',
    D: '♦',
    C: '♣',
    '♠': '♠',
    '♥': '♥',
    '♦': '♦',
    '♣': '♣',
  };
  return `${m[1]}${map[m[2]]}`;
}

const COMPASS: PlayerName[] = ['N', 'E', 'S', 'W'];

export function seatPartner(seat: PlayerName): PlayerName {
  return COMPASS[(COMPASS.indexOf(seat) + 2) % 4];
}

export function seatLho(seat: PlayerName): PlayerName {
  return COMPASS[(COMPASS.indexOf(seat) + 1) % 4];
}

export function seatRho(seat: PlayerName): PlayerName {
  return COMPASS[(COMPASS.indexOf(seat) + 3) % 4];
}

/**
 * Rotates a compass seat so that `declarer` maps to South ('S'),
 * partner maps to North ('N'), LHO maps to West ('W'), and RHO maps to East ('E').
 */
export function rotateSeatToSouthDeclarer(seat: PlayerName, declarer: PlayerName): PlayerName {
  const delta = (2 - COMPASS.indexOf(declarer) + 4) % 4;
  return COMPASS[(COMPASS.indexOf(seat) + delta) % 4];
}

export interface RotatedDealView {
  north: string;
  south: string;
  lead: PlayerName;
  pinnedEast: string[];
  pinnedWest: string[];
  auction: ShowcaseAuction | null;
  rotationSummary: string | null;
}

/**
 * Deterministically rotates extracted compass hands, lead, defender pins, and auction dealer
 * so that `declarer` sits South and dummy sits North.
 */
export function projectDealForDeclarer(
  rawHands: Partial<Record<PlayerName, string>>,
  declarer: PlayerName,
  rawLead?: PlayerName,
  rawPins?: Partial<Record<PlayerName, string[]>>,
  rawAuction?: ShowcaseAuction | null,
): RotatedDealView {
  const partner = seatPartner(declarer);
  const lho = seatLho(declarer);
  const rho = seatRho(declarer);

  const south = rawHands[declarer] ?? '';
  const north = rawHands[partner] ?? '';
  const lead = rawLead ? rotateSeatToSouthDeclarer(rawLead, declarer) : 'W';
  const pinnedWest = rawPins?.[lho] ? [...rawPins[lho]!] : [];
  const pinnedEast = rawPins?.[rho] ? [...rawPins[rho]!] : [];
  const auction: ShowcaseAuction | null =
    rawAuction && rawAuction.bids.length > 0
      ? {
          dealer: rotateSeatToSouthDeclarer(rawAuction.dealer, declarer),
          bids: [...rawAuction.bids],
        }
      : null;

  const seatFull: Record<PlayerName, string> = {
    N: 'North',
    E: 'East',
    S: 'South',
    W: 'West',
  };
  const rotationSummary =
    declarer === 'S'
      ? null
      : `Rotated ${seatFull[declarer]} → South (Declarer), ${seatFull[partner]} → North (Dummy), ${seatFull[lho]} → West (LHO)`;

  return {
    north,
    south,
    lead,
    pinnedEast,
    pinnedWest,
    auction,
    rotationSummary,
  };
}

export interface VisionSettings {
  apiKey: string;
  model: string;
  proxyUrl?: string;
}

const STORAGE_KEY_API = 'sure_tricks_gemini_key';
const STORAGE_KEY_MODEL = 'sure_tricks_gemini_model';
const STORAGE_KEY_PROXY = 'sure_tricks_gemini_proxy';

export const DEFAULT_GEMINI_MODEL = 'gemini-3.5-flash-lite';

export const GEMINI_MODEL_OPTIONS = [
  { id: 'gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash-Lite (Fast & Accurate)' },
  { id: 'gemini-2.5-pro', label: 'Gemini 2.5 Pro (Best for Difficult Photos)' },
] as const;

const BUILTIN_SCAN_PROXY_URL = (
  (import.meta.env?.VITE_AI_PROXY_URL as string | undefined) || ''
)
  .trim()
  .replace(/\/+$/, '');

export function loadVisionSettings(): VisionSettings {
  try {
    const apiKey = localStorage.getItem(STORAGE_KEY_API) ?? '';
    const model = localStorage.getItem(STORAGE_KEY_MODEL) || DEFAULT_GEMINI_MODEL;
    const proxyUrl =
      localStorage.getItem(STORAGE_KEY_PROXY) ||
      (BUILTIN_SCAN_PROXY_URL ? `${BUILTIN_SCAN_PROXY_URL}/scan` : '');
    return {
      apiKey,
      model,
      proxyUrl: proxyUrl || undefined,
    };
  } catch {
    return {
      apiKey: '',
      model: DEFAULT_GEMINI_MODEL,
      proxyUrl: BUILTIN_SCAN_PROXY_URL ? `${BUILTIN_SCAN_PROXY_URL}/scan` : undefined,
    };
  }
}

export function saveVisionSettings(settings: VisionSettings): void {
  try {
    localStorage.setItem(STORAGE_KEY_API, settings.apiKey.trim());
    localStorage.setItem(STORAGE_KEY_MODEL, settings.model.trim() || DEFAULT_GEMINI_MODEL);
    if (settings.proxyUrl && settings.proxyUrl.trim()) {
      localStorage.setItem(STORAGE_KEY_PROXY, settings.proxyUrl.trim());
    } else {
      localStorage.removeItem(STORAGE_KEY_PROXY);
    }
  } catch {
    // Ignore storage errors (e.g. private browsing quota restrictions)
  }
}

export function hasVisionCredentials(settings: VisionSettings): boolean {
  return Boolean(settings.apiKey.trim() || settings.proxyUrl?.trim());
}

/**
 * Resizes large photos/screenshots via an HTML <canvas> to at most `maxDim` pixels
 * on the longest edge and encodes as JPEG (quality 0.86) for fast mobile uploads.
 */
export async function compressImageToBase64(
  file: Blob,
  maxDim = 1600,
): Promise<{ base64: string; mimeType: string }> {
  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Could not decode image file.'));
      el.src = objectUrl;
    });

    const naturalW = img.naturalWidth || img.width;
    const naturalH = img.naturalHeight || img.height;
    if (!naturalW || !naturalH) {
      throw new Error('Image has invalid dimensions.');
    }

    const scale = Math.min(1, maxDim / Math.max(naturalW, naturalH));
    const targetW = Math.max(1, Math.round(naturalW * scale));
    const targetH = Math.max(1, Math.round(naturalH * scale));

    const canvas = document.createElement('canvas');
    canvas.width = targetW;
    canvas.height = targetH;

    const ctx = canvas.getContext('2d');
    if (!ctx) {
      throw new Error('Canvas 2D context is unavailable.');
    }

    // Fill white background so transparent PNG screenshots convert cleanly to JPEG
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, targetW, targetH);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, targetW, targetH);

    const mimeType = 'image/jpeg';
    const dataUrl = canvas.toDataURL(mimeType, 0.86);
    const commaIdx = dataUrl.indexOf(',');
    if (commaIdx === -1) {
      throw new Error('Failed to encode image as base64.');
    }

    return {
      base64: dataUrl.slice(commaIdx + 1),
      mimeType,
    };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

const VALID_RANK_SET = new Set<string>(RANKS);
const VALID_SUIT_SET = new Set<string>(SUITS);

const UNICODE_SUIT_TO_LETTER: Record<string, SuitName> = {
  '♠': 'S',
  '♤': 'S',
  '♥': 'H',
  '♡': 'H',
  '♦': 'D',
  '♢': 'D',
  '♣': 'C',
  '♧': 'C',
};

/**
 * Normalizes a PBN hand string into strict `S.H.D.C` format:
 * - Uppercase, no spaces
 * - Replaces `10` with `T`
 * - Strips void dashes (`-`, `—`, `–`)
 * - Removes invalid characters and deduplicates ranks within each suit
 * - Sorts each suit high-to-low (A..2)
 */
export function sanitizePbnHand(raw: string): string {
  if (!raw || typeof raw !== 'string') return '...';

  const cleaned = raw
    .trim()
    .toUpperCase()
    .replace(/10/g, 'T')
    .replace(/\s+/g, '');

  const rawParts = cleaned.split('.');
  const parts: string[] = [];

  for (let i = 0; i < 4; i++) {
    const seg = (rawParts[i] ?? '').replace(/[-—–]/g, '');
    const seen = new Set<string>();
    const validRanks: string[] = [];
    for (const ch of seg) {
      if (VALID_RANK_SET.has(ch) && !seen.has(ch)) {
        seen.add(ch);
        validRanks.push(ch);
      }
    }
    validRanks.sort((a, b) => rankValue(b) - rankValue(a));
    parts.push(validRanks.join(''));
  }

  return parts.join('.');
}

function sanitizeCardToken(raw: string): string | null {
  if (!raw || typeof raw !== 'string') return null;
  let token = raw.trim().toUpperCase().replace(/10/g, 'T').replace(/\s+/g, '');
  if (!token) return null;

  for (const [sym, letter] of Object.entries(UNICODE_SUIT_TO_LETTER)) {
    token = token.replaceAll(sym, letter);
  }

  // Handle "<Suit><Rank>" (e.g. "SK", "HT") or "<Rank><Suit>" (e.g. "KS", "TH")
  if (token.length === 2) {
    const [a, b] = [token[0], token[1]];
    if (VALID_SUIT_SET.has(a) && VALID_RANK_SET.has(b)) {
      return `${a}${b}`;
    }
    if (VALID_RANK_SET.has(a) && VALID_SUIT_SET.has(b)) {
      return `${b}${a}`;
    }
  }
  return null;
}

function sanitizeCardList(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const result: string[] = [];
  for (const item of raw) {
    if (typeof item !== 'string') continue;
    const card = sanitizeCardToken(item);
    if (card && !seen.has(card)) {
      seen.add(card);
      result.push(card);
    }
  }
  return result;
}

function sanitizeTrump(raw: unknown): TrumpName {
  if (typeof raw !== 'string') return 'NT';
  const v = raw.trim().toUpperCase();
  if (v === 'NT' || v === 'NOTRUMP' || v === 'NO TRUMP') return 'NT';
  if (v === 'S' || v === '♠' || v === 'SPADES' || v === 'SPADE') return 'S';
  if (v === 'H' || v === '♥' || v === 'HEARTS' || v === 'HEART') return 'H';
  if (v === 'D' || v === '♦' || v === 'DIAMONDS' || v === 'DIAMOND') return 'D';
  if (v === 'C' || v === '♣' || v === 'CLUBS' || v === 'CLUB') return 'C';
  return 'NT';
}

function sanitizePlayer(raw: unknown): PlayerName {
  if (typeof raw !== 'string') return 'W';
  const v = raw.trim().toUpperCase();
  if (v === 'N' || v === 'NORTH') return 'N';
  if (v === 'E' || v === 'EAST') return 'E';
  if (v === 'S' || v === 'SOUTH') return 'S';
  if (v === 'W' || v === 'WEST') return 'W';
  return 'W';
}

const BRIDGE_VISION_SYSTEM_PROMPT = `You are an expert Contract Bridge card-reading vision assistant.
Your job is to accurately transcribe a bridge deal from an image into structured JSON for a single-dummy bridge solver.

The image may be:
1. An online bridge screenshot (BBO / Bridge Base Online, Funbridge, RealBridge, Trickster, BridgeComposer, etc.).
2. A printed bridge book, magazine, or newspaper diagram.
3. A camera photo of physical playing cards laid out on a bridge table.

CRITICAL RULES:
- Transcribe hands AS PRINTED in their original compass seats (north, east, south, west) — do NOT mentally rotate the deal! Our app will rotate the chosen declarer to South automatically.
- Output hands in strict PBN dot-separated format: SPADES.HEARTS.DIAMONDS.CLUBS (exactly 3 dots, 4 suit segments).
- Use empty strings between dots for voids (e.g. "AK92.A2.."). NEVER use "-" or "void".
- Use single-character ranks ONLY: A, K, Q, J, T, 9, 8, 7, 6, 5, 4, 3, 2.
- ALWAYS write "T" for Ten — NEVER write "10".
- Carefully verify card counts! For a full bridge deal, each visible hand MUST have 13 cards with ZERO duplicate cards across seats. Recount every suit before finalizing your answer.
- Always fill "north" and "south" if those seats are visible; also fill "east" and "west" whenever East/West hands are visible (especially if East or West is declarer, or in a 4-hand diagram!).
- Identify "declarer" ("S", "N", "E", or "W") from the contract/caption/table (e.g. "4♠ by West" -> "W", "3NT by North" -> "N"). Default to "S" if unclear.
- If the image shows a partial endgame (fewer than 13 cards per hand, e.g. 5-card ending):
  - Transcribe all visible hands with their remaining cards (equal count).
  - If defender hands are listed as a combined pool rather than separate E/W hands, put them in "oppCards" in S.H.D.C format.
- Identify "contract" (e.g. "4S", "3NT", "6Cx", "7D") if visible in the image or implied by the auction; otherwise empty string "".
- Identify "trump" ("NT", "S", "H", "D", or "C") from the contract (e.g. 3NT -> "NT", 4♠ -> "S"). Default to "NT" if no contract is shown.
- If a bidding/auction table is clearly visible in the image, extract "auctionDealer" ("N", "E", "S", or "W" in ORIGINAL compass coordinates — the seat of the first bid) and "auctionBids" (ordered array of calls like ["1S", "Pass", "2C", "X", "4S", "Pass", "Pass", "Pass"]). If no auction is visible, set "auctionBids" to [].
- Identify "lead" ("N", "E", "S", or "W") in ORIGINAL compass coordinates: who is on lead next (for a fresh deal, the player to declarer's left: W if S declares, E if N declares, N if W declares, S if E declares).
- "pinnedNorth", "pinnedEast", "pinnedSouth", "pinnedWest": ONLY include specific known/led defender cards (formatted like "SK", "HA", "DT", "C2") if a card is visibly led on the table or explicitly noted as a clue. Do NOT pin all 13 cards of a full visible defender hand (the single-dummy solver needs defender cards unpinned unless actually played/known).
- "notes": Give a brief 1-2 sentence summary of what you read (e.g. "Detected 4♠ by West; North led ♥K") and flag any blurry or uncertain cards.`;

const RESPONSE_SCHEMA = {
  type: 'OBJECT',
  properties: {
    declarer: {
      type: 'STRING',
      enum: ['S', 'N', 'E', 'W'],
      description: 'Original compass seat of declarer in the image (S, N, E, or W)',
    },
    north: {
      type: 'STRING',
      description: 'Original North hand in PBN S.H.D.C format, or empty string if hidden',
    },
    east: {
      type: 'STRING',
      description: 'Original East hand in PBN S.H.D.C format, or empty string if hidden',
    },
    south: {
      type: 'STRING',
      description: 'Original South hand in PBN S.H.D.C format, or empty string if hidden',
    },
    west: {
      type: 'STRING',
      description: 'Original West hand in PBN S.H.D.C format, or empty string if hidden',
    },
    oppCards: {
      type: 'STRING',
      description: 'Optional. Only for partial endgames (<13 cards per hand) if opponent cards are given as a combined pool',
    },
    contract: {
      type: 'STRING',
      description: 'Final contract if visible, e.g. "4S", "3NT", "6Cx", or empty string ""',
    },
    trump: {
      type: 'STRING',
      enum: ['NT', 'S', 'H', 'D', 'C'],
      description: 'Trump suit or NT',
    },
    auctionDealer: {
      type: 'STRING',
      enum: ['N', 'E', 'S', 'W'],
      description: 'Original compass seat of dealer (first bidder) if an auction is visible',
    },
    auctionBids: {
      type: 'ARRAY',
      items: { type: 'STRING' },
      description: 'Ordered auction calls if visible (e.g. ["1S", "Pass", "4S", "Pass", "Pass", "Pass"]), else []',
    },
    lead: {
      type: 'STRING',
      enum: ['N', 'E', 'S', 'W'],
      description: 'Original compass seat of player on lead',
    },
    pinnedNorth: {
      type: 'ARRAY',
      items: { type: 'STRING' },
      description: 'Specific known/led cards for original North (if defender), e.g. ["HK"]',
    },
    pinnedEast: {
      type: 'ARRAY',
      items: { type: 'STRING' },
      description: 'Specific known/led cards for original East (if defender), e.g. ["HA"]',
    },
    pinnedSouth: {
      type: 'ARRAY',
      items: { type: 'STRING' },
      description: 'Specific known/led cards for original South (if defender), e.g. ["C4"]',
    },
    pinnedWest: {
      type: 'ARRAY',
      items: { type: 'STRING' },
      description: 'Specific known/led cards for original West (if defender), e.g. ["SK"]',
    },
    notes: {
      type: 'STRING',
      description: 'Brief explanation of what was read, source type, and any assumptions',
    },
  },
  required: [
    'declarer',
    'north',
    'south',
    'trump',
    'lead',
    'pinnedNorth',
    'pinnedEast',
    'pinnedSouth',
    'pinnedWest',
    'notes',
  ],
};

interface GeminiApiResponse {
  candidates?: Array<{
    content?: {
      parts?: Array<{
        text?: string;
      }>;
    };
    finishReason?: string;
  }>;
  error?: {
    code?: number;
    message?: string;
    status?: string;
  };
}

export async function scanDealFromImage(
  file: Blob,
  settings: VisionSettings,
): Promise<ScannedDeal> {
  const apiKey = settings.apiKey.trim();
  const proxyUrl = settings.proxyUrl?.trim();
  const model = settings.model.trim() || DEFAULT_GEMINI_MODEL;

  if (!apiKey && !proxyUrl) {
    throw new Error('Please enter a Gemini API key (or custom proxy URL) in Settings first.');
  }

  const { base64, mimeType } = await compressImageToBase64(file, 1600);

  const endpoint = proxyUrl
    ? proxyUrl
    : `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;

  const requestBody = {
    systemInstruction: {
      parts: [{ text: BRIDGE_VISION_SYSTEM_PROMPT }],
    },
    contents: [
      {
        role: 'user',
        parts: [
          {
            text: 'Read this bridge deal image and extract all visible hands in their original compass seats (N, E, S, W), declarer seat, trump suit, original player on lead, any clearly led/known defender cards, and brief notes. Double-check card counts and use T for 10.',
          },
          {
            inlineData: {
              mimeType,
              data: base64,
            },
          },
        ],
      },
    ],
    generationConfig: {
      responseMimeType: 'application/json',
      responseSchema: RESPONSE_SCHEMA,
      temperature: 0.1,
    },
  };

  let res: Response;
  try {
    res = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(requestBody),
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Network error';
    throw new Error(`Could not reach Gemini API: ${msg}`);
  }

  let data: GeminiApiResponse;
  try {
    data = (await res.json()) as GeminiApiResponse;
  } catch {
    throw new Error(`Gemini API returned a non-JSON response (HTTP ${res.status}).`);
  }

  if (!res.ok) {
    const apiMsg = data?.error?.message;
    if (res.status === 400 && apiMsg?.toLowerCase().includes('api key')) {
      throw new Error('Invalid Gemini API key. Check your key in Settings.');
    }
    if (res.status === 401 || res.status === 403) {
      throw new Error(apiMsg || 'Authentication failed. Check your Gemini API key permissions.');
    }
    if (res.status === 429) {
      throw new Error(apiMsg || 'Gemini API rate limit reached. Wait a moment and try again.');
    }
    throw new Error(apiMsg || `Gemini API request failed (HTTP ${res.status}).`);
  }

  const text = data.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!text) {
    const reason = data.candidates?.[0]?.finishReason;
    throw new Error(
      reason
        ? `Gemini returned no deal data (finishReason: ${reason}).`
        : 'Gemini returned an empty response. Try a clearer photo or screenshot.',
    );
  }

  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(text) as Record<string, unknown>;
  } catch {
    throw new Error('Gemini returned malformed JSON. Please retry scanning the image.');
  }

  const rawHands: Partial<Record<PlayerName, string>> = {};
  const cleanSeat = (val: unknown): string | undefined => {
    if (typeof val !== 'string' || !val.trim()) return undefined;
    const s = sanitizePbnHand(val);
    return s !== '...' ? s : undefined;
  };
  const nHand = cleanSeat(parsed.north);
  const eHand = cleanSeat(parsed.east);
  const sHand = cleanSeat(parsed.south);
  const wHand = cleanSeat(parsed.west);
  if (nHand) rawHands.N = nHand;
  if (eHand) rawHands.E = eHand;
  if (sHand) rawHands.S = sHand;
  if (wHand) rawHands.W = wHand;

  const declarer = parsed.declarer ? sanitizePlayer(parsed.declarer) : 'S';
  const rawLead = parsed.lead ? sanitizePlayer(parsed.lead) : seatLho(declarer);
  const rawPins: Partial<Record<PlayerName, string[]>> = {
    N: sanitizeCardList(parsed.pinnedNorth),
    E: sanitizeCardList(parsed.pinnedEast),
    S: sanitizeCardList(parsed.pinnedSouth),
    W: sanitizeCardList(parsed.pinnedWest),
  };

  const rawAuctionBids = Array.isArray(parsed.auctionBids)
    ? parsed.auctionBids
        .map((b) => (typeof b === 'string' ? sanitizeBid(b) : null))
        .filter((b): b is string => Boolean(b))
    : [];
  const rawAuction: ShowcaseAuction | null =
    rawAuctionBids.length > 0
      ? {
          dealer: parsed.auctionDealer ? sanitizePlayer(parsed.auctionDealer) : 'N',
          bids: rawAuctionBids,
        }
      : null;

  const contract = sanitizeContract(parsed.contract);
  const target = parseContractTarget(contract);
  const projected = projectDealForDeclarer(rawHands, declarer, rawLead, rawPins, rawAuction);

  const rawOpp = typeof parsed.oppCards === 'string' && parsed.oppCards.trim()
    ? sanitizePbnHand(parsed.oppCards)
    : undefined;
  // If partial endgame (<13 cards) and both defenders' hands were transcribed separately, combine them into oppCards
  let oppCards = rawOpp && rawOpp !== '...' ? rawOpp : undefined;
  const southCount = projected.south.replace(/\./g, '').length;
  if (!oppCards && southCount > 0 && southCount < 13) {
    const lhoHand = rawHands[seatLho(declarer)];
    const rhoHand = rawHands[seatRho(declarer)];
    if (lhoHand && rhoHand) {
      const lp = lhoHand.split('.');
      const rp = rhoHand.split('.');
      const merged = [0, 1, 2, 3]
        .map((i) => `${lp[i] ?? ''}${rp[i] ?? ''}`)
        .join('.');
      const cleanMerged = sanitizePbnHand(merged);
      if (cleanMerged !== '...') oppCards = cleanMerged;
    }
  }

  const trump = sanitizeTrump(parsed.trump);

  const notes =
    typeof parsed.notes === 'string' && parsed.notes.trim()
      ? parsed.notes.trim()
      : 'Deal scanned from image.';

  return {
    north: projected.north,
    south: projected.south,
    ...(oppCards ? { oppCards } : {}),
    trump,
    lead: projected.lead,
    pinnedEast: projected.pinnedEast,
    pinnedWest: projected.pinnedWest,
    notes,
    ...(contract ? { contract } : {}),
    ...(target !== undefined ? { target } : {}),
    ...(projected.auction ? { auction: projected.auction } : {}),
    originalDeclarer: declarer,
    rawHands,
    rawLead,
    rawPins,
    rawAuction,
  };
}
