import type {
  CompletedTrick,
  PinOwner,
  PlayerName,
  SuitName,
  TrickPlay,
  TrumpName,
} from './types';

export const SUITS: SuitName[] = ['S', 'H', 'D', 'C'];
export const RANKS = ['A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3', '2'] as const;
export const PLAYERS: PlayerName[] = ['W', 'N', 'E', 'S'];

export const SUIT_SYMBOL: Record<SuitName, string> = {
  S: '♠',
  H: '♥',
  D: '♦',
  C: '♣',
};

export const SUIT_NAME: Record<SuitName, string> = {
  S: 'Spades',
  H: 'Hearts',
  D: 'Diamonds',
  C: 'Clubs',
};

export const PLAYER_LABEL: Record<PlayerName, string> = {
  N: 'North (Dummy)',
  E: 'East',
  S: 'South (Declarer)',
  W: 'West',
};

export const PLAYER_SHORT: Record<PlayerName, string> = {
  N: 'North',
  E: 'East',
  S: 'South',
  W: 'West',
};

export function isRedSuit(suit: SuitName): boolean {
  return suit === 'H' || suit === 'D';
}

export function isDeclarerSide(player: PlayerName): boolean {
  return player === 'N' || player === 'S';
}

export function nextPlayer(player: PlayerName): PlayerName {
  switch (player) {
    case 'W':
      return 'N';
    case 'N':
      return 'E';
    case 'E':
      return 'S';
    case 'S':
      return 'W';
  }
}

export function rankValue(rank: string): number {
  const idx = RANKS.indexOf(rank as (typeof RANKS)[number]);
  return idx === -1 ? -1 : 14 - idx;
}

export function rankHcp(rank: string): number {
  switch (rank) {
    case 'A':
      return 4;
    case 'K':
      return 3;
    case 'Q':
      return 2;
    case 'J':
      return 1;
    default:
      return 0;
  }
}

export function cardSuit(card: string): SuitName {
  return card[0] as SuitName;
}

export function cardRank(card: string): string {
  return card.slice(1);
}

export function cardHcp(card: string): number {
  return rankHcp(cardRank(card));
}

export function formatCardDisplay(card: string): { suit: SuitName; symbol: string; rank: string } {
  const suit = cardSuit(card);
  const rank = cardRank(card);
  return {
    suit,
    symbol: SUIT_SYMBOL[suit],
    rank: rank === 'T' ? '10' : rank,
  };
}

export function sortCards(cards: string[]): string[] {
  return [...cards].sort((a, b) => {
    const suitDiff = SUITS.indexOf(cardSuit(a)) - SUITS.indexOf(cardSuit(b));
    if (suitDiff !== 0) return suitDiff;
    return rankValue(cardRank(b)) - rankValue(cardRank(a));
  });
}

export interface ParsedPbn {
  suits: Record<SuitName, string[]>; // ranks per suit
  cards: string[]; // e.g. ["SA", "SK", ...]
  hcp: number;
  error: string | null;
}

export function parsePbnHand(pbn: string): ParsedPbn {
  const empty: Record<SuitName, string[]> = { S: [], H: [], D: [], C: [] };
  const trimmed = pbn.trim().toUpperCase().replace(/\s+/g, '');
  if (!trimmed) {
    return { suits: empty, cards: [], hcp: 0, error: 'Hand cannot be empty' };
  }
  const parts = trimmed.split('.');
  if (parts.length !== 4) {
    return {
      suits: empty,
      cards: [],
      hcp: 0,
      error: 'Must have 4 dot-separated suits (S.H.D.C), e.g. AKQ2.JT9.876.543',
    };
  }

  const suits: Record<SuitName, string[]> = { S: [], H: [], D: [], C: [] };
  const seen = new Set<string>();
  const cards: string[] = [];
  let hcp = 0;

  for (let i = 0; i < 4; i++) {
    const suit = SUITS[i];
    const rankStr = parts[i].replace(/10/g, 'T');
    for (const ch of rankStr) {
      if (ch === '-') continue;
      if (!RANKS.includes(ch as (typeof RANKS)[number])) {
        return {
          suits: empty,
          cards: [],
          hcp: 0,
          error: `Invalid rank "${ch}" in ${SUIT_NAME[suit]}`,
        };
      }
      const card = `${suit}${ch}`;
      if (seen.has(card)) {
        return {
          suits: empty,
          cards: [],
          hcp: 0,
          error: `Duplicate card ${SUIT_SYMBOL[suit]}${ch} in hand`,
        };
      }
      seen.add(card);
      suits[suit].push(ch);
      cards.push(card);
      hcp += rankHcp(ch);
    }
    suits[suit].sort((a, b) => rankValue(b) - rankValue(a));
  }

  return {
    suits,
    cards: sortCards(cards),
    hcp,
    error: null,
  };
}

export function allDeckCards(): string[] {
  const deck: string[] = [];
  for (const s of SUITS) {
    for (const r of RANKS) {
      deck.push(`${s}${r}`);
    }
  }
  return deck;
}

export interface DealValidation {
  valid: boolean;
  error: string | null;
  handSize: number;
  north: ParsedPbn;
  south: ParsedPbn;
  oppCards: string[];
  oppBySuit: Record<SuitName, string[]>;
  oppHcp: number;
}

export function validateDeal(northPbn: string, southPbn: string, oppPbn?: string): DealValidation {
  const north = parsePbnHand(northPbn);
  const south = parsePbnHand(southPbn);
  const emptyOppBySuit: Record<SuitName, string[]> = { S: [], H: [], D: [], C: [] };

  if (north.error) {
    return {
      valid: false,
      error: `North: ${north.error}`,
      handSize: 0,
      north,
      south,
      oppCards: [],
      oppBySuit: emptyOppBySuit,
      oppHcp: 0,
    };
  }
  if (south.error) {
    return {
      valid: false,
      error: `South: ${south.error}`,
      handSize: 0,
      north,
      south,
      oppCards: [],
      oppBySuit: emptyOppBySuit,
      oppHcp: 0,
    };
  }

  const handSize = north.cards.length;
  if (handSize === 0) {
    return {
      valid: false,
      error: 'Hands must contain at least 1 card.',
      handSize: 0,
      north,
      south,
      oppCards: [],
      oppBySuit: emptyOppBySuit,
      oppHcp: 0,
    };
  }
  if (handSize > 13) {
    return {
      valid: false,
      error: `North has ${handSize} cards (maximum is 13).`,
      handSize,
      north,
      south,
      oppCards: [],
      oppBySuit: emptyOppBySuit,
      oppHcp: 0,
    };
  }
  if (south.cards.length !== handSize) {
    return {
      valid: false,
      error: `North has ${handSize} cards, but South has ${south.cards.length}. Both hands must have equal card counts.`,
      handSize,
      north,
      south,
      oppCards: [],
      oppBySuit: emptyOppBySuit,
      oppHcp: 0,
    };
  }

  const northSet = new Set(north.cards);
  for (const c of south.cards) {
    if (northSet.has(c)) {
      const f = formatCardDisplay(c);
      return {
        valid: false,
        error: `Duplicate card ${f.symbol}${f.rank} appears in both North and South.`,
        handSize,
        north,
        south,
        oppCards: [],
        oppBySuit: emptyOppBySuit,
        oppHcp: 0,
      };
    }
  }

  const nsSet = new Set([...north.cards, ...south.cards]);
  let oppCards: string[] = [];

  if (handSize === 13 && (!oppPbn || !oppPbn.trim())) {
    oppCards = allDeckCards().filter((c) => !nsSet.has(c));
  } else if (oppPbn && oppPbn.trim()) {
    const parsedOpp = parsePbnHand(oppPbn);
    if (parsedOpp.error) {
      return {
        valid: false,
        error: `Opponents pool: ${parsedOpp.error}`,
        handSize,
        north,
        south,
        oppCards: [],
        oppBySuit: emptyOppBySuit,
        oppHcp: 0,
      };
    }
    for (const c of parsedOpp.cards) {
      if (nsSet.has(c)) {
        const f = formatCardDisplay(c);
        return {
          valid: false,
          error: `Card ${f.symbol}${f.rank} appears in both N/S and Opponents pool.`,
          handSize,
          north,
          south,
          oppCards: [],
          oppBySuit: emptyOppBySuit,
          oppHcp: 0,
        };
      }
    }
    if (parsedOpp.cards.length !== handSize * 2) {
      return {
        valid: false,
        error: `Opponents pool has ${parsedOpp.cards.length} cards, expected ${handSize * 2} (2 × ${handSize}).`,
        handSize,
        north,
        south,
        oppCards: parsedOpp.cards,
        oppBySuit: emptyOppBySuit,
        oppHcp: parsedOpp.hcp,
      };
    }
    oppCards = parsedOpp.cards;
  } else {
    return {
      valid: false,
      error: `For ${handSize}-card endgames, specify the ${handSize * 2} opposing cards.`,
      handSize,
      north,
      south,
      oppCards: [],
      oppBySuit: emptyOppBySuit,
      oppHcp: 0,
    };
  }

  const oppBySuit: Record<SuitName, string[]> = { S: [], H: [], D: [], C: [] };
  let oppHcp = 0;
  for (const c of oppCards) {
    oppBySuit[cardSuit(c)].push(c);
    oppHcp += cardHcp(c);
  }
  for (const s of SUITS) {
    oppBySuit[s] = sortCards(oppBySuit[s]);
  }

  return {
    valid: true,
    error: null,
    handSize,
    north,
    south,
    oppCards,
    oppBySuit,
    oppHcp,
  };
}

export interface PossibleShape {
  key: string;
  east: [number, number, number, number];
  west: [number, number, number, number];
  weight: number;
  probabilityPct: number;
}

function binom(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  const m = Math.min(k, n - k);
  let res = 1;
  for (let i = 1; i <= m; i++) {
    res = (res * (n - m + i)) / i;
  }
  return Math.round(res);
}

/**
 * Enumerates all valid East suit-length distributions (s, h, d, c) satisfying
 * pin and suit min/max constraints, computes exact combinatorial weights and
 * probabilities, and sorts descending by weight (most probable first).
 */
export function enumerateAllowedEastShapes(
  handSize: number,
  oppBySuit: Record<SuitName, string[]>,
  pins: Record<string, PinOwner>,
  eastSuitMin: [number, number, number, number],
  eastSuitMax: [number, number, number, number],
): PossibleShape[] {
  const lo: [number, number, number, number] = [0, 0, 0, 0];
  const hi: [number, number, number, number] = [0, 0, 0, 0];
  const avail: [number, number, number, number] = [0, 0, 0, 0];
  const pinnedE: [number, number, number, number] = [0, 0, 0, 0];
  const floating: [number, number, number, number] = [0, 0, 0, 0];

  for (let i = 0; i < 4; i++) {
    const suit = SUITS[i];
    const cards = oppBySuit[suit];
    avail[i] = cards.length;
    let pE = 0;
    let pW = 0;
    for (const c of cards) {
      if (pins[c] === 'E') pE++;
      else if (pins[c] === 'W') pW++;
    }
    pinnedE[i] = pE;
    floating[i] = cards.length - pE - pW;
    lo[i] = Math.max(eastSuitMin[i], pE);
    hi[i] = Math.min(eastSuitMax[i], cards.length - pW);
    if (lo[i] > hi[i]) return [];
  }

  const shapes: PossibleShape[] = [];
  let totalWeight = 0;

  for (let s = lo[0]; s <= hi[0]; s++) {
    const ws = binom(floating[0], s - pinnedE[0]);
    for (let h = lo[1]; h <= hi[1]; h++) {
      if (s + h > handSize) break;
      const wh = ws * binom(floating[1], h - pinnedE[1]);
      for (let d = lo[2]; d <= hi[2]; d++) {
        const c = handSize - s - h - d;
        if (c >= lo[3] && c <= hi[3]) {
          const weight =
            wh * binom(floating[2], d - pinnedE[2]) * binom(floating[3], c - pinnedE[3]);
          totalWeight += weight;
          shapes.push({
            key: `${s}-${h}-${d}-${c}`,
            east: [s, h, d, c],
            west: [avail[0] - s, avail[1] - h, avail[2] - d, avail[3] - c],
            weight,
            probabilityPct: 0,
          });
        }
      }
    }
  }

  if (totalWeight > 0) {
    for (const shape of shapes) {
      shape.probabilityPct = (shape.weight / totalWeight) * 100;
    }
  }

  shapes.sort((a, b) => b.weight - a.weight || a.key.localeCompare(b.key));
  return shapes;
}

/**
 * Counts how many valid East suit-length distributions (s, h, d, c) satisfy:
 *  - s + h + d + c === handSize
 *  - eastSuitMin[i] <= len[i] <= eastSuitMax[i]
 *  - pinnedEastCount[i] <= len[i] <= oppSuitCount[i] - pinnedWestCount[i]
 */
export function countAllowedEastShapes(
  handSize: number,
  oppBySuit: Record<SuitName, string[]>,
  pins: Record<string, PinOwner>,
  eastSuitMin: [number, number, number, number],
  eastSuitMax: [number, number, number, number],
): number {
  const lo: [number, number, number, number] = [0, 0, 0, 0];
  const hi: [number, number, number, number] = [0, 0, 0, 0];

  for (let i = 0; i < 4; i++) {
    const suit = SUITS[i];
    const cards = oppBySuit[suit];
    let pinnedE = 0;
    let pinnedW = 0;
    for (const c of cards) {
      if (pins[c] === 'E') pinnedE++;
      else if (pins[c] === 'W') pinnedW++;
    }
    lo[i] = Math.max(eastSuitMin[i], pinnedE);
    hi[i] = Math.min(eastSuitMax[i], cards.length - pinnedW);
    if (lo[i] > hi[i]) return 0;
  }

  let count = 0;
  for (let s = lo[0]; s <= hi[0]; s++) {
    for (let h = lo[1]; h <= hi[1]; h++) {
      if (s + h > handSize) break;
      for (let d = lo[2]; d <= hi[2]; d++) {
        const c = handSize - s - h - d;
        if (c >= lo[3] && c <= hi[3]) {
          count++;
        }
      }
    }
  }
  return count;
}

export function trickWinner(plays: TrickPlay[], trump: TrumpName): PlayerName {
  let best = plays[0];
  const ledSuit = cardSuit(best.card);

  for (let i = 1; i < plays.length; i++) {
    const p = plays[i];
    const pSuit = cardSuit(p.card);
    const bSuit = cardSuit(best.card);

    if (trump !== 'NT') {
      if (pSuit === trump && bSuit !== trump) {
        best = p;
        continue;
      }
      if (bSuit === trump && pSuit !== trump) {
        continue;
      }
    }

    if (pSuit === bSuit && rankValue(cardRank(p.card)) > rankValue(cardRank(best.card))) {
      best = p;
    } else if (pSuit === ledSuit && bSuit !== ledSuit && (trump === 'NT' || bSuit !== trump)) {
      best = p;
    }
  }

  return best.player;
}

export interface PlayState {
  completedTricks: CompletedTrick[];
  currentTrick: TrickPlay[];
  currentLead: PlayerName;
  currentPlayer: PlayerName;
  nsTricks: number;
  ewTricks: number;
  remainingNorth: string[];
  remainingSouth: string[];
  remainingOpp: string[];
  isComplete: boolean;
  legalMovesFallback: string[];
}

export function simulatePlay(
  northCards: string[],
  southCards: string[],
  oppCards: string[],
  trump: TrumpName,
  initialLead: PlayerName,
  playedCards: string[],
): PlayState {
  const remN = new Set(northCards);
  const remS = new Set(southCards);
  const remOpp = new Set(oppCards);

  const completedTricks: CompletedTrick[] = [];
  let currentTrick: TrickPlay[] = [];
  let currentLead: PlayerName = initialLead;
  let currentPlayer: PlayerName = initialLead;
  let nsTricks = 0;
  let ewTricks = 0;

  for (const card of playedCards) {
    currentTrick.push({ player: currentPlayer, card });
    if (currentPlayer === 'N') remN.delete(card);
    else if (currentPlayer === 'S') remS.delete(card);
    else remOpp.delete(card);

    if (currentTrick.length === 4) {
      const winner = trickWinner(currentTrick, trump);
      completedTricks.push({
        index: completedTricks.length + 1,
        lead: currentLead,
        plays: currentTrick,
        winner,
      });
      if (isDeclarerSide(winner)) nsTricks++;
      else ewTricks++;
      currentTrick = [];
      currentLead = winner;
      currentPlayer = winner;
    } else {
      currentPlayer = nextPlayer(currentPlayer);
    }
  }

  const remainingNorth = sortCards([...remN]);
  const remainingSouth = sortCards([...remS]);
  const remainingOpp = sortCards([...remOpp]);
  const isComplete =
    remainingNorth.length === 0 &&
    remainingSouth.length === 0 &&
    remainingOpp.length === 0 &&
    currentTrick.length === 0;

  let legalMovesFallback: string[] = [];
  if (!isComplete) {
    const pool =
      currentPlayer === 'N'
        ? remainingNorth
        : currentPlayer === 'S'
          ? remainingSouth
          : remainingOpp;

    if (currentTrick.length > 0) {
      const ledSuit = cardSuit(currentTrick[0].card);
      const inSuit = pool.filter((c) => cardSuit(c) === ledSuit);
      // For N/S, must follow suit if able. For E/W, opponent might be void so any opp card could be legal in general,
      // though the WASM solver's `legalMoves` is authoritative when available.
      if (isDeclarerSide(currentPlayer)) {
        legalMovesFallback = inSuit.length > 0 ? inSuit : pool;
      } else {
        legalMovesFallback = pool;
      }
    } else {
      legalMovesFallback = pool;
    }
  }

  return {
    completedTricks,
    currentTrick,
    currentLead,
    currentPlayer,
    nsTricks,
    ewTricks,
    remainingNorth,
    remainingSouth,
    remainingOpp,
    isComplete,
    legalMovesFallback,
  };
}
