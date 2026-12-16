export type SuitName = 'S' | 'H' | 'D' | 'C';
export type TrumpName = SuitName | 'NT';
export type PlayerName = 'N' | 'E' | 'S' | 'W';

export interface SolveRequest {
  north: string;          // e.g. "AKQ2.JT9.876.543"
  south: string;          // e.g. "543.AK2.KQ2.AK2"
  oppCards?: string;      // optional for endgames; if omitted on 13-card deals, inferred as complement
  trump: TrumpName;
  lead: PlayerName;
  pinnedEast: string[];   // e.g. ["SA", "HK"]
  pinnedWest: string[];   // e.g. ["DJ"]
  eastSuitMin: [number, number, number, number]; // [S, H, D, C]
  eastSuitMax: [number, number, number, number]; // [S, H, D, C]
  allowedEastShapes?: [number, number, number, number][];
  playedCards?: string[]; // sequence of cards already played from root (for interactive play-tree stepping)
  includeMoveScores?: boolean;
  maxNodes?: number;
}

export interface MoveInfo {
  card: string;           // e.g. "SA"
  isWinning?: boolean;    // for declarer: guarantees target; for defense: holds declarer to <= target
}

export interface SolveResponse {
  sureTricks: number;     // total NS tricks guaranteed from root (including tricks already won in playedCards)
  tricksWonSoFar: number;
  currentPlayer: PlayerName;
  validShapesCount: number;
  validLayoutsCount?: string; // exact combinatorial layout count, e.g. "10400600"
  nodes: number;
  elapsedMs: number;
  bestMove: string | null;
  legalMoves: string[];
  moveScores?: Record<string, number>;
  aborted?: boolean;
  error?: string;
}

export interface MaxProbRequest extends SolveRequest {
  target: number;
  maxSplits?: number;
}

export interface LineTreeBranchJson {
  defense: string;
  next: LineTreeNodeJson;
}

export interface LineTreeNodeJson {
  player: string;
  card: string;
  branches: LineTreeBranchJson[];
}

export interface MaxProbLineJson {
  probPct: number;
  leads: string[];
  firstMove: string | null;
  clauses: string[];
  failClauses?: string[];
  shapeWins?: Record<string, number>;
  gainsOverBestPct?: number;
  givesUpVsBestPct?: number;
  tree?: LineTreeNodeJson;
}

export interface MaxProbResponse {
  target: number;
  totalLayouts: string;
  ddWinPct: number;
  ddDeadPct: number;
  ddUnknownPct: number;
  bestProbPct: number;
  bestMove: string | null;
  bestLine: MaxProbLineJson;
  altLines: MaxProbLineJson[];
  moveProbs: Record<string, number>;
  shapeTotals?: Record<string, number>;
  elapsedMs: number;
  isRefining?: boolean;
  refiningLabel?: string | null;
  error?: string | null;
}

export interface ProgressUpdate {
  testingTarget: number;
  nodes: number;
  elapsedMs: number;
}

export type WorkerRequest =
  | { type: 'solve'; id: number; payload: SolveRequest }
  | { type: 'step'; id: number; payload: SolveRequest }
  | { type: 'maxProb'; id: number; payload: MaxProbRequest };

export type WorkerResponse =
  | { type: 'progress'; id: number; payload: ProgressUpdate }
  | { type: 'result'; id: number; mode: 'solve' | 'step'; payload: SolveResponse }
  | { type: 'maxProbProgress'; id: number; payload: Record<string, number> }
  | { type: 'maxProbSnapshot'; id: number; payload: MaxProbResponse }
  | { type: 'maxProbResult'; id: number; payload: MaxProbResponse }
  | { type: 'error'; id: number; error: string };

export type PinOwner = 'unknown' | 'E' | 'W';

export type MobileTab = 'play' | 'deal' | 'constraints';

export interface ShowcaseAuction {
  dealer: PlayerName;
  bids: string[];
}

export interface PhoneNarrative {
  headline: string;
  shortSummary?: string;
  contrast?: string;
  plan: string;
  whenItMakes: string;
  watchOut: string;
}

export interface ShowcaseLine {
  probPct: number;
  layouts: string;
  leads: string[];
  clauses: string[];
  failClauses?: string[];
  phoneNarrative?: PhoneNarrative;
}

export interface ShowcaseAttribution {
  author: string;
  source: string;
  url: string;
}

export interface ShowcaseDeal {
  id: string;
  title: string;
  category: string;
  event?: string;
  difficulty: string;
  contract: string;
  target: number;
  sureTricks?: number;
  north: string;
  south: string;
  oppCards: string;
  trump: TrumpName;
  lead: PlayerName;
  pinnedEast: string[];
  pinnedWest: string[];
  eastSuitMin?: [number, number, number, number];
  eastSuitMax?: [number, number, number, number];
  constraintNote?: string;
  allowedEastShapes: [number, number, number, number][] | null;
  playedCards: string[];
  auction?: ShowcaseAuction | null;
  players?: {
    W: string;
    N: string;
    E: string;
    S: string;
  };
  tableStory?: string;
  isSwing?: boolean;
  isDoubled?: boolean;
  actualResult?: number | null;
  biddingNote: string;
  concept: string;
  attribution: ShowcaseAttribution;
  totalLayouts: string;
  ddWinPct: number;
  ddDeadPct: number;
  ddUnknownPct: number;
  isSureTricks: boolean;
  elapsedMs: number;
  bestLine: ShowcaseLine;
  altLines: ShowcaseLine[];
}

export interface PresetDeal {
  id: string;
  name: string;
  shortName: string;
  subtitle: string;
  description: string;
  request: SolveRequest;
}

export interface TrickPlay {
  player: PlayerName;
  card: string;
}

export interface CompletedTrick {
  index: number;
  lead: PlayerName;
  plays: TrickPlay[];
  winner: PlayerName;
}
