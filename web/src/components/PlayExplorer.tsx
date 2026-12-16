import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  ExternalLink,
  Gavel,
  Loader2,
  Play,
  RotateCcw,
  Shield,
  SlidersHorizontal,
  Sparkles,
  Square,
  Undo2,
} from 'lucide-react';
import {
  cardSuit,
  countAllowedEastShapes,
  DealValidation,
  formatCardDisplay,
  isDeclarerSide,
  isRedSuit,
  PLAYER_SHORT,
  simulatePlay,
  SUITS,
  SUIT_SYMBOL,
} from '../bridge';
import { PRESET_DEALS } from '../presets';
import {
  AI_PROVIDER_PRESETS,
  explainPositionWithAi,
  hasBuiltinAiProxy,
  isAiConfigured,
  isUsingBuiltinProxy,
  type AiConfig,
  type LiveAiExplanation,
} from '../llmNarrator';
import type {
  LineTreeNodeJson,
  MaxProbResponse,
  PinOwner,
  PlayerName,
  ProgressUpdate,
  ShowcaseDeal,
  SolveResponse,
  TrumpName,
} from '../types';
import { getScoreTier, PlayingCard } from './PlayingCard';

interface PlayExplorerProps {
  selectedPresetId: string;
  onSelectPreset: (presetId: string) => void;
  validation: DealValidation;
  trump: TrumpName;
  lead: PlayerName;
  pins: Record<string, PinOwner>;
  eastSuitMin: [number, number, number, number];
  eastSuitMax: [number, number, number, number];
  playedCards: string[];
  awaitingOpeningLead?: boolean;
  isSolving: boolean;
  progress: ProgressUpdate | null;
  result: SolveResponse | null;
  resultIsFresh: boolean;
  error: string | null;
  onSolve: () => void;
  onCancel: () => void;
  onPlayCard: (card: string) => void;
  onPlayBest: () => void;
  onUndoMove: () => void;
  onResetPlay: () => void;
  canUndo: boolean;
  canReset?: boolean;
  constraintsModified?: boolean;
  autoDefense: boolean;
  onToggleAutoDefense: () => void;
  onOpenConstraints?: () => void;
  onCyclePin?: (card: string) => void;
  possibleShapes?: import('../bridge').PossibleShape[];
  suitSplitWeights?: Record<string, number>;
  onCycleSuitSplitWeight?: (suitIdx: number, eastLen: number) => void;
  onResetWeights?: () => void;
  hasCustomWeights?: boolean;
  probTarget?: number;
  onChangeProbTarget?: (target: number) => void;
  isSolvingMaxProb?: boolean;
  maxProbResult?: MaxProbResponse | null;
  maxProbIsFresh?: boolean;
  streamingMoveProbs?: Record<string, number> | null;
  maxProbError?: string | null;
  onSolveMaxProb?: (targetOverride?: number) => void;
  onCancelMaxProb?: () => void;
  activeDeal?: ShowcaseDeal | null;
  activeDealIndex?: number;
  totalDeals?: number;
  onPrevDeal?: () => void;
  onNextDeal?: () => void;
  onOpenDealPicker?: () => void;
  onOpenCustomDeal?: () => void;
  isReplayingIntro?: boolean;
  replayPausedAtTrickEnd?: boolean;
  replayTotalCards?: number;
  onAdvanceReplay?: () => void;
  onPrevTrickReplay?: () => void;
  onSkipReplay?: () => void;
  onReplayIntro?: () => void;
  aiConfig: AiConfig;
  onOpenAiSettings: () => void;
}

function formatNumber(n: number): string {
  return n.toLocaleString();
}

function formatLayoutsCount(raw: string): string {
  const num = Number(raw);
  if (!Number.isFinite(num) || num < 0) return raw;
  if (num >= 1_000_000_000) {
    return `${(num / 1_000_000_000).toFixed(1).replace(/\.0$/, '')}B`;
  }
  if (num >= 1_000_000) {
    return `${(num / 1_000_000).toFixed(1).replace(/\.0$/, '')}M`;
  }
  if (num >= 100_000) {
    return `${(num / 1_000).toFixed(1).replace(/\.0$/, '')}K`;
  }
  return num.toLocaleString();
}

function formatMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

function getFanOverlap(count: number, size: 'north' | 'south'): { mobile: number; desktop: number } {
  if (size === 'north') {
    if (count <= 6) return { mobile: 4, desktop: 6 };
    const mobileStep = Math.floor((312 - 44) / Math.max(count - 1, 1));
    const mobileMargin = Math.min(4, mobileStep - 44);
    const desktopStep = Math.floor((520 - 52) / Math.max(count - 1, 1));
    const desktopMargin = Math.min(6, desktopStep - 52);
    return { mobile: mobileMargin, desktop: desktopMargin };
  } else {
    if (count <= 5) return { mobile: 5, desktop: 8 };
    const mobileStep = Math.floor((312 - 54) / Math.max(count - 1, 1));
    const mobileMargin = Math.min(5, mobileStep - 54);
    const desktopStep = Math.floor((560 - 62) / Math.max(count - 1, 1));
    const desktopMargin = Math.min(8, desktopStep - 62);
    return { mobile: mobileMargin, desktop: desktopMargin };
  }
}

export const PlayExplorer: React.FC<PlayExplorerProps> = ({
  selectedPresetId,
  validation,
  trump,
  lead,
  pins,
  eastSuitMin,
  eastSuitMax,
  playedCards,
  awaitingOpeningLead = false,
  isSolving,
  progress,
  result,
  resultIsFresh,
  error,
  onSolve,
  onCancel,
  onPlayCard,
  onPlayBest,
  onUndoMove,
  onResetPlay,
  canUndo,
  canReset = true,
  constraintsModified = false,
  autoDefense,
  onToggleAutoDefense,
  onOpenConstraints,
  onCyclePin,
  possibleShapes = [],
  suitSplitWeights = {},
  onCycleSuitSplitWeight,
  onResetWeights,
  hasCustomWeights = false,
  probTarget = 1,
  onChangeProbTarget,
  isSolvingMaxProb = false,
  maxProbResult = null,
  maxProbIsFresh = false,
  maxProbError = null,
  onSolveMaxProb,
  onCancelMaxProb,
  activeDeal = null,
  activeDealIndex = -1,
  totalDeals = 0,
  onPrevDeal,
  onNextDeal,
  onOpenDealPicker,
  onOpenCustomDeal,
  isReplayingIntro = false,
  replayPausedAtTrickEnd = false,
  replayTotalCards = 0,
  onAdvanceReplay,
  onPrevTrickReplay,
  onSkipReplay,
  onReplayIntro,
  aiConfig,
  onOpenAiSettings,
}) => {
  const [showAuction, setShowAuction] = useState(false);
  const [showStory, setShowStory] = useState(
    () => typeof window !== 'undefined' && window.innerWidth >= 900,
  );
  const [hoveredLineCard, setHoveredLineCard] = useState<string | null>(null);
  const [expandedTrees, setExpandedTrees] = useState<Record<string, boolean>>({});
  const [showRawClauses, setShowRawClauses] = useState(false);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const [aiExplanation, setAiExplanation] = useState<LiveAiExplanation | null>(null);

  // Clear stale AI explanation & expanded trees whenever deal, target, or playedCards changes
  useEffect(() => {
    setAiExplanation(null);
    setAiError(null);
    setExpandedTrees({});
  }, [activeDeal?.id, probTarget, playedCards.length, constraintsModified]);
  const [showTweakOpps, setShowTweakOpps] = useState(
    () => typeof window !== 'undefined' && window.innerWidth < 900,
  );
  const playLogScrollRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = playLogScrollRef.current;
    if (el) {
      el.scrollLeft = el.scrollWidth;
    }
  }, [playedCards.length]);

  const playState = useMemo(
    () =>
      simulatePlay(
        validation.north.cards,
        validation.south.cards,
        validation.oppCards,
        trump,
        lead,
        playedCards,
      ),
    [validation.north.cards, validation.south.cards, validation.oppCards, trump, lead, playedCards],
  );

  const freshResult = resultIsFresh ? result : null;
  const activePlayer: PlayerName = freshResult?.currentPlayer ?? playState.currentPlayer;
  const declTurn = isDeclarerSide(activePlayer);
  const isDefenseTurn = !playState.isComplete && !declTurn;

  const legalSet = useMemo(() => {
    if (freshResult && freshResult.legalMoves.length > 0) {
      return new Set(freshResult.legalMoves);
    }
    return new Set(playState.legalMovesFallback);
  }, [freshResult, playState.legalMovesFallback]);

  const moveScores = freshResult?.moveScores;
  const bestMove =
    freshResult?.bestMove ??
    (freshResult && freshResult.legalMoves.length === 1 ? freshResult.legalMoves[0] : null);
  const bestMoveDisp = bestMove ? formatCardDisplay(bestMove) : null;

  // Auto-play optimal defense after a brief 380ms visual beat
  const autoPlayCard =
    autoDefense && isDefenseTurn && resultIsFresh && !isSolving && bestMove ? bestMove : null;
  // If Auto-Defense finished/aborted without a proven optimal card (e.g. node cap on a 13-card hand),
  // hand control back to the user via the manual defender tray instead of spinning forever.
  const autoDefenseStalled =
    autoDefense && isDefenseTurn && resultIsFresh && !isSolving && !bestMove;

  useEffect(() => {
    if (!autoPlayCard) return;
    const timer = window.setTimeout(() => {
      onPlayCard(autoPlayCard);
    }, 380);
    return () => window.clearTimeout(timer);
  }, [autoPlayCard, playedCards.length, onPlayCard]);

  const bestScore = useMemo(() => {
    if (moveScores) {
      const vals = Object.values(moveScores);
      if (vals.length > 0) {
        return declTurn ? Math.max(...vals) : Math.min(...vals);
      }
    }
    return freshResult?.sureTricks ?? 0;
  }, [moveScores, declTurn, freshResult]);

  // Constraint summary for Details drawer
  const constraintSummary = useMemo(() => {
    if (!validation.valid) return 'Invalid deal';
    const shapes =
      freshResult?.validShapesCount ??
      countAllowedEastShapes(
        validation.handSize,
        validation.oppBySuit,
        pins,
        eastSuitMin,
        eastSuitMax,
      );
    const pinCount = validation.oppCards.reduce((acc, c) => acc + (pins[c] ? 1 : 0), 0);
    const parts: string[] = [`${shapes} ${shapes === 1 ? 'shape' : 'shapes'}`];

    if (freshResult?.validLayoutsCount) {
      const formatted = formatLayoutsCount(freshResult.validLayoutsCount);
      parts.push(
        `${formatted} ${freshResult.validLayoutsCount === '1' ? 'layout' : 'layouts'}`,
      );
    }

    if (pinCount > 0) {
      parts.push(`${pinCount} ${pinCount === 1 ? 'pin' : 'pins'}`);
    }
    return parts.join(' · ');
  }, [
    validation,
    freshResult?.validShapesCount,
    freshResult?.validLayoutsCount,
    pins,
    eastSuitMin,
    eastSuitMax,
  ]);

  // Keep the last completed trick visible on the felt until the next trick starts
  const showingLastTrick =
    playState.currentTrick.length === 0 && playState.completedTricks.length > 0;
  const lastCompletedTrick = showingLastTrick
    ? playState.completedTricks[playState.completedTricks.length - 1]
    : null;

  const trickBySeat: Partial<Record<PlayerName, string>> = {};
  if (playState.currentTrick.length > 0) {
    for (const p of playState.currentTrick) {
      trickBySeat[p.player] = p.card;
    }
  } else if (lastCompletedTrick) {
    for (const p of lastCompletedTrick.plays) {
      trickBySeat[p.player] = p.card;
    }
  }

  const northOverlap = getFanOverlap(playState.remainingNorth.length, 'north');
  const southOverlap = getFanOverlap(playState.remainingSouth.length, 'south');

  const activePreset = PRESET_DEALS.find((p) => p.id === selectedPresetId);

  const trumpSymbol = trump === 'NT' ? 'NT' : SUIT_SYMBOL[trump];
  const contractPillLabel = useMemo(() => {
    if (activePreset) {
      const match = activePreset.name.match(/\b([1-7])(♠|♥|♦|♣|NT)\b/i);
      if (match) return `${match[1]}${match[2].toUpperCase()}`;
    }
    return trumpSymbol;
  }, [activePreset, trumpSymbol]);
  const contractIsRed = trump !== 'NT' && isRedSuit(trump);

  const renderTrickSlot = (seat: PlayerName, className: string) => {
    const card = trickBySeat[seat];
    const isSeatTurn = !playState.isComplete && activePlayer === seat;
    const isWinner = Boolean(lastCompletedTrick && lastCompletedTrick.winner === seat);
    return (
      <div className={`compass-slot ${className}`}>
        {card ? (
          <div
            className={`compass-card-wrap ${showingLastTrick ? 'is-last-trick' : ''} ${isWinner ? 'is-winner' : ''}`}
          >
            <PlayingCard card={card} size="trick" />
          </div>
        ) : (
          <span
            className={`compass-seat-pip ${isSeatTurn ? 'is-turn' : ''}`}
            title={`${PLAYER_SHORT[seat]}${isSeatTurn ? ' (to play)' : ''}`}
          >
            {seat}
          </span>
        )}
      </div>
    );
  };

  // Canonicalize a card to the highest touching equivalent card in the active hand
  // (e.g. if South holds ♣AKQ with no intervening cards in other hands, ♣K and ♣Q map to ♣A).
  const canonicalizeActiveCard = (code: string | null | undefined): string | null => {
    if (!code || code.length < 2) return null;
    const isN = activePlayer === 'N';
    const isS = activePlayer === 'S';
    if (!isN && !isS) return code;
    const handCards = isN ? playState.remainingNorth : playState.remainingSouth;
    const partnerCards = isN ? playState.remainingSouth : playState.remainingNorth;
    if (!handCards.includes(code)) return code;
    const suit = code[0];
    const rankOrder = '23456789TJQKA';
    let rIdx = rankOrder.indexOf(code[1]);
    if (rIdx < 0) return code;
    const handSet = new Set(handCards);
    const otherSet = new Set([...partnerCards, ...playState.remainingOpp]);
    let topIdx = rIdx;
    for (let next = rIdx + 1; next < rankOrder.length; next++) {
      const cand = suit + rankOrder[next];
      if (otherSet.has(cand)) break;
      if (handSet.has(cand)) {
        topIdx = next;
      }
    }
    return suit + rankOrder[topIdx];
  };

  const renderHandFan = (
    cards: string[],
    seat: 'N' | 'S',
    overlap: { mobile: number; desktop: number },
  ) => {
    const isTurn = !isReplayingIntro && !playState.isComplete && activePlayer === seat;
    const size = seat === 'N' ? 'north' : 'south';

    // Show color-matched % bubbles ONLY on the canonical (highest touching) opening card of each distinct line.
    // Multiple lines starting on equivalent cards (e.g. ♣K and ♣A from ♣AKQ) stack their badges on ♣A!
    const lineBadgeMap: Record<string, Array<{ pct: number; colorIdx: number }>> = {};
    const registerLineBadge = (code: string | null | undefined, pct: number, colorIdx: number) => {
      const canon = canonicalizeActiveCard(code);
      if (!canon) return;
      if (!lineBadgeMap[canon]) lineBadgeMap[canon] = [];
      lineBadgeMap[canon].push({ pct, colorIdx });
    };
    const showLiveMaxProb =
      Boolean(maxProbResult && maxProbIsFresh) &&
      !(activeDeal && atDealStart && probTarget === activeDeal.target && maxProbResult?.isRefining);
    if (showLiveMaxProb && maxProbResult) {
      const bestCode =
        maxProbResult.bestLine.firstMove ||
        (maxProbResult.bestLine.leads[0] ? prettyLeadToCode(maxProbResult.bestLine.leads[0]) : null);
      registerLineBadge(bestCode, maxProbResult.bestProbPct, 0);
      maxProbResult.altLines.slice(0, 2).forEach((alt, i) => {
        const altCode = alt.firstMove || (alt.leads[0] ? prettyLeadToCode(alt.leads[0]) : null);
        registerLineBadge(altCode, alt.probPct, i + 1);
      });
    } else if (activeDeal && atDealStart && probTarget === activeDeal.target) {
      const bestCode = activeDeal.bestLine.leads[0]
        ? prettyLeadToCode(activeDeal.bestLine.leads[0])
        : null;
      registerLineBadge(bestCode, activeDeal.bestLine.probPct, 0);
      (activeDeal.altLines || []).slice(0, 2).forEach((alt, i) => {
        const altCode = alt.leads[0] ? prettyLeadToCode(alt.leads[0]) : null;
        registerLineBadge(altCode, alt.probPct, i + 1);
      });
    }

    if (cards.length === 0) {
      return <div className="hand-empty">No cards left</div>;
    }

    return (
      <div
        className={`card-fan card-fan-${size}`}
        style={
          {
            '--overlap-mobile': `${overlap.mobile}px`,
            '--overlap-desktop': `${overlap.desktop}px`,
          } as React.CSSProperties
        }
      >
        {cards.map((card, idx) => {
          const isLegal = isTurn && legalSet.has(card);
          const isBest = isTurn && bestMove === card;
          const score = isTurn && isLegal ? moveScores?.[card] : undefined;
          const tier =
            score !== undefined ? getScoreTier(score, bestScore, true) : undefined;
          const lineBadges = isTurn && isLegal ? lineBadgeMap[card] : undefined;
          const rawProb = lineBadges?.[0]?.pct;
          const prevSuit = idx > 0 ? cardSuit(cards[idx - 1]) : null;
          const suitBreak = prevSuit !== null && prevSuit !== cardSuit(card);

          return (
            <div
              key={card}
              className={`card-fan-slot ${idx === 0 ? 'first' : ''} ${suitBreak ? 'suit-break' : ''}`}
              style={{ zIndex: idx + 1 }}
            >
              <PlayingCard
                card={card}
                size={size}
                probBadges={lineBadges}
                isLineHighlighted={Boolean(lineBadges && lineBadges.length > 0 && hoveredLineCard === card)}
                isTurn={isTurn}
                isLegal={isLegal}
                isBest={isBest}
                score={score}
                scoreTier={tier}
                disabled={!isLegal || isSolving}
                onClick={isLegal ? () => onPlayCard(card) : undefined}
                onMouseEnter={isLegal ? () => setHoveredLineCard(card) : undefined}
                onMouseLeave={isLegal ? () => setHoveredLineCard((prev) => (prev === card ? null : prev)) : undefined}
                title={
                  isLegal
                    ? [
                        `Play ${card}`,
                        score !== undefined ? `${score} sure tricks` : null,
                        rawProb !== undefined ? `${Math.round(rawProb)}% to make ${probTarget}` : null,
                      ]
                        .filter(Boolean)
                        .join(' · ')
                    : undefined
                }
              />
            </div>
          );
        })}
      </div>
    );
  };

  const turnPromptText = useMemo(() => {
    if (playState.isComplete) {
      return `Done · NS won ${playState.nsTricks}/${validation.handSize}`;
    }
    if (activePlayer === 'S') return 'Your turn (South)';
    if (activePlayer === 'N') return "Dummy's turn (North)";
    if (autoDefense) {
      if (autoPlayCard && bestMoveDisp) {
        return `${PLAYER_SHORT[activePlayer]} plays ${bestMoveDisp.symbol}${bestMoveDisp.rank}`;
      }
      if (autoDefenseStalled) {
        return `${PLAYER_SHORT[activePlayer]} to play · pick card below`;
      }
      return `${PLAYER_SHORT[activePlayer]} thinking…`;
    }
    return `${PLAYER_SHORT[activePlayer]} to play`;
  }, [
    playState.isComplete,
    playState.nsTricks,
    validation.handSize,
    activePlayer,
    autoDefense,
    autoPlayCard,
    autoDefenseStalled,
    bestMoveDisp,
  ]);

  // Check if we're at the active championship deal's initial decision point (so pre-solved LLM lines apply instantaneously!)
  const atDealStart = useMemo(() => {
    if (!activeDeal || constraintsModified || probTarget !== activeDeal.target) return false;
    const base = activeDeal.playedCards || [];
    if (playedCards.length !== base.length) return false;
    for (let i = 0; i < base.length; i++) {
      if (playedCards[i] !== base[i]) return false;
    }
    return true;
  }, [activeDeal, constraintsModified, playedCards, probTarget]);

  const auctionRows = useMemo(() => {
    const auc = activeDeal?.auction;
    if (!auc || !auc.bids.length) return [];
    const order: PlayerName[] = ['W', 'N', 'E', 'S'];
    const pad = Math.max(0, order.indexOf(auc.dealer));
    const cells = [...Array(pad).fill(''), ...auc.bids];
    const rows: string[][] = [];
    for (let i = 0; i < cells.length; i += 4) {
      const r = cells.slice(i, i + 4);
      while (r.length < 4) r.push('');
      rows.push(r);
    }
    return rows;
  }, [activeDeal]);

  const prettyLeadToCode = (pretty: string): string | null => {
    const map: Record<string, string> = { '♠': 'S', '♥': 'H', '♦': 'D', '♣': 'C' };
    const head = pretty.trim().split(/\s+/)[0] || '';
    if (head.length !== 2) return null;
    const s = map[head[0]];
    return s ? `${s}${head[1]}` : null;
  };

  const formatLiveClause = (clause: string): string => {
    const tSym = trump !== 'NT' ? SUIT_SYMBOL[trump] : null;
    let s = clause.trim();
    if (tSym) {
      s = s.replace(
        new RegExp(`${tSym}\\s+(\\d+-\\d+(?:\\s+or\\s+\\d+-\\d+)*)`, 'g'),
        'trumps $1',
      );
    }
    s = s
      .replace(/\s+and\s+/g, ', ')
      .replace(/\s+or\s+/g, '/')
      .replace(/not \(trumps ([^)]+)\)/g, 'trumps not $1')
      .replace(/not \(([^)]+)\)/g, 'not $1');
    return s;
  };

  const toggleTree = (key: string) =>
    setExpandedTrees((prev) => ({ ...prev, [key]: !prev[key] }));

  const renderStrategyTree = (node: LineTreeNodeJson, depth = 0): React.ReactNode => {
    // Collapse linear "Any defense" chains into a compact inline sequence (e.g. "N ♥2 → S ♠A → S ♣A")
    const chain: Array<{ player: string; card: string }> = [{ player: node.player, card: node.card }];
    let cur = node;
    while (cur.branches.length === 1 && cur.branches[0].defense === 'Any defense') {
      cur = cur.branches[0].next;
      chain.push({ player: cur.player, card: cur.card });
    }
    const shortSeat = (p: string) => (p === 'North' ? 'N' : p === 'South' ? 'S' : p);
    return (
      <div className={`mp-tree-node depth-${depth}`}>
        <div className="mp-tree-play-row">
          {chain.map((step, idx) => (
            <React.Fragment key={idx}>
              {idx > 0 && <span className="mp-tree-arrow">→</span>}
              <span className="mp-tree-step">
                <span className="mp-tree-seat">{shortSeat(step.player)}</span>{' '}
                <strong className="mp-tree-card">{step.card}</strong>
              </span>
            </React.Fragment>
          ))}
        </div>
        {cur.branches.length > 0 && (
          <ul className="mp-tree-branches">
            {cur.branches.map((br, bIdx) => (
              <li key={bIdx} className="mp-tree-branch">
                <span className="mp-tree-def">{br.defense}:</span>
                <div className="mp-tree-child">{renderStrategyTree(br.next, depth + 1)}</div>
              </li>
            ))}
          </ul>
        )}
      </div>
    );
  };

  // Truncate each displayed line right after its first distinguishing play vs other displayed lines.
  const truncateLineLeads = (allLines: string[][], idx: number, fallback: string): string => {
    const leads = allLines[idx] || [];
    if (leads.length === 0) return fallback;
    if (allLines.length <= 1) return leads[0];
    let maxShared = 0;
    for (let j = 0; j < allLines.length; j++) {
      if (j === idx) continue;
      const other = allLines[j] || [];
      let shared = 0;
      while (shared < leads.length && shared < other.length && leads[shared] === other[shared]) {
        shared++;
      }
      if (shared > maxShared) maxShared = shared;
    }
    if (maxShared >= leads.length) {
      return idx > 0 ? `${leads.slice(0, 3).join(', ')} (later branch)` : leads.slice(0, 3).join(', ');
    }
    return leads.slice(0, Math.min(leads.length, maxShared + 1, 3)).join(', ');
  };

  // Simplify raw disjunctive solver clauses into natural bridge English:
  // e.g. "♣A in East; ♦K in East and ♣A in West" -> "East holds ♣A or ♦K."
  // e.g. "♦K in East and ♣A in West; not (♦ 3-4 or 4-3 or 5-2) and ♦K in West and ♣A in West"
  //      -> "West holds ♣A (unless West also holds ♦K with ♦ 3-4, 4-3, or 5-2)."
  const summarizeLiveClauses = (rawClauses: string[]): string => {
    if (!rawClauses || rawClauses.length === 0) return '';
    const tSym = trump !== 'NT' ? SUIT_SYMBOL[trump] : null;
    const fmtSplits = (expr: string): string => {
      let s = expr.trim();
      if (tSym) {
        s = s.replace(
          new RegExp(`${tSym}\\s+(\\d+-\\d+(?:\\s+or\\s+\\d+-\\d+)*)`, 'g'),
          'trumps $1',
        );
      }
      const parts = s.split(/\s+or\s+/);
      if (parts.length <= 1) return s;
      if (parts.length === 2) return `${parts[0]} or ${parts[1]}`;
      return `${parts.slice(0, -1).join(', ')}, or ${parts[parts.length - 1]}`;
    };
    const oppSeat = (seat: string) => (seat === 'East' ? 'West' : 'East');
    const parseLoc = (atom: string): { card: string; seat: string } | null => {
      const m = atom.trim().match(/^([♠♥♦♣][AKQJT2-9])\s+in\s+(East|West)$/);
      return m ? { card: m[1], seat: m[2] } : null;
    };
    const parseNot = (atom: string): string | null => {
      const m = atom.trim().match(/^not\s+\((.+)\)$/);
      return m ? m[1].trim() : null;
    };
    const formatAtomList = (atoms: string[]): string => {
      const eastCards: string[] = [];
      const westCards: string[] = [];
      const other: string[] = [];
      for (const a of atoms) {
        const loc = parseLoc(a);
        if (loc) {
          if (loc.seat === 'East') eastCards.push(loc.card);
          else westCards.push(loc.card);
        } else {
          const inner = parseNot(a);
          if (inner) {
            const f = fmtSplits(inner);
            other.push(f.startsWith('trumps ') ? `trumps not ${f.slice(7)}` : `not ${f}`);
          } else {
            other.push(fmtSplits(a));
          }
        }
      }
      const parts: string[] = [];
      const joinList = (arr: string[]) =>
        arr.length <= 1 ? arr[0] : arr.length === 2 ? `${arr[0]} and ${arr[1]}` : `${arr.slice(0, -1).join(', ')}, and ${arr[arr.length - 1]}`;
      if (eastCards.length > 0) parts.push(`East holds ${joinList(eastCards)}`);
      if (westCards.length > 0) parts.push(`West holds ${joinList(westCards)}`);
      parts.push(...other);
      return parts.join(', ');
    };

    const clauses = rawClauses.map((c) => c.split(/\s+and\s+/).map((x) => x.trim()).filter(Boolean));

    // Pattern 1: Single-seat OR chain ("X in S; Y in S and X in opp(S); ...") on leading clauses
    if (clauses.length >= 2 && clauses[0].length === 1) {
      const firstLoc = parseLoc(clauses[0][0]);
      if (firstLoc) {
        const seat = firstLoc.seat;
        const orCards: string[] = [firstLoc.card];
        let matchedCount = 1;
        for (let i = 1; i < clauses.length; i++) {
          if (!clauses[i].every((a) => parseLoc(a) !== null)) break;
          const locs = clauses[i].map((a) => parseLoc(a)!);
          const inSeat = locs.filter((l) => l.seat === seat).map((l) => l.card);
          const inOpp = locs.filter((l) => l.seat === oppSeat(seat)).map((l) => l.card);
          if (inSeat.length === 1 && inOpp.length === orCards.length && orCards.every((c) => inOpp.includes(c))) {
            orCards.push(inSeat[0]);
            matchedCount++;
          } else {
            break;
          }
        }
        if (orCards.length >= 2) {
          const list =
            orCards.length === 2
              ? `${orCards[0]} or ${orCards[1]}`
              : `${orCards.slice(0, -1).join(', ')}, or ${orCards[orCards.length - 1]}`;
          const extra = clauses.length > matchedCount ? ' (plus rare extra cases)' : '';
          return `${seat} holds ${list}${extra}.`;
        }
      }
    }

    // Pattern 2: Base + unless exception on the first two clauses
    // Clause 0: [...base, Y in S]
    // Clause 1: [...base, Y in opp(S), not (E)]
    if (clauses.length >= 2) {
      const [c0, c1] = clauses;
      const base = c0.filter((a) => c1.includes(a));
      const rem0 = c0.filter((a) => !base.includes(a));
      const rem1 = c1.filter((a) => !base.includes(a));
      const tryUnless = (posRem: string[], negRem: string[]): string | null => {
        if (posRem.length !== 1 || negRem.length !== 2) return null;
        const posLoc = parseLoc(posRem[0]);
        if (!posLoc) return null;
        const negLoc = negRem.map(parseLoc).find((l) => l && l.card === posLoc.card && l.seat === oppSeat(posLoc.seat));
        const negNot = negRem.map(parseNot).find((n) => n !== null);
        if (!negLoc || !negNot) return null;
        const baseStr = base.length > 0 ? formatAtomList(base) : 'Makes';
        const baseMentionsOpp = base.some((a) => parseLoc(a)?.seat === negLoc.seat);
        const also = baseMentionsOpp ? 'also ' : '';
        const extra = clauses.length > 2 ? ', unless an endplay rescues it' : '';
        return `${baseStr} (unless ${negLoc.seat} ${also}holds ${negLoc.card} with ${fmtSplits(negNot)}${extra}).`;
      };
      const res = tryUnless(rem0, rem1) || tryUnless(rem1, rem0);
      if (res) return res;
    }

    const formatted = clauses.slice(0, 2).map(formatAtomList).join('; ');
    return formatted ? `${formatted}.` : '';
  };

  const aiConfigured = isAiConfigured(aiConfig);
  const usingBuiltinProxy = isUsingBuiltinProxy(aiConfig);
  const aiProviderLabel = usingBuiltinProxy
    ? 'AI'
    : AI_PROVIDER_PRESETS[aiConfig.provider].shortLabel;

  const handleRunAiExplain = async () => {
    if (!aiConfigured) {
      onOpenAiSettings();
      return;
    }
    const useLive = Boolean(maxProbResult && maxProbIsFresh);
    const bestSrc = useLive
      ? maxProbResult!.bestLine
      : activeDeal && atDealStart
        ? activeDeal.bestLine
        : null;
    if (!bestSrc) return;
    const altSrc = useLive
      ? maxProbResult!.altLines
      : activeDeal && atDealStart
        ? activeDeal.altLines || []
        : [];
    setAiLoading(true);
    setAiError(null);
    try {
      const res = await explainPositionWithAi(
        {
          title: activeDeal ? activeDeal.title : 'Custom Deal',
          contract: activeDeal ? activeDeal.contract : contractPillLabel,
          target: probTarget,
          trump,
          north: activeDeal ? activeDeal.north : validation.north.cards.join(' '),
          south: activeDeal ? activeDeal.south : validation.south.cards.join(' '),
          playedCards,
          ddWinPct: useLive ? maxProbResult!.ddWinPct : activeDeal?.ddWinPct ?? 100,
          bestLine: bestSrc,
          altLines: altSrc,
        },
        aiConfig,
      );
      setAiExplanation(res);
    } catch (err) {
      setAiError(err instanceof Error ? err.message : String(err));
    } finally {
      setAiLoading(false);
    }
  };

  // Optional auto-explain for fresh mid-hand / custom positions when user enabled it in AI Settings
  useEffect(() => {
    if (
      !aiConfig.autoExplain ||
      !aiConfigured ||
      atDealStart ||
      aiLoading ||
      aiExplanation ||
      aiError ||
      !maxProbResult ||
      !maxProbIsFresh ||
      maxProbResult.isRefining
    ) {
      return;
    }
    void handleRunAiExplain();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    aiConfig.autoExplain,
    aiConfigured,
    atDealStart,
    maxProbResult,
    maxProbIsFresh,
    aiExplanation,
    aiError,
  ]);

  return (
    <div className="play-table-shell">
      {/* Unified Championship Deal Header + Optional Auction */}
      {onOpenDealPicker && (
        <div className="uv-deal-bar">
          <div className="uv-deal-nav">
            {onPrevDeal && (
              <button type="button" className="uv-nav-btn" onClick={onPrevDeal} aria-label="Previous deal">
                <ChevronLeft size={16} />
              </button>
            )}
            <button type="button" className="uv-picker-btn" onClick={onOpenDealPicker}>
              <BookOpen size={14} />
              <span className="uv-picker-title">
                {activeDeal
                  ? `${activeDealIndex >= 0 ? `#${activeDealIndex + 1}/${totalDeals} · ` : ''}${activeDeal.title}`
                  : `Browse ${totalDeals} Championship Deals`}
              </span>
              <ChevronDown size={14} />
            </button>
            {onNextDeal && (
              <button type="button" className="uv-nav-btn" onClick={onNextDeal} aria-label="Next deal">
                <ChevronRight size={16} />
              </button>
            )}
            {onOpenCustomDeal && (
              <button type="button" className="uv-custom-btn" onClick={onOpenCustomDeal}>
                Custom
              </button>
            )}
          </div>

          {activeDeal && (
            <div className="uv-deal-subrow">
              <div className="uv-attr">
                <span className="uv-attr-text">
                  {activeDeal.attribution.author} · {activeDeal.attribution.source}
                </span>
                {activeDeal.attribution.url && (
                  <a
                    href={activeDeal.attribution.url}
                    target="_blank"
                    rel="noreferrer"
                    className="uv-attr-link"
                    title="Open original PBN / source"
                  >
                    <ExternalLink size={11} />
                  </a>
                )}
              </div>
              {auctionRows.length > 0 && (
                <button
                  type="button"
                  className={`uv-auction-toggle ${showAuction ? 'active' : ''}`}
                  onClick={() => setShowAuction((v) => !v)}
                >
                  <Gavel size={12} />
                  <span>Auction</span>
                </button>
              )}
            </div>
          )}

          {activeDeal && showAuction && auctionRows.length > 0 && (
            <div className="uv-auction-box">
              <div className="uv-auction-grid uv-auction-head">
                {(['W', 'N', 'E', 'S'] as const).map((seat) => {
                  const full =
                    seat === 'W' ? 'West' : seat === 'N' ? 'North' : seat === 'E' ? 'East' : 'South';
                  const pname = activeDeal.players?.[seat];
                  const showName = Boolean(pname && pname !== seat && pname !== full);
                  return (
                    <span key={seat} className="uv-auction-seat">
                      <span className="uv-auction-dir">{full}</span>
                      {showName && <span className="uv-auction-player">{pname}</span>}
                    </span>
                  );
                })}
              </div>
              {auctionRows.map((row, rIdx) => (
                <div key={rIdx} className="uv-auction-grid">
                  {row.map((bid, cIdx) => {
                    const isRed = bid.includes('♥') || bid.includes('♦');
                    return (
                      <span key={cIdx} className={`uv-bid ${isRed ? 'is-red' : ''}`}>
                        {bid || '—'}
                      </span>
                    );
                  })}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Compact 2-Row Top Bar */}
      <div className="table-hud">
        <div className="hud-row hud-row-1">
          <div className="hud-left">
            <span
              className={`hud-contract-pill ${contractIsRed ? 'is-red' : ''}`}
              title={`Trump: ${trump === 'NT' ? 'No Trump' : trump}`}
            >
              {activeDeal ? activeDeal.contract : contractPillLabel}
            </span>

            <div className="hud-tricks-pill" title="Tricks won so far">
              <span className="hud-ns">NS {playState.nsTricks}</span>
              <span className="hud-sep">–</span>
              <span className="hud-ew">EW {playState.ewTricks}</span>
            </div>

            <button
              type="button"
              className={`hud-autodef-pill ${autoDefense ? 'is-on' : 'is-off'}`}
              onClick={onToggleAutoDefense}
              title={
                autoDefense
                  ? 'Auto-Defense is ON: East & West play best defense automatically. Tap for manual defense.'
                  : 'Auto-Defense is OFF: pick East & West cards manually. Tap to auto-play defense.'
              }
              aria-pressed={autoDefense}
            >
              <Bot size={12} />
              <span>Auto: {autoDefense ? 'On' : 'Off'}</span>
            </button>
          </div>

          <div className="hud-right">
            <button
              type="button"
              className="hud-icon-btn"
              onClick={() => {
                if (canUndo) {
                  onUndoMove();
                } else if (onPrevTrickReplay && playedCards.length >= 4) {
                  onPrevTrickReplay();
                }
              }}
              disabled={isSolving || (!canUndo && !(onPrevTrickReplay && playedCards.length >= 4))}
              title={
                canUndo
                  ? autoDefense
                    ? 'Undo to last declarer turn'
                    : 'Undo last card'
                  : 'Step back one trick'
              }
              aria-label={canUndo ? 'Undo' : 'Previous trick'}
            >
              <Undo2 size={15} />
            </button>
            {onReplayIntro && !isReplayingIntro && (
              <button
                type="button"
                className="hud-icon-btn"
                onClick={onReplayIntro}
                title="Replay opening tricks"
                aria-label="Replay opening tricks"
              >
                <Play size={14} />
              </button>
            )}
            <button
              type="button"
              className="hud-icon-btn"
              onClick={onResetPlay}
              disabled={isSolving || isReplayingIntro || !canReset}
              title="Reset hand and constraints to starting position"
              aria-label="Reset hand"
            >
              <RotateCcw size={15} />
            </button>
          </div>
        </div>

        <div className="hud-row hud-row-2">
          {/* Always show BOTH Sure Tricks and Safest Line (Target + Max %) */}
          <div className="hud-sure-wrap">
            {isReplayingIntro ? (
              <div className="hud-solving-group">
                {onPrevTrickReplay && playedCards.length >= 4 && (
                  <button
                    type="button"
                    className="hud-sure-pill skip-pill"
                    onClick={onPrevTrickReplay}
                    title="Go back one trick (←)"
                    aria-label="Previous trick"
                  >
                    <ChevronLeft size={12} />
                    <span>Prev</span>
                  </button>
                )}
                {replayPausedAtTrickEnd ? (
                  <button
                    type="button"
                    className="hud-sure-pill replaying"
                    onClick={onAdvanceReplay}
                    title="Click or press Space / Enter to play the next trick"
                  >
                    <Play size={11} fill="currentColor" />
                    <span>
                      Next T{Math.floor(playedCards.length / 4) + 1}/{Math.max(1, Math.ceil(replayTotalCards / 4))}
                    </span>
                  </button>
                ) : (
                  <span className="hud-sure-pill replaying">
                    <Play size={11} fill="currentColor" />
                    <span>
                      T
                      {Math.min(
                        Math.ceil((playedCards.length + 1) / 4),
                        Math.max(1, Math.ceil(replayTotalCards / 4)),
                      )}
                      /{Math.max(1, Math.ceil(replayTotalCards / 4))}
                    </span>
                  </span>
                )}
                <button
                  type="button"
                  className="hud-sure-pill skip-pill"
                  onClick={onSkipReplay}
                  title="Skip straight to the decision point (Esc)"
                >
                  Skip
                </button>
              </div>
            ) : awaitingOpeningLead ? (
              <span
                className="hud-sure-pill"
                title={`Select ${PLAYER_SHORT[activePlayer]}'s opening lead on the table to start analysis`}
              >
                <span>Opening lead</span>
              </span>
            ) : isSolving ? (
              <div className="hud-solving-group">
                <span className="hud-sure-pill solving">
                  <Loader2 size={12} className="spin" />
                  {progress && progress.testingTarget > 0
                    ? `Try ${progress.testingTarget}…`
                    : 'Solving…'}
                </span>
                <button
                  type="button"
                  className="hud-icon-btn danger"
                  onClick={onCancel}
                  title="Stop Sure Tricks solve"
                  aria-label="Stop solve"
                >
                  <Square size={11} fill="currentColor" />
                </button>
              </div>
            ) : freshResult ? (
              <span
                className="hud-sure-pill solved"
                title={
                  freshResult.aborted
                    ? `Search budget reached — guaranteed at least ${freshResult.sureTricks} sure tricks (${formatNumber(freshResult.nodes)} nodes · ${formatMs(freshResult.elapsedMs)})`
                    : `Guaranteed ${freshResult.sureTricks} sure tricks (${formatNumber(freshResult.nodes)} nodes · ${formatMs(freshResult.elapsedMs)})`
                }
              >
                <Shield size={11} />
                <span>
                  {freshResult.aborted ? '≥' : ''}
                  {freshResult.sureTricks}/{validation.handSize} Sure
                </span>
              </span>
            ) : (
              <button
                type="button"
                className="hud-sure-pill action"
                onClick={onSolve}
                disabled={!validation.valid}
                title="Solve guaranteed sure tricks"
              >
                <Play size={11} fill="currentColor" />
                <span>Sure</span>
              </button>
            )}
          </div>

          {/* Trick Target Stepper */}
          {onSolveMaxProb && validation.valid && !playState.isComplete && (() => {
            const minProbTarget = Math.max(
              1,
              freshResult?.sureTricks ??
                (activeDeal && atDealStart ? (activeDeal.sureTricks ?? 1) : 1),
            );
            return (
              <div className="mp-target-controls hud-target-group">
                <span className="mp-target-lbl">Target</span>
                <button
                  type="button"
                  className="mp-step-btn"
                  disabled={probTarget <= minProbTarget || isSolvingMaxProb}
                  onClick={() => onChangeProbTarget?.(Math.max(minProbTarget, probTarget - 1))}
                  aria-label="Decrease target tricks"
                >
                  −
                </button>
                <strong className="mp-target-val">{probTarget}</strong>
                <button
                  type="button"
                  className="mp-step-btn"
                  disabled={probTarget >= validation.handSize || isSolvingMaxProb}
                  onClick={() => onChangeProbTarget?.(probTarget + 1)}
                  aria-label="Increase target tricks"
                >
                  +
                </button>

                {isSolvingMaxProb && (
                  <button
                    type="button"
                    className="mp-run-btn is-stop"
                    onClick={onCancelMaxProb}
                  >
                    <Loader2 size={12} className="spin" />
                    <span>Stop</span>
                  </button>
                )}
              </div>
            );
          })()}
        </div>
      </div>

      {/* Error Banner */}
      {(error || !validation.valid) && (
        <div className="table-error-banner" role="alert">
          <AlertTriangle size={14} style={{ flexShrink: 0 }} />
          <span>{error || validation.error}</span>
        </div>
      )}

      {/* Clean Emerald Felt Playing Table */}
      <div
        className={`felt-stage ${isReplayingIntro && replayPausedAtTrickEnd ? 'is-replay-paused' : ''}`}
        onClick={isReplayingIntro && replayPausedAtTrickEnd ? onAdvanceReplay : undefined}
        title={
          isReplayingIntro && replayPausedAtTrickEnd
            ? 'Click or press Space to continue to the next trick'
            : undefined
        }
      >
        {/* North (Dummy) Hand */}
        <section
          className={`hand-zone hand-zone-north ${!playState.isComplete && activePlayer === 'N' ? 'is-active' : ''}`}
          aria-label="North Dummy hand"
        >
          {renderHandFan(playState.remainingNorth, 'N', northOverlap)}
        </section>

        {/* Center Felt Compass & Turn Prompt */}
        <section
          className="felt-center"
          onClick={isReplayingIntro && replayPausedAtTrickEnd ? onAdvanceReplay : undefined}
          style={isReplayingIntro && replayPausedAtTrickEnd ? { cursor: 'pointer' } : undefined}
        >
          <div className="compass-arena" aria-label="Current trick">
            {renderTrickSlot('N', 'slot-n')}
            {renderTrickSlot('W', 'slot-w')}
            <div className="compass-center-badge">
              <span className={`compass-trump ${contractIsRed ? 'is-red' : ''}`}>
                {trumpSymbol}
              </span>
              <span className="compass-trick-num">
                T
                {showingLastTrick && lastCompletedTrick && (replayPausedAtTrickEnd || playState.isComplete)
                  ? lastCompletedTrick.index
                  : Math.min(
                      playState.completedTricks.length + 1,
                      Math.max(validation.handSize, 1),
                    )}
                /{validation.handSize || '—'}
              </span>
            </div>
            {renderTrickSlot('E', 'slot-e')}
            {renderTrickSlot('S', 'slot-s')}
          </div>

          {/* Fixed-height single-line status row (never wraps or shifts South's hand) */}
          <div className="felt-prompt-row">
            {isReplayingIntro && replayPausedAtTrickEnd ? (
              <span className="status-pill declarer">
                <span className="turn-pulse-dot" />
                Tap / Space for Trick {Math.floor(playedCards.length / 4) + 1} →
              </span>
            ) : isReplayingIntro ? (
              <span className="status-pill declarer">
                <span className="turn-pulse-dot" />
                Opening tricks · Trick {Math.floor(playedCards.length / 4) + 1}
              </span>
            ) : playState.isComplete ? (
              <span className="status-pill complete">
                <CheckCircle2 size={13} />
                {turnPromptText}
              </span>
            ) : awaitingOpeningLead ? (
              <span className="status-pill defense">
                <span className="turn-pulse-dot" />
                Choose {PLAYER_SHORT[activePlayer]}&apos;s opening lead
              </span>
            ) : (
              <span className={`status-pill ${declTurn ? 'declarer' : 'defense'}`}>
                {isDefenseTurn && autoDefense && !autoPlayCard && !autoDefenseStalled ? (
                  <Loader2 size={11} className="spin" />
                ) : (
                  <span className="turn-pulse-dot" />
                )}
                {showingLastTrick && lastCompletedTrick
                  ? `Trick ${lastCompletedTrick.index + 1} · ${turnPromptText}`
                  : turnPromptText}
              </span>
            )}
          </div>

          {/* Manual Defender Play Tray (shown when awaiting opening lead, Auto-Defense is OFF, or Auto-Defense hit budget limit) */}
          {(awaitingOpeningLead || (isDefenseTurn && (!autoDefense || autoDefenseStalled))) && (
            <div
              className="defender-tray"
              aria-label={`${PLAYER_SHORT[activePlayer]} defense play tray`}
            >
              <div className="defender-tray-head">
                <div className="defender-tray-title">
                  <Shield size={13} />
                  <span>
                    {awaitingOpeningLead
                      ? `${PLAYER_SHORT[activePlayer]} Opening Lead`
                      : autoDefenseStalled
                        ? `${PLAYER_SHORT[activePlayer]} Defense (budget limit · pick card)`
                        : `${PLAYER_SHORT[activePlayer]} Defense`}
                  </span>
                </div>
                {!awaitingOpeningLead && !autoDefenseStalled && (
                  <button
                    type="button"
                    className="btn-best-defense"
                    onClick={onPlayBest}
                    disabled={isSolving || !bestMove}
                    title={
                      bestMove
                        ? `Play strongest defense (${bestMove})`
                        : 'Waiting for solver recommendation'
                    }
                  >
                    <Play size={12} fill="currentColor" />
                    <span>
                      Best Defense
                      {bestMoveDisp ? `: ${bestMoveDisp.symbol}${bestMoveDisp.rank}` : ''}
                    </span>
                  </button>
                )}
              </div>

              <div className="defender-suits">
                {SUITS.map((suit) => {
                  const cards = playState.remainingOpp.filter(
                    (c) => cardSuit(c) === suit && legalSet.has(c),
                  );
                  if (cards.length === 0) return null;
                  return (
                    <div key={suit} className="defender-suit-group">
                      <span
                        className={`defender-suit-sym ${isRedSuit(suit) ? 'suit-red' : 'suit-black'}`}
                      >
                        {SUIT_SYMBOL[suit]}
                      </span>
                      <div className="defender-cards-row">
                        {cards.map((card) => {
                          const disp = formatCardDisplay(card);
                          const pin = pins[card];
                          const score = moveScores?.[card];
                          const tier =
                            score !== undefined
                              ? getScoreTier(score, bestScore, false)
                              : undefined;
                          const isBest = bestMove === card;

                          return (
                            <button
                              key={card}
                              type="button"
                              className={`def-card-btn ${isRedSuit(disp.suit) ? 'is-red' : ''} ${isBest ? 'is-best' : ''} ${pin === 'E' ? 'pin-e' : pin === 'W' ? 'pin-w' : ''}`}
                              onClick={() => onPlayCard(card)}
                              disabled={isSolving}
                              title={`Play ${disp.symbol}${disp.rank} for ${PLAYER_SHORT[activePlayer]}${score !== undefined ? ` (declarer makes ${score} sure tricks)` : ''}`}
                            >
                              {pin && (
                                <span className={`def-pin-dot ${pin === 'E' ? 'e' : 'w'}`}>
                                  {pin}
                                </span>
                              )}
                              <span className="def-card-rank">{disp.rank}</span>
                              {score !== undefined && tier && (
                                <span className={`def-score-pill tier-${tier}`}>{score}</span>
                              )}
                              {score === undefined && isBest && !isSolving && (
                                <span className="def-score-pill tier-optimal">★</span>
                              )}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </section>

        {/* South (Declarer) Hand */}
        <section
          className={`hand-zone hand-zone-south ${!playState.isComplete && activePlayer === 'S' ? 'is-active' : ''}`}
          aria-label="South Declarer hand"
        >
          {renderHandFan(playState.remainingSouth, 'S', southOverlap)}
        </section>
      </div>

      {/* Compact Play-So-Far Trick Strip */}
      {(playState.completedTricks.length > 0 || playState.currentTrick.length > 0) && (
        <div className="play-log-strip" aria-label="Play so far">
          <span className="play-log-label">Play</span>
          <div className="play-log-scroll" ref={playLogScrollRef}>
            {playState.completedTricks.map((t) => (
              <span
                key={t.index}
                className={`play-log-chip ${isDeclarerSide(t.winner) ? 'won-ns' : 'won-ew'}`}
                title={`Trick ${t.index}: won by ${t.winner}`}
              >
                <span className="play-log-tnum">T{t.index}</span>
                {t.plays.map((p, idx) => {
                  const d = formatCardDisplay(p.card);
                  const isWin = p.player === t.winner;
                  return (
                    <span
                      key={idx}
                      className={`play-log-card ${isRedSuit(d.suit) ? 'is-red' : ''} ${isWin ? 'is-win' : ''}`}
                    >
                      {d.symbol}
                      {d.rank}
                    </span>
                  );
                })}
              </span>
            ))}
            {playState.currentTrick.length > 0 && (
              <span className="play-log-chip is-current">
                <span className="play-log-tnum">T{playState.completedTricks.length + 1}</span>
                {playState.currentTrick.map((p, idx) => {
                  const d = formatCardDisplay(p.card);
                  return (
                    <span
                      key={idx}
                      className={`play-log-card ${isRedSuit(d.suit) ? 'is-red' : ''}`}
                    >
                      {d.symbol}
                      {d.rank}
                    </span>
                  );
                })}
              </span>
            )}
          </div>
        </div>
      )}

      {/* Max Probability Lines Card (Best + Alt with contrastive summaries; hidden until intro replay reaches the decision point or opening lead is chosen) */}
      {onSolveMaxProb && validation.valid && !playState.isComplete && !isReplayingIntro && !awaitingOpeningLead && (
        <div className="mp-unified-card">
          {maxProbError && <div className="mp-err">{maxProbError}</div>}

          {/* Show Live WASM Max-Prob Result (kept visible dimmed while re-solving to avoid layout jumps) OR Pre-Solved Deal Lines */}
          {maxProbResult &&
          (maxProbIsFresh || (isSolvingMaxProb && !atDealStart)) &&
          !(activeDeal && atDealStart && probTarget === activeDeal.target && maxProbResult.isRefining) ? (
            <div className={`mp-result-body ${!maxProbIsFresh ? 'is-stale' : ''}`}>
              <div className="mp-result-top">
                {(() => {
                  const cardsLeft = Math.max(
                    1,
                    validation.north.cards.length - Math.floor(playedCards.length / 4),
                  );
                  const ddHigh = maxProbResult.ddWinPct;
                  const ddLow = Math.min(
                    ddHigh,
                    Math.max(maxProbResult.bestProbPct, Math.max(0, ddHigh - maxProbResult.ddUnknownPct)),
                  );
                  const isDdExact = maxProbResult.ddUnknownPct <= 0.05 || ddHigh - ddLow < 0.05;
                  const ddText = isDdExact
                    ? `${ddHigh.toFixed(1)}%`
                    : `${ddLow.toFixed(1)}%–${ddHigh.toFixed(1)}%`;
                  const isOptimal =
                    !hasCustomWeights &&
                    (maxProbResult.bestProbPct >= ddHigh - 0.05 ||
                      (cardsLeft <= 8 && maxProbResult.ddUnknownPct <= 0.05 && !maxProbResult.isRefining));
                  return (
                    <>
                      <span className="mp-sd-badge">
                        {hasCustomWeights
                          ? `Weighted Best Line So Far ${maxProbResult.bestProbPct.toFixed(1)}%`
                          : isOptimal
                          ? `Optimal Line Found ${maxProbResult.bestProbPct.toFixed(1)}%`
                          : `Best Line So Far ${maxProbResult.bestProbPct.toFixed(1)}%`}
                      </span>
                      {!hasCustomWeights && (
                        <span
                          className="mp-dd-badge"
                          title={
                            isDdExact
                              ? 'Exact double-dummy makeable ceiling'
                              : `Guaranteed double-dummy ceiling range (${ddLow.toFixed(1)}% proven makeable to ${ddHigh.toFixed(1)}% upper bound; ${maxProbResult.ddUnknownPct.toFixed(1)}% unresolved)`
                          }
                        >
                          {`(DD ceiling ${ddText})`}
                        </span>
                      )}
                    </>
                  );
                })()}
                {maxProbResult.isRefining && isSolvingMaxProb && (
                  <span
                    className="mp-dd-badge"
                    style={{ opacity: 0.85, fontStyle: 'italic' }}
                    title="Anytime solver is deepening the search in the background"
                  >
                    {maxProbResult.refiningLabel || 'Refining…'}
                  </span>
                )}
                {maxProbResult.bestLine.leads.length > 0 && (
                  <span className="mp-leads">
                    {truncateLineLeads(
                      [maxProbResult.bestLine.leads, ...maxProbResult.altLines.slice(0, 2).map((a) => a.leads)],
                      0,
                      'Optimal line',
                    )}
                  </span>
                )}
                {!isReplayingIntro &&
                  maxProbResult.bestMove &&
                  legalSet.has(maxProbResult.bestMove) &&
                  isDeclarerSide(activePlayer) && (
                    <button
                      type="button"
                      className="mp-play-best-btn"
                      onClick={() => onPlayCard(maxProbResult.bestMove!)}
                    >
                      <Play size={11} />
                      <span>
                        Play{' '}
                        {(() => {
                          const f = formatCardDisplay(maxProbResult.bestMove!);
                          return `${f.symbol}${f.rank}`;
                        })()}
                      </span>
                    </button>
                  )}
              </div>

              <div className="mp-lines-compact">
                {(() => {
                  const displayedLeads = [
                    maxProbResult.bestLine.leads,
                    ...maxProbResult.altLines.slice(0, 2).map((a) => a.leads),
                  ];
                  const findShowcaseSummary = (cardCode: string | null, livePct: number): string | null => {
                    if (!activeDeal || !atDealStart || !cardCode) return null;
                    const pool = [activeDeal.bestLine, ...(activeDeal.altLines || [])];
                    for (const ln of pool) {
                      const raw = ln.leads[0] ? prettyLeadToCode(ln.leads[0]) : null;
                      const canon = canonicalizeActiveCard(raw);
                      if (
                        canon &&
                        canon === cardCode &&
                        Math.abs(ln.probPct - livePct) < 0.5 &&
                        ln.phoneNarrative?.shortSummary
                      ) {
                        return ln.phoneNarrative.shortSummary;
                      }
                    }
                    return null;
                  };
                  const rawBestCode =
                    maxProbResult.bestLine.firstMove ||
                    (maxProbResult.bestLine.leads[0]
                      ? prettyLeadToCode(maxProbResult.bestLine.leads[0])
                      : null);
                  const bestCode = canonicalizeActiveCard(rawBestCode);
                  const bestHighlighted = Boolean(bestCode && hoveredLineCard === bestCode);
                  const niceBestSummary =
                    aiExplanation?.bestSummary ||
                    findShowcaseSummary(bestCode, maxProbResult.bestLine.probPct);
                  return (
                    <div
                      className={`mp-line-card is-best line-accent-0 ${bestHighlighted ? 'is-highlighted' : ''}`}
                      onMouseEnter={() => bestCode && setHoveredLineCard(bestCode)}
                      onMouseLeave={() => setHoveredLineCard((prev) => (prev === bestCode ? null : prev))}
                    >
                      <div className="mp-line-head">
                        <strong className="mp-line-title">
                          <span className="line-color-dot line-color-0" aria-hidden="true" />
                          {truncateLineLeads(displayedLeads, 0, 'Optimal line')}
                        </strong>
                        <span className="mp-line-pct line-pct-0">{maxProbResult.bestProbPct.toFixed(1)}%</span>
                      </div>
                      <div className="mp-line-desc">
                        {niceBestSummary || summarizeLiveClauses(maxProbResult.bestLine.clauses)}
                      </div>
                      {!niceBestSummary &&
                        maxProbResult.bestLine.failClauses &&
                        maxProbResult.bestLine.failClauses.length > 0 &&
                        maxProbResult.bestProbPct < 99.95 && (
                          <div className="mp-fail-line">
                            <strong>Fails on {(100 - maxProbResult.bestProbPct).toFixed(1)}%:</strong>{' '}
                            {maxProbResult.bestLine.failClauses.slice(0, 3).map(formatLiveClause).join('; ')}
                          </div>
                        )}
                      {maxProbResult.bestLine.tree && maxProbResult.bestLine.tree.branches.length > 0 && (
                        <div className="mp-tree-wrap">
                          <button
                            type="button"
                            className="mp-tree-toggle"
                            onClick={() => toggleTree('best')}
                            aria-expanded={Boolean(expandedTrees.best)}
                          >
                            {expandedTrees.best ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                            <span>{expandedTrees.best ? 'Hide play tree' : 'Show play tree'}</span>
                          </button>
                          {expandedTrees.best && (
                            <div className="mp-tree-box">
                              {renderStrategyTree(maxProbResult.bestLine.tree)}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })()}
                {maxProbResult.altLines.slice(0, 2).map((alt, i) => {
                  const displayedLeads = [
                    maxProbResult.bestLine.leads,
                    ...maxProbResult.altLines.slice(0, 2).map((a) => a.leads),
                  ];
                  const rawCode = alt.firstMove || (alt.leads[0] ? prettyLeadToCode(alt.leads[0]) : null);
                  const code = canonicalizeActiveCard(rawCode);
                  const canPlay = Boolean(!isReplayingIntro && code && legalSet.has(code) && isDeclarerSide(activePlayer));
                  const cIdx = (i + 1) % 4;
                  const altHighlighted = Boolean(code && hoveredLineCard === code);
                  const showcaseAltSummary = (() => {
                    if (!activeDeal || !atDealStart || !code) return null;
                    const pool = [activeDeal.bestLine, ...(activeDeal.altLines || [])];
                    for (const ln of pool) {
                      const raw = ln.leads[0] ? prettyLeadToCode(ln.leads[0]) : null;
                      const canon = canonicalizeActiveCard(raw);
                      if (
                        canon &&
                        canon === code &&
                        Math.abs(ln.probPct - alt.probPct) < 0.5 &&
                        ln.phoneNarrative?.shortSummary
                      ) {
                        return ln.phoneNarrative.shortSummary;
                      }
                    }
                    return null;
                  })();
                  const niceAltSummary = aiExplanation?.altSummaries?.[i] || showcaseAltSummary;
                  const diffPrefix =
                    !niceAltSummary &&
                    alt.gainsOverBestPct !== undefined &&
                    alt.givesUpVsBestPct !== undefined &&
                    (alt.gainsOverBestPct > 0 || alt.givesUpVsBestPct > 0)
                      ? alt.gainsOverBestPct > 0
                        ? `Gains +${alt.gainsOverBestPct.toFixed(1)}% over Best, gives up ${alt.givesUpVsBestPct.toFixed(1)}% · `
                        : `Gives up ${alt.givesUpVsBestPct.toFixed(1)}% vs Best · `
                      : '';
                  return (
                    <div
                      key={i}
                      className={`mp-line-card line-accent-${cIdx} ${altHighlighted ? 'is-highlighted' : ''}`}
                      onMouseEnter={() => code && setHoveredLineCard(code)}
                      onMouseLeave={() => setHoveredLineCard((prev) => (prev === code ? null : prev))}
                    >
                      <div className="mp-line-head">
                        <strong className="mp-line-title">
                          <span className={`line-color-dot line-color-${cIdx}`} aria-hidden="true" />
                          {truncateLineLeads(displayedLeads, i + 1, 'Alternative')}
                        </strong>
                        <div className="mp-line-actions">
                          <span className={`mp-line-pct line-pct-${cIdx}`}>{alt.probPct.toFixed(1)}%</span>
                          {canPlay && alt.leads[0] && (
                            <button
                              type="button"
                              className="mp-mini-play"
                              onClick={() => onPlayCard(code!)}
                              title={`Play ${alt.leads[0].split(' ')[0]}`}
                            >
                              Play {alt.leads[0].split(' ')[0]}
                            </button>
                          )}
                        </div>
                      </div>
                      <div className="mp-line-desc">
                        {niceAltSummary || `${diffPrefix}${summarizeLiveClauses(alt.clauses)}`}
                      </div>
                      {alt.tree && alt.tree.branches.length > 0 && (
                        <div className="mp-tree-wrap">
                          <button
                            type="button"
                            className="mp-tree-toggle"
                            onClick={() => toggleTree(`alt-${i}`)}
                            aria-expanded={Boolean(expandedTrees[`alt-${i}`])}
                          >
                            {expandedTrees[`alt-${i}`] ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                            <span>{expandedTrees[`alt-${i}`] ? 'Hide play tree' : 'Show play tree'}</span>
                          </button>
                          {expandedTrees[`alt-${i}`] && (
                            <div className="mp-tree-box">{renderStrategyTree(alt.tree)}</div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          ) : activeDeal && atDealStart ? (
              <div className="mp-result-body">
                <div className="mp-result-top">
                  {(() => {
                    const cardsLeft = Math.max(
                      1,
                      validation.north.cards.length - Math.floor(playedCards.length / 4),
                    );
                    const ddHigh = activeDeal.ddWinPct;
                    const ddLow = Math.min(
                      ddHigh,
                      Math.max(activeDeal.bestLine.probPct, Math.max(0, ddHigh - activeDeal.ddUnknownPct)),
                    );
                    const isDdExact = activeDeal.ddUnknownPct <= 0.05 || ddHigh - ddLow < 0.05;
                    const ddText = isDdExact
                      ? `${ddHigh.toFixed(1)}%`
                      : `${ddLow.toFixed(1)}%–${ddHigh.toFixed(1)}%`;
                    const isOptimal =
                      activeDeal.isSureTricks ||
                      activeDeal.bestLine.probPct >= ddHigh - 0.05 ||
                      (cardsLeft <= 8 && activeDeal.ddUnknownPct <= 0.05);
                    return (
                      <>
                        <span className="mp-sd-badge">
                          {activeDeal.isSureTricks
                            ? 'Optimal Line Found 100.0%'
                            : isOptimal
                            ? `Optimal Line Found ${activeDeal.bestLine.probPct.toFixed(1)}%`
                            : `Best Line So Far ${activeDeal.bestLine.probPct.toFixed(1)}%`}
                        </span>
                        <span
                          className="mp-dd-badge"
                          title={
                            isDdExact
                              ? 'Exact double-dummy makeable ceiling'
                              : `Guaranteed double-dummy ceiling range (${ddLow.toFixed(1)}% proven makeable to ${ddHigh.toFixed(1)}% upper bound; ${activeDeal.ddUnknownPct.toFixed(1)}% unresolved)`
                          }
                        >
                          {`(DD ceiling ${ddText})`}
                        </span>
                      </>
                    );
                  })()}
                  <span className="mp-leads">
                    {truncateLineLeads(
                      [activeDeal.bestLine, ...(activeDeal.altLines || []).slice(0, 2)].map((l) => l.leads),
                      0,
                      'Optimal line',
                    )}
                  </span>
                  {(() => {
                    const code = activeDeal.bestLine.leads[0]
                      ? prettyLeadToCode(activeDeal.bestLine.leads[0])
                      : null;
                    if (isReplayingIntro || !code || !legalSet.has(code) || !isDeclarerSide(activePlayer)) return null;
                    return (
                      <button
                        type="button"
                        className="mp-play-best-btn"
                        onClick={() => onPlayCard(code)}
                      >
                        <Play size={11} />
                        <span>Play {activeDeal.bestLine.leads[0].split(' ')[0]}</span>
                      </button>
                    );
                  })()}
                </div>

                <div className="mp-lines-compact">
                  {(() => {
                    const shownLines = [activeDeal.bestLine, ...(activeDeal.altLines || []).slice(0, 2)];
                    const shownLeads = shownLines.map((l) => l.leads);
                    return shownLines.map((ln, idx) => {
                      const rawCode = ln.leads[0] ? prettyLeadToCode(ln.leads[0]) : null;
                      const code = canonicalizeActiveCard(rawCode);
                      const canPlay = Boolean(!isReplayingIntro && code && legalSet.has(code) && isDeclarerSide(activePlayer));
                      const leadLabel = truncateLineLeads(shownLeads, idx, idx === 0 ? 'Optimal line' : 'Alternative');
                      const cIdx = idx % 4;
                      const lineHighlighted = Boolean(code && hoveredLineCard === code);
                      return (
                        <div
                          key={idx}
                          className={`mp-line-card ${idx === 0 ? 'is-best' : ''} line-accent-${cIdx} ${lineHighlighted ? 'is-highlighted' : ''}`}
                          onMouseEnter={() => code && setHoveredLineCard(code)}
                          onMouseLeave={() => setHoveredLineCard((prev) => (prev === code ? null : prev))}
                        >
                          <div className="mp-line-head">
                            <strong className="mp-line-title">
                              <span className={`line-color-dot line-color-${cIdx}`} aria-hidden="true" />
                              {leadLabel}
                            </strong>
                            <div className="mp-line-actions">
                              <span className={`mp-line-pct line-pct-${cIdx}`}>{ln.probPct.toFixed(1)}%</span>
                              {canPlay && idx > 0 && (
                                <button
                                  type="button"
                                  className="mp-mini-play"
                                  onClick={() => onPlayCard(code!)}
                                  title={`Play ${ln.leads[0]}`}
                                >
                                  Play {ln.leads[0]}
                                </button>
                              )}
                            </div>
                          </div>
                          {(ln.phoneNarrative?.shortSummary || ln.phoneNarrative?.whenItMakes || ln.clauses?.length) && (
                            <div className="mp-line-desc">
                              {ln.phoneNarrative?.shortSummary ||
                                ln.phoneNarrative?.whenItMakes ||
                                summarizeLiveClauses(ln.clauses || [])}
                            </div>
                          )}
                          {idx === 0 &&
                            ln.failClauses &&
                            ln.failClauses.length > 0 &&
                            ln.probPct < 99.95 && (
                              <div className="mp-fail-line">
                                <strong>Fails on {(100 - ln.probPct).toFixed(1)}%:</strong>{' '}
                                {ln.failClauses.slice(0, 3).map(formatLiveClause).join('; ')}
                              </div>
                            )}
                          {ln.phoneNarrative?.contrast && (
                            <div className="mp-line-contrast">{ln.phoneNarrative.contrast}</div>
                          )}
                        </div>
                      );
                    });
                  })()}
                </div>

                <button
                  type="button"
                  className="mp-clauses-btn"
                  onClick={() => setShowRawClauses((v) => !v)}
                >
                  <span>Exact symbolic proof ({activeDeal.bestLine.clauses.length} clauses)</span>
                  {showRawClauses ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                </button>
                {showRawClauses && (
                  <ul className="mp-clauses-ul">
                    {activeDeal.bestLine.clauses.map((c, i) => (
                      <li key={i}>{c}</li>
                    ))}
                  </ul>
                )}
              </div>
          ) : (
            <div className="mp-stale-row">
              <span>
                {isSolvingMaxProb
                  ? `Analyzing max probability for Target ${probTarget}…`
                  : `Position updated — tap Re-analyze for Target ${probTarget}.`}
              </span>
                {!isSolvingMaxProb && (
                <button
                  type="button"
                  className="mp-mini-play"
                  onClick={() => onSolveMaxProb(probTarget)}
                >
                  Re-analyze
                </button>
              )}
            </div>
          )}

          {/* Collapsible At-the-Table Story (collapsed by default on mobile for a calm screen) */}
          {activeDeal?.tableStory && (
            <div className="uv-story-box">
              <button
                type="button"
                className="uv-story-toggle"
                onClick={() => setShowStory((v) => !v)}
                aria-expanded={showStory}
              >
                <span className="uv-story-label">At the table</span>
                {showStory ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
              </button>
              {showStory && (
                <>
                  <p className="uv-story-text">{activeDeal.tableStory}</p>
                  {activeDeal.attribution && (
                    <div className="uv-story-source">
                      <span>
                        {activeDeal.attribution.author} · {activeDeal.attribution.source}
                      </span>
                      {activeDeal.attribution.url && (
                        <a
                          href={activeDeal.attribution.url}
                          target="_blank"
                          rel="noreferrer"
                          className="uv-attr-link"
                        >
                          Source ↗
                        </a>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {aiError && <div className="mp-err">{aiError}</div>}

          {aiExplanation && (
            <div className="mp-ai-box">
              {aiExplanation.bestSummary && (
                <div>
                  <strong>Best:</strong> {aiExplanation.bestSummary}
                </div>
              )}
              {aiExplanation.whyNot100 && (
                <div className="mp-fail-line">
                  <strong>Why not 100%:</strong> {aiExplanation.whyNot100}
                </div>
              )}
              {aiExplanation.altComparison && (
                <div className="mp-line-contrast">
                  <strong>Contrast:</strong> {aiExplanation.altComparison}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Slim Secondary Tools Bar Below South's Hand */}
      <div className="play-tools-shell">
        <div className="play-tools-bar">
          <div className="play-tools-left">
            <button
              type="button"
              className={`quiet-tool-btn tweak-toggle-desktop-only ${showTweakOpps ? 'is-open' : ''}`}
              onClick={() => setShowTweakOpps((v) => !v)}
              aria-expanded={showTweakOpps}
              title="Pin opposing honors or adjust suit-split frequencies"
            >
              <SlidersHorizontal size={13} />
              <span>Tweak Opponents</span>
              {hasCustomWeights && <span className="tweak-active-dot" aria-hidden="true" />}
              {showTweakOpps ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            </button>
            {hasCustomWeights && onResetWeights && (
              <button
                type="button"
                className="quiet-tool-btn"
                onClick={onResetWeights}
                title="Reset all layout frequency weights to 1×"
              >
                <RotateCcw size={12} />
                <span>Reset 1×</span>
              </button>
            )}
            {((maxProbResult && maxProbIsFresh) || (activeDeal && atDealStart)) && (
              <button
                type="button"
                className="quiet-tool-btn"
                disabled={aiLoading}
                onClick={handleRunAiExplain}
                title={
                  aiConfigured
                    ? `Explain this position with ${aiProviderLabel}`
                    : 'Configure Bring-Your-Own-AI key'
                }
              >
                <Sparkles size={12} />
                <span>{aiLoading ? `Asking ${aiProviderLabel}…` : 'AI Explain'}</span>
              </button>
            )}
            {aiConfigured && !hasBuiltinAiProxy() && (
              <button
                type="button"
                className="quiet-tool-btn"
                onClick={onOpenAiSettings}
                title="AI provider & key settings"
              >
                <span>AI Settings</span>
              </button>
            )}
          </div>
        </div>

        {/* Inline Opponents Tweak Tray: Pin Honors & Adjust Suit-Split Frequencies */}
        {showTweakOpps && validation.valid && (
          <div className="opps-tweak-tray">
            {/* Key Outstanding Honors */}
            {onCyclePin && (() => {
              const playedSet = new Set(playedCards);
              const honors = validation.oppCards.filter((c) => {
                if (playedSet.has(c)) return false;
                const r = c.slice(1);
                return r === 'A' || r === 'K' || r === 'Q' || r === 'J' || r === 'T';
              });
              if (honors.length === 0) return null;
              return (
                <div className="tweak-section">
                  <div className="tweak-section-head">
                    <span>Pin Honors</span>
                    <span className="tweak-hint">Tap to cycle Any / E / W</span>
                  </div>
                  <div className="tweak-honors-row">
                    {honors.map((card) => {
                      const owner = pins[card] ?? 'unknown';
                      const disp = formatCardDisplay(card);
                      return (
                        <button
                          key={card}
                          type="button"
                          className={`tweak-honor-chip owner-${owner}`}
                          onClick={() => onCyclePin(card)}
                          title={`${disp.symbol}${disp.rank}: ${owner === 'unknown' ? 'Unpinned' : owner === 'E' ? 'East' : 'West'} — click to cycle`}
                        >
                          <span className={disp.suit === 'H' || disp.suit === 'D' ? 'suit-red' : 'suit-black'}>
                            {disp.symbol}
                            {disp.rank}
                          </span>
                          {owner !== 'unknown' && (
                            <span className="tweak-owner-tag">{owner}</span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })()}

            {/* Suit-Split Frequency Multipliers */}
            {onCycleSuitSplitWeight && possibleShapes.length > 0 && (
              <div className="tweak-section">
                <div className="tweak-section-head">
                  <span>Suit-Split Frequencies</span>
                  <span className="tweak-hint">Tap split: 1× → 3× → 10× → 0×</span>
                </div>
                <div className="tweak-splits-list">
                  {(['S', 'H', 'D', 'C'] as const).map((suit, sIdx) => {
                    const avail = validation.oppBySuit[suit].length;
                    if (avail === 0) return null;
                    const eastLens = Array.from(
                      new Set(possibleShapes.map((sh) => sh.east[sIdx])),
                    ).sort((a, b) => b - a);
                    if (eastLens.length <= 1) return null;
                    const sym = SUIT_SYMBOL[suit];
                    const red = suit === 'H' || suit === 'D';
                    return (
                      <div key={suit} className="tweak-split-row">
                        <span className={`tweak-suit-lbl ${red ? 'suit-red' : 'suit-black'}`}>
                          {sym}
                        </span>
                        <div className="tweak-split-pills">
                          {eastLens.map((eLen) => {
                            const wLen = avail - eLen;
                            const mult = suitSplitWeights[`${sIdx}:${eLen}`] ?? 1;
                            const stateCls =
                              mult === 0
                                ? 'is-excluded'
                                : mult > 1
                                  ? 'is-boosted'
                                  : '';
                            return (
                              <button
                                key={eLen}
                                type="button"
                                className={`tweak-split-pill ${stateCls}`}
                                onClick={() => onCycleSuitSplitWeight(sIdx, eLen)}
                                title={`West ${wLen}${sym}, East ${eLen}${sym} — currently ${mult === 0 ? 'excluded (0×)' : `${mult}×`}`}
                              >
                                <span>
                                  W{wLen}–E{eLen}
                                </span>
                                {mult !== 1 && (
                                  <span className="tweak-split-mult">
                                    {mult === 0 ? '0×' : `${mult}×`}
                                  </span>
                                )}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {onOpenConstraints && (
              <div className="tweak-footer">
                <button
                  type="button"
                  className="details-edit-btn"
                  onClick={onOpenConstraints}
                >
                  <SlidersHorizontal size={11} />
                  <span>Full Shape Weights</span>
                </button>
              </div>
            )}
          </div>
        )}

        {/* Always-expanded Details Panel */}
        <div className="details-drawer">
            <div className="details-row">
              <span className="details-constraints-text">{constraintSummary}</span>
              {onOpenConstraints && (
                <button
                  type="button"
                  className="details-edit-btn"
                  onClick={onOpenConstraints}
                >
                  <SlidersHorizontal size={11} />
                  <span>Edit</span>
                </button>
              )}
            </div>

            <div className="details-stats-row">
              {freshResult ? (
                <>
                  <span>{formatNumber(freshResult.nodes)} nodes</span>
                  <span>·</span>
                  <span>{formatMs(freshResult.elapsedMs)}</span>
                </>
              ) : isSolving && progress ? (
                <>
                  <span>{formatNumber(progress.nodes)} nodes</span>
                  <span>·</span>
                  <span>{formatMs(progress.elapsedMs)}</span>
                </>
              ) : (
                <span>{activePreset ? activePreset.subtitle : 'Custom Deal'}</span>
              )}
            </div>

            {activePreset && (
              <p className="table-preset-note">{activePreset.description}</p>
            )}
        </div>
      </div>
    </div>
  );
};
