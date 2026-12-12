import React from 'react';
import { formatCardDisplay, isRedSuit } from '../bridge';

export type ScoreTier = 'optimal' | 'sub1' | 'sub2';

export function getScoreTier(
  score: number,
  bestScore: number,
  isDeclarer: boolean,
): ScoreTier {
  if (isDeclarer) {
    if (score >= bestScore) return 'optimal';
    if (score === bestScore - 1) return 'sub1';
    return 'sub2';
  } else {
    if (score <= bestScore) return 'optimal';
    if (score === bestScore + 1) return 'sub1';
    return 'sub2';
  }
}

export interface ProbBadgeItem {
  pct: number;
  colorIdx: number;
}

export interface PlayingCardProps {
  card: string;
  size: 'north' | 'south' | 'trick';
  isTurn?: boolean;
  isLegal?: boolean;
  isBest?: boolean;
  score?: number;
  scoreTier?: ScoreTier;
  probBadges?: ProbBadgeItem[];
  highlightColorIdx?: number;
  isLineHighlighted?: boolean;
  disabled?: boolean;
  onClick?: () => void;
  onMouseEnter?: () => void;
  onMouseLeave?: () => void;
  style?: React.CSSProperties;
  title?: string;
}

export const PlayingCard: React.FC<PlayingCardProps> = ({
  card,
  size,
  isTurn = false,
  isLegal = false,
  isBest = false,
  score,
  scoreTier,
  probBadges,
  highlightColorIdx,
  isLineHighlighted = false,
  disabled = false,
  onClick,
  onMouseEnter,
  onMouseLeave,
  style,
  title,
}) => {
  const { suit, symbol, rank } = formatCardDisplay(card);
  const red = isRedSuit(suit);

  const classes = [
    'pcard',
    `pcard-${size}`,
    red ? 'pcard-red' : 'pcard-black',
  ];

  if (size !== 'trick') {
    if (isTurn && isLegal) {
      classes.push('pcard-playable');
      if (scoreTier === 'optimal' || (score === undefined && isBest)) {
        classes.push('pcard-optimal');
      }
      if (isLineHighlighted) {
        const cIdx = highlightColorIdx ?? probBadges?.[0]?.colorIdx ?? 0;
        classes.push(`pcard-line-hover line-hover-${cIdx % 4}`);
      }
    } else if (isTurn && !isLegal) {
      classes.push('pcard-illegal');
    } else {
      classes.push('pcard-idle');
    }
  }

  const showBadge = size !== 'trick' && isTurn && isLegal && score !== undefined && scoreTier;
  const showProbBadges = size !== 'trick' && isTurn && isLegal && probBadges && probBadges.length > 0;

  const inner = (
    <>
      {showBadge && (
        <span
          className={`pcard-score-badge tier-${scoreTier}`}
          aria-label={`${score} sure tricks`}
        >
          {score}
        </span>
      )}
      {showProbBadges && (
        <span className="pcard-prob-stack">
          {probBadges.map((b, i) => (
            <span
              key={i}
              className={`pcard-prob-badge line-color-${b.colorIdx % 4}`}
              aria-label={`${Math.round(b.pct)}% chance`}
            >
              {Math.round(b.pct)}%
            </span>
          ))}
        </span>
      )}
      <div className="pcard-corner">
        <span className="pcard-rank">{rank}</span>
        <span className="pcard-pip">{symbol}</span>
      </div>
      <div className="pcard-center" aria-hidden="true">
        {symbol}
      </div>
    </>
  );

  if (size === 'trick' || !onClick) {
    return (
      <div
        className={classes.join(' ')}
        style={style}
        title={title}
        onMouseEnter={onMouseEnter}
        onMouseLeave={onMouseLeave}
      >
        {inner}
      </div>
    );
  }

  return (
    <button
      type="button"
      className={classes.join(' ')}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
      disabled={disabled}
      style={style}
      title={title}
      aria-label={`Play ${rank} of ${suit}${score !== undefined ? `, ${score} sure tricks` : ''}`}
    >
      {inner}
    </button>
  );
};
