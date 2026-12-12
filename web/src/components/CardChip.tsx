import React from 'react';
import { formatCardDisplay, isRedSuit } from '../bridge';
import type { PinOwner } from '../types';

interface CardChipProps {
  card: string;
  onClick?: () => void;
  disabled?: boolean;
  pinOwner?: PinOwner;
  isBest?: boolean;
  badgeText?: string;
  title?: string;
}

export const CardChip: React.FC<CardChipProps> = ({
  card,
  onClick,
  disabled = false,
  pinOwner,
  isBest = false,
  badgeText,
  title,
}) => {
  const { suit, symbol, rank } = formatCardDisplay(card);
  const red = isRedSuit(suit);

  const classes = ['card-chip'];
  if (!onClick) classes.push('static');
  if (pinOwner === 'E') classes.push('pin-east');
  if (pinOwner === 'W') classes.push('pin-west');
  if (isBest) classes.push('best-move');

  const content = (
    <>
      <span className={red ? 'suit-red' : 'suit-black'}>{symbol}</span>
      <span className={red ? 'suit-red' : 'suit-black'}>{rank}</span>
      {isBest && <span className="card-chip-badge best">{badgeText ?? '★'}</span>}
      {!isBest && pinOwner === 'E' && <span className="card-chip-badge east">E</span>}
      {!isBest && pinOwner === 'W' && <span className="card-chip-badge west">W</span>}
    </>
  );

  if (!onClick) {
    return (
      <span className={classes.join(' ')} title={title}>
        {content}
      </span>
    );
  }

  return (
    <button
      type="button"
      className={classes.join(' ')}
      onClick={onClick}
      disabled={disabled}
      title={title}
    >
      {content}
    </button>
  );
};
